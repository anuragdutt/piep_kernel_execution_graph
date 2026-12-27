"""What the measuring programs run: prompts, memory needs, and single modules with the inputs they get in a real pass."""
import torch
import torch.distributed as dist

from engine.models import MODELS  # noqa: F401  (re-exported for the programs)

from .settings import BATCHES, PROMPTS

MARGIN = 2**29  # bytes per GPU kept free on top of the estimate
PARTS = {"norm": ("norm1", "norm2"), "attention": ("attention",), "mlp": ("mlp",), "moe_mlp": ("mlp",)}


def prompts(engine, batch, length):
    """The same random token numbers in every run; in DP, this GPU's share of the batch. A shorter prompt is the start
    of the longer one and a smaller batch the first rows of the larger one."""
    table = torch.randint(10, 30000, (max(BATCHES), max(PROMPTS)), generator=torch.Generator().manual_seed(0))
    assert batch <= table.shape[0] and length <= table.shape[1]
    tokens = table[:batch, :length]
    return (tokens.chunk(engine.gpus)[engine.rank] if engine.mode == "dp" else tokens).cuda()


def share(engine, batch):
    """Sequences per GPU."""
    return batch // engine.gpus if engine.mode == "dp" else batch


def cache_bytes(engine, batch, max_len):
    return 2 * len(engine.blocks) * batch * engine.kv_heads * max_len * engine.config.head_dim * 2


def pass_bytes(engine, batch, length):
    """Upper limit of the intermediate results of a pass over `length` tokens per sequence. The largest are those of
    the norm (in FP32), the MLP or the attention; the residual is kept next to them."""
    c, split = engine.config, engine.gpus if engine.mode == "tp" else 1
    norm = 2 * c.hidden + 16 * c.hidden
    f = c.ffn // split
    mlp = 2 * (3 * c.hidden + 4 * f) + (2 * 8 * c.hidden if c.experts else 0)
    attention = 2 * (2 * c.hidden + 5 * (engine.heads + 2 * engine.kv_heads) * c.head_dim)
    return batch * length * max(norm, mlp, attention)


def smallest_on_all(engine, value):
    value = torch.tensor([value], dtype=torch.int64, device="cuda")
    if engine.gpus > 1:
        dist.all_reduce(value, op=dist.ReduceOp.MIN)
    return value.item()


def free_bytes():
    return torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()


def prepare(engine, batch, longest_pass, max_len):
    """Allocate the KV cache for `batch` sequences on this GPU. False if that does not fit on every GPU."""
    engine.caches, engine.batch, engine.max_len = [], 0, max_len
    torch.cuda.empty_cache()
    need = cache_bytes(engine, batch, max_len) + pass_bytes(engine, batch, longest_pass) + MARGIN
    if not smallest_on_all(engine, int(need < free_bytes())):
        return False
    engine.allocate(batch)
    return True


def weight_bytes(engine):
    """Weights on this GPU."""
    seen, total, stack = set(), 0, [engine.embedding, engine.norm, engine.head, *engine.blocks]
    while stack:
        x = stack.pop()
        if isinstance(x, torch.Tensor):
            total += x.numel() * x.element_size()
        elif isinstance(x, list):
            stack += x
        elif hasattr(x, "__dict__") and id(x) not in seen:
            seen.add(id(x))
            stack += vars(x).values()
    return total


def fits_on_paper(engine, batch, longest_pass, max_len, gpu_bytes):
    """As prepare(), but calculated, for an engine on the "meta" device. For planning; the programs test it for real."""
    return weight_bytes(engine) + cache_bytes(engine, batch, max_len) + pass_bytes(engine, batch, longest_pass) + MARGIN < gpu_bytes


class Keep:
    """Stands in for a module during one pass and keeps its input, on the GPU or, during the pass, on the CPU."""

    def __init__(self, module, on_cpu=False):
        self.module, self.on_cpu, self.input = module, on_cpu, None

    def __call__(self, x, *rest):
        self.input = x.cpu() if self.on_cpu else x
        return self.module(x, *rest)


@torch.inference_mode()
def module_calls(engine, module, tokens, pos):
    """[function without arguments], each one call of `module` with its own weights and the input it gets in the pass
    over `tokens` at position `pos`. The pass is run once to collect the inputs. If they do not all fit into memory,
    only some blocks are used, evenly spaced; the list has the same length on every GPU. If not even one block's inputs
    fit next to the pass, they wait on the CPU until it is over. Empty if this GPU does not run the module. The KV cache
    must already hold the tokens before `pos`; a call writes the same values again."""
    if module == "embedding":
        engine.forward(tokens, pos)
        return [lambda: engine.embedding(tokens)] if engine.embedding else []
    if module == "head":
        keep = engine.head and Keep(engine.head)
        engine.head = keep
        engine.forward(tokens, pos)
        if keep:
            engine.head = keep.module
            return [lambda: engine.head(keep.input)]
        return []
    names = PARTS[module]
    torch.cuda.empty_cache()
    room = free_bytes() - pass_bytes(engine, *tokens.shape) - MARGIN
    size = tokens.numel() * engine.config.hidden * 2 * len(names)
    fit = smallest_on_all(engine, min(len(engine.blocks), room // size))
    count = max(1, fit)
    chosen = [i * len(engine.blocks) // count for i in range(count)]
    kept = []
    for i in chosen:
        for name in names:
            keep = Keep(getattr(engine.blocks[i], name), on_cpu=fit < 1)
            setattr(engine.blocks[i], name, keep)
            kept.append((engine.blocks[i], name, keep, engine.caches[i]))
    engine.forward(tokens, pos)
    calls = []
    for block, name, keep, cache in kept:
        setattr(block, name, keep.module)
        keep.input = keep.input.cuda()  # no copy if it is there already
        rest = (pos, cache) if name == "attention" else ()
        calls.append(lambda f=keep.module, x=keep.input, rest=rest: f(x, *rest))
    return calls


def fill_cache(engine, prompt, tokens_in_cache):
    """Run a real prefill and as many decode steps as needed. Returns the tokens [batch, tokens_in_cache] in the cache."""
    length = min(prompt.shape[1], tokens_in_cache)
    tokens = [prompt[:, :length]]
    with torch.inference_mode():
        new = engine.forward(tokens[0], 0)
        for pos in range(length, tokens_in_cache):
            tokens.append(new)
            new = engine.forward(new, pos)
    return torch.cat(tokens, 1)


markers = 16  # kernels before every recording, see gpu_kernels()


def gpu_kernels(function):
    """[(is communication, start ns, end ns)] of every kernel this GPU ran, in order, from the GPU profiler (CUPTI, as in
    nsys). When it is used again in a program that has run for a while, it loses the first kernels of the recording, and
    more of them the longer the program runs. So marker kernels go first, twice as many once half of them get lost.
    Callers must still check the number of kernels."""
    global markers
    from torch.profiler import ProfilerActivity, profile
    marker = torch.zeros(1, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(markers):
            marker.bitwise_xor_(1)  # an operation that no model uses
        function()
        torch.cuda.synchronize()
    found, kept = [], 0
    for e in p.profiler.kineto_results.events():
        name = e.name().lower()
        if e.device_type() != torch.profiler.DeviceType.CUDA or name.startswith(("memcpy", "memset", "nccl:")):
            continue
        if "bitwisexor" in name.replace("_", ""):
            kept += 1
        else:
            found.append(("nccl" in name, e.start_ns(), e.start_ns() + e.duration_ns()))
    if kept <= markers // 2:
        markers *= 2
    return sorted(found, key=lambda k: k[1])


class OneAtATime:
    """In PP only one GPU works and the others wait in a posted receive. Runs function() `times` on GPU `active` while
    the others do just that. With active=None (TP and DP) all GPUs run it."""

    def __init__(self, engine_or_gpus, rank=None):
        self.gpus = engine_or_gpus if isinstance(engine_or_gpus, int) else engine_or_gpus.gpus
        self.rank = rank if rank is not None else engine_or_gpus.rank
        self.flag = torch.zeros(1, device="cuda")

    def __call__(self, active, function, times, others_take_part=()):
        if active is None or self.rank == active or self.rank in others_take_part:
            for _ in range(times):
                function()
        if active is None:
            return
        for other in range(self.gpus):
            if other != active and other not in others_take_part:
                if self.rank == active:
                    dist.send(self.flag, other)
                elif self.rank == other:
                    dist.recv(self.flag, active)
