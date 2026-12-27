"""Functions that run in the GPU processes of the multi-GPU tests."""
import torch

from engine.engine import Engine

BATCH, PROMPT, TOTAL = 8, 24, 40


def tokens():
    return torch.randint(0, 500, (BATCH, TOTAL), generator=torch.Generator().manual_seed(2))


@torch.inference_mode()
def logits_and_tokens(rank, gpus, folders, modes, path):
    """Logits of every position after a prefill and single steps, and generated tokens, for each model and mode."""
    out = {}
    for folder in folders:
        for mode in modes:
            engine = Engine(folder, mode, rank, gpus, torch.float32, "math", max_len=TOTAL)
            mine = tokens() if mode != "dp" else tokens().chunk(gpus)[rank]
            mine = mine.cuda()
            engine.allocate(len(mine))
            steps = [engine.logits(mine[:, :PROMPT], 0)]
            steps += [engine.logits(mine[:, i:i + 1], i) for i in range(PROMPT, TOTAL)]
            generated = engine.generate(mine[:, :PROMPT], TOTAL - PROMPT)
            out[folder, mode] = (torch.cat(steps, 1).cpu() if engine.is_last else None, generated.cpu())
    torch.save(out, f"{path}/{gpus}.{rank}")


class Recorded:
    """Stands in for a module and notes that it was called, and with which sizes."""

    def __init__(self, module, name, calls):
        self.module, self.name, self.calls = module, name, calls

    def __call__(self, *args):
        out = self.module(*args)
        given = tuple(args[0].shape) if isinstance(args[0], torch.Tensor) else ()
        self.calls.append((self.name, given, tuple(out.shape) if out is not None else ()))
        return out

    def __getattr__(self, name):
        return getattr(self.module, name)


class Halves:
    def __init__(self, reduce, block, calls):
        self.both, self.n = [Recorded(reduce, f"block{block}.allreduce{i}", calls) for i in (1, 2)], 0

    def __call__(self, x):
        self.n += 1
        return self.both[(self.n - 1) % 2](x)


def record(engine):
    calls = []
    for name in ("embedding", "norm", "head", "receive", "send", "return_token", "all_gather"):
        if getattr(engine, name):
            setattr(engine, name, Recorded(getattr(engine, name), "last_norm" if name == "norm" else name, calls))
    for i, b in enumerate(engine.blocks, engine.first):
        for name in ("norm1", "attention", "norm2", "mlp"):
            setattr(b, name, Recorded(getattr(b, name), f"block{i}.{name}", calls))
        if b.reduce:
            b.reduce = Halves(b.reduce, i, calls)
    return calls


@torch.inference_mode()
def graph_against_engine(rank, gpus, folders, path):
    """For each model and mode: the calls the engine really makes, those in the graph, and whether running the graph
    module by module gives the engine's result."""
    from engine.graph import Runner, one_gpu, trace
    out = {}
    for folder in folders:
        for mode in ("tp", "pp", "dp"):
            if gpus == 1 and mode != "tp":
                continue
            prompt = (tokens() if mode != "dp" else tokens().chunk(gpus)[rank])[:, :PROMPT].cuda()
            build = lambda: Engine(folder, mode, rank, gpus, torch.float32, "math", max_len=TOTAL)  # noqa: E731
            engine = build()
            engine.allocate(len(prompt))
            calls = record(engine)
            expected, real = [], {}
            token = prompt
            for phase, pos in (("prefill", 0), ("decode", PROMPT)):
                calls.clear()
                token = engine.forward(token, pos)
                expected.append(token.cpu())
                real[phase] = list(calls)
            calls.clear()
            engine.finish(torch.cat([token] * 5, 1))
            real["end"] = list(calls)
            graph = {phase: [(n.name, n.input, n.output) for n in one_gpu(folder, mode, rank, gpus, phase, len(prompt),
                                                                          length, pos) if n.module != "add"]
                     for phase, length, pos in (("prefill", PROMPT, 0), ("decode", 1, PROMPT), ("end", 5, 0))}
            engine = build()
            engine.allocate(len(prompt))
            traced, got, token = trace(engine), [], prompt
            for pos in (0, PROMPT):  # the same graph serves both phases
                token = Runner(traced, meta=False).run(token, pos)
                got.append(token.cpu())
            out[folder, mode] = real, graph, all(torch.equal(a, b) for a, b in zip(got, expected))
    torch.save(out, f"{path}/graph{gpus}.{rank}")


def one_at_a_time(rank, gpus, path):
    """How often each GPU ran the function when GPU 0, 1, 2 was active, and with all active."""
    from experiments.workload import OneAtATime
    runner, counts = OneAtATime(gpus, rank), []
    for active in (0, 1, 2, None):
        done = []
        runner(active, lambda: done.append(1), 5)
        torch.cuda.synchronize()
        counts.append(len(done))
    torch.save(counts, f"{path}/{rank}")


def allreduce_kernels(rank, gpus, path):
    """Kernel names of AllReduces of 64 KiB and 64 MiB, and the bytes the PCIe counters of this GPU saw for the large."""
    import pynvml as nvml
    from engine.check_kernels import kernels
    from engine.layers import AllReduce
    from experiments.features import volume
    nvml.nvmlInit()
    handle, reduce, names, size, times = nvml.nvmlDeviceGetHandleByIndex(rank), AllReduce(), [], 2**26, 50

    def counters():
        out = []
        for field in (nvml.NVML_FI_DEV_PCIE_COUNT_TX_BYTES, nvml.NVML_FI_DEV_PCIE_COUNT_RX_BYTES):
            value = nvml.nvmlDeviceGetFieldValues(handle, [field])[0]
            if value.nvmlReturn != nvml.NVML_SUCCESS:
                return None
            out.append(value.value.ullVal)
        return out

    for bytes_ in (2**16, size):
        x = torch.zeros(bytes_ // 2, dtype=torch.float16, device="cuda")
        names += [n for n in kernels(lambda: [reduce(x) for _ in range(4)]) if "nccl" in n.lower() and "kernel" in n.lower()]
    before = counters()
    for _ in range(times):
        reduce(x)
    torch.cuda.synchronize()
    after = counters()
    sent, received = (b - a for a, b in zip(before, after)) if before and after else (None, None)
    torch.save((names, sent, received, times * volume("allreduce", gpus, size)), f"{path}/{gpus}.{rank}")


def recordings_after_a_while(rank, gpus):
    """The profiler, normal work for several seconds, the profiler again: the sequence in which it loses kernels."""
    from engine.layers import AllReduce
    from experiments import workload
    reduce, small, big = AllReduce(), *(torch.zeros(n, device="cuda", dtype=torch.float16) for n in (32768, 16777216))
    counts = []
    for _ in range(4):
        kernels = workload.gpu_kernels(lambda: [reduce(small) for _ in range(100)])
        counts.append((len(kernels), sum(k[0] for k in kernels)))
        for _ in range(4000):
            reduce(big)
        torch.cuda.synchronize()
    assert counts == [(100, 100)] * 4, counts


def repeated_allreduce(rank, gpus):
    from experiments.run_communication import operation
    call, _ = operation("allreduce", rank, gpus, 65536, None)
    for _ in range(100):
        x = call()
        assert torch.isfinite(x).all() and (x != 0).float().mean() > 0.95


def memory_setting(rank, gpus):
    torch.zeros(1, device="cuda")
    assert torch.cuda.memory._snapshot()["allocator_settings"]["expandable_segments"]


def one_gpu_fails(rank, gpus):
    """GPU 0 fails in the middle of a pass, while the other one goes on and waits for it in an AllReduce."""
    from engine.layers import AllReduce
    reduce, x = AllReduce(), torch.zeros(2**27, device="cuda", dtype=torch.float16)
    for number in range(20):
        if rank == 0 and number == 10:
            raise RuntimeError("made-up failure")
        reduce(x)
    torch.cuda.synchronize()


@torch.inference_mode()
def steps_without_allreduce(rank, gpus, folder, path):
    """Kernels and results of a decode step with and without its AllReduces, and with them once more."""
    from engine.check_kernels import kernels
    from experiments.allreduce_test import allreduces, profile_steps
    engine = Engine(folder, "tp", rank, gpus, max_len=TOTAL)  # FP16 and the attention kernel of the real runs
    mine = tokens().cuda()
    engine.allocate(BATCH)
    engine.forward(mine, 0)
    token, pos, out, rows = mine[:, -1:], TOTAL - 1, {}, {}
    logits = {}

    def several(n):
        for _ in range(n):
            engine.forward(token, pos)

    for name, on in (("with", True), ("without", False), ("again", True)):
        with allreduces(engine, on):
            logits[name] = engine.logits(token, pos).cpu()
            out[name] = kernels(lambda: several(1))
            rows[on] = profile_steps(engine, several, 2 * len(engine.blocks) if on else 0)[rank]
    out.update(rows=rows, finite=all(bool(torch.isfinite(x).all()) for x in logits.values()),
               same_result_afterwards=torch.equal(logits["with"], logits["again"]),
               other_result_without=not torch.equal(logits["with"], logits["without"]))
    torch.save(out, f"{path}/{gpus}.{rank}")
