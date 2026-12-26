"""The module graph: every module call of one pass, in the order the engine makes them, and what each one depends on.

The graph is traced from the engine's own code with torch.fx, as in section IV-A of the paper. A node is one call of a
module object from layers.py, or a residual addition; a module is never opened up further. The engine is built on the
"meta" device: tensors have shapes but no numbers, so even the 70B model is traced in seconds without a GPU.

Phases: "prefill" (the whole prompt at once), "decode" (one token), and "end" (DP only: AllGather after the last token).
"""
import operator
from dataclasses import asdict, dataclass, field

import torch
import torch.fx

from .engine import Engine
from .layers import AllGather, AllReduce, KVCache, MoE, Receive, ReturnToken, Send

PHASES = ("prefill", "decode", "end")
COMMUNICATION = ("allreduce", "transfer", "token_return", "allgather")


@dataclass
class Node:
    name: str           # block3.attention
    module: str         # attention
    gpu: str            # "all" (every GPU does the same at the same time), "1", or "0>1"
    inputs: list = field(default_factory=list)  # names of the nodes it needs
    input: tuple = ()   # shapes on one GPU
    output: tuple = ()
    weights: tuple = ()  # (name, shape) of everything it reads besides its input


class Leaf(torch.nn.Module):
    """One module object of the engine, as torch.fx wants to see it."""

    def __init__(self, target, kind, label):
        super().__init__()
        self.target, self.kind, self.label = target, kind, label

    def forward(self, *args):
        return self.target(*args)


class Tracer(torch.fx.Tracer):
    def is_leaf_module(self, m, name):
        return isinstance(m, Leaf)

    def create_arg(self, a):
        return a.label if isinstance(a, KVCache) else super().create_arg(a)


class Pass(torch.nn.Module):
    """One pass of an engine whose module objects are replaced by Leafs. The engine's code itself is not changed."""

    def __init__(self, engine, function):
        super().__init__()
        self.function, self.caches = function, {}
        for name, kind in (("embedding", "embedding"), ("norm", "norm"), ("head", "head"), ("receive", "receive"),
                           ("send", "send"), ("return_token", "token_return"), ("all_gather", "allgather")):
            if getattr(engine, name):
                setattr(engine, name, self._leaf(getattr(engine, name), kind, {"norm": "last_norm"}.get(name, name)))
        for i, (block, cache) in enumerate(zip(engine.blocks, engine.caches), engine.first):
            cache.label = f"cache{i}"
            self.caches[cache.label] = cache
            for name, kind in (("norm1", "norm"), ("attention", "attention"), ("norm2", "norm"),
                               ("mlp", "moe_mlp" if isinstance(block.mlp, MoE) else "mlp")):
                setattr(block, name, self._leaf(getattr(block, name), kind, f"block{i}.{name}"))
            if block.reduce:
                block.reduce = AfterEachHalf(self._leaf(block.reduce, "allreduce", f"block{i}.allreduce1"),
                                             self._leaf(block.reduce, "allreduce", f"block{i}.allreduce2"))

    def _leaf(self, target, kind, label):
        leaf = Leaf(target, kind, label)
        self.add_module(label.replace(".", "_"), leaf)
        return leaf

    def forward(self, tokens, pos):
        return self.function(tokens, pos)


class AfterEachHalf:
    """A block calls its one AllReduce object twice; this gives the two calls their own names."""

    def __init__(self, first, second):
        self.leafs, self.calls = (first, second), 0

    def __call__(self, x):
        self.calls += 1
        return self.leafs[(self.calls - 1) % 2](x)


class Runner(torch.fx.Interpreter):
    """Runs a traced pass module by module, exactly in graph order. Used to get the shapes, and by the tests to show
    that the listed modules together do what the engine does."""

    def __init__(self, traced, meta=True):
        super().__init__(traced[0], garbage_collect_values=False)
        self.caches, self.shapes, self.meta = traced[1].caches, {}, meta

    def call_module(self, target, args, kwargs):
        leaf = self.module.get_submodule(target)
        args = [self.caches.get(a, a) if isinstance(a, str) else a for a in args]
        if self.meta and isinstance(leaf.target, (AllReduce, AllGather, MoE, Send, Receive, ReturnToken)):
            out = without_numbers(leaf.target, args)  # these cannot run without other GPUs or real numbers
        else:
            out = leaf(*args)
        given = args[0].shape if isinstance(args[0], torch.Tensor) else ()
        self.shapes[target] = (tuple(given), tuple(out.shape) if out is not None else ())
        return out


def without_numbers(module, args):
    if isinstance(module, Send):
        return None
    if isinstance(module, Receive):
        return torch.empty(*args, module.hidden, device="meta", dtype=module.dtype)
    if isinstance(module, AllGather):
        return torch.empty(module.gpus * args[0].shape[0], args[0].shape[1], device="meta", dtype=args[0].dtype)
    return torch.empty_like(args[0])


def trace(engine, function=None):
    """(fx graph module, Pass). This replaces the engine's module objects, so build a new engine for normal use."""
    root = Pass(engine, function or engine.forward)
    graph = Tracer().trace(root)
    return torch.fx.GraphModule(root, graph), root


def weights_of(module):
    """[(name, shape)] of the tensors a module holds."""
    if isinstance(module, MoE):
        return (("gate", tuple(module.gate.shape)),
                *((f"{len(module.experts)}x {n}", s) for n, s in weights_of(module.experts[0])))
    out = []
    for name, value in vars(module).items():
        if isinstance(value, torch.Tensor):
            out.append((name, tuple(value.shape)))
        elif name in ("q_norm", "k_norm") and value:
            out.append((name, tuple(value.weight.shape)))
    return tuple(out)


def one_gpu(model, mode, rank, gpus, phase, batch, length, pos, blocks=None):
    """Nodes of one GPU. `batch` is what this GPU works on (in DP: its share)."""
    engine = Engine(model, mode, rank, gpus, max_len=pos + length, blocks=blocks, device="meta", attention_kernel="math")
    engine.allocate(batch)
    function = (lambda tokens, pos: engine.finish(tokens)) if phase == "end" else None
    traced = trace(engine, function)
    runner = Runner(traced)
    with torch.inference_mode():
        runner.run(torch.zeros(batch, length, dtype=torch.int64, device="meta"), pos)
    nodes, source = [], {}  # source: which listed nodes a value comes from
    adds = 0
    for n in traced[0].graph.nodes:
        before = list(dict.fromkeys(s for a in n.all_input_nodes for s in source.get(a, ())))
        if n.op == "call_module":
            leaf = traced[0].get_submodule(n.target)
            given, out = runner.shapes[n.target]
            node = Node(leaf.label, leaf.kind, str(rank), before, given, out, weights_of(leaf.target))
        elif n.op == "call_function" and n.target is operator.add:
            block, adds = engine.first + adds // 2, adds + 1
            shape = tuple(runner.env[n].shape)
            node = Node(f"block{block}.add{2 - adds % 2}", "add", str(rank), before, shape, shape)
        else:  # inputs, outputs and views do no work
            source[n] = before
            continue
        nodes.append(node)
        source[n] = [node.name]
    return nodes


def module_graph(model, mode, gpus, phase, batch, length, pos, blocks=None):
    """Nodes of one pass over all GPUs, in order. `batch` is the total; `pos` is the number of tokens in the KV cache."""
    if phase == "end" and mode != "dp":
        return []
    share = batch // gpus if mode == "dp" else batch
    if mode != "pp":  # all GPUs do the same at the same time
        nodes = one_gpu(model, mode, 0, gpus, phase, share, length, pos, blocks)
        for n in nodes:
            n.gpu = "all"
        return nodes
    nodes = []
    for rank in range(gpus):  # one GPU after the other; a send and its receive are one transfer
        part = one_gpu(model, mode, rank, gpus, phase, share, length, pos, blocks)
        for n in part:
            if n.module == "receive":
                sent = nodes[-1]
                assert sent.module == "send" and sent.input == n.output
                nodes[-1] = Node(f"transfer{rank - 1}", "transfer", f"{rank - 1}>{rank}", sent.inputs, sent.input, n.output)
                for later in part:
                    later.inputs = [nodes[-1].name if i == "receive" else i for i in later.inputs]
            elif n.module != "token_return" or rank == gpus - 1:
                if n.module == "token_return":
                    n.gpu = f"{gpus - 1}>0"
                nodes.append(n)
    return nodes


def as_dicts(nodes):
    return [asdict(n) for n in nodes]
