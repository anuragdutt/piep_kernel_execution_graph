#!/usr/bin/env python3
"""List every GPU kernel and memory copy that each module starts, as recorded by the GPU profiler (CUPTI).

    python -m engine.check_kernels --model vicuna-7b

Runs on one GPU with the first two blocks. A kernel that is not in the source of layers.py would show up here.
"""
import argparse
from collections import Counter

import torch
from torch.profiler import ProfilerActivity, profile

from .engine import Engine
from .launch import launch
from .models import MODELS


def kernels(function):
    function()  # first call: allocations and one-time setup
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        function()
        torch.cuda.synchronize()
    return [e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]


def short(name):
    for noise in ("void ", "at::native::", "(anonymous namespace)::", "_GLOBAL__N__"):
        name = name.replace(noise, "")
    return name[:110]


@torch.inference_mode()
def run(rank, gpus, model):
    e = Engine(model, blocks=2, max_len=600)
    e.allocate(8)
    c, block, cache = e.config, e.blocks[0], e.caches[0]
    for phase, length, pos in (("prompt", 512, 0), ("generation", 1, 512)):
        tokens = torch.randint(10, 1000, (8, length), device=e.device)
        x = torch.randn(8, length, c.hidden, device=e.device, dtype=e.dtype)
        modules = {"embedding": lambda: e.embedding(tokens), "norm": lambda: block.norm1(x),
                   "attention": lambda: block.attention(x, pos, cache), "mlp": lambda: block.mlp(x),
                   "head": lambda: e.head(x[:, -1:]), "block": lambda: block(x, pos, cache),
                   "whole step, 2 blocks": lambda: e.next_token(e.forward(tokens, pos), 8)}
        for name, function in modules.items():
            found = kernels(function)
            print(f"\n{model} {phase} {name}: {len(found)} kernels")
            if name in ("embedding", "norm", "attention", "mlp", "head"):
                for kernel, n in Counter(map(short, found)).items():
                    print(f"   {n} x {kernel}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="vicuna-7b")
    launch(run, 1, parser.parse_args().model)


if __name__ == "__main__":
    main()
