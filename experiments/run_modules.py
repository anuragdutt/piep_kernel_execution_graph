#!/usr/bin/env python3
"""Energy and resource use of every module, run on its own with the code and tensor sizes of the full model.

    python -m experiments.run_modules --model vicuna-7b --gpus 2

Each window repeats one module for at least 30 s. One pass calls it once for every block of the model, each time with
that block's own weights and KV cache, as the full run does. Prompt processing works on 512 tokens at once; generation
on one token, with the attention measured at three context lengths. power_logger.py records GPU, CPU and memory use.

The module's own launch cost is part of its window: with one token the small modules are limited by how fast Python
starts kernels, not by the GPU. build_dataset.py compares the sum of the modules with the full run.
"""
import argparse

import torch

from engine.engine import Engine
from engine.launch import launch, require_free_gpus
from engine.models import MODELS

from .measure import Run, Windows
from .run_model import fits


def passes(engine, batch, length, pos):
    """{module: function that calls it once per block (embedding and head: once)}"""
    c, blocks, caches = engine.config, engine.blocks, engine.caches
    tokens = torch.randint(10, 30000, (batch, length), generator=torch.Generator().manual_seed(1)).cuda()
    x = engine.embedding(tokens)
    last = x[:, -1:]

    def each_block(call):
        def one_pass():
            for block, cache in zip(blocks, caches):
                call(block, cache)
        return one_pass

    out = {"embedding": (1, lambda: engine.embedding(tokens)),
           "norm": (2 * len(blocks), each_block(lambda b, _: (b.norm1(x), b.norm2(x)))),
           "attention": (len(blocks), each_block(lambda b, cache: b.attention(x, pos, cache))),
           "mlp": (len(blocks), each_block(lambda b, _: b.mlp(x))),
           "head": (1, lambda: engine.next_token(engine.head(last), batch))}
    if engine.reduce:
        y = torch.zeros_like(x)  # zeros: the sum stays finite however often it is repeated
        out["allreduce"] = (2 * len(blocks), each_block(lambda b, _: (b.reduce(y), b.reduce(y))))
    return out


def run(rank, gpus, args, folder):
    windows = Windows(folder, rank, gpus)
    longest = args.prompt + args.new_tokens
    engine = Engine(args.model, "tp", rank, gpus, max_len=longest)
    windows.idle("idle_loaded", args.idle)
    contexts = [args.prompt, args.prompt + args.new_tokens // 2, longest - 1]
    with torch.inference_mode():
        for batch in args.batches:
            if not fits(engine, batch, longest):
                with windows.window("skipped", model=args.model, gpus=gpus, batch=batch, reason="does not fit"):
                    pass
                continue
            engine.allocate(batch)
            plan = []
            for phase, length, pos in [("prompt", args.prompt, 0)] + [("generation", 1, c) for c in contexts]:
                for module, (calls, one_pass) in passes(engine, batch, length, pos).items():
                    if module not in args.modules or (pos > args.prompt and module != "attention"):
                        continue  # only attention depends on the context length
                    what = dict(model=args.model, mode="tp", gpus=gpus, module=module, phase=phase, batch=batch,
                                length=length, context=pos)
                    plan.append((what, calls, one_pass, windows.repeats(one_pass, args.seconds)))
            for repeat in range(args.repeats):  # all modules once, then all again: slow drift shows up between repeats
                for what, calls, one_pass, n in plan:
                    with windows.window("module", **what, calls=n * calls, repeat=repeat):
                        for _ in range(n):
                            one_pass()
            if rank == 0:
                print(f"{args.model} tp{gpus} batch {batch}: done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="vicuna-7b")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--modules", nargs="+", default=["embedding", "norm", "attention", "mlp", "head", "allreduce"])
    parser.add_argument("--prompt", type=int, default=512)
    parser.add_argument("--new-tokens", type=int, default=1024, help="longest context = prompt + new tokens")
    parser.add_argument("--seconds", type=float, default=30, help="minimum length of a window")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--idle", type=float, default=30)
    args = parser.parse_args()
    require_free_gpus()
    with Run(f"modules_{args.model}_tp{args.gpus}", vars(args), resources=True) as r:
        print("writing", r.folder, flush=True)
        Windows(r.folder).idle("idle_empty", args.idle)
        launch(run, args.gpus, args, r.folder)
    print("finished", r.folder)


if __name__ == "__main__":
    main()
