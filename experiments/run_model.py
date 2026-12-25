#!/usr/bin/env python3
"""Whole-model energy: the same batch generated again and again, with only the C++ meter logger running.

    python -m experiments.run_model --model vicuna-7b --mode tp --gpus 2

Idle power first, then 5 windows of at least 60 s for every batch size and output length. The energy
counters are read only before and after a window. Settings that do not fit in GPU memory are recorded as skipped.
With --resources, one window per setting is recorded with GPU, CPU and memory use instead (power_logger.py).
"""
import argparse

import torch

from engine.engine import Engine
from engine.launch import launch, require_free_gpus
from engine.models import MODELS

from .measure import Run, Windows

SPARE = 1.5 * 2**30  # bytes per GPU kept free for intermediate results


def fits(engine, batch, length):
    """Whether the KV cache for `batch` sequences of `length` tokens fits next to the weights on every GPU."""
    c = engine.config
    need = 2 * len(engine.blocks) * batch * engine.kv_heads * length * c.head_dim * 2
    engine.caches, engine.batch = [], 0
    torch.cuda.empty_cache()
    ok = torch.tensor([need + SPARE < torch.cuda.mem_get_info()[0]], dtype=torch.int32, device="cuda")
    if engine.gpus > 1:
        torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
    return bool(ok)


def prompts(engine, batch, length):
    """The same random token numbers for every run; in dp, this GPU's share of the batch."""
    tokens = torch.randint(10, 30000, (batch, length), generator=torch.Generator().manual_seed(0))
    if engine.mode == "dp":
        tokens = tokens.chunk(engine.gpus)[engine.rank]
    return tokens.cuda()


def run(rank, gpus, args, folder):
    windows = Windows(folder, rank, gpus)
    engine = Engine(args.model, args.mode, rank, gpus, max_len=args.prompt + max(args.new_tokens))
    windows.idle("idle_loaded", args.idle)
    calls = {}
    for repeat in range(args.repeats):  # all settings once, then all again: slow drift shows up between repeats
        for batch in args.batches:
            prompt = prompts(engine, batch, args.prompt)
            for new_tokens in args.new_tokens:
                what = dict(model=args.model, mode=args.mode, gpus=gpus, batch=batch, prompt=args.prompt,
                            new_tokens=new_tokens)
                engine.max_len = args.prompt + new_tokens
                if not fits(engine, len(prompt), engine.max_len):
                    if repeat == 0:
                        with windows.window("skipped", **what, reason="does not fit in GPU memory"):
                            pass
                    continue
                engine.allocate(len(prompt))
                if (batch, new_tokens) not in calls:
                    calls[batch, new_tokens] = windows.repeats(lambda: engine.generate(prompt, new_tokens), args.seconds)
                else:
                    engine.generate(prompt, 8)  # touch the newly allocated cache before measuring
                n = calls[batch, new_tokens]
                with windows.window("model", **what, calls=n, repeat=repeat):
                    for _ in range(n):
                        engine.generate(prompt, new_tokens)
        if rank == 0:
            print(f"{args.model} {args.mode}{gpus}: repeat {repeat + 1} of {args.repeats} done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="vicuna-7b")
    parser.add_argument("--mode", choices=["tp", "pp", "dp"], default="tp")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--prompt", type=int, default=512, help="input tokens")
    parser.add_argument("--new-tokens", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--seconds", type=float, default=60, help="minimum length of a window")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--idle", type=float, default=30, help="seconds of idle power before the runs")
    parser.add_argument("--resources", action="store_true")
    args = parser.parse_args()
    if args.resources:
        args.repeats = 1
    require_free_gpus()
    label = f"model_{args.model}_{args.mode}{args.gpus}" + ("_resources" if args.resources else "")
    with Run(label, vars(args), args.resources) as r:
        print("writing", r.folder, flush=True)
        Windows(r.folder).idle("idle_empty", args.idle)
        launch(run, args.gpus, args, r.folder)
    print("finished", r.folder)


if __name__ == "__main__":
    main()
