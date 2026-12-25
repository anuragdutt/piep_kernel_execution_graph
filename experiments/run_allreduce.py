#!/usr/bin/env python3
"""AllReduce inside real inference: how long each GPU waits for the others and how long the transfer takes.

    python -m experiments.run_allreduce --model vicuna-7b --gpus 2

Two parts, for every batch size:
  timing   The GPU profiler (CUPTI) records when the AllReduce kernel starts and ends on every GPU, all on the host's
           clock. For the k-th AllReduce of a step:   wait start = the first GPU's kernel starts,
           transfer start = the last GPU's kernel starts, finish = the last kernel ends.
           A GPU's waiting time is the transfer start minus its own start. Every sample is kept (allreduce_<...>.npz).
           The profiler slows the launching of kernels, so nothing recorded here is used as energy.
  power    One GPU is held back on purpose for a few milliseconds before every AllReduce, so the others spend nearly
           all their time waiting in it. Their energy counters then give the power of waiting.
"""
import argparse
import time

import numpy as np
import torch
import torch.distributed as dist

from engine.engine import Engine
from engine.launch import launch, require_free_gpus
from engine.models import MODELS

from .measure import Run, Windows
from .run_model import fits, prompts


def allreduce_kernels(function):
    """[(start, end)] in ns of the host clock, one row per AllReduce kernel this GPU ran."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        function()
        torch.cuda.synchronize()
    events = [e for e in p.profiler.kineto_results.events() if "nccl" in e.name().lower() and "kernel" in e.name().lower()]
    return np.array(sorted((e.start_ns(), e.start_ns() + e.duration_ns()) for e in events), dtype=np.int64).reshape(-1, 2)


def gather(rows, gpus):
    """[gpu, sample, start/end] on every GPU."""
    mine = torch.from_numpy(rows).cuda()
    count = torch.tensor([len(rows)], device="cuda")
    counts = [torch.zeros_like(count) for _ in range(gpus)]
    dist.all_gather(counts, count)
    assert len({int(n) for n in counts}) == 1, f"GPUs saw different numbers of AllReduce kernels: {counts}"
    out = [torch.zeros_like(mine) for _ in range(gpus)]
    dist.all_gather(out, mine)
    return torch.stack(out).cpu().numpy()


@torch.inference_mode()
def generation_steps(engine, tokens, pos, steps):
    for i in range(steps):
        tokens = engine.next_token(engine.forward(tokens, pos + i), len(tokens))
    return tokens


def timing(engine, windows, args, batch, folder):
    prompt, per_step = prompts(engine, batch, args.prompt), 2 * len(engine.blocks)
    engine.generate(prompt, 4)
    with torch.inference_mode():
        for phase, steps, rounds in (("prompt", 1, args.prompt_rounds), ("generation", 32, args.rounds)):
            samples = []
            for round_ in range(rounds):
                # generation rounds are spread evenly over the context lengths of a full run
                pos = 0 if phase == "prompt" else args.prompt + round_ * (args.new_tokens - steps) // max(1, rounds - 1)
                tokens = prompt if phase == "prompt" else prompt[:, :1]
                windows.barrier()
                rows = gather(allreduce_kernels(lambda: generation_steps(engine, tokens, pos, steps)), engine.gpus)
                assert rows.shape[1] == per_step * steps, f"{rows.shape[1]} AllReduce kernels, expected {per_step * steps}"
                samples.append(rows)
            if engine.rank == 0:
                rows = np.concatenate(samples, 1)
                np.savez_compressed(folder / f"allreduce_{phase}_batch{batch}.npz", start_end_ns=rows)
                start, end = rows[..., 0], rows[..., 1]
                wait = (start.max(0) - start) / 1000
                transfer = (end.max(0) - start.max(0)) / 1000
                print(f"batch {batch} {phase}: {rows.shape[1]} AllReduces, transfer median {np.median(transfer):.0f} us, "
                      f"waiting mean per GPU {', '.join(f'{w:.0f}' for w in wait.mean(1))} us, "
                      f"95th percentile {np.percentile(wait.max(0), 95):.0f} us", flush=True)


def waiting_power(engine, windows, args, batch):
    for phase, length in (("prompt", args.prompt), ("generation", 1)):
        y = torch.zeros(batch, length, engine.config.hidden, device="cuda", dtype=engine.dtype)

        def one(late):
            if engine.rank == late:
                torch.cuda.synchronize()  # this GPU has finished the previous one
                time.sleep(args.delay_ms / 1000)
            engine.reduce(y)

        for late in range(engine.gpus):
            n = windows.repeats(lambda: one(late), args.seconds)
            with windows.window("waiting", model=args.model, mode="tp", gpus=engine.gpus, phase=phase, batch=batch,
                                length=length, late_gpu=late, delay_ms=args.delay_ms, calls=n):
                for _ in range(n):
                    one(late)


def run(rank, gpus, args, folder):
    windows = Windows(folder, rank, gpus)
    engine = Engine(args.model, "tp", rank, gpus, max_len=args.prompt + args.new_tokens)
    windows.idle("idle_loaded", args.idle)
    for batch in args.batches:
        if not fits(engine, batch, engine.max_len):
            continue
        engine.allocate(batch)
        timing(engine, windows, args, batch, folder)
        waiting_power(engine, windows, args, batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="vicuna-7b")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--prompt", type=int, default=512)
    parser.add_argument("--new-tokens", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=8, help="profiled rounds of 32 generation steps")
    parser.add_argument("--prompt-rounds", type=int, default=16, help="profiled prompt steps")
    parser.add_argument("--delay-ms", type=float, default=10)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--idle", type=float, default=30)
    args = parser.parse_args()
    require_free_gpus()
    with Run(f"allreduce_{args.model}_tp{args.gpus}", vars(args)) as r:
        print("writing", r.folder, flush=True)
        Windows(r.folder).idle("idle_empty", args.idle)
        launch(run, args.gpus, args, r.folder)
    print("finished", r.folder)


if __name__ == "__main__":
    main()
