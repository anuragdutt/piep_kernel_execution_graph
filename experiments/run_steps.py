#!/usr/bin/env python3
"""Energy of the AllReduces inside a real TP decode step: the same step with them and without them.

    python -m experiments.run_steps --model vicuna-7b --gpus 2 --context 1024 --samples 30 \\
        --warm-up setting --longest-warm-up 600 --idle-seconds 30 --clock-interval 0.5 --data-dir data/collection

An AllReduce that is repeated on its own does not cost what it costs in a step (AllReduce test, 27 December 2026), so its
decode energy is the difference between the two. build_dataset.py writes it to steps.csv, predict/check_sums.py uses it.

A sample repeats one real decode step for 5 to 6 s, always at the same place: --context tokens in the KV cache after it,
as when decode attention is measured on its own. In the steps without AllReduce every GPU goes on with its own part of the
sum. The numbers are then wrong, but every other kernel runs as before, on inputs of the same size; the program checks
that nothing overflows. The speed differs between program starts, so both kinds are always measured in the same start,
equally often, and the launcher spreads the samples over several starts by asking for 10, then 20, then 30.
compare_allreduce.py sets the results against the modules and AllReduces measured alone.

  windows.jsonl   the energy samples, kind "step", with "allreduce" true or false
  kernels.csv     from the GPU profiler, per GPU and step: time in forward kernels, in AllReduce kernels, and without any
                  kernel (idle_us, the GPU waits for Python). The profiler slows Python down, so idle_us is an upper limit.
                  Only for understanding the results. It has no rows for a setting in which the profiler kept losing kernels
Settings that already have enough good samples in --data-dir are skipped.
"""
import argparse
import csv
from contextlib import contextmanager

import torch
import torch.distributed as dist

from engine.engine import Engine
from engine.launch import launch, require_free_gpus

from .measure import Run, Windows, add_common_arguments, good_samples
from .run_inside import STEPS
from .settings import BATCHES, GPUS, PROMPTS
from .workload import MODELS, fill_cache, gpu_kernels, prepare, prompts, smallest_on_all

KEYS = ("model", "gpus", "batch", "context", "allreduce")
COLUMNS = ["model", "gpus", "batch", "context", "allreduce", "gpu", "steps", "kernels", "compute_us", "communication_us", "idle_us",
           "span_us"]
TRIES = 5  # profiled rounds before giving up, because the profiler sometimes loses a kernel


@contextmanager
def allreduces(engine, on):
    """With on=False, the blocks skip their AllReduces until the end of the with statement."""
    before = [b.reduce for b in engine.blocks]
    for b in engine.blocks:
        b.reduce = b.reduce if on else None
    try:
        yield
    finally:
        for b, reduce in zip(engine.blocks, before):
            b.reduce = reduce


def per_step(kernels, steps):
    """Averages of one GPU per step, from [(is communication, start ns, end ns)] sorted by start."""
    busy, reached = 0, kernels[0][1]
    for _, start, end in kernels:
        busy += max(0, end - max(start, reached))
        reached = max(reached, end)
    span = reached - kernels[0][1]
    took = lambda communication: sum(e - s for c, s, e in kernels if c == communication)  # noqa: E731
    return dict(steps=steps, kernels=len(kernels) / steps, **{name: ns / steps / 1e3 for name, ns in dict(
        compute_us=took(False), communication_us=took(True), idle_us=span - busy, span_us=span).items()})


def profile_steps(engine, several, allreduces_per_step):
    """[per_step() of every GPU] from one round in which the profiler lost no kernel, or [] if there was none. The energy
    samples do not depend on it, so it must not end the program."""
    for _ in range(TRIES):
        kernels = gpu_kernels(lambda: several(STEPS))
        found = [None] * engine.gpus
        dist.all_gather_object(found, (sum(k[0] for k in kernels), sum(not k[0] for k in kernels)))
        if len(set(found)) == 1 and found[0][0] == STEPS * allreduces_per_step and found[0][1] % STEPS == 0:
            rows = [None] * engine.gpus
            dist.all_gather_object(rows, per_step(kernels, STEPS))
            return rows
    if engine.rank == 0:
        print(f"no kernel times: the profiler lost kernels in {TRIES} rounds, the last time it found {found}", flush=True)
    return []


def run(rank, gpus, args, folder, missing):
    windows = Windows(folder, rank, gpus)
    engine = Engine(args.model, "tp", rank, gpus, max_len=args.context)
    windows.idle("idle_loaded", args.idle_seconds)
    writer, warm, length = None, False, min(max(PROMPTS), args.context)
    if rank == 0:
        writer = csv.DictWriter(open(folder / "kernels.csv", "w", newline="", buffering=1), COLUMNS, lineterminator="\n")
        writer.writeheader()
    for batch, samples in missing:
        setting = dict(model=args.model, gpus=gpus, batch=batch, context=args.context)
        if not prepare(engine, batch, length, args.context):
            windows.note("skipped", **setting, reason="does not fit in GPU memory")
            continue
        token, pos = fill_cache(engine, prompts(engine, batch, length), args.context)[:, -1:], args.context - 1

        def several(n):
            for _ in range(n):
                engine.forward(token, pos)

        for on in (True, False):
            with torch.inference_mode(), allreduces(engine, on):
                if not smallest_on_all(engine, int(torch.isfinite(engine.logits(token, pos)).all())):
                    raise RuntimeError(f"{setting}, allreduce {on}: the numbers overflow, so the power would not be that of real steps")
                calls = windows.sample_calls(several, *args.sample_seconds)
                if args.warm_up == "setting" or args.warm_up == "start" and not warm:
                    windows.warm_up(lambda: several(max(1, calls // 5)), 1, args.change, args.stretch, args.longest_warm_up,
                                    **setting, allreduce=on)
                    warm = True
                several(calls)  # not recorded: the first meter reading of a sample still covers what ran before
                for number in range(samples):
                    with windows.window("step", **setting, allreduce=on, calls=calls, sample=number):
                        several(calls)
                rows = profile_steps(engine, several, 2 * len(engine.blocks) if on else 0)
            if rank == 0:
                for gpu, row in enumerate(rows):
                    writer.writerow({k: f"{v:.2f}" if isinstance(v, float) else v for k, v in dict(setting, allreduce=on, gpu=gpu, **row).items()})
                print(f"{args.model} tp{gpus} batch {batch} context {args.context} {'with' if on else 'without'} AllReduce: "
                      f"{samples} samples of {calls} steps", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--gpus", type=int, choices=GPUS, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    parser.add_argument("--context", type=int, required=True, help="tokens in the KV cache after the step")
    add_common_arguments(parser)
    args = parser.parse_args()
    have = good_samples(args.data_dir, "step", KEYS)
    missing = [(batch, args.samples - min(have[args.model, args.gpus, batch, args.context, on] for on in (True, False))) for batch in args.batches]
    missing = [(batch, n) for batch, n in missing if n > 0]
    if not missing:
        print("nothing to do: every setting has its samples")
        return
    require_free_gpus()
    with Run(f"steps_{args.model}_tp{args.gpus}", vars(args), args.data_dir, clock_interval=args.clock_interval) as r:
        print("writing", r.folder, flush=True)
        Windows(r.folder).idle("idle_empty", args.idle_seconds)
        launch(run, args.gpus, args, r.folder, missing)
    print("finished", r.folder)


if __name__ == "__main__":
    main()
