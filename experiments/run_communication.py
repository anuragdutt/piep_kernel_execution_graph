#!/usr/bin/env python3
"""Duration and power of the communication modules at the message sizes of catalog/message_sizes.csv.

    python -m experiments.run_communication --mode tp --gpus 2 --timed 1000 --samples 30 --warm-up setting \\
        --longest-warm-up 600 --idle-seconds 30 --data-dir data/collection

For every operation of the parallelism and every message size:
  transfers.csv    --timed single transfers: how long the transfer's kernel ran on every GPU that takes part, from the GPU
                   profiler, exactly as run_inside.py times them in real runs. The time Python needs to start a transfer
                   is not in it, because in a real run the GPU is still busy then. The GPU that arrives last waits for
                   nobody, so the shortest of the times is the transfer itself.
  windows.jsonl    samples of 5 to 6 s with the same transfer over and over, for the average power

PP: the transfer goes from one GPU to the next. The samples take the pairs of neighbours in turn, and GPUs that do not
take part wait for data, as in a real run. How long GPUs wait for each other in real runs is measured by run_inside.py.
"""
import argparse
import csv

import torch
import torch.distributed as dist

from engine.launch import launch, require_free_gpus
from engine.layers import AllGather, AllReduce, Receive, ReturnToken, Send
from engine.models import DTYPE

from .measure import REPO, Run, Windows, add_common_arguments, good_samples
from .settings import GPUS, MODES
from .workload import OneAtATime, gpu_kernels

ROUND = 100  # transfers per profiled round
MOST_LOST = 20  # rounds with a lost kernel before giving up
KEYS = ("operation", "gpus", "phase", "message_bytes")
OPERATIONS = {"tp": ["allreduce"], "pp": ["transfer", "token_return"], "dp": ["allgather"]}


def catalog_sizes(operations):
    with open(REPO / "catalog/message_sizes.csv") as f:
        return [(r["operation"], r["phase"], int(r["message_bytes"])) for r in csv.DictReader(f) if r["operation"] in operations]


def repeated_allreduce(gpus, size, device, dtype):
    """AllReduce of real numbers. Zeros would never overflow, but they draw up to 3 % less power (content_test.py). Every
    call multiplies the numbers by up to the number of GPUs, so they start small and are set back before they overflow."""
    reduce, first = AllReduce(), (torch.randn(size // 2, device=device).clamp(-5, 5) / 2**12).to(dtype)
    x, most, done = first.clone(), 24 // (gpus.bit_length() - 1), 0

    def call():
        nonlocal done
        if done == most:
            x.copy_(first)
            done = 0
        done += 1
        reduce(x)
        return x
    return call


def operation(name, rank, gpus, size, hop, dtype=DTYPE):
    """(function that does one transfer, GPUs that take part). `hop`: the GPU that sends, for a transfer in PP."""
    device = torch.device("cuda", rank)
    if name == "allreduce":
        return repeated_allreduce(gpus, size, device, dtype), list(range(gpus))
    if name == "allgather":
        gather, tokens = AllGather(gpus), torch.randint(0, 30000, (size // 8 // gpus, 1), device=device)
        return lambda: gather(tokens), list(range(gpus))
    if name == "token_return":
        back, token = ReturnToken(rank, gpus), torch.randint(0, 30000, (size // 8, 1), device=device)
        return lambda: back(token), [0, gpus - 1]
    if rank == hop:
        send, x = Send(hop + 1), torch.randn(size // 2, device=device).to(dtype)
        return lambda: send(x), [hop, hop + 1]
    receive = Receive(hop, size // 2, device, dtype)
    return lambda: receive(1, 1), [hop, hop + 1]


def time_transfers(function, takes_part, times, gpus):
    """[[microseconds on every GPU] for every transfer]: how long its kernel ran there, empty for GPUs that take no part.
    A round in which the profiler lost a kernel is repeated."""
    def several(n):
        for _ in range(n):
            function()
    if takes_part:
        several(20)  # not recorded: connections are made at the first transfer
    rows, lost = [], 0
    while len(rows) < times:
        n = min(ROUND, times - len(rows))
        mine = [(end - start) / 1e3 for communication, start, end in gpu_kernels(lambda: several(n)) if communication] if takes_part else [None] * n
        per_gpu = [None] * gpus
        dist.all_gather_object(per_gpu, mine)
        if all(len(x) == n for x in per_gpu):
            rows += zip(*per_gpu)
            continue
        lost += 1
        if lost > MOST_LOST:
            raise RuntimeError(f"expected {n} communication kernels per GPU, found {[len(x) for x in per_gpu]}")
    return rows


def run(rank, gpus, args, folder, missing):
    windows, one_at_a_time, warm = Windows(folder, rank, gpus), OneAtATime(gpus, rank), False
    windows.idle("idle_loaded", args.idle_seconds)
    writer = None
    if rank == 0:
        file = open(folder / "transfers.csv", "w", newline="", buffering=1)
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["operation", "gpus", "phase", "message_bytes", "hop", "number", *(f"gpu{i}_us" for i in range(gpus))])
    for (name, phase, size), samples in missing:
        hops = list(range(gpus - 1)) if name == "transfer" else [None]
        functions = [operation(name, rank, gpus, size, hop) for hop in hops]
        for hop, (function, members) in zip(hops, functions):
            times = -(-args.timed // len(hops))
            windows.barrier()
            rows = time_transfers(function, rank in members, times, gpus)
            if rank == 0:
                for number, row in enumerate(rows):
                    writer.writerow([name, gpus, phase, size, "" if hop is None else f"{hop}>{hop + 1}", number,
                                     *("" if t is None else f"{t:.2f}" for t in row)])

        def sample(number, times):
            function, members = functions[number % len(functions)]
            one_at_a_time(members[0], function, times, members)

        setting = dict(operation=name, gpus=gpus, phase=phase, message_bytes=size)
        calls = [windows.sample_calls(lambda n: sample(hop, n), *args.sample_seconds) for hop in range(len(hops))]
        if args.warm_up == "setting" or args.warm_up == "start" and not warm:
            turn = iter(range(10**9))
            windows.warm_up(lambda: sample(next(turn), max(1, min(calls) // 5)), 1, args.change, args.stretch,
                            args.longest_warm_up, **setting)
            warm = True
        sample(0, calls[0])  # not recorded: the first meter reading of a sample still covers what ran before
        for number in range(samples):
            with windows.window("communication", **setting, calls=calls[number % len(hops)], hop=hops[number % len(hops)],
                                sample=number):
                sample(number, calls[number % len(hops)])
        del functions
        torch.cuda.empty_cache()
        if rank == 0:
            print(f"{name} on {gpus} GPUs, {phase}, {size} bytes: {args.timed} timed, {samples} samples of {min(calls)} to {max(calls)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--gpus", type=int, choices=GPUS, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", help="only these message sizes (bytes) of the catalogue")
    parser.add_argument("--timed", type=int, required=True, help="single timed transfers per size")
    add_common_arguments(parser)
    args = parser.parse_args()
    have = good_samples(args.data_dir, "communication", KEYS)
    wanted = [s for s in catalog_sizes(OPERATIONS[args.mode]) if not args.sizes or s[2] in args.sizes]
    missing = [(s, args.samples - have[s[0], args.gpus, s[1], s[2]]) for s in wanted]
    missing = [(s, n) for s, n in missing if n > 0]
    if not missing:
        print("nothing to do: every size has its samples")
        return
    require_free_gpus()
    with Run(f"communication_{args.mode}{args.gpus}", vars(args), args.data_dir, clock_interval=args.clock_interval) as r:
        print("writing", r.folder, flush=True)
        Windows(r.folder).idle("idle_empty", args.idle_seconds)
        launch(run, args.gpus, args, r.folder, missing)
    print("finished", r.folder)


if __name__ == "__main__":
    main()
