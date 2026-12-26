#!/usr/bin/env python3
"""Duration and power of the communication modules at the message sizes of catalog/message_sizes.csv.

    python -m experiments.run_communication --mode tp --gpus 2 --timed 1000 --samples 30 --warm-up setting \\
        --longest-warm-up 600 --idle-seconds 30 --data-dir data/collection

For every operation of the parallelism and every message size:
  transfers.csv    --timed single transfers, each timed on every GPU that takes part, with the GPU's own clock. The GPU
                   that arrives last waits for nobody, so the shortest of the times is the transfer itself.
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
from .workload import OneAtATime

KEYS = ("operation", "gpus", "phase", "message_bytes")
OPERATIONS = {"tp": ["allreduce"], "pp": ["transfer", "token_return"], "dp": ["allgather"]}


def catalog_sizes(operations):
    with open(REPO / "catalog/message_sizes.csv") as f:
        return [(r["operation"], r["phase"], int(r["message_bytes"])) for r in csv.DictReader(f) if r["operation"] in operations]


def operation(name, rank, gpus, size, hop, dtype=DTYPE):
    """(function that does one transfer, GPUs that take part). `hop`: the GPU that sends, for a transfer in PP."""
    device = torch.device("cuda", rank)
    if name == "allreduce":
        reduce, x = AllReduce(), torch.zeros(size // 2, device=device, dtype=dtype)  # zeros: the sum stays finite
        return lambda: reduce(x), list(range(gpus))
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


def time_transfers(function, times):
    """Microseconds of every transfer on this GPU, from events in its own command stream."""
    for _ in range(20):
        function()  # not recorded: connections are made at the first transfer
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(times)]
    for before, after in events:
        before.record()
        function()
        after.record()
    torch.cuda.synchronize()
    return [before.elapsed_time(after) * 1000 for before, after in events]


def on_all_gpus(mine, times, gpus):
    mine = torch.tensor(mine or [float("nan")] * times, dtype=torch.float64, device="cuda")
    out = [torch.empty_like(mine) for _ in range(gpus)]
    dist.all_gather(out, mine)
    return torch.stack(out, 1).tolist()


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
            rows = on_all_gpus(time_transfers(function, times) if rank in members else None, times, gpus)
            if rank == 0:
                for number, row in enumerate(rows):
                    writer.writerow([name, gpus, phase, size, "" if hop is None else f"{hop}>{hop + 1}", number,
                                     *("" if t != t else f"{t:.2f}" for t in row)])

        def sample(number, times):
            function, members = functions[number % len(functions)]
            one_at_a_time(members[0], function, times, members)

        setting = dict(operation=name, gpus=gpus, phase=phase, message_bytes=size)
        calls = windows.sample_calls(lambda: sample(0, 1), *args.sample_seconds)
        calls = windows.sample_calls(lambda: sample(0, max(1, calls // 5)), args.sample_seconds[0] * 1.0,
                                     args.sample_seconds[1]) * max(1, calls // 5)  # one at a time adds pauses
        if args.warm_up == "setting" or args.warm_up == "start" and not warm:
            turn = iter(range(10**9))
            windows.warm_up(lambda: sample(next(turn), max(1, calls // 5)), 1, args.change, args.stretch,
                            args.longest_warm_up, **setting)
            warm = True
        sample(0, calls)  # not recorded: the first meter reading of a sample still covers what ran before
        for number in range(samples):
            with windows.window("communication", **setting, calls=calls, hop=hops[number % len(hops)], sample=number):
                sample(number, calls)
        del functions
        torch.cuda.empty_cache()
        if rank == 0:
            print(f"{name} on {gpus} GPUs, {phase}, {size} bytes: {args.timed} timed, {samples} samples of {calls}", flush=True)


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
    with Run(f"communication_{args.mode}{args.gpus}", vars(args), args.data_dir) as r:
        print("writing", r.folder, flush=True)
        Windows(r.folder).idle("idle_empty", args.idle_seconds)
        launch(run, args.gpus, args, r.folder, missing)
    print("finished", r.folder)


if __name__ == "__main__":
    main()
