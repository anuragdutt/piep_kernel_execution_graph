#!/usr/bin/env python3
"""Does an AllReduce draw the same power on zeros as on real numbers?

    python -m experiments.content_test --gpus 2 --sizes 65536 33554432 --rounds 3 --seconds 6 --data-dir data/spot_tests

An AllReduce that is repeated adds its result up again and again, so real numbers soon overflow; zeros never do. Here both
are measured in turns. The buffer is set back to its first content every few calls in both cases, so the only difference
is the content. Prints the wall power, the GPU power and the time per AllReduce for both.
"""
import argparse
import statistics

import torch

from engine.launch import launch, require_free_gpus
from engine.layers import AllReduce
from engine.models import DTYPE

from .measure import Run, Windows, read_windows

CALLS = 6  # before the buffer is set back: 4 GPUs multiply a number by up to 4 each time, 4^6 x 5 stays below 65,504


def run(rank, gpus, args, folder):
    windows, reduce = Windows(folder, rank, gpus), AllReduce()
    for size in args.sizes:
        x = torch.empty(size // 2, device="cuda", dtype=DTYPE)
        contents = {"zeros": torch.zeros_like(x), "numbers": torch.randn(size // 2, device="cuda").clamp(-5, 5).to(DTYPE)}

        def several(content):
            x.copy_(contents[content])
            for _ in range(CALLS):
                reduce(x)
        times = windows.repeats(lambda: several("numbers"), args.seconds)
        assert torch.isfinite(x).all()
        for number in range(args.rounds + 1):
            for content in list(contents)[::1 if number % 2 else -1]:
                if number == 0:  # not recorded: the load has just started
                    several(content)
                    continue
                with windows.window("content", content=content, gpus=gpus, message_bytes=size, calls=times * CALLS, sample=number):
                    for _ in range(times):
                        several(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", required=True, help="message sizes in bytes")
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()
    require_free_gpus()
    with Run(f"content-test_{args.gpus}", vars(args), args.data_dir, resources=False) as r:
        launch(run, args.gpus, args, r.folder)
    windows = read_windows(r.folder)
    for size in args.sizes:
        for content in ("zeros", "numbers"):
            mine = [w for w in windows if w["message_bytes"] == size and w["content"] == content]
            show = lambda values: f"{statistics.fmean(values):7.1f} +- {statistics.stdev(values):4.1f}"  # noqa: E731
            print(f"{args.gpus} GPUs, {size:>9} bytes, {content:<8} wall {show([w['wall_power_w'] for w in mine])} W   "
                  f"GPUs {show([sum(w['gpu_energy_j']) / w['seconds'] for w in mine])} W   "
                  f"{show([w['seconds'] / w['calls'] * 1e6 for w in mine])} us")


if __name__ == "__main__":
    main()
