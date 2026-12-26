#!/usr/bin/env python3
"""How finely can the GPU clocks be tracked, and what does it cost? Decides the interval for the data collection.

    python -m experiments.clock_test --gpus 2 --rounds 5 --seconds 20 --data-dir data/spot_tests

1. The driver keeps a short history of its own (nvmlDeviceGetSamples). Prints whether this GPU has one for the core and
   memory clock, how far apart its values are and how long it lasts.
2. Runs a constant load and reads the clocks of all GPUs in a separate process: not at all, from the driver's history
   once per second, and by polling every 1, 0.5 and 0.2 s. The ways take turns, --rounds times. clock_test.csv holds
   the wall power of every turn and the mean clock that was seen.
"""
import argparse
import csv
import multiprocessing
import statistics
import time

import pynvml as nvml
import torch

from engine.launch import launch, require_free_gpus

from .measure import Run, Windows, mean_power, read_wall

WAYS = {"none": None, "history": 1.0, "poll 1 s": 1.0, "poll 0.5 s": 0.5, "poll 0.2 s": 0.2}
CLOCKS = {"core": (nvml.NVML_PROCESSOR_CLK_SAMPLES, nvml.NVML_CLOCK_SM), "memory": (nvml.NVML_MEMORY_CLK_SAMPLES, nvml.NVML_CLOCK_MEM)}


def history(handle, kind, since):
    """[(time in us, MHz)] that the driver has kept since then, or the error's text."""
    try:
        _, samples = nvml.nvmlDeviceGetSamples(handle, kind, since)
        return [(s.timeStamp, s.sampleValue.uiVal) for s in samples if s.timeStamp > since]
    except nvml.NVMLError as error:
        return str(error)


def reader(way, stop, result):
    """Runs in its own process. Puts {clock: [values of all GPUs]} into `result`."""
    nvml.nvmlInit()
    handles = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]
    seen, last = {name: [] for name in CLOCKS}, {}
    next_time = time.monotonic()
    while not stop.is_set():
        for i, h in enumerate(handles):
            for name, (kind, clock) in CLOCKS.items():
                if way == "history":
                    values = history(h, kind, last.get((i, name), int(time.time() * 1e6) - 10**6))
                    if not isinstance(values, str) and values:
                        last[i, name] = values[-1][0]
                        seen[name] += [(i, v) for _, v in values]
                else:
                    seen[name].append((i, nvml.nvmlDeviceGetClockInfo(h, clock)))
        next_time += WAYS[way]
        stop.wait(max(0, next_time - time.monotonic()))
    result.put(seen)


def describe_history():
    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByIndex(0)
    for name, (kind, _) in CLOCKS.items():
        values = history(handle, kind, 0)
        if isinstance(values, str) or len(values) < 2:
            print(f"driver's history of the {name} clock: not available ({values})", flush=True)
            continue
        steps = [(b[0] - a[0]) / 1e6 for a, b in zip(values, values[1:])]
        print(f"driver's history of the {name} clock: {len(values)} values over {(values[-1][0] - values[0][0]) / 1e6:.1f} s, "
              f"median step {statistics.median(steps):.3f} s, longest {max(steps):.3f} s, newest {time.time() - values[-1][0] / 1e6:.2f} s old", flush=True)


def load(rank, gpus, args, folder):
    """A constant load, and on GPU 0 the bookkeeping."""
    windows = Windows(folder, rank, gpus)
    a, b = (torch.randn(8192, 8192, device="cuda", dtype=torch.float16) for _ in "ab")
    work = lambda: torch.mm(a, b)  # noqa: E731
    calls = windows.repeats(work, 0.5)
    windows.warm_up(work, calls, args.change, args.stretch, args.longest_warm_up)
    if rank == 0:
        describe_history()
        context = multiprocessing.get_context("spawn")
        out = csv.writer(open(folder / "clock_test.csv", "w", newline="", buffering=1), lineterminator="\n")
        out.writerow(["round", "way", "start", "end", "readings_per_gpu", "core_mhz", "memory_mhz"])
    for number in range(args.rounds):
        ways = list(WAYS)[number % len(WAYS):] + list(WAYS)[:number % len(WAYS)]  # every way starts a round once
        for way in ways:
            if rank == 0 and WAYS[way]:
                stop, result = context.Event(), context.Queue()
                process = context.Process(target=reader, args=(way, stop, result))
                process.start()
            for _ in range(4):  # 2 s: the reader starts, and the meter's reading covers only this way
                for _ in range(calls):
                    work()
                torch.cuda.synchronize()
            start = time.time()
            while windows._same_on_all(time.time() - start) < args.seconds:
                for _ in range(calls):
                    work()
                torch.cuda.synchronize()
            if rank == 0:
                end, seen = time.time(), {name: [] for name in CLOCKS}
                if WAYS[way]:
                    stop.set()
                    seen = result.get(timeout=20)
                    process.join()
                used = {name: [v for i, v in values if i < gpus] for name, values in seen.items()}
                out.writerow([number, way, f"{start:.3f}", f"{end:.3f}", len(used["core"]) / gpus,
                              *(f"{statistics.fmean(v):.1f}" if v else "" for v in used.values())])


def report(folder):
    wall, rows = read_wall(folder), list(csv.DictReader(open(folder / "clock_test.csv")))
    watts = {(r["round"], r["way"]): mean_power(wall, float(r["start"]) - 1, float(r["end"])) for r in rows}
    print(f"\n{'way':<12}{'extra wall power':>22}{'readings/GPU/s':>17}{'core MHz':>10}{'memory MHz':>12}")
    for way in WAYS:
        mine = [r for r in rows if r["way"] == way]
        extra = [watts[r["round"], way] - watts[r["round"], "none"] for r in mine]
        error = statistics.stdev(extra) / len(extra)**0.5 if len(extra) > 1 else float("nan")
        seconds = statistics.fmean(float(r["end"]) - float(r["start"]) + 2 for r in mine)
        clocks = [statistics.fmean(float(r[c]) for r in mine) if mine[0][c] else float("nan") for c in ("core_mhz", "memory_mhz")]
        print(f"{way:<12}{statistics.fmean(extra):>+12.1f} +- {error:.1f} W{statistics.fmean(float(r['readings_per_gpu']) for r in mine) / seconds:>16.1f}"
              f"{clocks[0]:>10.0f}{clocks[1]:>12.0f}")
    print(f"wall power without reading the clocks: {statistics.fmean(v for (_, w), v in watts.items() if w == 'none'):.0f} W")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--seconds", type=float, required=True, help="length of one turn")
    parser.add_argument("--change", type=float, default=0.01)
    parser.add_argument("--stretch", type=float, default=30)
    parser.add_argument("--longest-warm-up", type=float, required=True)
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()
    require_free_gpus()
    with Run("clock_test", vars(args), args.data_dir, resources=False) as r:  # the wall meters only
        print("writing", r.folder, flush=True)
        launch(load, args.gpus, args, r.folder)
    report(r.folder)


if __name__ == "__main__":
    main()
