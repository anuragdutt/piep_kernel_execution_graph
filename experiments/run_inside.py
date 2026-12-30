#!/usr/bin/env python3
"""Communication inside real runs: how long it takes and how long GPUs wait for each other. No energy is measured here.

    python -m experiments.run_inside --model vicuna-7b --mode tp --gpus 2 --prefills 20 --decode-steps 320 \\
        --full-runs 3 --data-dir data/collection

inside.csv has one row per communication, times in microseconds:
  observed   what the paper calls the observed duration, waiting included
             AllReduce, AllGather: from the moment a GPU arrives until it is done, mean over the GPUs
             PP: from the end of the last forward kernel on one GPU to the start of the first one on the next GPU
  transfer   the duration on the GPU that arrived last and so waited for nobody, which is the shortest (PP: the sender's kernel)
  waiting    observed - transfer
  per_gpu    AllReduce, AllGather: the duration on every GPU
  gap        AllReduce: from the last forward kernel before it to the first one after it, mean over the GPUs. It also
             holds the time in which Python has not yet started the next kernel

TP and PP: kernel start and end times from the GPU profiler (CUPTI, as in nsys). Its clocks drift apart by up to several
hundred microseconds within a round, so times of different GPUs are never compared for an AllReduce. PP still does that
and must be corrected before it is used. The profiler sometimes loses a kernel; such a
round is thrown away and repeated. Decode steps are spread evenly over the context lengths of a full run, and the KV
cache is allocated as in one.
DP: --full-runs complete runs, because the GPUs drift apart over the whole run before the one AllGather.
Settings whose rounds are all in --data-dir already are skipped.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist

from engine.engine import Engine
from engine.launch import launch, require_free_gpus

from .measure import Run, Windows
from .settings import BATCHES, GPUS, MODES, NEW_TOKENS, PROMPTS, run_cache
from .workload import MODELS, fill_cache, gpu_kernels, prepare, prompts, share

STEPS = 32  # decode steps per profiled round
COLUMNS = ["model", "mode", "gpus", "phase", "batch", "prompt", "context", "operation", "message_bytes", "round", "event",
           "observed_us", "transfer_us", "waiting_us", "gap_us", "per_gpu_us"]


def neighbours(kernels):
    """For every communication kernel: (end of the forward kernel before it, start, end, start of the next forward one)."""
    out = []
    for i, (is_communication, start, end) in enumerate(kernels):
        if is_communication:
            before = next((k[2] for k in reversed(kernels[:i]) if not k[0]), None)
            after = next((k[1] for k in kernels[i + 1:] if not k[0]), None)
            out.append((before, start, end, after))
    return out


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def meeting(per_gpu):
    """Row values of a communication in which all GPUs take part, from [(before, start, end, after)] per GPU."""
    took = [(k[2] - k[1]) / 1e3 for k in per_gpu]
    gaps = [k[3] - k[0] for k in per_gpu if k[0] is not None and k[3] is not None]
    return dict(observed_us=mean(took), transfer_us=min(took), waiting_us=mean(took) - min(took),
                gap_us=mean(gaps) / 1e3 if len(gaps) == len(per_gpu) else None, per_gpu_us=" ".join(f"{t:.2f}" for t in took))


def tp_rows(all_kernels, passes, per_pass):
    """None if the profiler lost a kernel."""
    lists = [neighbours(k) for k in all_kernels]
    if any(len(x) != passes * per_pass for x in lists):
        return None
    return [dict(operation="allreduce", event=i, **meeting(per_gpu)) for i, per_gpu in enumerate(zip(*lists))]


def pp_rows(all_kernels, passes):
    """Every GPU has two communication kernels per pass: it receives and it sends (GPU 0 sends first)."""
    lists, gpus = [neighbours(k) for k in all_kernels], len(all_kernels)
    if any(len(x) != 2 * passes for x in lists):
        return None
    rows = []
    for p in range(passes):
        for r in range(gpus):  # the last one returns the token to GPU 0
            to = (r + 1) % gpus
            before, start, end, _ = lists[r][2 * p + (0 if r == 0 else 1)]
            after = lists[to][2 * p + (1 if to == 0 else 0)][3]
            if before is None or after is None:
                continue  # after the last pass GPU 0 has nothing left to do
            rows.append(dict(operation="token_return" if to == 0 else "transfer", event=p * gpus + r, transfer_us=(end - start) / 1e3,
                             observed_us=(after - before) / 1e3, waiting_us=(after - before - end + start) / 1e3))
    return rows


def message_bytes(operation, hidden, batch, length):
    return batch * 8 if operation == "token_return" else batch * length * hidden * 2


class Timed:
    """Around the AllGather: clock times when this GPU has finished its work and when the AllGather is done."""

    def __init__(self, module):
        self.module, self.times = module, []

    def __call__(self, x):
        torch.cuda.synchronize()
        start = time.time_ns()
        out = self.module(x)
        torch.cuda.synchronize()
        self.times.append((None, start, time.time_ns(), None))
        return out


def everywhere(engine, value):
    out = [None] * engine.gpus
    dist.all_gather_object(out, value)
    return out


def rounds_of(engine, function, passes, number, tries):
    """`number` complete rounds as (round, rows)."""
    done = 0
    for _ in range(tries):
        kernels = everywhere(engine, gpu_kernels(function))
        rows = pp_rows(kernels, passes) if engine.mode == "pp" else tp_rows(kernels, passes, 2 * len(engine.blocks))
        if rows is not None:
            yield done, rows
            done += 1
            if done == number:
                return
    raise RuntimeError(f"the profiler lost kernels in too many rounds: {done} of {number} complete after {tries}")


def finished(args):
    """{(batch, prompt)} that earlier runs of committed code have measured completely."""
    rounds = {}
    for info in Path(args.data_dir).glob("*/run.json"):
        file = info.parent / "inside.csv"
        if not file.exists() or json.loads(info.read_text())["uncommitted_changes"]:
            continue
        with open(file) as f:
            rows = csv.DictReader(f)
            if "per_gpu_us" not in rows.fieldnames:
                continue  # from before 27 December 2026: waiting times spoiled by the drift of the profiler's clocks
            for r in rows:
                if (r["model"], r["mode"], r["gpus"]) == (args.model, args.mode, str(args.gpus)):
                    rounds.setdefault((int(r["batch"]), int(r["prompt"])), set()).add((r["phase"], r["context"], r["round"]))
    need = ({"end": args.full_runs * len(args.new_tokens)} if args.mode == "dp" else
            {"prefill": args.prefills, "decode": max(1, args.decode_steps // STEPS)})
    return {setting for setting, found in rounds.items() if all(sum(r[0] == p for r in found) >= n for p, n in need.items())}


def run(rank, gpus, args, folder, missing):
    windows = Windows(folder, rank, gpus)
    engine = Engine(args.model, args.mode, rank, gpus, max_len=max(args.prompts) + max(args.new_tokens))
    writer = None
    if rank == 0:
        writer = csv.DictWriter(open(folder / "inside.csv", "w", newline="", buffering=1), COLUMNS, lineterminator="\n")
        writer.writeheader()

    def write(rows, phase, batch, prompt, context, number, length):
        for row in rows if rank == 0 else ():
            size = row.pop("message_bytes", None) or message_bytes(row["operation"], engine.config.hidden, batch, length)
            writer.writerow({k: f"{v:.2f}" if isinstance(v, float) else v for k, v in dict(
                row, model=args.model, mode=args.mode, gpus=gpus, phase=phase, batch=batch, prompt=prompt, context=context,
                message_bytes=size, round=number).items()})

    for batch in args.batches:
        for length in args.prompts:
            if (batch, length) not in missing:
                continue
            end = length + max(args.new_tokens)
            if not prepare(engine, share(engine, batch), length, run_cache(end)):
                windows.note("skipped", model=args.model, mode=args.mode, gpus=gpus, batch=batch, prompt=length,
                             reason="does not fit in GPU memory")
                continue
            prompt = prompts(engine, batch, length)
            if args.mode == "dp":
                for new in args.new_tokens:
                    engine.generate(prompt, 4)
                    engine.all_gather = timed = Timed(engine.all_gather)
                    for _ in range(args.full_runs):
                        windows.barrier()
                        engine.generate(prompt, new)
                    engine.all_gather = timed.module
                    for number, per_gpu in enumerate(zip(*everywhere(engine, timed.times))):
                        write([dict(operation="allgather", event=0, message_bytes=batch * new * 8, **meeting(per_gpu))], "end",
                              batch, length, length + new, number, 1)
                continue
            tokens = fill_cache(engine, prompt, end)
            with torch.inference_mode():
                for number, rows in rounds_of(engine, lambda: engine.forward(prompt, 0), 1, args.prefills, 3 * args.prefills):
                    write(rows, "prefill", batch, length, length, number, length)
                number_of_rounds = max(1, args.decode_steps // STEPS)
                for i in range(number_of_rounds):
                    start = length + i * (end - length - STEPS) // max(1, number_of_rounds - 1)

                    def steps():
                        token = tokens[:, start:start + 1]
                        for pos in range(start, start + STEPS):
                            token = engine.forward(token, pos)

                    for _, rows in rounds_of(engine, steps, STEPS, 1, 5):
                        write(rows, "decode", batch, length, start, i, 1)
            if rank == 0:
                print(f"{args.model} {args.mode}{gpus} batch {batch} prompt {length}: done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--gpus", type=int, choices=GPUS, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=BATCHES, help="total over all GPUs")
    parser.add_argument("--prompts", type=int, nargs="+", default=PROMPTS)
    parser.add_argument("--new-tokens", type=int, nargs="+", default=NEW_TOKENS)
    parser.add_argument("--prefills", type=int, required=True, help="TP and PP: profiled prefills per setting")
    parser.add_argument("--decode-steps", type=int, required=True, help=f"TP and PP: profiled decode steps, in rounds of {STEPS}")
    parser.add_argument("--full-runs", type=int, required=True, help="DP: complete runs per setting")
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()
    done = finished(args)
    missing = [(b, p) for b in args.batches for p in args.prompts if (b, p) not in done]
    if not missing:
        print("nothing to do: every setting has its rounds")
        return
    require_free_gpus()
    with Run(f"inside_{args.model}_{args.mode}{args.gpus}", vars(args), args.data_dir) as r:
        print("writing", r.folder, flush=True)
        launch(run, args.gpus, args, r.folder, missing)
    print("finished", r.folder)


if __name__ == "__main__":
    main()
