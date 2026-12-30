#!/usr/bin/env python3
"""Phase 2: the full data collection. Start it again after an interruption and it goes on where it stopped.

    python -m launchers.collect --modes tp --models vicuna-7b --dry-run ...     # shows the plan and the time it takes
    python -m launchers.collect --modes tp pp dp --models all ...

For every parallelism: communication on 2 and 4 GPUs, then for every model the modules, whole runs, in TP the decode step
with and without its AllReduces (--step-samples of each, spread over --step-starts program starts), and the communication
inside real runs. A regressor is one module, phase and model family; its --samples-per-regressor are spread evenly over
the family's models, GPU counts, batches and lengths that fit in memory. Values without a default have not been agreed
on. Every program is logged in logs/, skips what is already measured, and is repeated (--passes) to replace rejected
samples. If another user's program is on a GPU, the launcher waits. With --push, data and logs are committed and pushed
after every model, while nothing is being measured.
"""
import argparse
import math
import subprocess
import sys
import time

from engine.engine import Engine
from engine.launch import busy_gpus
from engine.models import MODELS, load_config
from experiments.run_communication import OPERATIONS, catalog_sizes
from experiments.settings import BATCHES, FAMILIES, FAMILY, GPUS, MODES, MODULE_PREFILL_LENGTHS, NEW_TOKENS, PROMPTS, run_cache
from experiments.workload import fits_on_paper, share

from .runs import Log, save_to_git, stop_on_terminate


def gpu_bytes():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return (min(map(int, out.stdout.split())) - 700) * 2**20  # 700 MiB: driver and CUDA itself


def compute_modules(model):
    return ["embedding", "norm", "attention", "moe_mlp" if load_config(model).experts else "mlp", "head"]


class Plan:
    """Which settings fit, and how many samples each one gets."""

    def __init__(self, args):
        self.args, self.memory, self.engines = args, gpu_bytes(), {}

    def fits(self, model, mode, gpus, batch, longest, max_len):
        ranks = range(gpus) if mode == "pp" else [0]
        for rank in ranks:
            key = model, mode, gpus, rank
            if key not in self.engines:
                self.engines[key] = Engine(model, mode, rank, gpus, max_len=8, device="meta")
            e = self.engines[key]
            if not fits_on_paper(e, share(e, batch), longest, max_len, self.memory):
                return False
        return True

    def module_settings(self, model, mode, gpus, module, phase):
        """[(batch, length or context)] that fit."""
        if phase == "prefill":
            return [(b, n) for b in BATCHES for n in MODULE_PREFILL_LENGTHS if self.fits(model, mode, gpus, b, n, n)]
        contexts = self.args.contexts if module == "attention" else [min(self.args.contexts)]
        return [(b, c) for b in BATCHES for c in contexts if self.fits(model, mode, gpus, b, min(c, max(PROMPTS)), c)]

    def samples(self, model, mode):
        """{module/phase: samples per setting} so that the whole family together gets --samples-per-regressor."""
        out = {}
        for module in compute_modules(model):
            for phase in ("prefill", "decode"):
                settings = sum(len(self.module_settings(m, mode, g, module, phase)) for m in FAMILIES[FAMILY[model]]
                               if module in compute_modules(m) for g in GPUS)
                out[f"{module}/{phase}"] = math.ceil(self.args.samples_per_regressor / settings) if settings else 0
        return out

    def run_settings(self, model, mode, gpus):
        full = [(b, p, n) for b in BATCHES for p in PROMPTS for n in NEW_TOKENS if self.fits(model, mode, gpus, b, p, run_cache(p + n))]
        return full, sorted({(b, p) for b in BATCHES for p in PROMPTS if self.fits(model, mode, gpus, b, p, p + 1)})

    def hours(self):
        """[(what, settings, samples, hours)]; full runs are left out: their length is only known once they have run."""
        args, rows = self.args, []
        warm = max(2 * args.stretch, 60) if args.warm_up == "setting" else 0
        cost = lambda settings, samples: (settings * (warm + args.sample_seconds) + samples * args.sample_seconds) / 3600  # noqa: E731
        for mode in args.modes:
            sizes = len(catalog_sizes(OPERATIONS[mode])) * len(GPUS)
            rows.append((f"{mode} communication", sizes, sizes * args.communication_samples, cost(sizes, sizes * args.communication_samples)))
            for model in args.models:
                each, settings, samples = self.samples(model, mode), 0, 0
                for name, n in each.items():
                    found = sum(len(self.module_settings(model, mode, g, *name.split("/"))) for g in GPUS)
                    settings, samples = settings + found, samples + found * n
                rows.append((f"{mode} {model} modules", settings, samples, cost(settings, samples)))
                if mode == "tp":
                    settings = 2 * sum(self.fits(model, mode, g, b, min(max(PROMPTS), args.step_context), args.step_context)
                                       for g in GPUS for b in BATCHES)
                    rows.append((f"{mode} {model} decode steps", settings, settings * args.step_samples,
                                 cost(settings * args.step_starts, settings * args.step_samples)))
                full, prefill = (sum(len(self.run_settings(model, mode, g)[i]) for g in GPUS) for i in (0, 1))
                rows.append((f"{mode} {model} prefill runs", prefill, prefill * args.model_samples, cost(prefill, prefill * args.model_samples)))
                rows.append((f"{mode} {model} full runs", full, full * args.model_samples, None))
        return rows


def wait_for_free_gpus():
    said = False
    while busy := busy_gpus():
        if not said:
            print("waiting, other programs are using the GPUs:\n" + busy, flush=True)
            said = True
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", nargs="+", choices=MODES, required=True)
    parser.add_argument("--models", nargs="+", choices=["all", *MODELS], required=True)
    parser.add_argument("--contexts", type=int, nargs="+", required=True, help="KV cache lengths for decode attention")
    parser.add_argument("--samples-per-regressor", type=int, default=1000)
    parser.add_argument("--model-samples", type=int, default=30, help="whole runs: samples per setting")
    parser.add_argument("--communication-samples", type=int, required=True, help="energy samples per message size")
    parser.add_argument("--timed", type=int, default=1000, help="timed transfers per message size")
    parser.add_argument("--shortest-full-sample", type=float, required=True, help="seconds; one sample is at least one full run")
    parser.add_argument("--step-context", type=int, required=True, help="TP: KV cache length of the step with and without AllReduces")
    parser.add_argument("--step-samples", type=int, required=True, help="TP: samples of the step with, and as many without")
    parser.add_argument("--step-starts", type=int, required=True, help="TP: program starts over which they are spread")
    parser.add_argument("--warm-up", choices=["setting", "start"], required=True)
    parser.add_argument("--stretch", type=float, default=30)
    parser.add_argument("--sample-seconds", type=float, default=6, help="only for the time estimate")
    parser.add_argument("--longest-warm-up", type=float, required=True)
    parser.add_argument("--idle-seconds", type=float, required=True)
    parser.add_argument("--clock-interval", type=float, required=True, help="seconds between two readings of the GPU clocks")
    parser.add_argument("--prefills", type=int, required=True, help="profiled for the waiting times, per setting")
    parser.add_argument("--decode-steps", type=int, required=True, help="profiled for the waiting times, per setting")
    parser.add_argument("--full-runs", type=int, required=True, help="DP: timed for the waiting times, per setting")
    parser.add_argument("--passes", type=int, required=True, help="how often to go over everything to replace rejected samples")
    parser.add_argument("--data-dir", default="data/collection")
    parser.add_argument("--push", action="store_true", help="commit and push data and logs after every model")
    parser.add_argument("--trailer", action="append", default=[], help="line for the end of the commit messages, e.g. 'Co-Authored-By: ...'")
    parser.add_argument("--dry-run", action="store_true", help="only show the plan")
    args = parser.parse_args()
    args.models = list(MODELS) if "all" in args.models else args.models
    plan = Plan(args)
    rows = plan.hours()
    print(f"{'':<34}{'settings':>9}{'samples':>9}{'hours':>8}")
    for what, settings, samples, hours in rows:
        print(f"{what:<34}{settings:>9}{samples:>9}{'?' if hours is None else f'{hours:.1f}':>8}")
    print(f"total without full runs: {sum(h or 0 for *_, h in rows) / 24:.1f} days", flush=True)
    if args.dry_run:
        return 0
    stop_on_terminate()
    log, failed = Log(), []
    common = ["--warm-up", args.warm_up, "--stretch", args.stretch, "--longest-warm-up", args.longest_warm_up,
              "--idle-seconds", args.idle_seconds, "--clock-interval", args.clock_interval, "--data-dir", args.data_dir]

    def step(label, module, *arguments):
        wait_for_free_gpus()
        if log.run(label, module, *arguments):
            failed.append(label)

    def push(what):
        if args.push:
            save_to_git([args.data_dir, "logs"], f"Data: {what}, pass {number + 1} of {args.passes}", args.trailer)

    for number in range(args.passes):
        failed.clear()
        for mode in args.modes:
            for gpus in GPUS:
                step(f"collect communication {mode}{gpus}", "experiments.run_communication", "--mode", mode, "--gpus", gpus,
                     "--timed", args.timed, "--samples", args.communication_samples, *common)
            push(f"communication {mode}")
            for model in args.models:
                each = [f"{name}={n}" for name, n in plan.samples(model, mode).items() if n]
                possible = [g for g in GPUS if plan.fits(model, mode, g, min(BATCHES), min(MODULE_PREFILL_LENGTHS), min(MODULE_PREFILL_LENGTHS))]
                for gpus in GPUS:
                    where = ["--model", model, "--mode", mode, "--gpus", gpus]
                    if gpus not in possible:
                        print(f"{model} {mode}{gpus}: does not fit in GPU memory at all")
                        continue
                    step(f"collect modules {model} {mode}{gpus}", "experiments.run_modules", *where, "--contexts", *args.contexts,
                         "--samples", *each, *common)
                    step(f"collect runs {model} {mode}{gpus}", "experiments.run_model", *where, "--samples", args.model_samples,
                         "--shortest-full-sample", args.shortest_full_sample, *common)
                    if number == 0:
                        step(f"collect inside {model} {mode}{gpus}", "experiments.run_inside", *where, "--prefills", args.prefills,
                             "--decode-steps", args.decode_steps, "--full-runs", args.full_runs, "--data-dir", args.data_dir)
                for start in range(args.step_starts if mode == "tp" else 0):
                    for gpus in possible:
                        step(f"collect steps {model} {mode}{gpus}", "experiments.run_steps", "--model", model, "--gpus", gpus, "--context",
                             args.step_context, "--samples", math.ceil(args.step_samples * (start + 1) / args.step_starts), *common)
                push(f"{model} {mode}")
    print("all steps finished" if not failed else "FAILED in the last pass: " + ", ".join(failed))
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
