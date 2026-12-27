#!/usr/bin/env python3
"""Phase 1: small tests that show whether the code works. Every test is logged in logs/. Nothing here is used as data.

    python -m launchers.spot_tests unit                                      # everything in tests/, about a minute
    python -m launchers.spot_tests unit --files tests/test_engine.py
    python -m launchers.spot_tests weights --models all --blocks 4 --full-gpus 4      # with the published weights
    python -m launchers.spot_tests measure --model vicuna-7b                          # a few samples of everything, in
                                                                                      # data/spot_tests
    python -m launchers.spot_tests largest --model vicuna-7b --mode tp --gpus 2       # do the largest settings fit
    python -m launchers.spot_tests repeat --model vicuna-7b --mode tp --gpus 2 ...    # finished settings once more, and
                                                                                      # is their energy the same
    python -m launchers.spot_tests clocks --rounds 5 --seconds 20                     # cost of tracking the GPU clocks
    python -m launchers.spot_tests content --rounds 3 --seconds 6                     # AllReduce on zeros and on numbers
    python -m launchers.spot_tests allreduce --model vicuna-7b --context 1024 ...     # what AllReduce costs in a real step
    python -m launchers.spot_tests program run_modules -- --model vicuna-7b ...       # one measuring program, any settings

It goes on after a failure and lists all failures at the end.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from engine.models import MODELS
from experiments.settings import BATCHES, GPUS, MODES, NEW_TOKENS, PROMPTS

from .runs import Log, stop_on_terminate


SPOT_DATA = "data/spot_tests"
ALONE = "test_workload"  # it reads memory and PCIe counters, which cover everything that runs on a GPU


def unit_tests(log, files):
    """Every test file in its own process and log: first the ones that need the GPUs to themselves, then the rest together."""
    def one(file):
        return f"unit {Path(file).stem}" if log.run(f"unit {Path(file).stem}", "pytest", "-v", "--color=no", file) else None
    alone = [f for f in files if ALONE in f]
    failed = [one(f) for f in alone]
    with ThreadPoolExecutor(8) as pool:
        failed += pool.map(one, [f for f in files if f not in alone])
    return [f for f in failed if f]


def measure_a_little(log, args):
    """Every measuring program with the smallest settings, 2 samples and no warm-up. Shows that they work, nothing else."""
    failed, short = [], ["--samples", 2, "--warm-up", "none", "--longest-warm-up", 60, "--idle-seconds", 3,
                         "--clock-interval", 0.5, "--data-dir", SPOT_DATA]
    size = {"tp": [65536, 33554432], "pp": [64, 65536, 33554432], "dp": [32768]}
    for mode in args.modes:
        for gpus in args.gpus:
            where = ["--mode", mode, "--gpus", gpus]
            steps = [("modules", "experiments.run_modules", ["--model", args.model, "--batches", 8, "--lengths", 128, "--contexts", 512, *short]),
                     ("runs", "experiments.run_model", ["--model", args.model, "--batches", 8, "--prompts", 512, "--new-tokens", 512,
                                                        "--shortest-full-sample", 5, *short]),
                     ("communication", "experiments.run_communication", ["--sizes", *size[mode], "--timed", 100, *short]),
                     ("inside", "experiments.run_inside", ["--model", args.model, "--batches", 8, "--prompts", 512, "--new-tokens", 512,
                                                           "--prefills", 2, "--decode-steps", 64, "--full-runs", 1, "--data-dir", SPOT_DATA])]
            for name, module, rest in steps:
                if name not in args.programs:
                    continue
                label = f"spot {name} {mode}{gpus}"
                if log.run(label, module, *where, *rest):
                    failed.append(label)
    return failed


def largest(log, args):
    """The settings that need the most memory, briefly. The timing runs use the prefill and the KV cache of whole runs."""
    where = ["--model", args.model, "--mode", args.mode, "--gpus", args.gpus, "--batches", max(BATCHES), "--data-dir", SPOT_DATA]
    steps = [("inside", "experiments.run_inside", ["--prompts", max(PROMPTS), "--prefills", 2, "--decode-steps", 64, "--full-runs", 1]),
             ("modules", "experiments.run_modules", ["--lengths", max(PROMPTS), "--contexts", max(PROMPTS) + max(NEW_TOKENS), "--samples", 1,
                                                     "--warm-up", "none", "--longest-warm-up", 60, "--idle-seconds", 3, "--clock-interval", 0.5])]
    return [name for name, module, rest in steps if log.run(f"largest {name} {args.mode}{args.gpus}", module, *where, *rest)]


def repeat(log, args):
    """Measure finished settings again and compare. The settings of the measurement have to be those of the old data."""
    where = ["--model", args.model, "--mode", args.mode, "--gpus", args.gpus, "--samples", args.samples, "--warm-up", "setting", "--stretch",
             args.stretch, "--longest-warm-up", args.longest_warm_up, "--idle-seconds", args.idle_seconds, "--clock-interval",
             args.clock_interval, "--data-dir", args.new]
    steps = [("repeat modules", "experiments.run_modules", [*where, "--batches", *args.module_batches, "--modules", *args.modules,
                                                            "--lengths", *args.lengths, "--contexts", *args.contexts]),
             ("repeat runs", "experiments.run_model", [*where, "--batches", *args.run_batches, "--prompts", *args.prompts, "--new-tokens",
                                                       *args.new_tokens, "--shortest-full-sample", args.shortest_full_sample]),
             ("compare samples", "experiments.compare_samples", ["--old", args.old, "--new", args.new, "--limit", args.limit])]
    return [name for name, module, rest in steps if log.run(name, module, *rest)]


def allreduce(log, args):
    """Real decode steps with and without their AllReduces, then the comparison with the modules measured alone."""
    failed = []
    for gpus in args.gpus:
        if log.run(f"allreduce test {gpus}", "experiments.allreduce_test", "--model", args.model, "--gpus", gpus, "--batches", *args.batches,
                   "--context", args.context, "--samples", args.samples, "--warm-up", "setting", "--stretch", args.stretch, "--longest-warm-up",
                   args.longest_warm_up, "--idle-seconds", args.idle_seconds, "--clock-interval", args.clock_interval, "--data-dir", args.data_dir):
            failed.append(f"allreduce test {gpus}")
    if log.run("compare allreduce", "experiments.compare_allreduce", "--data-dir", args.data_dir, "--datasets", args.datasets, "--outliers",
               args.outliers, "--out", args.out):
        failed.append("compare allreduce")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest="kind", required=True)
    unit = kinds.add_parser("unit", help="the tests in tests/, with tiny random models")
    unit.add_argument("--files", nargs="+")
    weights = kinds.add_parser("weights", help="engine against transformers with the published weights")
    weights.add_argument("--models", nargs="+", choices=["all", *MODELS], required=True)
    weights.add_argument("--blocks", type=int, required=True, help="blocks in the exact FP32 comparison")
    weights.add_argument("--full-gpus", type=int, choices=[0, 2, 4], required=True,
                         help="GPUs for the full FP16 pass that looks for overflow; 0 skips it")
    measure = kinds.add_parser("measure", help="a few samples with every measuring program")
    measure.add_argument("--model", choices=MODELS, required=True)
    measure.add_argument("--modes", nargs="+", choices=["tp", "pp", "dp"], default=["tp", "pp", "dp"])
    measure.add_argument("--gpus", type=int, nargs="+", choices=[2, 4], default=[2, 4])
    measure.add_argument("--programs", nargs="+", choices=["modules", "runs", "communication", "inside"],
                         default=["modules", "runs", "communication", "inside"])
    big = kinds.add_parser("largest", help="the settings that need the most memory")
    again = kinds.add_parser("repeat", help="measure finished settings again and compare their energy")
    for p in (big, again):
        p.add_argument("--model", choices=MODELS, required=True)
        p.add_argument("--mode", choices=MODES, required=True)
        p.add_argument("--gpus", type=int, choices=GPUS, required=True)
    again.add_argument("--old", default="data/collection")
    again.add_argument("--new", required=True, help="folder for the new samples")
    again.add_argument("--limit", type=float, required=True, help="largest difference of the energy, in percent")
    for name in ("--module-batches", "--lengths", "--contexts", "--run-batches", "--prompts", "--new-tokens"):
        again.add_argument(name, type=int, nargs="+", required=True)
    again.add_argument("--modules", nargs="+", required=True)
    again.add_argument("--samples", type=int, required=True, help="per setting")
    for name in ("--shortest-full-sample", "--stretch", "--longest-warm-up", "--idle-seconds", "--clock-interval"):
        again.add_argument(name, type=float, required=True, help="as in the old data")
    clocks = kinds.add_parser("clocks", help="experiments/clock_test.py")
    clocks.add_argument("--gpus", type=int, default=2)
    clocks.add_argument("--rounds", type=int, required=True)
    clocks.add_argument("--seconds", type=float, required=True)
    content = kinds.add_parser("content", help="experiments/content_test.py")
    content.add_argument("--gpus", type=int, nargs="+", choices=[2, 4], default=[2, 4])
    content.add_argument("--rounds", type=int, required=True)
    content.add_argument("--seconds", type=float, required=True)
    reduce = kinds.add_parser("allreduce", help="experiments/allreduce_test.py and compare_allreduce.py")
    reduce.add_argument("--model", choices=MODELS, required=True)
    reduce.add_argument("--gpus", type=int, nargs="+", choices=GPUS, default=GPUS)
    reduce.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    reduce.add_argument("--context", type=int, required=True, help="tokens in the KV cache after the decode step")
    reduce.add_argument("--samples", type=int, required=True, help="per setting")
    for name in ("--stretch", "--longest-warm-up", "--idle-seconds", "--clock-interval"):
        reduce.add_argument(name, type=float, required=True, help="as in the collection")
    reduce.add_argument("--outliers", type=float, required=True, help="robust standard deviations from the median")
    reduce.add_argument("--data-dir", required=True)
    reduce.add_argument("--datasets", required=True, help="built by launchers.predictors datasets")
    reduce.add_argument("--out", required=True)
    program = kinds.add_parser("program", help="one measuring program with the arguments after --; the data goes to " + SPOT_DATA)
    program.add_argument("name", choices=["run_modules", "run_model", "run_communication", "run_inside", "allreduce_test"])
    program.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    stop_on_terminate()
    log, failed = Log(), []
    if args.kind == "unit":
        failed += unit_tests(log, args.files or sorted(str(f) for f in Path("tests").glob("test_*.py")))
    elif args.kind == "clocks":
        if log.run("clock test", "experiments.clock_test", "--gpus", args.gpus, "--rounds", args.rounds, "--seconds", args.seconds,
                   "--longest-warm-up", 300, "--data-dir", SPOT_DATA):
            failed.append("clock test")
    elif args.kind == "content":
        failed += [f"content test {g}" for g in args.gpus
                   if log.run(f"content test {g}", "experiments.content_test", "--gpus", g, "--sizes", 65536, 33554432, "--rounds",
                              args.rounds, "--seconds", args.seconds, "--data-dir", SPOT_DATA)]
    elif args.kind == "program":
        given = [a for a in args.arguments if a != "--"]
        failed += [args.name] if log.run(f"spot {args.name}", f"experiments.{args.name}", *given, "--data-dir", SPOT_DATA) else []
    elif args.kind == "allreduce":
        failed += allreduce(log, args)
    elif args.kind in ("largest", "repeat"):
        failed += (largest if args.kind == "largest" else repeat)(log, args)
    elif args.kind == "measure":
        failed += measure_a_little(log, args)
    else:
        for model in MODELS if "all" in args.models else args.models:
            if log.run(f"weights {model}", "engine.check_outputs", "--model", model, "--blocks", args.blocks,
                       "--full-gpus", args.full_gpus):
                failed.append(model)
    print("all passed" if not failed else "FAILED: " + ", ".join(failed))
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
