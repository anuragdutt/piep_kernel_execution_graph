#!/usr/bin/env python3
"""Phase 1: small tests that show whether the code works. Every test is logged in logs/. Nothing here is used as data.

    python -m launchers.spot_tests unit                                      # everything in tests/, about a minute
    python -m launchers.spot_tests unit --files tests/test_engine.py
    python -m launchers.spot_tests weights --models all --blocks 4 --full-gpus 4      # with the published weights

It goes on after a failure and lists all failures at the end.
"""
import argparse
import sys

from engine.models import MODELS

from .runs import Log, stop_on_terminate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest="kind", required=True)
    unit = kinds.add_parser("unit", help="the tests in tests/, with tiny random models")
    unit.add_argument("--files", nargs="+", default=["tests"])
    weights = kinds.add_parser("weights", help="engine against transformers with the published weights")
    weights.add_argument("--models", nargs="+", choices=["all", *MODELS], required=True)
    weights.add_argument("--blocks", type=int, required=True, help="blocks in the exact FP32 comparison")
    weights.add_argument("--full-gpus", type=int, choices=[0, 2, 4], required=True,
                         help="GPUs for the full FP16 pass that looks for overflow; 0 skips it")
    args = parser.parse_args()
    stop_on_terminate()
    log, failed = Log(), []
    if args.kind == "unit":
        if log.run("unit tests", "pytest", "-v", "--color=no", *args.files):
            failed.append("unit tests")
    else:
        for model in MODELS if "all" in args.models else args.models:
            if log.run(f"weights {model}", "engine.check_outputs", "--model", model, "--blocks", args.blocks,
                       "--full-gpus", args.full_gpus):
                failed.append(model)
    print("all passed" if not failed else "FAILED: " + ", ".join(failed))
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
