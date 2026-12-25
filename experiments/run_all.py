#!/usr/bin/env python3
"""Run every tensor parallel measurement for the given models, then build the datasets.

    python -m experiments.run_all --models vicuna-7b --gpus 2
    python -m experiments.run_all --models vicuna-7b vicuna-13b --gpus 2 4

For each model and number of GPUs: whole-model energy, module energy, AllReduce waiting and transfer, and one
whole-model pass with resource use. Start it again after an interruption: steps that already have a finished folder in
data/ are skipped. Before each step it waits until no other program uses a GPU.
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime

from engine.launch import busy_gpus
from engine.models import MODELS

from .measure import REPO, code_state

STEPS = [("model-{m}-tp{g}", "run_model", []), ("modules-{m}-tp{g}", "run_modules", []),
         ("allreduce-{m}-tp{g}", "run_allreduce", []), ("model-{m}-tp{g}-resources", "run_model", ["--resources"])]


def say(text):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {text}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=MODELS, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 4])
    args = parser.parse_args()
    if changes := code_state()["uncommitted_changes"]:
        sys.exit("commit the code first, the dataset builder refuses anything else: " + "; ".join(changes))
    failed = []
    for model in args.models:
        for gpus in args.gpus:
            for label, program, extra in STEPS:
                label = label.format(m=model, g=gpus)
                if list((REPO / "data").glob(f"????-??-??_??-??-??_{label}/complete")):
                    say(f"{label}: already done")
                    continue
                if busy_gpus():
                    say(f"{label}: waiting for the GPUs")
                    while busy_gpus():
                        time.sleep(30)
                say(f"{label}: started")
                command = [sys.executable, "-m", f"experiments.{program}", "--model", model, "--gpus", str(gpus), *extra]
                code = subprocess.run(command, cwd=REPO).returncode
                say(f"{label}: {'finished' if code == 0 else f'FAILED with code {code}'}")
                if code:
                    failed.append(label)
    subprocess.run([sys.executable, "-m", "experiments.build_dataset"], cwd=REPO, check=True)
    say("all steps finished" if not failed else "FAILED: " + ", ".join(failed))
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
