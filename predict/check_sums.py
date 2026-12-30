#!/usr/bin/env python3
"""Do the measured modules and communication add up to the measured whole runs? No predictor is involved.

    python -m predict.check_sums --datasets datasets --mode tp --contexts 512 1024 2048 --limit 10 --out results/sums

For every whole-run setting: the calls of every module (catalog/modules.csv) times its measured energy per call, plus the
communication. An AllReduce in decode counts with the energy that it adds to a real step (steps.csv, from run_steps.py),
every other communication as its mean duration inside that real run times the wall power measured for that message size,
because no other one has been measured inside a pass. The weights of
Eq. 4 stay between 0.9 and 1.1, so they cannot repair a difference of more than 10 %: with one, the program ends with exit
code 1. Writes sums_<mode>.csv.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from .composition import COMMUNICATION, catalog, parts_of_run
from .data import load, mean_duration


def allreduce_in_step(steps):
    """{(model, gpus, batch): joules per AllReduce} over the program starts, each weighted with its samples."""
    if not len(steps):
        return {}
    weight = steps[["samples_with", "samples_without"]].min(axis=1)
    rows = steps.assign(weight=weight, joules=weight * steps["allreduces_j"] / steps["allreduces_per_step"])
    rows = rows.groupby(["model", "gpus", "batch"])[["joules", "weight"]].sum()
    return (rows["joules"] / rows["weight"]).to_dict()


def sums(data, inside, steps, calls, contexts):
    """One row per whole-run setting and phase: measured energy, sum of the modules, communication, difference in %."""
    modules = data[data["kind"] == "module"].groupby(
        ["model", "mode", "num_gpus", "module", "phase", "batch_size", "sequence_length"])["energy_per_call_j"].mean()
    power = data[data["kind"] == "communication"].groupby(["module", "num_gpus", "phase", "message_bytes"])["wall_power_w"].mean()
    duration = mean_duration(inside, ["model", "mode", "gpus", "batch", "prompt", "operation", "phase", "message_bytes"], "observed_us") / 1e6
    setting = ["model", "mode", "num_gpus", "batch_size", "prompt"]
    prefills = data[data["kind"] == "prefill"].groupby(setting)["energy_per_call_j"].mean()
    full = data[data["kind"] == "model"].groupby([*setting, "new_tokens"])["energy_per_call_j"].mean()
    rows, missing, in_step = [], [], allreduce_in_step(steps)
    for (model, mode, gpus, batch, prompt, new), energy in full.items():
        run, total = dict(model=model, mode=mode, gpus=gpus, batch=int(batch), prompt=int(prompt), new_tokens=int(new)), {}
        try:
            before = prefills[model, mode, gpus, batch, prompt]
            for phase, parts in parts_of_run(calls, model, mode, gpus, run["batch"], run["prompt"], run["new_tokens"], contexts).items():
                for p in parts:
                    if p.module == "allreduce" and p.phase == "decode":
                        joules = in_step[model, gpus, batch]
                    elif p.module in COMMUNICATION:
                        joules = (duration[model, mode, gpus, batch, prompt, p.module, p.phase, p.message_bytes]
                                  * power[p.module, gpus, p.phase, p.message_bytes])
                    else:
                        joules = modules[model, mode, gpus, p.module, p.phase, batch, p.length]
                    where = total.setdefault("prefill" if phase == "prefill" else "decode", {"modules": 0.0, "communication": 0.0})
                    where["communication" if p.module in COMMUNICATION else "modules"] += p.count * joules
        except KeyError as e:
            missing.append(f"{run}: no measurement for {e}")
            continue
        total["both"] = {k: sum(t[k] for t in total.values()) for k in ("modules", "communication")}
        for phase, measured in (("prefill", before), ("decode", energy - before), ("both", energy)):
            added = sum(total[phase].values())
            rows.append(dict(run, phase=phase, measured_j=measured, modules_j=total[phase]["modules"],
                             communication_j=total[phase]["communication"], sum_j=added, difference_pct=(added / measured - 1) * 100))
    return pd.DataFrame(rows), missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--mode", choices=["tp", "pp", "dp"], required=True)
    parser.add_argument("--contexts", type=int, nargs="+", required=True, help="KV cache lengths at which decode attention was measured")
    parser.add_argument("--limit", type=float, required=True, help="percent; a whole run beyond it makes the check fail")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, inside, steps = load(args.datasets), pd.read_csv(args.datasets / "inside.csv"), pd.read_csv(args.datasets / "steps.csv")
    table, missing = sums(data[data["mode"] == args.mode], inside, steps, catalog(), args.contexts)
    for line in missing:
        print("left out:", line)
    if not len(table):
        sys.exit("no whole run could be checked")
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / f"sums_{args.mode}.csv", index=False, float_format="%.6g")
    print(table.groupby(["model", "gpus", "phase"], sort=False)["difference_pct"].agg(["mean", "min", "max", "count"]).round(1).to_string())
    whole = table[table["phase"] == "both"]
    far = whole[whole["difference_pct"].abs() > args.limit]
    if len(far):
        print(f"\n{len(far)} of {len(whole)} whole runs differ by more than {args.limit:g} %:")
        print(far.drop(columns="phase").round(1).to_string(index=False))
    print(f"\nwhole runs within {args.limit:g} %: {len(whole) - len(far)} of {len(whole)}")
    return bool(len(far) or missing)


if __name__ == "__main__":
    sys.exit(main())
