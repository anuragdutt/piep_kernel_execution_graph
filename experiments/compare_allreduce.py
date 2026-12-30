#!/usr/bin/env python3
"""One TP decode step: measured with and without its AllReduces, against the modules and AllReduces measured alone.

    python -m experiments.compare_allreduce --data-dir data/allreduce_test --datasets datasets --outliers 3 --out results/allreduce

Writes allreduce.csv with one row per setting, in joules and milliseconds per decode step:
  with, without         the real step with its AllReduces and with them skipped (run_steps.py)
  whole_run             a decode step of the whole runs whose average context is that of the test: (run - prefill) / steps.
                        It shows whether the repeated step costs what a step of a real run costs
  allreduce_in_step     the difference: what the AllReduces really add to a step
  modules_alone         sum over the module calls of a step, every module measured on its own
  allreduce_in_sum      what predict/check_sums.py adds for them: mean duration inside real runs x power when repeated alone
  modules_error_pct     modules_alone against the step without AllReduces
  sum_error_pct         modules_alone + allreduce_in_sum against the real step
  gpu_w, clock_mhz      power of the GPUs together and their mean clock
  compute, communication, idle   GPU time per step from the profiler, mean over the GPUs, with and without AllReduces
"""
import argparse
import statistics
import sys
from pathlib import Path

import pandas as pd

from engine.models import load_config
from predict.composition import catalog
from predict.data import load, mean_duration

from .build_dataset import load_run, outliers, problem, resource_readings

SETTING = ["model", "gpus", "batch", "context"]


def measured_steps(data_dir, limit):
    """Mean energy, time and power per step for every setting, with and without AllReduces, and the samples left out."""
    rows, kernels = [], []
    for info in sorted(Path(data_dir).glob("*/run.json")):
        data, reason = load_run(info.parent)
        if reason:
            continue
        for number, w in enumerate(data["windows"]):
            if w["kind"] != "step" or problem(w, readings := resource_readings(data, w)):
                continue
            rows.append({**{k: w[k] for k in SETTING}, "allreduce": w["allreduce"], "id": f"{info.parent.name}#{number}",
                         "j": w["wall_energy_j"] / w["calls"], "ms": 1e3 * w["seconds"] / w["calls"], "w": w["wall_power_w"],
                         "gpu_w": sum(w["gpu_energy_j"][:w["gpus"]]) / w["seconds"], "clock_mhz": statistics.fmean(readings["gpu_clock_mhz"])})
        if (info.parent / "kernels.csv").exists():
            kernels.append(pd.read_csv(info.parent / "kernels.csv"))
    if not rows:
        sys.exit(f"no usable samples in {data_dir}")
    far = outliers([(dict(setting=(r["id"].split("#")[0], *(r[k] for k in [*SETTING, "allreduce"])), sample_id=r["id"]), None,
                     dict(energy_per_call_j=r["j"])) for r in rows], limit)  # within one program start, as in build_dataset.py
    table = pd.DataFrame([r for r in rows if r["id"] not in far])
    means = table.groupby([*SETTING, "allreduce"])[["j", "ms", "w", "gpu_w", "clock_mhz"]].mean()
    return means.join(table.groupby([*SETTING, "allreduce"]).size().rename("samples")), pd.concat(kernels), far


def whole_run_steps(data):
    """{(model, gpus, batch, average context): (joules, seconds, watts) per decode step} from the whole runs."""
    columns, setting = ["energy_per_call_j", "execution_time_s"], ["model", "num_gpus", "batch_size", "prompt"]
    prefills = data[data["kind"] == "prefill"].groupby(setting)[columns].mean()
    out = {}
    for (*run, new), full in data[data["kind"] == "model"].groupby([*setting, "new_tokens"])[columns].mean().iterrows():
        if tuple(run) in prefills.index and new > 1:
            joules, seconds = (full - prefills.loc[tuple(run)]) / (new - 1)
            out[(*run[:3], run[3] + new / 2)] = joules, seconds, joules / seconds
    return out


def compare(steps, kernels, data, inside, calls):
    """One row per setting that was measured both ways."""
    data = data[data["mode"] == "tp"]
    alone = data[data["kind"] == "module"].groupby(["model", "num_gpus", "module", "phase", "batch_size", "sequence_length"])[
        ["energy_per_call_j", "execution_time_s"]].mean()
    contexts = sorted(data[(data["kind"] == "module") & (data["module"] == "attention") & (data["phase"] == "decode")]["sequence_length"].unique())
    power = data[data["kind"] == "communication"].groupby(["num_gpus", "phase", "message_bytes"])["wall_power_w"].mean()
    inside = inside[(inside["mode"] == "tp") & (inside["phase"] == "decode")]
    duration = mean_duration(inside, ["model", "gpus", "batch", "message_bytes"], "observed_us") / 1e6
    profile = kernels.groupby([*SETTING, "allreduce"])[["compute_us", "communication_us", "idle_us"]].mean() / 1e3
    out, runs = [], whole_run_steps(data)
    for setting in dict.fromkeys(i[:-1] for i in steps.index):
        if (*setting, True) not in steps.index or (*setting, False) not in steps.index:
            continue
        model, gpus, batch, context = setting
        real, skipped = steps.loc[(*setting, True)], steps.loc[(*setting, False)]
        joules = seconds = 0.0
        reduce_j = reduce_s = None
        for module, phase, n in calls[model, "tp", gpus, "decode"]:
            if module == "allreduce":
                size = batch * load_config(model).hidden * 2
                reduce_s = n * duration[model, gpus, batch, size]
                reduce_j = reduce_s * power[gpus, "decode", size]
                continue
            one = alone.loc[(model, gpus, module, phase, batch, context if module == "attention" else contexts[0])]
            joules, seconds = joules + n * one["energy_per_call_j"], seconds + n * one["execution_time_s"]
        row = dict(zip(SETTING, setting), samples_with=int(real["samples"]), samples_without=int(skipped["samples"]),
                   with_j=real["j"], with_ms=real["ms"], with_w=real["w"], without_j=skipped["j"], without_ms=skipped["ms"], without_w=skipped["w"],
                   allreduce_in_step_j=real["j"] - skipped["j"], allreduce_in_step_ms=real["ms"] - skipped["ms"],
                   modules_alone_j=joules, modules_alone_ms=1e3 * seconds, allreduce_in_sum_j=reduce_j, allreduce_in_sum_ms=1e3 * reduce_s,
                   modules_error_pct=100 * (joules / skipped["j"] - 1), sum_error_pct=100 * ((joules + reduce_j) / real["j"] - 1))
        run_j, run_s, run_w = runs.get(setting, (None,) * 3)
        row.update(whole_run_j=run_j, whole_run_ms=run_s and 1e3 * run_s, whole_run_w=run_w, step_error_pct=run_j and 100 * (real["j"] / run_j - 1))
        for name, s in (("with", real), ("without", skipped)):
            row.update({f"{name}_gpu_w": s["gpu_w"], f"{name}_clock_mhz": s["clock_mhz"]})
        for on, name in ((True, "with"), (False, "without")):
            if (*setting, on) in profile.index:  # the profiler may have lost kernels in every start
                row.update({f"{k[:-3]}_{name}_ms": v for k, v in profile.loc[(*setting, on)].items()})
        out.append(row)
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--outliers", type=float, required=True, help="robust standard deviations from the median of the setting")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    steps, kernels, far = measured_steps(args.data_dir, args.outliers)
    table = compare(steps, kernels, load(args.datasets), pd.read_csv(args.datasets / "inside.csv"), catalog())
    if not len(table):
        sys.exit("no setting was measured both with and without AllReduces")
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "allreduce.csv", index=False, float_format="%.6g")
    print(f"{len(far)} outliers left out")
    for title, names in (("samples, power and clocks", [n for n in table if n.startswith("samples") or n.endswith(("_w", "_mhz"))]),
                         ("joules per step", [n for n in table if n.endswith("_j")]), ("milliseconds per step", [n for n in table if n.endswith("_ms")]),
                         ("percent", [n for n in table if n.endswith("_pct")])):
        print(f"\n{title}\n" + table[["gpus", "batch", *names]].round(3 if "per step" in title else 1).to_string(index=False))


if __name__ == "__main__":
    main()
