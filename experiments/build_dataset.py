#!/usr/bin/env python3
"""Build the datasets from raw run folders. Running it again on the same folders gives the same files.

    python -m experiments.build_dataset --data-dir data/collection --outliers 3 --out datasets

Every sample has an ID, <run folder>#<line in windows.jsonl>, which joins the first three files:
  static_features.csv   known before running: model structure, batch, lengths, GPUs, FLOPs, memory bytes, bytes moved
  runtime_features.csv  measured: utilization, clocks, execution time, GPU energy, effective bandwidth
  energy.csv            measured wall energy, kept apart so that it cannot slip in as a feature
  rejected.csv          every sample that was left out, with the reason
  steps.csv             energy and time that the AllReduces add to a real TP decode step, one row per program start
  transfers.csv         durations of single transfers
  inside.csv            durations of the communication inside real runs: the means of every profiled round, over `events`
                        communications. The single ones stay in the raw files; for 12 models they would be too large for GitHub
  runs.csv              the run folders used: commit, command and SHA-256 of the meter file

Values "per call" are for one call of a module, one transfer, one prefill or one complete run. A sample is rejected if
a reading is impossible (utilization outside 0 to 100 %, a clock above the hardware's maximum, wall power below that of
GPUs and CPU), if readings are missing, if another program used a GPU, or if it is an outlier: --outliers N leaves out
samples whose energy per call is more than N robust standard deviations (1.4826 x median absolute deviation) from the
median of their setting. The rule does not know any prediction. Decode steps (run_steps.py) are compared within their
program start, because the speed differs between starts and the difference is taken within one. Runs of uncommitted code
are not used at all.
"""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

from engine.models import load_config

from . import features
from .measure import meter_problem, read_windows
from .settings import FAMILY, run_cache

GPU_METRICS = {"gpu_util_pct": "util_pct", "gpu_mem_util_pct": "mem_util_pct", "gpu_clock_mhz": "sm_clock_mhz",
               "gpu_mem_clock_mhz": "mem_clock_mhz", "gpu_mem_used_mib": "mem_used_mib"}
CPU_METRICS = {"cpu_util_pct": "cpu_util_pct", "cpu_mem_util_pct": "ram_used_pct", "cpu_clock_mhz": "cpu_clock_mhz"}
MACHINE = json.loads((Path(__file__).parent / "machine.json").read_text())
LIMITS = {"gpu_util_pct": 100, "gpu_mem_util_pct": 100, "cpu_util_pct": 100, "cpu_mem_util_pct": 100,
          "gpu_clock_mhz": MACHINE["gpu_max_clock_mhz"], "gpu_mem_clock_mhz": MACHINE["gpu_max_mem_clock_mhz"],
          "cpu_clock_mhz": MACHINE["cpu_max_clock_mhz"], "gpu_mem_used_mib": 49140}
KINDS = ("module", "communication", "prefill", "model")
STEP = ("model", "gpus", "batch", "context")  # a setting of run_steps.py
MODE_OF = {"allreduce": "tp", "transfer": "pp", "token_return": "pp", "allgather": "dp"}


def load_run(folder):
    folder = Path(folder).resolve()
    if "piep_archive" in folder.parts:
        sys.exit(f"{folder}: archive data is never used")
    info = json.loads((folder / "run.json").read_text())
    if info["uncommitted_changes"]:
        return None, "the code was not committed: " + "; ".join(info["uncommitted_changes"])
    wall = next(iter([*folder.glob("wall.csv"), *folder.glob("*_wall.csv")]), None)
    if not wall:
        return None, "no meter file"
    info.update(folder=folder, sha256=hashlib.sha256(wall.read_bytes()).hexdigest(), windows=[], rows=[])
    if (folder / "windows.jsonl").exists():
        info["windows"] = read_windows(folder)
        with open(wall) as f:
            info["rows"] = [r for r in csv.DictReader(f) if r["unix_time_s"]]
    info["clocks"] = []
    if (folder / "clocks.csv").exists():
        with open(folder / "clocks.csv") as f:
            info["clocks"] = [r for r in csv.DictReader(f) if None not in r.values()]  # not a last line written by half
    return info, None


def resource_readings(info, w):
    """{metric: readings in the window}; GPU metrics over all GPUs of the setup, CPU metrics over time."""
    rows = [r for r in info["rows"] if w["start"] + 1 <= float(r["unix_time_s"]) <= w["end"]]
    clocks = [r for r in info["clocks"] if w["start"] <= float(r["unix_time_s"]) <= w["end"]]  # finer steps than the rest
    out = {name: [float(r[f"gpu{i}_{column}"]) for r in (clocks if "clock" in name and clocks else rows) for i in range(w["gpus"])]
           for name, column in GPU_METRICS.items()}
    out.update({name: [float(r[column]) for r in rows] for name, column in CPU_METRICS.items()})
    return out


def problem(w, readings):
    """Why this sample cannot be used, or None."""
    if reason := meter_problem(w):
        return reason
    if w["kind"] == "model" and w["cache"] != (agreed := run_cache(w["prompt"] + w["new_tokens"])):
        return f"the KV cache was allocated for {w['cache']} tokens instead of {agreed}"
    for name, values in readings.items():
        if min(values) < 0 or max(values) > LIMITS[name]:
            return f"{name} is outside 0 to {LIMITS[name]}: {min(values)} to {max(values)}"
    return None


def static_row(sample, w):
    mode = w.get("mode") or MODE_OF[w["operation"]]
    row = dict(sample_id=sample, setting="", kind=w["kind"], model=w.get("model"), family=FAMILY.get(w.get("model")), mode=mode,
               module=w.get("module") or w.get("operation"), phase=w["phase"], num_gpus=w["gpus"],
               batch_size=w.get("batch"), batch_per_gpu=None, sequence_length=None, tokens_per_call=None, prompt=w.get("prompt"),
               new_tokens=w.get("new_tokens"), flops_per_token=None, memory_bytes=None, message_bytes=w.get("message_bytes"),
               bytes_transferred=None, ffn_dim=None, transformer_blocks=None, hidden_size=None, attention_heads=None, kv_heads=None)
    if w["kind"] == "communication":
        work = features.communication(w["operation"], w["gpus"], w["message_bytes"])
        row.update(memory_bytes=work.bytes, bytes_transferred=features.volume(w["operation"], w["gpus"], w["message_bytes"]))
    else:
        c = load_config(w["model"])
        row.update(features.structure(c), batch_per_gpu=w["batch"] // (w["gpus"] if mode == "dp" else 1))
    if w["kind"] == "module":
        split = w["gpus"] if mode == "tp" else 1
        b = row["batch_per_gpu"]
        length = 1 if w["module"] == "head" else w["length"]  # the head only gets the last position
        work = features.work(c, w["module"], split, b, length, w["context"] - w["length"])
        copies = 1 if mode == "pp" else w["gpus"]  # GPUs that run it at the same time
        row.update(sequence_length=w["context"], tokens_per_call=w["batch"] * w["length"], memory_bytes=work.bytes,
                   flops_per_token=work.flops * copies / (w["batch"] * w["length"]))
    row["setting"] = "|".join(str(row[k] or "") for k in ("kind", "model", "mode", "num_gpus", "module", "phase", "batch_size",
                                                          "tokens_per_call", "sequence_length", "prompt", "new_tokens", "message_bytes"))
    return row


def runtime_row(sample, w, readings, static):
    row = dict(sample_id=sample, execution_time_s=w["seconds"] / w["calls"],
               gpu_energy_j=sum(w["gpu_energy_j"][:w["gpus"]]) / w["calls"])
    row["effective_bandwidth_bytes_per_s"] = (static["bytes_transferred"] / row["execution_time_s"]
                                              if w["kind"] == "communication" else None)
    for name, values in readings.items():
        row.update({f"{name}_mean": statistics.fmean(values), f"{name}_std": statistics.pstdev(values),
                    f"{name}_min": min(values), f"{name}_max": max(values)})
    row["cpu_mem_clock_mhz"] = MACHINE["cpu_mem_clock_mhz"]  # a fixed value
    return row


def energy_row(sample, w, idle):
    empty = idle.get("idle_empty")  # agreed on 27 December 2026: idle is the empty server, with its GPUs asleep
    above = w["wall_energy_j"] - empty * w["seconds"] if empty else None
    return dict(sample_id=sample, calls=w["calls"], seconds=w["seconds"], wall_power_w=w["wall_power_w"],
                idle_empty_w=empty, idle_loaded_w=idle.get("idle_loaded"), wall_energy_j=w["wall_energy_j"],
                energy_per_call_j=w["wall_energy_j"] / w["calls"],
                energy_above_idle_per_call_j=above / w["calls"] if empty else None,
                cpu_energy_per_call_j=w["cpu_energy_j"] / w["calls"], all_gpus_energy_per_call_j=sum(w["gpu_energy_j"]) / w["calls"])


def outliers(samples, limit):
    """IDs of the samples that are more than `limit` robust standard deviations from the median of their setting."""
    settings = {}
    for static, _, energy in samples:
        settings.setdefault(static["setting"], []).append((energy["energy_per_call_j"], static["sample_id"]))
    out = {}
    for values in settings.values():
        middle = statistics.median(v for v, _ in values)
        spread = 1.4826 * statistics.median(abs(v - middle) for v, _ in values)
        for v, sample in values:
            if spread and abs(v - middle) > limit * spread:
                out[sample] = f"outlier: {v:.6g} J per call, {abs(v - middle) / spread:.1f} robust standard deviations from {middle:.6g}"
    return out


ROUND = ("run", "model", "mode", "gpus", "phase", "batch", "prompt", "context", "operation", "message_bytes", "round")
DURATIONS = ("observed_us", "transfer_us", "waiting_us", "gap_us")


def rounds(rows):
    """One row per profiled round and message size, with the number of communications and their mean durations."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in ROUND), []).append(r)
    out = []
    for key, events in groups.items():
        values = {name: [float(r[name]) for r in events if r[name]] for name in DURATIONS}
        out.append(dict(zip(ROUND, key), events=len(events), **{name: statistics.fmean(v) if v else None for name, v in values.items()}))
    return out


def step_rows(steps):
    """What the AllReduces add to a decode step: the mean step with them minus the mean step without them, for every
    program start and setting. steps: [(static, None, energy)] as made by collect()."""
    groups = {}
    for static, _, energy in steps:
        both = groups.setdefault((static["run"], *(static[k] for k in STEP)), {True: [], False: []})
        both[static["allreduce"]].append((energy["energy_per_call_j"], energy["seconds"] / energy["calls"]))
    rows = []
    for (run, *setting), both in groups.items():
        if not both[True] or not both[False]:
            continue
        (with_j, with_s), (without_j, without_s) = ([statistics.fmean(x) for x in zip(*both[on])] for on in (True, False))
        row = dict(zip(STEP, setting), run=run, mode="tp", samples_with=len(both[True]), samples_without=len(both[False]),
                   with_j=with_j, without_j=without_j, with_s=with_s, without_s=without_s)
        rows.append(dict(row, allreduces_per_step=2 * load_config(row["model"]).blocks, allreduces_j=with_j - without_j,
                         allreduces_s=with_s - without_s))
    return rows


def collect(data_dir, limit):
    samples, rejected, runs, steps, tables = [], [], [], [], {"transfers": [], "inside": []}
    for file in sorted(Path(data_dir).glob("*/run.json")):
        info, reason = load_run(file.parent)
        if reason:
            rejected.append(dict(sample_id=file.parent.name, setting="", reason=reason))
            continue
        runs.append(dict(run=info["label"], commit=info["commit"], started=info["started"], wall_csv_sha256=info["sha256"],
                         command=" ".join(info["command"])))
        idle = {w["kind"]: w["wall_power_w"] for w in info["windows"] if w["kind"].startswith("idle")}
        for number, w in enumerate(info["windows"]):
            sample = f"{info['label']}#{number}"
            if w["kind"] == "skipped":
                what = ", ".join(f"{k} {v}" for k, v in w.items() if k not in ("kind", "reason"))
                rejected.append(dict(sample_id=sample, setting=what, reason=w["reason"]))
            if w["kind"] == "step":
                static = dict({k: w[k] for k in STEP}, run=info["label"], allreduce=w["allreduce"], sample_id=sample)
                static["setting"] = "|".join(map(str, ("step", static["run"], *(w[k] for k in STEP), "with" if w["allreduce"] else "without")))
                if reason := problem(w, resource_readings(info, w)):
                    rejected.append(dict(sample_id=sample, setting=static["setting"], reason=reason))
                else:
                    steps.append((static, None, energy_row(sample, w, idle)))
            if w["kind"] not in KINDS:
                continue
            static, readings = static_row(sample, w), resource_readings(info, w)
            if reason := problem(w, readings):
                rejected.append(dict(sample_id=sample, setting=static["setting"], reason=reason))
            else:
                samples.append((static, runtime_row(sample, w, readings, static), energy_row(sample, w, idle)))
        for name, table in tables.items():
            if (file.parent / f"{name}.csv").exists():
                with open(file.parent / f"{name}.csv") as f:
                    rows = csv.DictReader(f)
                    if name == "inside" and "per_gpu_us" not in rows.fieldnames:
                        rejected.append(dict(sample_id=f"{info['label']}/inside.csv", setting="",
                                             reason="waiting times spoiled by the drift of the profiler's clocks"))
                        continue
                    rows = [{"run": info["label"], **r} for r in rows]
                    table += rounds(rows) if name == "inside" else rows
    if limit is not None:
        far = outliers([*samples, *steps], limit)
        rejected += [dict(sample_id=s["sample_id"], setting=s["setting"], reason=far[s["sample_id"]])
                     for s, _, _ in [*samples, *steps] if s["sample_id"] in far]
        samples, steps = ([s for s in table if s[0]["sample_id"] not in far] for table in (samples, steps))
    tables["steps"] = step_rows(steps)
    return samples, rejected, runs, tables


def write(path, rows):
    names = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, names or ["empty"], lineterminator="\n", restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8g}" if isinstance(v, float) else "" if v is None else v for k, v in row.items()})
    print(f"{path}: {len(rows)} rows")


def build(data_dir, limit, out):
    samples, rejected, runs, tables = collect(data_dir, limit)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, i in (("static_features", 0), ("runtime_features", 1), ("energy", 2)):
        write(out / f"{name}.csv", [s[i] for s in samples])
    write(out / "rejected.csv", rejected)
    write(out / "runs.csv", runs)
    for name, rows in tables.items():
        write(out / f"{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--outliers", type=lambda x: None if x == "none" else float(x), required=True,
                        help="robust standard deviations from the median of the setting, or none")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.data_dir, args.outliers, args.out)


if __name__ == "__main__":
    main()
