#!/usr/bin/env python3
"""Build the datasets from raw run folders. Running it again on the same folders gives the same files.

    python -m experiments.build_dataset                         # every finished run in data/
    python -m experiments.build_dataset data/<run> data/<run>

  datasets/modules.csv     one row per measured window of one module: 44 feature columns and its energy
  datasets/models.csv      one row per measured window of the whole model
  datasets/breakdown.csv   one row per whole-model setting: idle, modules, AllReduce waiting and transfer, leftover
  datasets/rejected.csv    every window that was left out, with the reason

Every row names its run folder, window number, start time and code commit, and the SHA-256 of its meter file.
A window is rejected if any reading is impossible: utilization outside 0-100 %, a clock above the hardware's maximum,
GPU and CPU power above more than 3 wall readings, missing meter readings, other GPU programs, or no raw file. A run is refused if it is unfinished, if its code
was not committed, or if it lies in piep_archive.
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
from .measure import REPO, meter_problem, read_windows

GPU_METRICS = {"gpu_util_pct": "util_pct", "gpu_mem_util_pct": "mem_util_pct", "gpu_clock_mhz": "sm_clock_mhz",
               "gpu_mem_clock_mhz": "mem_clock_mhz"}
CPU_METRICS = {"cpu_util_pct": "cpu_util_pct", "cpu_mem_util_pct": "ram_used_pct", "cpu_clock_mhz": "cpu_clock_mhz"}
MACHINE = json.loads((Path(__file__).parent / "machine.json").read_text())
LIMITS = {"gpu_util_pct": 100, "gpu_mem_util_pct": 100, "cpu_util_pct": 100, "cpu_mem_util_pct": 100,
          "gpu_clock_mhz": MACHINE["gpu_max_clock_mhz"], "gpu_mem_clock_mhz": MACHINE["gpu_max_mem_clock_mhz"],
          "cpu_clock_mhz": MACHINE["cpu_max_clock_mhz"]}


def load_run(folder):
    folder = Path(folder).resolve()
    if "piep_archive" in folder.parts:
        sys.exit(f"{folder}: archive data is never used")
    for name in ("run.json", "wall.csv", "windows.jsonl", "complete"):
        if not (folder / name).exists():
            return None, f"{name} is missing"
    info = json.loads((folder / "run.json").read_text())
    if info["uncommitted_changes"]:
        return None, "the code was not committed: " + "; ".join(info["uncommitted_changes"])
    info["sha256"] = hashlib.sha256((folder / "wall.csv").read_bytes()).hexdigest()
    info["windows"] = read_windows(folder)
    with open(folder / "wall.csv") as f:
        info["samples"] = list(csv.DictReader(f))
    return info, None


def problems(w, samples):
    """Why this window cannot be used, or None."""
    if reason := meter_problem(w):
        return reason
    for name, values in samples.items():
        if min(values) < 0 or max(values) > LIMITS[name]:
            return f"{name} is outside 0 to {LIMITS[name]}: {min(values)} to {max(values)}"
    return None


def resource_samples(info, w):
    """{metric: readings in the window}; GPU metrics over all GPUs in use, CPU metrics over time."""
    rows = [r for r in info["samples"] if w["start"] + 1 <= float(r["unix_time_s"]) <= w["end"]]
    out = {name: [float(r[f"gpu{i}_{column}"]) for r in rows for i in range(w["gpus"])]
           for name, column in GPU_METRICS.items()}
    out.update({name: [float(r[column]) for r in rows] for name, column in CPU_METRICS.items()})
    return out


def spread(name, values):
    return {f"{name}_mean": statistics.fmean(values), f"{name}_std": statistics.pstdev(values),
            f"{name}_min": min(values), f"{name}_max": max(values)}


def module_work(c, w):
    b, l, g = w["batch"], w["length"], w["gpus"]
    return {"embedding": lambda: features.embedding(c, b, l), "norm": lambda: features.rms_norm(b * l, c.hidden),
            "attention": lambda: features.attention(c, g, b, l, w["context"]), "mlp": lambda: features.mlp(c, g, b, l),
            "head": lambda: features.head(c, b) + features.argmax(c, b),
            "allreduce": lambda: features.all_reduce(c, g, b, l)}[w["module"]]()


def idle_power(info):
    return {w["kind"]: w["wall_power_w"] for w in info["windows"] if w["kind"].startswith("idle")}


def source(info, number, w):
    return {"run": info["label"], "window": number, "start_unix_s": round(w["start"], 3), "commit": info["commit"],
            "wall_csv_sha256": info["sha256"]}


def energies(info, w):
    idle = idle_power(info)
    return {"wall_energy_j": w["wall_energy_j"], "wall_power_w": w["wall_power_w"], "cpu_energy_j": w["cpu_energy_j"],
            "all_gpus_energy_j": sum(w["gpu_energy_j"]), "idle_empty_w": idle["idle_empty"],
            "idle_loaded_w": idle["idle_loaded"],
            "wall_energy_above_idle_j": w["wall_energy_j"] - idle["idle_loaded"] * w["seconds"]}


def module_row(info, number, w, samples):
    c = load_config(w["model"])
    work = module_work(c, w)
    row = {"model": w["model"], "mode": w["mode"], "module": w["module"], "phase": w["phase"], "repeat": w["repeat"],
           "calls": w["calls"]}
    for name, values in samples.items():  # 28 columns, and 4 below for the CPU memory clock, a fixed value
        row.update(spread(name, values))
    row.update({f"cpu_mem_clock_mhz_{s}": MACHINE["cpu_mem_clock_mhz"] if s != "std" or MACHINE["cpu_mem_clock_mhz"] is None else 0
                for s in ("mean", "std", "min", "max")})
    row.update(memory_bytes=work.bytes, batch_size=w["batch"], sequence_length=w["context"] + w["length"],
               num_gpus=w["gpus"], flops_per_token=work.flops * w["gpus"] / (w["batch"] * w["length"]),
               execution_time_s=w["seconds"] / w["calls"],
               gpu_energy_j=sum(w["gpu_energy_j"][:w["gpus"]]) / w["calls"], **features.structure(c))
    row.update({"window_" + k: v for k, v in energies(info, w).items()})
    row["energy_per_call_j"] = w["wall_energy_j"] / w["calls"]
    row["energy_per_call_above_idle_j"] = row["window_wall_energy_above_idle_j"] / w["calls"]
    row.update(source(info, number, w))
    return row


def model_row(info, number, w):
    tokens = w["batch"] * w["new_tokens"] * w["calls"]
    row = {k: w[k] for k in ("model", "mode", "gpus", "batch", "prompt", "new_tokens", "calls", "repeat", "seconds")}
    row.update(energies(info, w))
    row.update(energy_per_call_j=w["wall_energy_j"] / w["calls"],
               energy_per_call_above_idle_j=row["wall_energy_above_idle_j"] / w["calls"],
               energy_per_token_j=w["wall_energy_j"] / tokens, **features.structure(load_config(w["model"])))
    row.update(source(info, number, w))
    return row


def write(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8g}" if isinstance(v, float) else "" if v is None else v for k, v in row.items()})
    print(f"{path.relative_to(REPO) if path.is_relative_to(REPO) else path}: {len(rows)} rows")


def collect(folders):
    modules, models, rejected, waiting = [], [], [], []
    for folder in sorted(folders):
        info, reason = load_run(folder)
        if reason:
            rejected.append({"run": Path(folder).name, "window": "", "kind": "", "reason": reason})
            continue
        for number, w in enumerate(info["windows"]):
            if w["kind"] in ("model", "module", "waiting"):
                samples = resource_samples(info, w) if w["kind"] == "module" else {}
                reason = problems(w, samples)
                if not reason:
                    if w["kind"] == "module":
                        modules.append(module_row(info, number, w, samples))
                    elif w["kind"] == "model":
                        models.append(model_row(info, number, w))
                    else:
                        waiting.append({**w, **energies(info, w)})
            elif w["kind"] == "skipped":
                reason = w["reason"]
            else:
                continue
            if reason:
                rejected.append({"run": info["label"], "window": number, "kind": w["kind"], "reason": reason})
    return modules, models, waiting, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run folders; default: all in data/")
    parser.add_argument("--out", type=Path, default=REPO / "datasets")
    args = parser.parse_args()
    folders = args.runs or [p.parent for p in (REPO / "data").glob("*/run.json")]
    modules, models, waiting, rejected = collect(folders)
    args.out.mkdir(exist_ok=True)
    write(args.out / "modules.csv", modules)
    write(args.out / "models.csv", models)
    write(args.out / "rejected.csv", rejected)
    from .breakdown import breakdown
    write(args.out / "breakdown.csv", breakdown(folders, modules, models, waiting))


if __name__ == "__main__":
    main()
