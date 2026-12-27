#!/usr/bin/env python3
"""Compare the energy of the same settings in two data folders, for example before and after a change of the code.

    python -m experiments.compare_samples --old data/collection --new data/memory_check --limit 0.5

Only samples that pass the checks count. The limit, in percent, is for the mean wall energy per call; time and GPU energy
are shown next to it. Exit code 1 if a setting differs by more, or is missing in --old.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from .measure import meter_problem, read_windows

KEYS = ("kind", "model", "mode", "gpus", "module", "operation", "phase", "batch", "length", "context", "prompt", "new_tokens",
        "message_bytes")
COLUMNS = ("wall energy", "time", "GPU energy")


def samples(folder):
    """{setting: [(wall energy, time, GPU energy) per call]}"""
    out = {}
    for info in sorted(Path(folder).glob("*/run.json")):
        if json.loads(info.read_text())["uncommitted_changes"]:
            continue
        for w in read_windows(info.parent):
            if "calls" in w and not meter_problem(w):
                values = w["wall_energy_j"], w["seconds"], sum(w["gpu_energy_j"][:w["gpus"]])
                out.setdefault(tuple(w.get(k) for k in KEYS), []).append(tuple(v / w["calls"] for v in values))
    return out


def differences(old, new):
    """[(setting, samples in old, samples in new, [difference in percent for each of COLUMNS] or None)]"""
    rows = []
    for setting, found in new.items():
        before = old.get(setting)
        mean = lambda rows, i: statistics.fmean(r[i] for r in rows)  # noqa: E731
        rows.append((setting, len(before or ()), len(found),
                     before and [100 * (mean(found, i) / mean(before, i) - 1) for i in range(len(COLUMNS))]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--limit", type=float, required=True, help="percent")
    args = parser.parse_args()
    rows, bad = differences(samples(args.old), samples(args.new)), 0
    print(f"{'setting':<58}{'old':>5}{'new':>5}" + "".join(f"{c:>13}" for c in COLUMNS))
    for setting, n_old, n_new, values in rows:
        too_far = values is None or abs(values[0]) > args.limit
        bad += too_far
        name = " ".join(f"{k} {v}" if isinstance(v, int) else v for k, v in zip(KEYS, setting) if v is not None and k != "kind")
        print(f"{name:<58}{n_old:>5}{n_new:>5}" + ("".join(f"{v:>+12.2f}%" for v in values) if values else "  not in the old data")
              + ("   ABOVE THE LIMIT" if too_far else ""))
    print(f"{len(rows)} settings, {bad} differ by more than {args.limit} %" if rows else "no samples to compare")
    return bool(bad) or not rows


if __name__ == "__main__":
    sys.exit(main())
