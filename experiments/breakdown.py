"""Does the energy add up? Splits the measured energy of a full run into the parts measured on their own.

    whole run = idle + modules + AllReduce transfer + AllReduce waiting + leftover        (wall energy per batch)

  idle       wall power with the model loaded and nothing running, times the length of the run
  modules    energy per call above idle, times the number of calls in the run. Attention during generation is
             interpolated between the measured context lengths.
  transfer   the same for the AllReduce measured on its own, where all GPUs arrive together
  waiting    mean waiting time of each GPU inside real inference, times the extra power of a waiting GPU
  leftover   what the parts do not explain. Positive: mostly the GPU waiting for Python to start the next kernel, and
             the additions between modules. Negative: the modules cost more on their own than inside the full run.
"""
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from engine.models import load_config


def interpolate(points, x):
    xs = sorted(points)
    return float(np.interp(x, xs, [points[k] for k in xs]))


def waiting_seconds(folders):
    """{(model, gpus, batch, phase): mean over AllReduces of the waiting time summed over the GPUs}"""
    import json
    out = {}
    for folder in map(Path, folders):
        settings = json.loads((folder / "run.json").read_text())["settings"]
        for file in folder.glob("allreduce_*_batch*.npz"):
            _, phase, batch = file.stem.split("_")
            start = np.load(file)["start_end_ns"][..., 0]
            out[settings["model"], settings["gpus"], int(batch[5:]), phase] = \
                float((start.max(0) - start).sum(0).mean()) / 1e9
    return out


def breakdown(folders, modules, models, waiting):
    per_call = defaultdict(lambda: defaultdict(list))
    for r in modules:
        key = (r["model"], r["num_gpus"], r["batch_size"], r["module"], r["phase"])
        per_call[key][r["sequence_length"]].append(r["energy_per_call_above_idle_j"])
    wait_s, wait_w = waiting_seconds(folders), defaultdict(list)
    for w in waiting:  # extra wall power above idle, per waiting GPU
        extra = w["wall_power_w"] - w["idle_loaded_w"]
        wait_w[w["model"], w["gpus"], w["batch"], w["phase"]].append(extra / (w["gpus"] - 1))

    rows, settings = [], defaultdict(list)
    for r in models:
        if r["mode"] == "tp":
            settings[r["model"], r["gpus"], r["batch"], r["prompt"], r["new_tokens"]].append(r)
    for (model, gpus, batch, prompt, new), runs in sorted(settings.items()):
        c, steps = load_config(model), new - 1
        calls = {"embedding": 1, "norm": 2 * c.blocks + 1, "attention": c.blocks, "mlp": c.blocks, "head": 1}
        if gpus > 1:
            calls["allreduce"] = 2 * c.blocks
        parts, complete = {}, True
        for module, n in calls.items():
            total = 0.0
            for phase in ("prompt", "generation"):
                points = {k: fmean(v) for k, v in per_call.get((model, gpus, batch, module, phase), {}).items()}
                if not points:
                    complete = False
                    continue
                lengths = [prompt] if phase == "prompt" else range(prompt + 1, prompt + steps + 1)
                total += n * sum(interpolate(points, x) for x in lengths)
            parts[module] = total
        waited = 0.0
        for phase, count in (("prompt", 1), ("generation", steps)) if gpus > 1 else ():
            key = (model, gpus, batch, phase)
            if key not in wait_s or key not in wait_w:
                complete = False
                continue
            waited += 2 * c.blocks * count * wait_s[key] * fmean(wait_w[key])
        if not complete:
            continue
        whole = fmean(r["energy_per_call_j"] for r in runs)
        seconds = fmean(r["seconds"] / r["calls"] for r in runs)
        idle = seconds * fmean(r["idle_loaded_w"] for r in runs)
        row = {"model": model, "mode": "tp", "gpus": gpus, "batch": batch, "prompt": prompt, "new_tokens": new,
               "seconds": seconds, "whole_run_j": whole, "idle_j": idle,
               **{f"{m}_j": e for m, e in parts.items() if m != "allreduce"},
               "allreduce_transfer_j": parts.get("allreduce", 0.0), "allreduce_waiting_j": waited}
        row["leftover_j"] = whole - idle - sum(parts.values()) - waited
        above = whole - idle
        row["leftover_share_of_whole"] = row["leftover_j"] / whole
        row["allreduce_share_above_idle"] = (row["allreduce_transfer_j"] + waited) / above
        row["runs"] = " ".join(sorted({r["run"] for r in runs}))
        rows.append(row)
    return rows
