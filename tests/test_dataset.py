"""The dataset builder on a made-up run folder: joined files, energy arithmetic, rejections and outliers."""
import csv
import json

import pandas as pd
import pytest

from experiments.build_dataset import build
from experiments.run_inside import COLUMNS
from experiments.measure import good_samples
from experiments.settings import run_cache
from predict.data import mean_duration

ENERGY_WORDS = ("wall", "idle")


def make_run(data, label, powers, changes=(), gpu_util=90):
    """One TP attention setting on 2 GPUs with a sample of 6 s for every power in `powers`, after 5 s at 230 W idle."""
    folder = data / label
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(dict(label=label, commit="abc", uncommitted_changes=list(changes),
                                                     started="now", command=["x"])))
    head = ["unix_time_s", "wall_power_w", "cpu_util_pct", "ram_used_pct", "cpu_clock_mhz"]
    head += [f"gpu{i}_{c}" for i in range(2) for c in ("util_pct", "mem_util_pct", "sm_clock_mhz", "mem_clock_mhz", "mem_used_mib")]
    level = lambda t: 230.0 if t <= 5 else powers[min(len(powers) - 1, int((t - 5.001) // 6))]  # noqa: E731
    with open(folder / "wall.csv", "w") as f:
        f.write(",".join(head) + "\n")
        for t in range(0, 5 + 6 * len(powers) + 3):
            f.write(",".join(map(str, [t, level(t), 10, 5, 3000] + [gpu_util, 50, 1800, 7600, 20000] * 2)) + "\n")
    lines = [dict(kind="idle_empty", start=0, end=5, seconds=5, gpu_energy_j=[100, 100], cpu_energy_j=200),
             dict(kind="idle_loaded", start=5, end=11, seconds=6, gpu_energy_j=[100, 100], cpu_energy_j=200)]  # not used as idle
    for i, _ in enumerate(powers):
        lines.append(dict(kind="module", model="vicuna-7b", mode="tp", gpus=2, module="attention", phase="decode", batch=8,
                          length=1, context=512, calls=1000, sample=i, start=5 + 6 * i, end=11 + 6 * i, seconds=6,
                          gpu_energy_j=[900, 900], cpu_energy_j=600))
    lines.append(dict(kind="skipped", model="vicuna-7b", reason="does not fit in GPU memory"))
    (folder / "windows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def read(folder, name):
    with open(folder / f"{name}.csv") as f:
        return list(csv.DictReader(f))


def test_files_are_joined_and_energy_is_right(tmp_path):
    make_run(tmp_path / "data", "a", [800, 802, 798])
    build(tmp_path / "data", None, tmp_path / "out")
    static, runtime, energy = (read(tmp_path / "out", n) for n in ("static_features", "runtime_features", "energy"))
    assert [r["sample_id"] for r in static] == [r["sample_id"] for r in runtime] == [r["sample_id"] for r in energy]
    assert len({r["sample_id"] for r in static}) == 3 and len({r["setting"] for r in static}) == 1
    assert float(energy[0]["energy_per_call_j"]) == pytest.approx(800 * 6 / 1000)
    assert float(energy[0]["energy_above_idle_per_call_j"]) == pytest.approx((800 - 230) * 6 / 1000)
    assert float(runtime[0]["execution_time_s"]) == 0.006 and runtime[0]["cpu_mem_clock_mhz"] == "1600"
    assert not [c for c in [*static[0], *runtime[0]] if any(w in c for w in ENERGY_WORDS)]  # the target is not a feature
    assert static[0]["family"] == "vicuna" and static[0]["hidden_size"] == "4096"


def test_clocks_come_from_the_finer_file(tmp_path):
    make_run(tmp_path / "data", "a", [800])
    rows = "".join(f"{t / 5},{1500 if t % 2 else 1300},7600,1400,7600\n" for t in range(25, 56))
    (tmp_path / "data/a/clocks.csv").write_text("unix_time_s," + ",".join(f"gpu{i}_{c}_clock_mhz" for i in range(2) for c in ("sm", "mem")) + "\n" + rows + "11.2,13")
    build(tmp_path / "data", None, tmp_path / "out")
    runtime, = read(tmp_path / "out", "runtime_features")
    assert float(runtime["gpu_clock_mhz_mean"]) == pytest.approx(1400, abs=5) and float(runtime["gpu_clock_mhz_min"]) == 1300
    assert float(runtime["gpu_util_pct_mean"]) == 90  # the rest still comes from the meter file


def test_bad_samples_are_listed_not_used(tmp_path):
    make_run(tmp_path / "data", "a", [800, 390, 800])  # 390 W is less than GPUs and CPU use: one meter missing
    make_run(tmp_path / "data", "b", [800], changes=[" M engine/layers.py"])
    make_run(tmp_path / "data", "c", [800], gpu_util=130)
    build(tmp_path / "data", None, tmp_path / "out")
    reasons = " / ".join(r["reason"] for r in read(tmp_path / "out", "rejected"))
    assert len(read(tmp_path / "out", "energy")) == 2
    for text in ("below the power", "not committed", "gpu_util_pct is outside", "does not fit"):
        assert text in reasons
    key = ("vicuna-7b", "attention", 512)
    assert good_samples(tmp_path / "data", "module", ("model", "module", "context"))[key] == 3  # a: 2, c: 1


def test_runs_with_another_cache_length_are_left_out(tmp_path):
    """512 + 1,024 tokens: old runs did not note their cache of 1,536 tokens, the agreed one is 2,048."""
    assert [run_cache(n) for n in (513, 1024, 1025, 1536, 2048)] == [1024, 1024, 2048, 2048, 2048]
    with pytest.raises(ValueError):
        run_cache(2049)
    for label, cache in (("old", {}), ("new", {"cache": 2048})):
        make_run(tmp_path / "data", label, [800, 802])
        file = tmp_path / "data" / label / "windows.jsonl"
        lines = [json.loads(x) for x in file.read_text().splitlines()]
        run = dict(kind="model", phase="full", prompt=512, new_tokens=1024, calls=1, **cache)
        file.write_text("".join(json.dumps(dict(x, **run) if x["kind"] == "module" else x) + "\n" for x in lines))
    build(tmp_path / "data", None, tmp_path / "out")
    assert [r["sample_id"].split("#")[0] for r in read(tmp_path / "out", "energy")] == ["new", "new"]
    assert sum("1536 tokens instead of 2048" in r["reason"] for r in read(tmp_path / "out", "rejected")) == 2
    keys = ("model", "prompt", "new_tokens", "cache")
    assert good_samples(tmp_path / "data", "model", keys) == {("vicuna-7b", 512, 1024, 1536): 2, ("vicuna-7b", 512, 1024, 2048): 2}


def test_communication_in_runs_is_averaged_per_round(tmp_path):
    """The mean over all communications must be the same from the short table as from the raw file."""
    make_run(tmp_path / "data", "a", [800])
    make_run(tmp_path / "data", "b", [800])
    raw = [dict(model="vicuna-7b", mode="tp", gpus=2, phase="decode", batch=8, prompt=512, context=512 + n, operation="allreduce",
                message_bytes=65536, round=n, event=i, observed_us=10 * n + i, transfer_us=8, waiting_us=10 * n + i - 8, gap_us="",
                per_gpu_us="1 2") for n, events in ((0, 2), (1, 6)) for i in range(events)]
    for name, columns in (("a", COLUMNS), ("b", [c for c in COLUMNS if c != "per_gpu_us"])):  # b: from before the correction
        with open(tmp_path / "data" / name / "inside.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(raw)
    build(tmp_path / "data", None, tmp_path / "out")
    rows = read(tmp_path / "out", "inside")
    assert [(r["run"], r["round"], r["events"], r["observed_us"], r["gap_us"]) for r in rows] == [("a", "0", "2", "0.5", ""), ("a", "1", "6", "12.5", "")]
    mean = mean_duration(pd.DataFrame(rows).astype({"observed_us": float, "events": int}), ["message_bytes"], "observed_us")
    assert list(mean) == [pytest.approx(sum(r["observed_us"] for r in raw) / 8)]
    assert "drift" in read(tmp_path / "out", "rejected")[-1]["reason"]


def test_outliers(tmp_path):
    make_run(tmp_path / "data", "a", [800, 801, 802, 799, 798, 900])
    build(tmp_path / "data", 3, tmp_path / "out")
    assert len(read(tmp_path / "out", "energy")) == 5
    assert "outlier" in read(tmp_path / "out", "rejected")[-1]["reason"]


def test_archive_is_refused(tmp_path):
    make_run(tmp_path / "piep_archive", "a", [800])
    with pytest.raises(SystemExit):
        build(tmp_path / "piep_archive", None, tmp_path / "out")
