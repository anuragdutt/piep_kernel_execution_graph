"""The AllReduce test: skipping the AllReduces changes nothing else, and the comparison finds a known cost."""
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from engine.launch import launch
from experiments import build_dataset, compare_allreduce, run_steps
from experiments.run_steps import per_step
from predict.check_sums import allreduce_in_step
from predict.composition import catalog
from tests import tiny, workers


@pytest.mark.parametrize("gpus", [2, 4])
def test_only_the_allreduces_disappear(tmp_path, gpus):
    tiny.save("llama", tmp_path / "model")
    launch(workers.steps_without_allreduce, gpus, str(tmp_path / "model"), str(tmp_path))
    for rank in range(gpus):
        got = torch.load(tmp_path / f"{gpus}.{rank}")
        communication = [n for n in got["with"] if "nccl" in n.lower()]
        assert communication and not any("nccl" in n.lower() for n in got["without"])
        assert [n for n in got["with"] if "nccl" not in n.lower()] == got["without"] and len(got["without"]) > 40
        assert got["finite"] and got["same_result_afterwards"] and got["other_result_without"]
        both = got["rows"]
        assert both[True]["kernels"] == both[False]["kernels"] + 2 * 4  # 4 blocks
        assert both[False]["communication_us"] == 0 < both[True]["communication_us"]


def test_time_without_a_kernel():
    """Forward kernels 0-10 and 20-30, an AllReduce 25-45 that overlaps the second one: 10 us of 45 us nothing runs."""
    row = per_step([(False, 0, 10_000), (False, 20_000, 30_000), (True, 25_000, 45_000)], 1)
    assert row == dict(steps=1, kernels=3, compute_us=20, communication_us=20, idle_us=10, span_us=45)
    half = per_step([(False, 0, 10_000), (False, 20_000, 30_000), (True, 25_000, 45_000)], 2)
    assert half["kernels"] == 1.5 and half["idle_us"] == 5


@pytest.mark.parametrize("bad_rounds", [0, 2, 99])
def test_lost_profiler_records_do_not_end_the_program(monkeypatch, capsys, bad_rounds):
    """3 forward kernels and 2 AllReduces per step. In a bad round this GPU's profiler has lost one forward kernel."""
    whole = sorted((n % 5 > 2, 1000 * n, 1000 * n + 500) for n in range(5 * run_steps.STEPS))
    rounds = []

    def kernels(function):
        function()
        rounds.append(1)
        return sorted(whole[1:] if len(rounds) <= bad_rounds else whole, key=lambda k: k[1])

    def all_gather(out, mine):  # the other GPU lost nothing
        out[:] = [mine, (2 * run_steps.STEPS, 3 * run_steps.STEPS)] if isinstance(mine, tuple) else [mine, mine]
    monkeypatch.setattr(run_steps, "gpu_kernels", kernels)
    monkeypatch.setattr(run_steps.dist, "all_gather_object", all_gather)
    steps = []
    rows = run_steps.profile_steps(SimpleNamespace(gpus=2, rank=0), steps.append, 2)
    assert len(rounds) == min(bad_rounds + 1, run_steps.TRIES) and set(steps) == {run_steps.STEPS}
    assert [r["kernels"] for r in rows] == ([] if bad_rounds == 99 else [5, 5])
    assert ("no kernel times" in capsys.readouterr().out) == (bad_rounds == 99)


def make_steps(folder, allreduce, watts, seconds_per_step, gpus=2, changes=()):
    """Four samples of 6 s at a constant wall power."""
    allreduces = allreduce if isinstance(allreduce, tuple) else (allreduce,) * 4  # with or without, for every sample
    allreduce = allreduces[0]
    if not isinstance(watts, tuple):
        watts = (watts,) * 4
    watts = [watts[max(0, min(3, (t - 1) // 6))] for t in range(26)]
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(dict(label=folder.name, commit="x", started="now", command=["x"], uncommitted_changes=list(changes))))
    readings = {"unix_time_s": range(26), "wall_power_w": watts, "cpu_util_pct": 10, "ram_used_pct": 5, "cpu_clock_mhz": 3000}
    for g in range(gpus):
        readings.update({f"gpu{g}_{k}": v for k, v in dict(util_pct=90, mem_util_pct=50, sm_clock_mhz=1800 if allreduce else 1600,
                                                          mem_clock_mhz=7600, mem_used_mib=20000).items()})
    pd.DataFrame(readings).to_csv(folder / "wall.csv", index=False)
    setting = dict(model="vicuna-7b", gpus=gpus, batch=8, context=1024)
    with open(folder / "windows.jsonl", "w") as f:
        for i in range(4):
            f.write(json.dumps(dict(kind="step", **setting, allreduce=allreduces[i], calls=round(6 / seconds_per_step), sample=i, start=6 * i, end=6 * i + 6, seconds=6,
                                    gpu_energy_j=[900, 900], cpu_energy_j=600, other_gpu_processes=[])) + "\n")
    pd.DataFrame([dict(setting, allreduce=allreduce, gpu=g, steps=32, kernels=10, compute_us=8000, communication_us=2000 * allreduce, idle_us=1000, span_us=9000)
                  for g in range(gpus)]).to_csv(folder / "kernels.csv", index=False)


def test_comparison_with_known_numbers(tmp_path):
    """The real step takes 20 ms at 1,000 W, without AllReduce 15 ms at 800 W. Every module alone takes 0.1 ms and 0.08 J."""
    make_steps(tmp_path / "data" / "a", True, 1000, 0.020)
    make_steps(tmp_path / "data" / "b", False, 800, 0.015)
    make_steps(tmp_path / "data" / "c", False, 5000, 0.015, changes=[" M engine/layers.py"])  # must not count
    steps, kernels, far = compare_allreduce.measured_steps(tmp_path / "data", 3)
    assert len(steps) == 2 and not far
    base = dict(model="vicuna-7b", mode="tp", num_gpus=2, batch_size=8, energy_per_call_j=0.08, execution_time_s=1e-4)
    data = pd.DataFrame([dict(base, kind="module", module=m, phase="decode", sequence_length=c) for m in ("embedding", "norm", "mlp", "head") for c in (512,)]
                        + [dict(base, kind="module", module="attention", phase="decode", sequence_length=c, energy_per_call_j=e)
                           for c, e in ((512, 9.0), (1024, 0.08), (2048, 9.0))]
                        + [dict(base, kind="prefill", phase="prefill", prompt=512, energy_per_call_j=100, execution_time_s=0.1),
                           dict(base, kind="model", phase="full", prompt=512, new_tokens=1024, energy_per_call_j=100 + 1023 * 25, execution_time_s=0.1 + 1023 * 0.025),
                           dict(base, kind="model", phase="full", prompt=512, new_tokens=512, energy_per_call_j=1e6)]  # another average context
                        + [dict(kind="communication", mode="tp", module="allreduce", num_gpus=2, phase="decode", message_bytes=8 * 4096 * 2, wall_power_w=700)])
    inside = pd.DataFrame([dict(model="vicuna-7b", mode="tp", gpus=2, batch=8, prompt=p, phase="decode", operation="allreduce",
                                message_bytes=8 * 4096 * 2, observed_us=us, events=640) for p, us in ((512, 40), (1024, 60))])
    row, = compare_allreduce.compare(steps, kernels, data, inside, catalog()).to_dict("records")
    calls = 4 * 32 + 3  # two norms, attention and MLP in each of the 32 blocks, then embedding, last norm and head
    expected = dict(with_j=20, without_j=12, allreduce_in_step_j=8, with_ms=20, without_ms=15, allreduce_in_step_ms=5,
                    modules_alone_j=0.08 * calls, modules_alone_ms=0.1 * calls, allreduce_in_sum_ms=64 * 0.05, allreduce_in_sum_j=64 * 50e-6 * 700,
                    modules_error_pct=100 * (0.08 * calls / 12 - 1), sum_error_pct=100 * ((0.08 * calls + 2.24) / 20 - 1),
                    whole_run_j=25, whole_run_ms=25, whole_run_w=1000, step_error_pct=-20, with_gpu_w=300, with_clock_mhz=1800, without_clock_mhz=1600,
                    compute_with_ms=8, communication_with_ms=2, communication_without_ms=0, idle_without_ms=1, samples_with=4)
    assert {k: row[k] for k in expected} == pytest.approx(expected, rel=0.01)
    row, = compare_allreduce.compare(steps, kernels[~kernels["allreduce"]], data, inside, catalog()).to_dict("records")
    assert "compute_with_ms" not in row and row["compute_without_ms"] == 8 and row["with_j"] == pytest.approx(20)  # lost kernel times


def test_energy_of_the_allreduces_in_a_step(tmp_path):
    """Two program starts, the second one slower. Steps of 20 ms: 1,000 W with and 800 W without AllReduces is 4 J. Steps of
    30 ms: 1,000 and 900 W is 3 J. A start with only one kind, or with uncommitted code, does not count."""
    both = (True, True, False, False)
    make_steps(tmp_path / "data" / "a", both, (1000, 1000, 800, 800), 0.020)
    make_steps(tmp_path / "data" / "b", both, (1000, 1000, 900, 900), 0.030)
    make_steps(tmp_path / "data" / "c", True, 3000, 0.020)
    make_steps(tmp_path / "data" / "d", both, (5000, 5000, 700, 700), 0.020, changes=[" M engine/layers.py"])
    build_dataset.build(tmp_path / "data", 3, tmp_path / "out")
    steps = pd.read_csv(tmp_path / "out" / "steps.csv")
    assert list(steps["run"]) == ["a", "b"] and list(steps["samples_with"]) == [2, 2] and set(steps["allreduces_per_step"]) == {64}
    assert list(steps["allreduces_j"]) == pytest.approx([4, 3]) and list(steps["allreduces_s"]) == pytest.approx([0, 0], abs=1e-6)
    assert allreduce_in_step(steps) == {("vicuna-7b", 2, 8): pytest.approx(3.5 / 64)}
    steps.loc[1, "samples_without"] = 1  # weighs half as much as the other start
    assert allreduce_in_step(steps) == {("vicuna-7b", 2, 8): pytest.approx((2 * 4 + 3) / 3 / 64)}


def test_samples_are_spread_over_starts(tmp_path, monkeypatch, capsys):
    """8 good samples with AllReduces and 4 without: both kinds are measured, as often as the rarer one needs."""
    make_steps(tmp_path / "a", True, 1000, 0.020)
    make_steps(tmp_path / "b", (True, True, False, False), 1000, 0.020)
    make_steps(tmp_path / "c", (True, True, False, False), 1000, 0.020)
    asked = []
    monkeypatch.setattr(run_steps, "require_free_gpus", lambda: None)
    monkeypatch.setattr(run_steps, "Run", lambda *a, **k: (_ for _ in ()).throw(SystemExit("starts")))

    def start(samples):
        monkeypatch.setattr(sys, "argv", f"""run_steps --model vicuna-7b --gpus 2 --batches 8 --context 1024 --samples {samples} --warm-up none
            --longest-warm-up 60 --idle-seconds 3 --clock-interval 0.5 --data-dir {tmp_path}""".split())
        run_steps.main()
    start(4)
    assert "nothing to do" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="starts"):
        start(5)
