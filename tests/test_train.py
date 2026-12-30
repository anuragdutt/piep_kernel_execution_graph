"""The whole prediction, from dataset files to errors, on a made-up server with known speed and power. The files exist
only in a temporary folder. Six real model configs; the last-but-one test looks at runs no predictor has seen."""
import sys

import numpy as np
import pandas as pd
import pytest

from engine.models import load_config
from experiments import build_dataset, features
from experiments.settings import BATCHES, GPUS, MODULE_PREFILL_LENGTHS, NEW_TOKENS, PROMPTS
from predict import check_sums, train
from predict.composition import COMMUNICATION, catalog, parts_of_run

MODELS, CONTEXTS, IDLE = ["vicuna-7b", "vicuna-13b", "vicuna-33b", "qwen-8b", "qwen-14b", "qwen-32b"], [512, 1024, 2048], 500.0
ALPHA, BETA, COMMUNICATION_POWER = 15e-6, 1 / 18e9, 850.0


def compute(c, module, gpus, batch, length, context):
    """(seconds, joules) of one call on the made-up server."""
    w = features.work(c, module, gpus, batch, 1 if module == "head" else length, context - length)
    seconds = 20e-6 + w.flops / 40e12 + w.bytes / 600e9
    return seconds, IDLE * seconds + gpus * (3e-12 * w.flops + 20e-12 * w.bytes)


def transfer_seconds(gpus, size):
    return ALPHA + BETA * features.volume("allreduce", gpus, size)


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    rng, rows, calls = np.random.default_rng(3), [], catalog()
    noisy = lambda x, by=0.01: float(x * (1 + by * rng.normal()))  # noqa: E731

    def sample(w, seconds, joules):
        name = f"made-up#{len(rows)}"
        static = build_dataset.static_row(name, w)
        util = 100 * (1 - 20e-6 / max(seconds, 21e-6))
        runtime = dict(sample_id=name, execution_time_s=noisy(seconds), gpu_energy_j=noisy(joules - IDLE * seconds + 1e-9),
                       cpu_mem_clock_mhz=1600)
        for metric, value in dict(cpu_util_pct=12, cpu_mem_util_pct=4, cpu_clock_mhz=3300, gpu_util_pct=util, gpu_mem_util_pct=util / 2,
                                  gpu_clock_mhz=1800, gpu_mem_clock_mhz=7600).items():
            runtime.update({f"{metric}_{s}": noisy(value) if s != "std" else 1.0 for s in ("mean", "std", "min", "max")})
        if w["kind"] == "communication":
            runtime["effective_bandwidth_bytes_per_s"] = static["bytes_transferred"] / seconds
        energy = dict(sample_id=name, wall_power_w=joules / seconds, idle_empty_w=IDLE, energy_per_call_j=joules,
                      energy_above_idle_per_call_j=joules - IDLE * seconds)
        rows.append((static, runtime, energy))

    transfers, inside, steps, sizes = [], [], [], set()
    for model in MODELS:
        c = load_config(model)
        for gpus in GPUS:
            for batch in BATCHES:
                steps.append(dict(model=model, gpus=gpus, batch=batch, samples_with=30, samples_without=30, allreduces_per_step=2 * c.blocks,
                                  allreduces_j=2 * c.blocks * COMMUNICATION_POWER * transfer_seconds(gpus, batch * c.hidden * 2)))
                for module in ("embedding", "norm", "attention", "mlp", "head"):
                    todo = [("prefill", n, n) for n in MODULE_PREFILL_LENGTHS]
                    todo += [("decode", 1, x) for x in (CONTEXTS if module == "attention" else CONTEXTS[:1])]
                    for phase, length, context in todo:
                        s, j = compute(c, module, gpus, batch, length, context)
                        for _ in range(4):
                            sample(dict(kind="module", model=model, mode="tp", gpus=gpus, module=module, phase=phase, batch=batch,
                                        length=length, context=context), s, noisy(j))
                for prompt in PROMPTS:
                    for new in NEW_TOKENS:
                        first = {}
                        for phase, parts in parts_of_run(calls, model, "tp", gpus, batch, prompt, new, CONTEXTS).items():
                            for p in parts:
                                if p.module in COMMUNICATION:
                                    j = COMMUNICATION_POWER * transfer_seconds(gpus, p.message_bytes)
                                    sizes.add((gpus, p.phase, p.message_bytes))
                                    if new == NEW_TOKENS[0]:
                                        inside.append(dict(model=model, mode="tp", gpus=gpus, batch=batch, prompt=prompt, operation="allreduce",
                                                           phase=p.phase, message_bytes=p.message_bytes, waiting_us=0.0, events=32,
                                                           observed_us=transfer_seconds(gpus, p.message_bytes) * 1e6))
                                else:
                                    j = compute(c, p.module, gpus, batch, p.length if p.phase == "prefill" else 1, p.length)[1]
                                first[phase] = first.get(phase, 0) + p.count * j * 1.04  # what no module sees: 4 %
                        run = dict(model=model, mode="tp", gpus=gpus, batch=batch, prompt=prompt)
                        sample(dict(run, kind="model", phase="full", new_tokens=new), 10, noisy(first["prefill"] + first["decode"], .003))
                        if new == NEW_TOKENS[0]:
                            sample(dict(run, kind="prefill", phase="prefill", new_tokens=1), 5, noisy(first["prefill"], .003))
    for gpus, phase, size in sorted(sizes):
        t = transfer_seconds(gpus, size)
        transfers += [dict(operation="allreduce", gpus=gpus, phase=phase, message_bytes=size, gpu0_us=noisy(t) * 1e6,
                           gpu1_us=t * 1.2e6) for _ in range(20)]
        sample(dict(kind="communication", operation="allreduce", gpus=gpus, phase=phase, message_bytes=size), t, COMMUNICATION_POWER * t)
    folder = tmp_path_factory.mktemp("datasets")
    for name, i in (("static_features", 0), ("runtime_features", 1), ("energy", 2)):
        pd.DataFrame([r[i] for r in rows]).to_csv(folder / f"{name}.csv", index=False)
    pd.DataFrame(transfers).to_csv(folder / "transfers.csv", index=False)
    pd.DataFrame(inside).to_csv(folder / "inside.csv", index=False)
    pd.DataFrame(steps).to_csv(folder / "steps.csv", index=False)
    return folder


def test_unseen_runs_are_predicted(datasets, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", f"""train --datasets {datasets} --mode tp --test 0.3 --validation 0.1 --seed 0 --contexts 512 1024 2048
        --depths none --leaves 1 --scales log --hidden 32,32 --epochs 40 --learning-rate 0.003 --out {tmp_path}""".split())
    train.main()
    print(capsys.readouterr().out[-3000:])
    summary = pd.read_csv(tmp_path / "summary.csv").set_index(["test", "phase"])["mape"]
    runs, modules = pd.read_csv(tmp_path / "runs.csv"), pd.read_csv(tmp_path / "modules.csv")
    assert (summary["split"] < 6).all(), summary["split"]
    assert abs(runs[runs["test"] == "split"]["error_of_plain_sum_pct"].mean() + 4) < 3  # the plain sum misses the 4 %
    assert modules[modules["test"] == "split"]["test_mape"].mean() < 8
    assert {f"variant {m}" for m in MODELS} | {"family vicuna", "family qwen"} <= set(modules["test"])
    fit = pd.read_csv(tmp_path / "communication.csv")
    # In prefill a message takes milliseconds, so alpha disappears in the noise; it does not matter there either.
    assert np.allclose(fit[fit["phase"] == "decode"]["alpha_s"], ALPHA, rtol=.05) and np.allclose(fit["power_w"], COMMUNICATION_POWER)
    assert (fit["mape_inside_real_runs"] < 3).all()
    tuning = pd.read_csv(tmp_path / "tuning.csv")
    assert set(tuning["target"]) == {"total", "above_idle"} and set(tuning["kind"]) == {"tree", "network"}


def test_sums_of_measured_modules(datasets, tmp_path, monkeypatch, capsys):
    """The made-up runs use 4 % more than their parts, so the sums must come out 1/1.04 - 1 = -3.8 % off."""
    def check(limit):
        monkeypatch.setattr(sys, "argv", f"check_sums --datasets {datasets} --mode tp --contexts 512 1024 2048 --limit {limit} --out {tmp_path}".split())
        return check_sums.main()
    assert not check(10)
    table = pd.read_csv(tmp_path / "sums_tp.csv")
    assert len(table) == 3 * len(MODELS) * len(GPUS) * len(BATCHES) * len(PROMPTS) * len(NEW_TOKENS)
    assert np.allclose(table["difference_pct"], -3.85, atol=2.5) and abs(table["difference_pct"].mean() + 3.85) < .5
    assert np.allclose(table["modules_j"] + table["communication_j"], table["sum_j"], rtol=1e-4) and (table["communication_j"] > 0).all()
    assert check(1) and "whole runs differ by more than 1 %" in capsys.readouterr().out
