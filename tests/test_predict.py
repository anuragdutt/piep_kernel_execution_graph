"""The predictors recover known answers from made-up data. This data exists only here and is never written to a dataset."""
import numpy as np
import pandas as pd
import pytest

from experiments.features import volume
from predict import alpha_beta, data
from predict.composition import Composition, Example, catalog, context_weights, parts_of_run
from predict.regressors import Network, Tree, candidates, tune

RNG = np.random.default_rng(0)


def made_up_module(settings=60, per_setting=12, noise=0.01):
    """Energy = GPU work + time x other power, over two orders of magnitude, with 1 % noise and useless extra columns."""
    rows = []
    for s in range(settings):
        batch, length, hidden = RNG.choice([8, 16, 32, 64]), RNG.choice([128, 256, 512, 1024]), RNG.choice([4096, 5120, 6656])
        flops = batch * length * hidden * 1e3
        time = 1e-4 + flops / 5e13
        for _ in range(per_setting):
            y = (300 * time + flops * 4e-12) * (1 + noise * RNG.normal())
            rows.append([batch, length, hidden, flops, time * (1 + noise * RNG.normal()), RNG.normal(), y, f"s{s}"])
    frame = pd.DataFrame(rows, columns=["batch", "length", "hidden", "flops", "time", "useless", "y", "setting"])
    return frame, ["batch", "length", "hidden", "flops", "time", "useless"]


def test_split_keeps_settings_together():
    frame, _ = made_up_module()
    part = data.split_by_setting(frame, test=0.3, validation=0.1, seed=1)
    assert (frame.groupby("setting").apply(lambda g: part[g.index].nunique(), include_groups=False) == 1).all()
    settings = frame.groupby(part)["setting"].nunique()
    assert settings["test"] == 18 and settings["validation"] == 6 and settings["train"] == 36
    assert (part == data.split_by_setting(frame, 0.3, 0.1, 1)).all()


def test_leave_one_out_never_trains_on_what_it_tests():
    frame = pd.DataFrame([dict(model=m, family=f) for f, ms in data.FAMILIES.items() for m in ms for _ in range(3)])
    names = []
    for name, train, test in data.leave_out(frame):
        names.append(name)
        assert not (train & test).any()
        kind, what = name.split()
        assert set(frame[test]["model" if kind == "variant" else "family"]) == {what}
        assert what not in set(frame[train]["model" if kind == "variant" else "family"])
        assert kind == "family" or frame[train]["family"].nunique() == 1
    assert len(names) == 16


def test_energy_is_never_a_feature():
    data.check_features(data.ALL_FEATURES)
    for name in ("wall_energy_j", "energy_per_call_j", "idle_loaded_w", "idle_empty_w"):
        with pytest.raises(AssertionError):
            data.check_features([name])


@pytest.mark.parametrize("make", [lambda: Tree(None, 2, "log", 0), lambda: Network([64, 64], 100, 1e-3, "log", 0)])
def test_regressors_learn_and_do_not_leak(make):
    frame, names = made_up_module(settings=200)
    part = data.split_by_setting(frame, 0.3, 0.1, 1)
    x, y, train, test = frame[names].to_numpy(float), frame["y"].to_numpy(), part == "train", part == "test"
    error = data.mape(make().fit(x[train], y[train]).predict(x[test]), y[test])
    shuffled = y.copy()
    RNG.shuffle(shuffled)
    nonsense = data.mape(make().fit(x[train], shuffled[train]).predict(x[test]), shuffled[test])
    assert error < 5, f"{error:.1f} %"
    assert nonsense > 50, f"only {nonsense:.0f} % off on shuffled energies: something leaks"


def test_tuning_picks_the_best_of_what_it_tried():
    frame, names = made_up_module(settings=30)
    x, y = frame[names].to_numpy(float), frame["y"].to_numpy()
    tries = candidates([1, None], [1], [[8, 8]], 20, 1e-3, ["raw", "log"], seed=0)
    make, log = tune(tries, x, y, np.zeros(len(y)), frame["setting"].to_numpy())
    best = min(log, key=lambda r: r["validation_mape"])
    assert len(log) == 6 and make().options.items() <= best.items() and best.get("depth", 0) != 1


@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_alpha_beta_are_recovered(noise):
    alpha, beta, rows = 12e-6, 1 / 20e9, []
    for size in [2**k for k in range(16, 21)] + [2**k for k in range(25, 31)]:
        for _ in range(300):
            t = (alpha + beta * volume("allreduce", 4, size)) * (1 + noise * RNG.normal()) * 1e6
            rows.append(dict(operation="allreduce", gpus=4, phase="decode", message_bytes=size, gpu0_us=t, gpu1_us=t + 3,
                             gpu2_us=t + 1, gpu3_us=t + 9))  # GPU 0 arrived last
    powers = pd.DataFrame([dict(module="allreduce", num_gpus=4, phase="decode", wall_power_w=800.0, idle_empty_w=500.0)])
    waiting = pd.DataFrame([dict(operation="allreduce", gpus=4, phase="decode", waiting_us=us, events=n) for us, n in ((10.0, 1), (40.0, 2))])
    c = alpha_beta.calibrate(pd.DataFrame(rows), powers, waiting)["allreduce", 4, "decode"]
    assert c["alpha_s"] == pytest.approx(alpha, rel=0.02) and c["beta_s_per_byte"] == pytest.approx(beta, rel=0.02)
    assert c["waiting_s"] == pytest.approx(30e-6)
    s = alpha + 30e-6 + beta * 1.5 * 2**20
    assert alpha_beta.energy(c, "allreduce", 4, 2**20) == pytest.approx(800 * s, rel=0.02)
    assert alpha_beta.energy(c, "allreduce", 4, 2**20, "above_idle") == pytest.approx(300 * s, rel=0.02)


def test_context_weights():
    cost = lambda c: 5 + 0.01 * c  # noqa: E731  linear in the context, like attention
    for first, last, measured in ((513, 1023, [512, 1024]), (513, 1535, [512, 1024, 2048]), (1025, 2047, [512, 1024, 2048])):
        weights = context_weights(first, last, measured)
        assert sum(weights.values()) == pytest.approx(last - first + 1)
        assert sum(n * cost(c) for c, n in weights.items()) == pytest.approx(sum(cost(c) for c in range(first, last + 1)))
    with pytest.raises(ValueError):
        context_weights(1025, 2047, [512, 1024])  # never predict beyond what was measured


def test_parts_of_a_run():
    calls = catalog()
    parts = parts_of_run(calls, "vicuna-7b", "tp", 2, 8, 512, 512, [512, 1024])
    count = lambda phase, module: sum(p.count for p in parts[phase] if p.module == module)  # noqa: E731
    assert count("prefill", "attention") == 32 and count("decode", "attention") == pytest.approx(32 * 511)
    assert count("prefill", "allreduce") == 64 and count("decode", "allreduce") == 64 * 511 and not parts["end"]
    assert {p.message_bytes for p in parts["prefill"] if p.module == "allreduce"} == {8 * 512 * 4096 * 2}
    assert [(p.phase, p.count) for p in parts["prefill"] if p.module == "norm"] == [("prefill", 64), ("decode", 1)]
    end, = parts_of_run(calls, "qwen-8b", "dp", 4, 8, 512, 1024, [512, 1024, 2048])["end"]
    assert end.module == "allgather" and end.message_bytes == 8 * 1024 * 8


def test_composition_learns_the_weights():
    """Runs whose modules really cost up to 8 % more or less than predicted, depending on two features."""
    direction = np.array([1.5, -1.0, 0.0])

    def example():
        x, energies = RNG.normal(size=(8, 3)), RNG.uniform(1, 20, 8)
        true = 1 + 0.08 * np.tanh(x @ direction)
        return Example(x, energies, float((true * energies).sum())), true

    train, test = [example() for _ in range(500)], [example() for _ in range(100)]
    model = Composition().fit([e for e, _ in train])
    measured = [e.measured for e, _ in test]
    plain = data.mape([e.energies.sum() for e, _ in test], measured)
    fitted = data.mape([model.predict(e) for e, _ in test], measured)
    assert fitted < 0.4 * plain, f"{fitted:.2f} % against {plain:.2f} % without weights"
    assert np.mean([np.abs(model.weights(e.features) - w).mean() for e, w in test]) < 0.02
    limits = np.concatenate([model.weights(e.features * 100) for e, _ in test])
    assert limits.min() > 0.9 - 1e-6 and limits.max() < 1.1 + 1e-6
