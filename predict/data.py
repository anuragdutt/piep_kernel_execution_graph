"""Datasets, features and splits for the predictors."""
import numpy as np
import pandas as pd

from experiments.settings import FAMILIES

_SPREAD = ["cpu_util_pct", "cpu_mem_util_pct", "cpu_clock_mhz", "gpu_util_pct", "gpu_mem_util_pct", "gpu_clock_mhz",
           "gpu_mem_clock_mhz"]
# Table I of the paper, without "intra-module kernel overlap", which needs kernel timings
RUNTIME = [f"{name}_{s}" for name in _SPREAD for s in ("mean", "std", "min", "max")] + \
          ["cpu_mem_clock_mhz", "execution_time_s", "gpu_energy_j"]
STATIC = ["memory_bytes", "batch_size", "sequence_length", "flops_per_token", "num_gpus", "ffn_dim", "transformer_blocks",
          "hidden_size", "attention_heads", "kv_heads"]
COMMUNICATION = ["bytes_transferred", "effective_bandwidth_bytes_per_s"]
FEATURES = STATIC + RUNTIME  # of a compute module
ALL_FEATURES = FEATURES + COMMUNICATION  # Eq. 4 has one W for all modules; what a module does not have is 0
TARGETS = {"total": "energy_per_call_j", "above_idle": "energy_above_idle_per_call_j"}


def load(folder):
    """One table with a row per sample, joined by sample ID."""
    tables = [pd.read_csv(f"{folder}/{name}.csv", low_memory=False) for name in ("static_features", "runtime_features", "energy")]
    data = tables[0]
    for other in tables[1:]:
        data = data.merge(other, on="sample_id", validate="one_to_one")
        assert len(data) == len(tables[0]) == len(other), "the files do not hold the same samples"
    check_features(FEATURES)
    return data


def mean_duration(inside, keys, column):
    """Mean of `column` over the single communications, for every combination of `keys`. A row of inside.csv is the mean
    over `events` of them."""
    total = inside.assign(total=inside[column] * inside["events"]).groupby(keys)[["total", "events"]].sum()
    return total["total"] / total["events"]


def check_features(names):
    bad = [n for n in names if "wall" in n or "idle" in n or n.startswith("energy")]
    assert not bad, f"measured wall energy must never be a feature: {bad}"


def split_by_setting(data, test, validation, seed):
    """'train', 'validation' or 'test' for every row. All samples of a setting get the same. The validation set gets at
    least 3 settings, one for each fold of the cross-validation."""
    settings = np.array(sorted(data["setting"].unique()))
    np.random.default_rng(seed).shuffle(settings)
    n_test, n_validation = round(test * len(settings)), max(3, round(validation * len(settings)))
    part = dict.fromkeys(settings[:n_test], "test")
    part.update(dict.fromkeys(settings[n_test:n_test + n_validation], "validation"))
    return data["setting"].map(part).fillna("train")


def leave_out(data):
    """(name, rows to train on, rows to test on) for every held-out variant (the rest of its family trains) and for
    every held-out family (the other families train)."""
    for family, models in FAMILIES.items():
        for model in models:
            train, test = (data["family"] == family) & (data["model"] != model), data["model"] == model
            if train.any() and test.any():
                yield f"variant {model}", train, test
        train, test = data["family"] != family, data["family"] == family
        if train.any() and test.any():
            yield f"family {family}", train, test


def mape(predicted, measured):
    """Mean absolute percentage error."""
    predicted, measured = np.asarray(predicted, float), np.asarray(measured, float)
    return float(np.mean(np.abs(predicted - measured) / measured) * 100)
