#!/usr/bin/env python3
"""Train and test the predictors of one parallelism: modules, communication, and whole runs (Eq. 4).

    python -m predict.train --datasets datasets --mode tp --test 0.3 --validation 0.1 --seed 0 --contexts 512 1024 2048 \\
        --depths 4 8 12 none --leaves 1 5 20 --scales raw log --hidden 64,64 --epochs 200 --learning-rate 0.001 --out results/tp

Every module, phase and model family has its own regressor. Tree or network, their sizes, and whether the total energy
or the energy above idle is learned are all chosen on the validation set, by the error of the total energy. The test
set is only used for the numbers that are written:
  modules.csv         test error of every module regressor, and what was chosen
  tuning.csv          everything that was tried, with its validation error
  communication.csv   alpha, beta, waiting, average power, and the error on communication inside real runs
  runs.csv            measured and predicted energy of every tested run: prefill, decode and both
  summary.csv         mean errors, for the 70/30 split and with every variant and every family left out
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import alpha_beta
from .composition import COMMUNICATION, Composition, Example, catalog, parts_of_run
from .data import ALL_FEATURES, FEATURES, TARGETS, leave_out, load, mape, mean_duration, split_by_setting
from .regressors import candidates, tune

ONE_REGRESSOR = ["family", "module", "phase"]


class Regressor:
    """The chosen model for one module and phase. Predicts the total energy per call."""

    def __init__(self, tries, validation, train):
        best = None
        self.log = []
        for target, column in TARGETS.items():
            idle = idle_energy(validation) if target == "above_idle" else np.zeros(len(validation))
            positive = min(validation[column].min(), train[column].min()) > 0
            make, log = tune(tries, matrix(validation), validation[column].to_numpy(float), idle,
                             validation["setting"].to_numpy(), positive)
            if not log:
                continue
            self.log += [dict(target=target, **row) for row in log]
            error = min(row["validation_mape"] for row in log)
            if best is None or error < best[0]:
                best = error, target, make
        self.validation_mape, self.target, make = best
        self.model = make().fit(matrix(train), train[TARGETS[self.target]].to_numpy(float))

    def predict(self, rows):
        return self.model.predict(matrix(rows)) + (idle_energy(rows) if self.target == "above_idle" else 0)


def matrix(rows):
    return rows[FEATURES].to_numpy(float)


def idle_energy(rows):
    return (rows["idle_empty_w"] * rows["execution_time_s"]).to_numpy(float)


def train_regressors(modules, part, tries, processes, family_of_all=None):
    """{(family, module, phase): Regressor}. With family_of_all, one regressor for all families in the data, stored
    under that name (for testing on a family that was left out)."""
    groups = list(modules.groupby(ONE_REGRESSOR if family_of_all is None else ONE_REGRESSOR[1:]))
    trained = Parallel(processes)(delayed(Regressor)(tries, rows[part[rows.index] == "validation"], rows[part[rows.index] == "train"])
                                  for _, rows in groups)
    return {key if family_of_all is None else (family_of_all, *key): r for (key, _), r in zip(groups, trained)}


def run_examples(runs, modules, regressors, calibration, calls, contexts):
    """[(row of the run, {phase: Example})]. The features of a module are the means over its samples in that setting.
    A run with a module that was not measured, or that no regressor knows (Mixtral's MLP when Mixtral is left out), is
    named and left out."""
    keys = ["model", "num_gpus", "module", "phase", "batch_size", "sequence_length"]
    profile = modules.groupby(keys)[[*FEATURES, "idle_empty_w"]].mean()
    full = runs[runs["kind"] == "model"].groupby(["model", "family", "mode", "num_gpus", "batch_size", "prompt", "new_tokens"])
    prefill = runs[runs["kind"] == "prefill"].groupby(["model", "num_gpus", "batch_size", "prompt"])["energy_per_call_j"].mean()
    out = []
    for (model, family, mode, gpus, batch, prompt, new), energy in full["energy_per_call_j"].mean().items():
        before = prefill.get((model, gpus, batch, prompt))
        if before is None:
            continue
        run = dict(model=model, family=family, gpus=gpus, batch=batch, prompt=prompt, new_tokens=new)
        features, energies, phases, unknown = [], [], [], []
        for phase, parts in parts_of_run(calls, model, mode, gpus, batch, int(prompt), int(new), contexts).items():
            for p in parts:
                if p.module in COMMUNICATION:
                    c = calibration[p.module, gpus, p.phase]
                    row = dict.fromkeys(ALL_FEATURES, 0.0)
                    moved = alpha_beta.volume(p.module, gpus, p.message_bytes)
                    row.update(num_gpus=gpus, batch_size=batch, bytes_transferred=moved,
                               effective_bandwidth_bytes_per_s=moved / alpha_beta.seconds(c, p.module, gpus, p.message_bytes))
                    one = alpha_beta.energy(c, p.module, gpus, p.message_bytes)
                else:
                    key, known = (model, gpus, p.module, p.phase, batch, p.length), (family, p.module, p.phase) in regressors
                    if not known or key not in profile.index:
                        unknown.append(f"{p.module}, {p.phase}: " + ("not measured at this size" if known else "no regressor"))
                        continue
                    measured = profile.loc[[key]]
                    row = {**dict.fromkeys(ALL_FEATURES, 0.0), **measured[FEATURES].iloc[0].to_dict()}
                    one = float(regressors[family, p.module, p.phase].predict(measured)[0])
                features.append([row[f] for f in ALL_FEATURES])
                energies.append(p.count * one)
                phases.append(phase)
        if unknown:
            print("no prediction for", " ".join(f"{k}={v}" for k, v in run.items()), "|", "; ".join(sorted(set(unknown))))
            continue
        features, energies, first = np.array(features), np.array(energies), np.array(phases) == "prefill"
        out.append((run, {"prefill": Example(features[first], energies[first], before),
                          "decode": Example(features[~first], energies[~first], energy - before),
                          "both": Example(features, energies, energy)}))
    return out


def test_runs(name, examples, is_test):
    """Train W and b on the runs that are not tested. [(row for runs.csv)]"""
    train = [e for (run, phases), t in zip(examples, is_test) if not t for e in (phases["prefill"], phases["both"])]
    if not train or not any(is_test):
        return []
    weights, rows = Composition().fit(train), []
    for (run, phases), t in zip(examples, is_test):
        if t:
            for phase, e in phases.items():
                rows.append(dict(test=name, **run, phase=phase, measured_j=e.measured, sum_of_modules_j=float(e.energies.sum()),
                                 predicted_j=weights.predict(e)))
    return rows


def check_communication(calibration, inside, mode_operations):
    """Error of T = alpha + beta V on communication inside real runs, which the fit has not seen."""
    rows = []
    for (operation, gpus, phase), c in calibration.items():
        if operation not in mode_operations:
            continue
        real = inside[(inside["operation"] == operation) & (inside["gpus"] == gpus) & (inside["phase"] == phase)]
        error = None
        if len(real):
            mean = mean_duration(real, ["message_bytes"], "observed_us") / 1e6
            error = mape([alpha_beta.seconds(c, operation, gpus, s) for s in mean.index], mean)
        rows.append(dict(operation=operation, gpus=gpus, phase=phase, **c, mape_inside_real_runs=error))
    return rows


def module_errors(name, regressors, modules, rows_to_test):
    out = []
    for key, rows in modules.loc[rows_to_test[rows_to_test].index].groupby(ONE_REGRESSOR):
        r = regressors.get(key)
        if r:
            out.append(dict(test=name, family=key[0], module=key[1], phase=key[2], test_mape=mape(r.predict(rows), rows["energy_per_call_j"]),
                            validation_mape=r.validation_mape, target=r.target, kind=r.model.kind, **r.model.options,
                            settings=rows["setting"].nunique(), samples=len(rows)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    number = lambda x: None if x == "none" else int(x)  # noqa: E731
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--mode", choices=["tp", "pp", "dp"], required=True)
    parser.add_argument("--test", type=float, required=True, help="share of the settings that is only used for testing")
    parser.add_argument("--validation", type=float, required=True, help="share of the settings that is used for tuning")
    parser.add_argument("--seed", type=int, required=True, help="of the random split and of the predictors")
    parser.add_argument("--contexts", type=int, nargs="+", required=True, help="KV cache lengths at which decode attention was measured")
    parser.add_argument("--depths", type=number, nargs="+", required=True, help="of the tree; none: no limit")
    parser.add_argument("--leaves", type=int, nargs="+", required=True, help="samples per leaf of the tree")
    parser.add_argument("--scales", nargs="+", choices=["raw", "log"], required=True)
    parser.add_argument("--hidden", type=lambda x: [int(n) for n in x.split(",")], nargs="+", required=True, help="layers of the network, e.g. 64,64")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=16, help="regressors trained at the same time")
    args = parser.parse_args()

    data = load(args.datasets)
    data = data[data["mode"] == args.mode].reset_index(drop=True)
    modules, runs = data[data["kind"] == "module"], data[data["kind"].isin(["model", "prefill"])]
    transfers, inside = (pd.read_csv(args.datasets / f"{n}.csv") for n in ("transfers", "inside"))
    calibration = alpha_beta.calibrate(transfers, data[data["kind"] == "communication"], inside)
    tries = candidates(args.depths, args.leaves, args.hidden, args.epochs, args.learning_rate, args.scales, args.seed)
    calls, tables = catalog(), {"modules": [], "tuning": [], "runs": []}

    part = pd.concat([split_by_setting(rows, args.test, args.validation, args.seed) for _, rows in modules.groupby(ONE_REGRESSOR)])
    regressors = train_regressors(modules, part, tries, args.processes)
    tables["modules"] += module_errors("split", regressors, modules, part == "test")
    tables["tuning"] += [dict(zip(ONE_REGRESSOR, key), **row) for key, r in regressors.items() for row in r.log]
    examples = run_examples(runs, modules, regressors, calibration, calls, args.contexts)
    names = pd.DataFrame({"setting": [str(run) for run, _ in examples]})
    tables["runs"] += test_runs("split", examples, split_by_setting(names, args.test, args.validation, args.seed) == "test")

    for name, train_rows, test_rows in leave_out(modules):
        kind, what = name.split()
        rest = modules[train_rows]
        rest_part = pd.concat([split_by_setting(rows, 0, args.validation, args.seed) for _, rows in rest.groupby(ONE_REGRESSOR)])
        some = train_regressors(rest, rest_part, tries, args.processes, family_of_all=what if kind == "family" else None)
        if kind == "family":  # W and b also learn from the other families only, with regressors that know those
            some.update({k: r for k, r in regressors.items() if k[0] != what})
        tables["modules"] += module_errors(name, some, modules, test_rows)
        known = runs[runs["family"] == what] if kind == "family" else runs[runs["model"] == what]
        wanted = runs if kind == "family" else runs[runs["family"] == known["family"].iloc[0]] if len(known) else runs.iloc[:0]
        ex = run_examples(wanted, modules, some, calibration, calls, args.contexts)
        tables["runs"] += test_runs(name, ex, [run[kind if kind == "family" else "model"] == what for run, _ in ex])

    args.out.mkdir(parents=True, exist_ok=True)
    tables["communication"] = check_communication(calibration, inside, set(inside["operation"]) | set(transfers["operation"]))
    table = pd.DataFrame(tables["runs"])
    if len(table):
        table["error_pct"] = (table["predicted_j"] / table["measured_j"] - 1) * 100
        table["error_of_plain_sum_pct"] = (table["sum_of_modules_j"] / table["measured_j"] - 1) * 100
        summary = table.assign(mape=table["error_pct"].abs(), mape_of_plain_sum=table["error_of_plain_sum_pct"].abs())
        summary = summary.groupby(["test", "phase"], sort=False)[["mape", "mape_of_plain_sum"]].mean().reset_index()
        tables["runs"], tables["summary"] = table, summary
        print(summary.round(1).to_string(index=False))
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False, float_format="%.6g")
    print(pd.DataFrame(tables["modules"]).groupby(["test", "module", "phase"], sort=False)["test_mape"].mean().round(1).to_string())
    print("written to", args.out)


if __name__ == "__main__":
    main()
