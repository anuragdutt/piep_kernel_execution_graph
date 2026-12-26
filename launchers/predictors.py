#!/usr/bin/env python3
"""Build the datasets from the raw data, check that the modules add up to the whole runs, and train and test the predictors.

    python -m launchers.predictors datasets --data-dir data/collection --outliers 3 --out datasets
    python -m launchers.predictors sums --modes tp --datasets datasets --contexts 512 1024 2048 --limit 10
    python -m launchers.predictors train --modes tp pp dp -- --datasets datasets --test 0.3 --validation 0.1 ...

Everything after "--" goes to predict/train.py, once for every mode; see `python -m predict.train --help`. The results
go to results/<mode>/.
"""
import argparse
import sys

from .runs import Log, stop_on_terminate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest="kind", required=True)
    datasets = kinds.add_parser("datasets")
    datasets.add_argument("--data-dir", required=True)
    datasets.add_argument("--outliers", required=True, help="robust standard deviations from the median, or none")
    datasets.add_argument("--out", required=True)
    sums = kinds.add_parser("sums", help="predict/check_sums.py: fails if a whole run differs by more than --limit percent")
    sums.add_argument("--modes", nargs="+", choices=["tp", "pp", "dp"], required=True)
    sums.add_argument("--datasets", required=True)
    sums.add_argument("--contexts", nargs="+", required=True)
    sums.add_argument("--limit", required=True, help="percent")
    sums.add_argument("--out", default="results/sums")
    train = kinds.add_parser("train")
    train.add_argument("--modes", nargs="+", choices=["tp", "pp", "dp"], required=True)
    train.add_argument("--results", default="results")
    train.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    stop_on_terminate()
    log = Log()
    if args.kind == "datasets":
        return log.run("datasets", "experiments.build_dataset", "--data-dir", args.data_dir, "--outliers", args.outliers,
                       "--out", args.out)
    if args.kind == "sums":
        return max(log.run(f"sums {mode}", "predict.check_sums", "--mode", mode, "--datasets", args.datasets, "--contexts",
                           *args.contexts, "--limit", args.limit, "--out", args.out) for mode in args.modes)
    rest = [a for a in args.arguments if a != "--"]
    return max(log.run(f"train {mode}", "predict.train", "--mode", mode, "--out", f"{args.results}/{mode}", *rest)
               for mode in args.modes)


if __name__ == "__main__":
    sys.exit(main())
