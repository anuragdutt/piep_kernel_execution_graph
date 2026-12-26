#!/usr/bin/env python3
"""Phase 1 and later: build the datasets from the raw data, and train and test the predictors on them.

    python -m launchers.predictors datasets --data-dir data/collection --outliers 3 --out datasets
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
    rest = [a for a in args.arguments if a != "--"]
    return max(log.run(f"train {mode}", "predict.train", "--mode", mode, "--out", f"{args.results}/{mode}", *rest)
               for mode in args.modes)


if __name__ == "__main__":
    sys.exit(main())
