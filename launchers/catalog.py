#!/usr/bin/env python3
"""Rebuild the module list, the message sizes and the module graphs from the engine's code. Needs no GPU; seconds.

    python -m launchers.catalog
"""
import argparse
import sys

from .runs import Log, stop_on_terminate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=".", help="folder that gets catalog/ and graphs/ (default: the repo)")
    args = parser.parse_args()
    stop_on_terminate()
    return Log().run("catalog", "experiments.make_catalog", "--out", args.out)


if __name__ == "__main__":
    sys.exit(main())
