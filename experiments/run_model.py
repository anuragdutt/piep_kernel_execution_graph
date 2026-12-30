#!/usr/bin/env python3
"""Energy of whole-model runs: prefill plus decode ("full"), and prefill alone ("prefill"). Decode is the difference.

    python -m experiments.run_model --model vicuna-7b --mode tp --gpus 2 --samples 30 --shortest-full-sample 5 \\
        --warm-up setting --longest-warm-up 600 --idle-seconds 30 --data-dir data/collection

A full sample is as many complete runs, from the prompt to the last token, as are needed to reach --shortest-full-sample
seconds; usually that is one. A prefill sample repeats the prefill for 5 to 6 s. Prompts are the same random tokens in
every run. The KV cache of a full run has the length of settings.run_cache(), that of a prefill just holds its tokens.
Settings that already have enough good samples in --data-dir are skipped, so the same command continues after an
interruption and replaces rejected samples.
"""
import argparse

import torch

from engine.engine import Engine
from engine.launch import launch, require_free_gpus

from .measure import Run, Windows, add_common_arguments, good_samples
from .settings import BATCHES, GPUS, MODES, NEW_TOKENS, PROMPTS, run_cache
from .workload import MODELS, prepare, prompts, share

KEYS = ("model", "mode", "gpus", "phase", "batch", "prompt", "new_tokens", "cache")


def settings(args):
    """[(phase, batch, prompt, new tokens, KV cache length)]; a prefill makes one token."""
    return [(phase, batch, prompt, new, args.cache or (prompt + new if phase == "prefill" else run_cache(prompt + new)))
            for batch in args.batches for prompt in args.prompts for phase in args.phases
            for new in ([1] if phase == "prefill" else args.new_tokens)]


def run(rank, gpus, args, folder, missing):
    windows = Windows(folder, rank, gpus)
    engine = Engine(args.model, args.mode, rank, gpus, max_len=max(args.prompts) + max(args.new_tokens))
    windows.idle("idle_loaded", args.idle_seconds)
    warm = False
    for (phase, batch, length, new, cache), samples in missing:
        setting = dict(model=args.model, mode=args.mode, gpus=gpus, phase=phase, batch=batch, prompt=length, new_tokens=new, cache=cache)
        if not prepare(engine, share(engine, batch), length, cache):
            windows.note("skipped", **setting, reason="does not fit in GPU memory")
            continue
        prompt = prompts(engine, batch, length)

        def once():
            engine.generate(prompt, new) if phase == "full" else engine.prefill(prompt)

        if phase == "full":
            calls = windows.repeats(once, args.shortest_full_sample)
        else:
            calls = windows.sample_calls(lambda n: [once() for _ in range(n)], *args.sample_seconds)
        if args.warm_up == "setting" or args.warm_up == "start" and not warm:
            windows.warm_up(once, 1, args.change, args.stretch, args.longest_warm_up, **setting)
            warm = True
        once()  # not recorded: the first meter reading of a sample still covers what ran before
        for number in range(samples):
            with windows.window("model" if phase == "full" else "prefill", **setting, calls=calls, sample=number):
                for _ in range(calls):
                    once()
        for _ in range(windows.repeats(lambda: engine.prefill(prompt), 1.5)):
            engine.prefill(prompt)  # not recorded: the last reading reaches up to a second past the last sample
        if rank == 0:
            print(f"{args.model} {args.mode}{gpus} batch {batch} prompt {length} {phase}, {new} new tokens: {samples} samples "
                  f"of {calls} runs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--gpus", type=int, choices=GPUS, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=BATCHES, help="total over all GPUs")
    parser.add_argument("--prompts", type=int, nargs="+", default=PROMPTS)
    parser.add_argument("--new-tokens", type=int, nargs="+", default=NEW_TOKENS)
    parser.add_argument("--phases", nargs="+", choices=["full", "prefill"], default=["full", "prefill"])
    parser.add_argument("--cache", type=int, help="KV cache length instead of the agreed ones, only for checks")
    parser.add_argument("--shortest-full-sample", type=float, required=True, help="seconds")
    add_common_arguments(parser)
    args = parser.parse_args()
    have = {kind: good_samples(args.data_dir, kind, KEYS) for kind in ("model", "prefill")}
    missing = [(s, args.samples - have["model" if s[0] == "full" else "prefill"][args.model, args.mode, args.gpus, *s])
               for s in settings(args)]
    missing = [(s, n) for s, n in missing if n > 0]
    if not missing:
        print("nothing to do: every setting has its samples")
        return
    require_free_gpus()
    with Run(f"model_{args.model}_{args.mode}{args.gpus}", vars(args), args.data_dir, clock_interval=args.clock_interval) as r:
        print("writing", r.folder, flush=True)
        Windows(r.folder).idle("idle_empty", args.idle_seconds)
        launch(run, args.gpus, args, r.folder, missing)
    print("finished", r.folder)


if __name__ == "__main__":
    main()
