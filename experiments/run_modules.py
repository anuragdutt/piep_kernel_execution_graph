#!/usr/bin/env python3
"""Energy and resource use of single modules, with the same code, weights and inputs as in a whole-model run.

    python -m experiments.run_modules --model vicuna-7b --mode tp --gpus 2 --contexts 512 1024 --samples 30 \\
        --warm-up setting --longest-warm-up 600 --idle-seconds 30 --data-dir data/collection

One setting is a module, a phase, a batch size and a length. Its samples of 5 to 6 s follow each other without a pause.
A sample repeats the module for the blocks of the model, each with its own weights, input and KV cache. The inputs come
from a real pass over the random prompt. Prefill: the whole prompt at once, at --lengths. Decode: one token; the
attention is measured with --contexts tokens in the KV cache (the new one included).

TP and DP: all GPUs run the module at the same time. PP: one GPU runs it while the others wait for data, as in a real
run; the samples take the GPUs in turn.

--samples takes one number for all settings, or one per module and phase: --samples mlp/decode=42 mlp/prefill=11.
Settings that already have enough good samples in --data-dir are skipped, so the same command continues after an
interruption and replaces rejected samples.
"""
import argparse

import torch

from engine.engine import Engine
from engine.launch import launch, require_free_gpus
from engine.models import load_config

from .measure import Run, Windows, add_common_arguments, good_samples
from .settings import BATCHES, GPUS, MODES, MODULE_PREFILL_LENGTHS, PROMPTS
from .workload import MODELS, PARTS, OneAtATime, fill_cache, module_calls, prepare, prompts, share

KEYS = ("model", "mode", "gpus", "module", "phase", "batch", "length", "context")


def settings(args):
    """[(batch, phase, length, context, module)]; context: tokens in the KV cache after the pass."""
    out = []
    for batch in args.batches:
        for phase in args.phases:
            for length in args.lengths if phase == "prefill" else [1]:
                for module in args.modules:
                    if phase == "decode" and module == "attention":
                        out += [(batch, phase, 1, context, module) for context in args.contexts]
                    elif phase == "decode":
                        out.append((batch, phase, 1, min(args.contexts), module))
                    else:
                        out.append((batch, phase, length, length, module))
    return out


def run(rank, gpus, args, folder, missing):
    windows = Windows(folder, rank, gpus)
    engine = Engine(args.model, args.mode, rank, gpus, max_len=max(args.contexts + args.lengths))
    windows.idle("idle_loaded", args.idle_seconds)
    one_at_a_time, warm = OneAtATime(engine), False
    for batch in args.batches:
        todo = [(s, n) for s, n in missing if s[0] == batch]
        if not todo:
            continue
        max_len = max(context for (_, _, _, context, _), _ in todo)
        longest = max(min(max(PROMPTS), context) for (_, _, _, context, _), _ in todo)
        what = dict(model=args.model, mode=args.mode, gpus=gpus, batch=batch)
        if not prepare(engine, share(engine, batch), longest, max_len):
            windows.note("skipped", **what, length=longest, context=max_len, reason="does not fit in GPU memory")
            continue
        prompt = prompts(engine, batch, longest)
        tokens = fill_cache(engine, prompt, max_len)
        for (_, phase, length, context, module), samples in todo:
            pos = context - length
            with torch.inference_mode():
                calls = module_calls(engine, module, tokens[:, pos:context], pos)
                active = [None]
                if args.mode == "pp":
                    active = [0] if module == "embedding" else [gpus - 1] if module == "head" else list(range(gpus))
                count = windows.largest_on_all(len(calls))

                def one_round():
                    for call in calls:
                        call()

                def sample(number, rounds):
                    one_at_a_time(active[number % len(active)], one_round, rounds)

                rounds = windows.sample_calls(lambda n: sample(0, n), *args.sample_seconds)
                setting = dict(what, module=module, phase=phase, length=length, context=context)
                if args.warm_up == "setting" or args.warm_up == "start" and not warm:
                    turn = iter(range(10**9))
                    windows.warm_up(lambda: sample(next(turn), max(1, rounds // 5)), 1, args.change, args.stretch,
                                    args.longest_warm_up, **setting)
                    warm = True
                sample(0, rounds)  # not recorded: the first meter reading of a sample still covers what ran before
                for number in range(samples):
                    with windows.window("module", **setting, calls=rounds * count, blocks_used=count,
                                        active_gpu=active[number % len(active)], sample=number):
                        sample(number, rounds)
            if rank == 0:
                print(f"{args.model} {args.mode}{gpus} batch {batch} {phase} {module} length {length} context {context}: "
                      f"{samples} samples of {rounds * count} calls", flush=True)
            calls = None  # frees the inputs, before those of the next module are collected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--gpus", type=int, choices=GPUS, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=BATCHES, help="total over all GPUs")
    parser.add_argument("--lengths", type=int, nargs="+", default=MODULE_PREFILL_LENGTHS, help="prompt tokens in prefill")
    parser.add_argument("--contexts", type=int, nargs="+", required=True, help="KV cache lengths for decode attention")
    parser.add_argument("--phases", nargs="+", choices=["prefill", "decode"], default=["prefill", "decode"])
    parser.add_argument("--modules", nargs="+", help="default: all compute modules of the model")
    parser.add_argument("--samples", nargs="+", required=True, help="samples per setting")
    add_common_arguments(parser, samples=False)
    args = parser.parse_args()
    samples = dict(s.split("=") for s in args.samples if "=" in s)
    if "=" not in args.samples[0]:
        samples = dict.fromkeys((f"{m}/{p}" for m in [*PARTS, "embedding", "head"] for p in ("prefill", "decode")), args.samples[0])
    mlp = "moe_mlp" if load_config(args.model).experts else "mlp"
    args.modules = args.modules or ["embedding", "norm", "attention", mlp, "head"]
    have = good_samples(args.data_dir, "module", KEYS)
    missing = [(s, int(samples.get(f"{s[4]}/{s[1]}", 0)) - have[args.model, args.mode, args.gpus, s[4], s[1], s[0], s[2], s[3]]) for s in settings(args)]
    missing = [(s, n) for s, n in missing if n > 0]
    if not missing:
        print("nothing to do: every setting has its samples")
        return
    require_free_gpus()
    with Run(f"modules_{args.model}_{args.mode}{args.gpus}", vars(args), args.data_dir, clock_interval=args.clock_interval) as r:
        print("writing", r.folder, flush=True)
        Windows(r.folder).idle("idle_empty", args.idle_seconds)
        launch(run, args.gpus, args, r.folder, missing)
    print("finished", r.folder)


if __name__ == "__main__":
    main()
