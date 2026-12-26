#!/usr/bin/env python3
"""Energy and GPU idle time of our engine against transformers' own generate(), same model, prompts and output length.

    python -m experiments.compare_engines --model vicuna-7b --gpus 1 2 --batches 8 32

For every setting: wall, GPU and CPU energy per generated token over a window of repeated batches, then a separate
short run under the GPU profiler for the number of kernels per token and the share of time the GPU was running one.
"""
import argparse

import torch

from engine.engine import Engine
from engine.launch import launch, require_free_gpus
from engine.models import DTYPE, MODELS, load_config, snapshot

from .measure import Run, Windows, read_windows

PROMPT = 512


class Transformers:
    """transformers with its defaults: generate(), growing cache, and its tensor parallel plan on several GPUs."""

    def __init__(self, model, rank, gpus):
        from transformers import AutoModelForCausalLM
        parallel = {"tp_plan": "auto"} if gpus > 1 else {}
        self.hf = AutoModelForCausalLM.from_pretrained(snapshot(model), torch_dtype=DTYPE,
                                                       attn_implementation="sdpa", **parallel).cuda().eval()

    @torch.inference_mode()
    def generate(self, prompt, new_tokens):
        out = self.hf.generate(prompt, attention_mask=torch.ones_like(prompt), min_new_tokens=new_tokens,
                               max_new_tokens=new_tokens, do_sample=False, temperature=None, top_p=None, pad_token_id=0)
        torch.cuda.synchronize()
        return out[:, prompt.shape[1]:]


def gpu_intervals(function):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        function()
        torch.cuda.synchronize()
    cuda = torch.autograd.DeviceType.CUDA
    return sorted((e.time_range.start, e.time_range.end) for e in p.events() if e.device_type == cuda)


def generation_profile(generate, prompt, steps=32):
    """Kernels per token, milliseconds per token and share of time with a kernel running, without the prompt step."""
    generate(prompt, 2)
    first = len(gpu_intervals(lambda: generate(prompt, 1)))  # kernels of the prompt step
    kernels = gpu_intervals(lambda: generate(prompt, 1 + steps))[first:]
    busy, end = 0.0, kernels[0][0]
    for a, b in kernels:
        busy, end = busy + max(0.0, b - max(a, end)), max(b, end)
    span = end - kernels[0][0]
    return dict(kernels_per_token=len(kernels) / steps, profiled_ms_per_token=span / steps / 1000, gpu_busy=busy / span)


def run(rank, gpus, model, engine, batches, new_tokens, seconds, repeats, folder):
    windows = Windows(folder, rank, gpus)
    runner = (Engine(model, "tp", rank, gpus, max_len=PROMPT + new_tokens) if engine == "ours"
              else Transformers(model, rank, gpus))
    windows.idle("idle_loaded", 15)
    for batch in batches:
        prompt = torch.randint(10, 30000, (batch, PROMPT), generator=torch.Generator().manual_seed(0)).cuda()
        if engine == "ours":
            runner.allocate(batch)
        n = windows.repeats(lambda: runner.generate(prompt, new_tokens), seconds)
        for repeat in range(repeats):
            with windows.window("generate", engine=engine, gpus=gpus, batch=batch, new_tokens=new_tokens, calls=n,
                                repeat=repeat):
                for _ in range(n):
                    out = runner.generate(prompt, new_tokens)
        assert out.shape == (batch, new_tokens)
        profile = generation_profile(runner.generate, prompt)
        with windows.window("profile", engine=engine, gpus=gpus, batch=batch, **profile):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="vicuna-7b")
    parser.add_argument("--engines", nargs="+", default=["ours", "transformers"])
    parser.add_argument("--gpus", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 32])
    parser.add_argument("--new-tokens", type=int, default=512)
    parser.add_argument("--seconds", type=float, default=30, help="minimum length of a window")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()
    require_free_gpus()
    with Run(f"compare-engines_{args.model}", vars(args), args.data_dir, resources=False) as r:
        print("writing", r.folder, flush=True)
        Windows(r.folder).idle("idle_empty", 15)
        for gpus in args.gpus:
            for engine in args.engines:
                launch(run, gpus, args.model, engine, args.batches, args.new_tokens, args.seconds, args.repeats, r.folder)
                r.check()
    report(r.folder)


def report(folder):
    windows = read_windows(folder)
    profiles = {(w["engine"], w["gpus"], w["batch"]): w for w in windows if w["kind"] == "profile"}
    for w in windows:
        if w["kind"].startswith("idle"):
            print(f"{w['kind']}: wall {w['wall_power_w']:.0f} W, GPUs {sum(w['gpu_energy_j']) / w['seconds']:.0f} W, "
                  f"CPU {w['cpu_energy_j'] / w['seconds']:.0f} W")
    print(f"{'GPUs':>4} {'batch':>5} {'engine':>13} {'ms/step':>8} {'wall J/tok':>11} {'GPU J/tok':>10} {'CPU J/tok':>10} "
          f"{'wall W':>7} {'kernels/step':>12} {'GPU busy':>8}")
    for w in windows:
        if w["kind"] == "generate":
            tokens, p = w["batch"] * w["new_tokens"] * w["calls"], profiles[w["engine"], w["gpus"], w["batch"]]
            print(f"{w['gpus']:>4} {w['batch']:>5} {w['engine']:>13} {1000 * w['seconds'] * w['batch'] / tokens:>8.1f} "
                  f"{w['wall_energy_j'] / tokens:>11.3f} {sum(w['gpu_energy_j']) / tokens:>10.3f} "
                  f"{w['cpu_energy_j'] / tokens:>10.3f} {w['wall_power_w']:>7.0f} {p['kernels_per_token']:>12.0f} "
                  f"{p['gpu_busy']:>8.0%}")


if __name__ == "__main__":
    main()
