#!/usr/bin/env python3
"""Check with the published weights that the engine computes the same as transformers, and that FP16 does not overflow.

    python -m engine.check_outputs --model vicuna-7b --blocks 4
    python -m engine.check_outputs --model llama-70b --blocks 2 --setups tp4 pp4

Both programs read the same 96 random tokens. Transformers gets all of it at once; the engine gets the first 64 tokens as
the prompt and the rest one at a time through its KV cache.
  1. FP32, first --blocks blocks: no rounding noise, so the logits must agree to 0.1 % of their spread in every setup.
     The blocks of a model are alike, and a few of them fit on one GPU even for the largest model.
  2. FP16, all blocks, TP on --full-gpus GPUs: every output of every module must be finite, and the next tokens are
     compared with those of transformers in FP16 (the two round differently, so this is reported, not required).
"""
import argparse
import os
import sys
import tempfile

import torch

from .engine import Engine
from .launch import launch, require_free_gpus
from .models import DTYPE, MODELS, load_config, snapshot

BATCH, PROMPT, TOTAL = 4, 64, 96


def tokens_for(model):
    generator = torch.Generator().manual_seed(0)
    return torch.randint(10, min(load_config(model).vocab, 30000), (BATCH, TOTAL), generator=generator)


@torch.inference_mode()
def reference(model, blocks, dtype):
    """Logits from transformers. With `blocks`, only that many; otherwise the whole model, spread over all GPUs."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.utils import logging
    logging.set_verbosity_error()  # it warns about the blocks that are left out on purpose
    logging.disable_progress_bar()
    config = AutoConfig.from_pretrained(snapshot(model))
    if blocks:
        config.num_hidden_layers = blocks
    hf = AutoModelForCausalLM.from_pretrained(snapshot(model), config=config, torch_dtype=dtype, device_map="auto",
                                              attn_implementation="eager" if blocks else "sdpa").eval()
    return hf(tokens_for(model).cuda(), use_cache=False).logits[:, PROMPT - 1:].float().cpu()


def reference_process(rank, gpus, model, blocks, dtype, path):
    torch.save(reference(model, blocks, dtype), path)


class Checked:
    """Stands in for a module and remembers whether its output was finite, and the largest number in it."""

    def __init__(self, module, name, seen):
        self.module, self.name, self.seen = module, name, seen

    def __call__(self, *args):
        out = self.module(*args)
        finite, largest = self.seen.get(self.name, (True, 0.0))
        size = out.float().abs().max().item()
        self.seen[self.name] = (finite and bool(torch.isfinite(out).all()), max(largest, size))
        return out


def check_every_module(engine):
    seen = {}
    engine.embedding = Checked(engine.embedding, "embedding", seen)
    for i, b in enumerate(engine.blocks):
        for part in ("norm1", "attention", "norm2", "mlp"):
            setattr(b, part, Checked(getattr(b, part), f"block {i} {part}", seen))
        if b.reduce:
            b.reduce = Checked(b.reduce, f"block {i} allreduce", seen)
    engine.norm = Checked(engine.norm, "last norm", seen)
    return seen


@torch.inference_mode()
def ours(rank, gpus, model, modes, blocks, path):
    """Saves {mode: logits}, and for the full FP16 pass also what every module's output looked like."""
    out = {}
    for mode in modes:
        engine = Engine(model, mode, rank, gpus, torch.float32 if blocks else DTYPE, "math" if blocks else "flash",
                        max_len=TOTAL, blocks=blocks)
        seen = None if blocks else check_every_module(engine)
        tokens = tokens_for(model)
        tokens = (tokens.chunk(gpus)[rank] if mode == "dp" else tokens).cuda()
        engine.allocate(len(tokens))
        logits = [engine.logits(tokens[:, :PROMPT], 0)]
        logits += [engine.logits(tokens[:, i:i + 1], i) for i in range(PROMPT, TOTAL)]
        out[mode] = (torch.cat(logits, 1).float().cpu() if engine.is_last else None, seen)
        del engine
        torch.cuda.empty_cache()
    torch.save(out, f"{path}.{rank}")


def run_ours(folder, gpus, model, modes, blocks):
    path = f"{folder}/ours{gpus}"
    launch(ours, gpus, model, modes, blocks, path)
    return [torch.load(f"{path}.{r}") for r in range(gpus)]


def compare(model, args, folder):
    failed = 0
    launch(reference_process, 1, model, args.blocks, torch.float32, f"{folder}/fp32")
    ref = torch.load(f"{folder}/fp32")
    spread = ref.std()
    for gpus in sorted({int(s[2:]) for s in args.setups}):
        modes = [s[:2] for s in args.setups if int(s[2:]) == gpus]
        parts = run_ours(folder, gpus, model, modes, args.blocks)
        for mode in modes:
            logits = [p[mode][0] for p in parts if p[mode][0] is not None]
            identical = mode != "tp" or all(torch.equal(x, logits[0]) for x in logits)
            got = torch.cat(logits) if mode == "dp" else logits[0]
            error = ((got - ref).abs().mean() / spread).item()
            ok = got.shape == ref.shape and error <= 1e-3 and identical
            failed += not ok
            print(f"{model} FP32 {args.blocks} blocks {mode}{gpus}: difference {error:.1e} (limit 1e-3)"
                  f"{'' if identical else ', GPUS DISAGREE'}  {'ok' if ok else 'FAILED'}", flush=True)
    if not args.full_gpus:
        return failed
    parts = run_ours(folder, args.full_gpus, model, ["tp"], None)
    seen = {f"GPU {r}, {name}": v for r, p in enumerate(parts) for name, v in p["tp"][1].items()}
    bad = [name for name, (finite, _) in seen.items() if not finite]
    where, (_, largest) = max(((n, v) for n, v in seen.items() if v[0]), key=lambda x: x[1][1])
    launch(reference_process, 1, model, None, DTYPE, f"{folder}/fp16")
    ref = torch.load(f"{folder}/fp16")
    got = parts[0]["tp"][0]
    same = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
    error = ((got - ref).abs().mean() / ref.std()).item()
    ok = not bad and bool(torch.isfinite(got).all())
    print(f"{model} FP16 all blocks tp{args.full_gpus}: {len(seen)} module outputs, {len(bad)} not finite"
          f"{' (first: ' + bad[0] + ')' if bad else ''}; largest number {largest:.0f} of 65504 ({where}); against "
          f"transformers in FP16: difference {error:.1e}, same next token {same:.0%}  {'ok' if ok else 'FAILED'}", flush=True)
    return failed + (not ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--blocks", type=int, required=True, help="blocks in the exact FP32 comparison")
    parser.add_argument("--setups", nargs="+", default=["tp2", "pp2", "dp2", "tp4", "pp4", "dp4"])
    parser.add_argument("--full-gpus", type=int, choices=[0, 2, 4], default=4, help="0: skip the full FP16 pass")
    args = parser.parse_args()
    require_free_gpus()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with tempfile.TemporaryDirectory() as folder:
        failed = compare(args.model, args, folder)
    print(f"{args.model}: " + ("all passed" if not failed else f"{failed} FAILED"))
    return failed


if __name__ == "__main__":
    sys.exit(main())
