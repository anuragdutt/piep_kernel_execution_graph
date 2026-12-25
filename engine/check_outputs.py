#!/usr/bin/env python3
"""Check that the engine computes the same thing as transformers, for the same weights and input.

    python -m engine.check_outputs --model vicuna-7b                         # 1 GPU, then tp, pp and dp
    python -m engine.check_outputs --model qwen-8b --setups tp1 tp2

Both read the same 96 random tokens. Transformers gets all of it at once; the engine gets the first 64 tokens as the
prompt and the rest one at a time through its KV cache. Two comparisons, over the logits of the last 33 positions:
  FP32   the same arithmetic without rounding noise: the logits must agree to 0.1 % of their spread.
  own    the model's published format and the attention kernel used in the experiments: the distance to the FP32
         reference may be at most 1.5 times that of transformers in the same format.
"""
import argparse
import os
import sys
import tempfile

import torch

from .engine import Engine
from .launch import launch, require_free_gpus
from .models import MODELS, load_config, snapshot

BATCH, PROMPT, TOTAL = 4, 64, 96


def tokens_for(model):
    generator = torch.Generator().manual_seed(0)
    return torch.randint(10, min(load_config(model).vocab, 30000), (BATCH, TOTAL), generator=generator)


def reference(rank, gpus, model, path):
    """Logits from transformers, FP32 and published format."""
    from transformers import AutoModelForCausalLM
    out, tokens = {}, tokens_for(model).cuda()
    for name, dtype, attention in (("fp32", torch.float32, "eager"), ("own", load_config(model).dtype, "sdpa")):
        hf = AutoModelForCausalLM.from_pretrained(snapshot(model), torch_dtype=dtype, attn_implementation=attention)
        hf = hf.cuda().eval()
        with torch.inference_mode():
            out[name] = hf(tokens, use_cache=False).logits[:, PROMPT - 1:].float().cpu()
        del hf
        torch.cuda.empty_cache()
    torch.save(out, path)


@torch.inference_mode()
def ours(rank, gpus, model, mode, precision, path):
    fp32 = precision == "fp32"
    engine = Engine(model, mode, rank, gpus, torch.float32 if fp32 else None, "math" if fp32 else "flash", max_len=TOTAL)
    tokens = tokens_for(model)
    if mode == "dp":
        tokens = tokens.chunk(gpus)[rank]
    tokens = tokens.cuda()
    engine.allocate(len(tokens))
    logits = [engine.forward(tokens[:, :PROMPT], 0)]
    logits += [engine.forward(tokens[:, i:i + 1], i) for i in range(PROMPT, TOTAL)]
    if engine.is_last:
        torch.save(torch.cat(logits, 1).float().cpu(), f"{path}.{rank}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="vicuna-7b")
    parser.add_argument("--setups", nargs="+", default=["tp1", "tp2", "tp4", "pp2", "pp4", "dp2", "dp4"])
    args = parser.parse_args()
    require_free_gpus()
    failed = 0
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        launch(reference, 1, args.model, folder + "/reference")
        ref = torch.load(folder + "/reference")
        spread = ref["fp32"].std().item()
        error = lambda x: (x - ref["fp32"]).abs().mean().item() / spread
        same = lambda x: (x.argmax(-1) == ref["fp32"].argmax(-1)).float().mean().item()
        noise = error(ref["own"])
        print(f"{args.model}: logits spread {spread:.2f}; transformers {load_config(args.model).dtype} differs from its own "
              f"FP32 by {noise:.2e} of that, same next token in {same(ref['own']):.0%}")
        for setup in args.setups:
            mode, gpus = setup[:2], int(setup[2:])
            for precision, limit in (("fp32", 1e-3), ("own", 1.5 * noise)):
                path = f"{folder}/{setup}.{precision}"
                launch(ours, gpus, args.model, mode, precision, path)
                parts = [torch.load(f"{path}.{r}") for r in range(gpus) if os.path.exists(f"{path}.{r}")]
                if mode == "tp":  # every GPU must arrive at exactly the same logits
                    identical = all(torch.equal(p, parts[0]) for p in parts)
                    logits = parts[0]
                else:
                    identical, logits = True, torch.cat(parts)
                ok = error(logits) <= limit and identical and logits.shape == ref["fp32"].shape
                failed += not ok
                print(f"  {setup} {precision:4s} difference {error(logits):.2e} (limit {limit:.1e}), same next token "
                      f"{same(logits):.0%}{'' if identical else ', GPUs DISAGREE'}  {'ok' if ok else 'FAILED'}", flush=True)
    print("all passed" if not failed else f"{failed} FAILED")
    return failed


if __name__ == "__main__":
    sys.exit(main())
