"""Functions that run in the GPU processes of the multi-GPU tests."""
import torch

from engine.engine import Engine

BATCH, PROMPT, TOTAL = 8, 24, 40


def tokens():
    return torch.randint(0, 500, (BATCH, TOTAL), generator=torch.Generator().manual_seed(2))


@torch.inference_mode()
def logits_and_tokens(rank, gpus, folders, modes, path):
    """Logits of every position after a prefill and single steps, and generated tokens, for each model and mode."""
    out = {}
    for folder in folders:
        for mode in modes:
            engine = Engine(folder, mode, rank, gpus, torch.float32, "math", max_len=TOTAL)
            mine = tokens() if mode != "dp" else tokens().chunk(gpus)[rank]
            mine = mine.cuda()
            engine.allocate(len(mine))
            steps = [engine.logits(mine[:, :PROMPT], 0)]
            steps += [engine.logits(mine[:, i:i + 1], i) for i in range(PROMPT, TOTAL)]
            generated = engine.generate(mine[:, :PROMPT], TOTAL - PROMPT)
            out[folder, mode] = (torch.cat(steps, 1).cpu() if engine.is_last else None, generated.cpu())
    torch.save(out, f"{path}/{gpus}.{rank}")
