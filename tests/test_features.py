"""FLOPs of every module against PyTorch's own counter, for all 12 models, and the communication volumes of Eq. 2."""
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from engine.engine import Engine
from engine.models import MODELS, load_config
from experiments import features


def counted(function):
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        function()
    return counter.get_total_flops()


def calls(engine, batch, length, pos):
    block, cache = engine.blocks[0], engine.caches[0]
    x = torch.zeros(batch, length, engine.config.hidden, device=engine.device, dtype=engine.dtype)
    tokens = torch.zeros(batch, length, dtype=torch.int64, device=engine.device)
    return {"embedding": lambda: engine.embedding(tokens), "norm": lambda: block.norm1(x),
            "attention": lambda: block.attention(x, pos, cache),
            "moe_mlp" if engine.config.experts else "mlp": lambda: block.mlp(x), "head": lambda: engine.head(x[:, -1:])}


def compare(engine, split, batch, length, pos):
    c = engine.config
    for module, call in calls(engine, batch, length, pos).items():
        work = features.work(c, module, split, batch, length, pos)
        expected = work.matmul
        if module == "attention":  # PyTorch counts all query-key pairs, also those that the causal mask leaves out
            all_pairs, used = length * (pos + length), length * pos + length * (length + 1) // 2
            expected += 4 * batch * c.heads // split * c.head_dim * (all_pairs - used)
        assert counted(call) == expected, module
        assert work.flops >= work.matmul and work.bytes > 0


@pytest.mark.parametrize("name", [n for n in MODELS if not load_config(n).experts])
def test_flops_of_the_real_models(name):
    for split in (1, 2, 4):
        engine = Engine(name, "tp", 0, split, max_len=600, blocks=1, device="meta", attention_kernel="math")
        engine.allocate(8)
        compare(engine, split, 8, 512, 0)
        compare(engine, split, 8, 1, 512)


def test_flops_of_tiny_models(tiny_model):
    """Also covers Mixtral, whose MLP needs real numbers to run."""
    engine = Engine(tiny_model[1], "tp", 0, 1, torch.float32, "math", max_len=64, device="cpu")
    engine.allocate(8)
    compare(engine, 1, 8, 24, 0)
    compare(engine, 1, 8, 1, 24)


def test_mixtral_flops_scale_like_two_experts():
    c = load_config("mixtral-8x7b")
    n = 8 * 512
    assert features.moe_mlp(c, 1, 8, 512).matmul == 2 * n * c.hidden * 8 + 2 * features.expert(c, 1, n).matmul


def test_volumes():
    mib = 2**20
    assert features.volume("allreduce", 2, mib) == mib and features.volume("allreduce", 4, mib) == 1.5 * mib
    assert features.volume("allgather", 4, mib) == 0.75 * mib and features.volume("transfer", 4, mib) == mib
