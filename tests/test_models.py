"""Configs of all 12 models, and reading weights whole or in slices."""
import pytest
import torch

from engine.models import DTYPE, MODELS, Weights, load_config


def test_all_twelve_models_load_their_config():
    configs = {name: load_config(name) for name in MODELS}
    assert len(configs) == 12 and DTYPE == torch.float16
    assert {n for n, c in configs.items() if c.experts} == {"mixtral-8x7b"}
    assert (configs["mixtral-8x7b"].experts, configs["mixtral-8x7b"].experts_per_token) == (8, 2)
    assert configs["llama-70b"].blocks == 80 and configs["llama-70b"].kv_heads == 8
    assert configs["vicuna-7b"].kv_heads == configs["vicuna-7b"].heads == 32  # not given in its config.json
    for c in configs.values():  # every model must split evenly over 2 and 4 GPUs
        assert c.heads % 4 == c.kv_heads % 4 == c.ffn % 4 == 0


@pytest.mark.parametrize("name", list(MODELS))
def test_every_published_weight_file_opens(name):
    c, w = load_config(name), Weights(name, "cpu", DTYPE)
    assert w.get(f"model.layers.{c.blocks - 1}.self_attn.o_proj.weight", 1, (3, 4)).shape == \
        (c.hidden, c.heads * c.head_dim // 4)


def test_slices_make_up_the_whole(tiny_model):
    kind, folder, hf = tiny_model
    w, name = Weights(folder, "cpu", torch.float32), "model.layers.1.self_attn.q_proj.weight"
    whole = w.get(name)
    assert torch.equal(whole, hf.state_dict()[name].cpu())  # other tests move this model to the GPU
    for dim in (0, 1):
        for gpus in (2, 4):
            assert torch.equal(torch.cat([w.get(name, dim, (r, gpus)) for r in range(gpus)], dim), whole)
