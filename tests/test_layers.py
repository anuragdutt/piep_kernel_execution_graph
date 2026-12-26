"""Every module of the engine gives the same output as the same part of transformers, for prefill and decode."""
import pytest
import torch

from engine.engine import Engine

BATCH, PROMPT = 3, 24


def recorded(hf, tokens):
    """Inputs and outputs of the parts of transformers' model: one prefill, then one decode step."""
    parts = {"embedding": hf.model.embed_tokens, "norm1": hf.model.layers[1].input_layernorm,
             "attention": hf.model.layers[1].self_attn, "norm2": hf.model.layers[1].post_attention_layernorm,
             "mlp": getattr(hf.model.layers[1], "mlp", None) or hf.model.layers[1].block_sparse_moe,
             "norm": hf.model.norm, "head": hf.lm_head}
    seen, first = {}, lambda x: x[0] if isinstance(x, tuple) else x
    hooks = [m.register_forward_hook(lambda _, args, kwargs, out, name=name: seen.update(
        {name: ((args or list(kwargs.values()))[0], first(out))}), with_kwargs=True) for name, m in parts.items()]
    out = hf(tokens[:, :PROMPT], use_cache=True)
    prefill = dict(seen)
    hf(tokens[:, PROMPT:PROMPT + 1], past_key_values=out.past_key_values, use_cache=True)
    for h in hooks:
        h.remove()
    return prefill, dict(seen)


@pytest.mark.parametrize("dtype, kernel, limit", [(torch.float32, "math", 2e-5), (torch.float16, "flash", 2e-2)])
def test_modules_match_transformers(tiny_model, dtype, kernel, limit):
    kind, folder, hf = tiny_model
    tokens = torch.randint(0, 500, (BATCH, PROMPT + 1), generator=torch.Generator().manual_seed(1)).cuda()
    with torch.inference_mode():
        phases = recorded(hf.cuda(), tokens)
        engine = Engine(folder, "tp", 0, 1, dtype, kernel, max_len=64)
        engine.allocate(BATCH)
        block, cache = engine.blocks[1], engine.caches[1]
        assert type(block.mlp).__name__ == ("MoE" if kind == "mixtral" else "MLP")
        for pos, seen in zip((0, PROMPT), phases):
            ours = {"embedding": engine.embedding, "norm1": block.norm1, "norm2": block.norm2, "norm": engine.norm,
                    "attention": lambda x: block.attention(x, pos, cache), "mlp": block.mlp, "head": engine.head.logits}
            for name, function in ours.items():
                given, expected = seen[name]
                got = function(given if name == "embedding" else given.to(dtype)).float()
                assert got.shape == expected.shape, name
                error = ((got - expected).abs().mean() / expected.abs().mean()).item()
                assert error < limit, f"{kind} {name} at position {pos}: {error:.1e}"
            assert torch.equal(engine.head(seen["head"][0].to(dtype)), seen["head"][1].to(dtype).argmax(-1)) or dtype != torch.float32


def test_moe_when_all_tokens_pick_the_same_experts():
    """Experts that no token picked must be skipped without harm."""
    from engine.layers import MLP, MoE
    torch.manual_seed(0)
    experts = [MLP(torch.randn(64, 16).cuda(), torch.randn(16, 32).cuda()) for _ in range(8)]
    gate = torch.zeros(8, 16).cuda()
    gate[2], gate[5] = 3.0, 2.0
    x = torch.rand(2, 5, 16).cuda()  # positive, so experts 2 and 5 always win
    share = (x @ gate[[2, 5]].T).softmax(-1)
    logits = x @ gate.T
    p = logits.softmax(-1)[..., [2, 5]]
    share = p / p.sum(-1, keepdim=True)
    expected = experts[2](x) * share[..., :1] + experts[5](x) * share[..., 1:]
    assert torch.allclose(MoE(gate, experts, 2)(x), expected, rtol=1e-4, atol=1e-4)
