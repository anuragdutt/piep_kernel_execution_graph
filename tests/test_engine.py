"""TP, PP and DP on 2 and 4 GPUs give the same result as 1 GPU, and prefill plus decode the same as one full pass."""
import pytest
import torch

from engine.launch import launch
from tests import tiny, workers


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    path = tmp_path_factory.mktemp("results")
    models = {kind: str(tmp_path_factory.mktemp(kind)) for kind in tiny.CONFIGS}
    reference = {}
    for kind, folder in models.items():
        hf = tiny.save(kind, folder).cuda()
        with torch.inference_mode():
            reference[kind] = hf(workers.tokens().cuda(), use_cache=False).logits[:, workers.PROMPT - 1:].cpu()
    for gpus, modes in ((1, ["tp"]), (2, ["tp", "pp", "dp"]), (4, ["tp", "pp", "dp"])):
        launch(workers.logits_and_tokens, gpus, list(models.values()), modes, str(path))
    return models, reference, {(g, r): torch.load(path / f"{g}.{r}") for g in (1, 2, 4) for r in range(g)}


@pytest.mark.parametrize("kind", list(tiny.CONFIGS))
def test_prefill_and_decode_equal_one_full_pass(results, kind):
    models, reference, out = results
    logits, _ = out[1, 0][models[kind], "tp"]
    assert torch.allclose(logits, reference[kind], atol=1e-4 * reference[kind].std())


@pytest.mark.parametrize("gpus", [2, 4])
@pytest.mark.parametrize("mode", ["tp", "pp", "dp"])
@pytest.mark.parametrize("kind", list(tiny.CONFIGS))
def test_split_equals_one_gpu(results, kind, mode, gpus):
    models, _, out = results
    one_logits, one_tokens = out[1, 0][models[kind], "tp"]
    parts = [out[gpus, r][models[kind], mode] for r in range(gpus)]
    if mode == "tp":
        assert all(torch.equal(p[0], parts[0][0]) for p in parts), "the GPUs disagree"
        logits, tokens = parts[0]
    elif mode == "pp":
        assert all(p[0] is None for p in parts[:-1])
        logits, tokens = parts[-1]
        assert torch.equal(parts[0][1], tokens), "the first GPU got other tokens back"
    else:
        logits = torch.cat([p[0] for p in parts])
        assert all(torch.equal(p[1], parts[0][1]) for p in parts), "AllGather differs"
        tokens = parts[0][1]
    assert torch.allclose(logits, one_logits, atol=1e-4 * one_logits.std())
    assert torch.equal(tokens, one_tokens)
