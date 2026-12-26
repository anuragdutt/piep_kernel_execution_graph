"""The module graph lists exactly the calls the engine makes, in order and with the same sizes, and running it module by
module gives the engine's result. The catalogue's numbers are checked for a model we know."""
import pytest
import torch

from engine.graph import module_graph
from engine.launch import launch
from experiments.make_catalog import message_sizes, module_rows, graph_of, positions
from tests import tiny, workers


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    path = tmp_path_factory.mktemp("graph")
    models = {kind: str(tmp_path_factory.mktemp(kind)) for kind in tiny.CONFIGS}
    for kind, folder in models.items():
        tiny.save(kind, folder)
    for gpus in (1, 2, 4):
        launch(workers.graph_against_engine, gpus, list(models.values()), str(path))
    return models, {(g, r): torch.load(path / f"graph{g}.{r}") for g in (1, 2, 4) for r in range(g)}


@pytest.mark.parametrize("gpus, mode", [(1, "tp"), *((g, m) for g in (2, 4) for m in ("tp", "pp", "dp"))])
@pytest.mark.parametrize("kind", list(tiny.CONFIGS))
def test_graph_is_what_the_engine_does(results, kind, gpus, mode):
    models, out = results
    for rank in range(gpus):
        real, graph, same_result = out[gpus, rank][models[kind], mode]
        for phase in ("prefill", "decode", "end"):
            assert real[phase] == graph[phase], f"GPU {rank}, {phase}"
        assert len(real["prefill"]) >= 4 and same_result
        assert len(real["end"]) == (mode == "dp")


def test_dependencies():
    nodes = {n.name: n for n in module_graph("vicuna-7b", "tp", 2, "decode", 8, 1, 512, 2)}
    assert nodes["block1.add1"].inputs == ["block0.add2", "block1.allreduce1"]  # the residual skips norm and attention
    assert nodes["block1.norm1"].inputs == ["block0.add2"] and nodes["head"].inputs == ["last_norm"]
    order = list(nodes)
    assert all(order.index(i) < order.index(n.name) for n in nodes.values() for i in n.inputs)
    pp = {n.name: n for n in module_graph("vicuna-33b", "pp", 4, "prefill", 8, 512, 0)}
    assert [n for n in pp if n.startswith("transfer")] == ["transfer0", "transfer1", "transfer2"]
    assert pp["transfer1"].gpu == "1>2" and pp["block30.norm1"].inputs == ["transfer1"] and pp["block30.norm1"].gpu == "2"


def test_catalog_numbers():
    rows = {(r["module"], r["input"]): r for r in module_rows("llama-70b", "tp", 4, "decode",
                                                              graph_of("llama-70b", "tp", 4, "decode"))}
    assert rows["allreduce", "[B, 1, 8192]"]["calls_per_pass"] == 160 and rows["norm", "[B, 1, 8192]"]["calls_per_pass"] == 161
    sizes = [r for r in message_sizes()]
    assert sum(r["operation"] == "allreduce" for r in sizes) == 29 and sum(r["operation"] == "allgather" for r in sizes) == 5
    assert min(r["message_bytes"] for r in sizes if r["operation"] == "allreduce") == 8 * 4096 * 2
    assert positions([1, 5, 9, 13, 14]) == "1 to 13 in steps of 4; 14" and positions([7]) == "7"
