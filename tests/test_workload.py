"""A module measured on its own is the module of the whole run: same inputs, same results, same GPU kernels. And the
memory estimate is never too low."""
import pytest
import torch

from engine.check_kernels import kernels
from engine.engine import Engine
from engine.graph import Runner, trace
from engine.launch import launch
from experiments import workload
from tests import tiny, workers

MODULES = {"llama": "mlp", "mistral": "mlp", "qwen3": "mlp", "mixtral": "moe_mlp"}


def engine_for(folder):
    engine = Engine(folder, "tp", 0, 1, max_len=200)  # FP16 and the attention kernel of the real runs
    engine.allocate(8)
    return engine


def test_kernels_alone_and_in_a_run(tiny_model):
    kind, folder, _ = tiny_model
    prompt = torch.randint(0, 500, (8, 128), device="cuda")
    with torch.inference_mode():
        engine = engine_for(folder)
        whole = {pos: kernels(lambda: engine.forward(tokens, pos)) for pos, tokens in ((0, prompt), (128, prompt[:, :1]))}
        traced = trace(engine_for(folder))
        for pos, tokens in ((0, prompt), (128, prompt[:, :1])):
            alone = []

            class OneByOne(Runner):
                def call_module(self, target, args, kwargs):
                    out = super().call_module(target, args, kwargs)
                    alone.extend(kernels(lambda: Runner.call_module(self, target, args, kwargs)))
                    return out

                def call_function(self, target, args, kwargs):
                    out = super().call_function(target, args, kwargs)
                    alone.extend(kernels(lambda: target(*args, **kwargs)))
                    return out

            OneByOne(traced, meta=False).run(tokens, pos)
            assert len(whole[pos]) > 40 and alone == whole[pos], f"{kind} at position {pos}"


def test_module_calls_use_the_inputs_of_a_real_pass(tiny_model):
    kind, folder, _ = tiny_model
    engine = engine_for(folder)
    prompt = torch.randint(0, 500, (8, 128), device="cuda")
    tokens = workload.fill_cache(engine, prompt, 150)
    assert tokens.shape == (8, 150) and torch.equal(tokens[:, :128], prompt)
    before = [(c.k.clone(), c.v.clone()) for c in engine.caches]
    for pos, length in ((0, 128), (149, 1)):
        with torch.inference_mode():
            expected = engine.forward(tokens[:, pos:pos + length], pos)
            for module in ("embedding", "norm", "attention", MODULES[kind], "head"):
                calls = workload.module_calls(engine, module, tokens[:, pos:pos + length], pos)
                assert len(calls) == {"embedding": 1, "head": 1, "norm": 8}.get(module, 4)
                for _ in range(3):
                    out = [call() for call in calls]
                assert torch.equal(out[0], expected) if module == "head" else all(torch.isfinite(x).all() for x in out)
            assert torch.equal(engine.forward(tokens[:, pos:pos + length], pos), expected)  # the engine is as before
    assert all(torch.equal(c.k, k) and torch.equal(c.v, v) for c, (k, v) in zip(engine.caches, before))


def test_module_calls_when_memory_is_tight(tiny_model, monkeypatch):
    """The inputs of one block that wait on the CPU during the pass are the same, and back on the GPU for the calls."""
    kind, folder, _ = tiny_model
    engine = engine_for(folder)
    tokens = torch.randint(0, 500, (8, 128), device="cuda")
    with torch.inference_mode():
        for module, inputs in (("norm", 2), ("attention", 1), (MODULES[kind], 1)):
            monkeypatch.undo()
            expected = [call() for call in workload.module_calls(engine, module, tokens, 0)[:inputs]]
            monkeypatch.setattr(workload, "free_bytes", lambda: 0)
            on_cpu, keep = [], workload.Keep
            monkeypatch.setattr(workload, "Keep", lambda m, on_cpu=False, seen=on_cpu: seen.append(on_cpu) or keep(m, on_cpu))
            calls = workload.module_calls(engine, module, tokens, 0)
            assert on_cpu == [True] * inputs and len(calls) == inputs
            assert all(torch.equal(call(), y) for call, y in zip(calls, expected))


@pytest.mark.parametrize("name", ["vicuna-7b", "qwen-8b"])
def test_memory_estimate(name):
    engine = Engine(name, "tp", 0, 1, max_len=1032, blocks=2)
    for batch, length in ((8, 1024), (32, 512)):
        assert workload.prepare(engine, batch, length, length + 8)
        prompt = torch.randint(0, 30000, (batch, length), device="cuda")
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        engine.prefill(prompt)
        used, estimate = torch.cuda.max_memory_allocated() - before, workload.pass_bytes(engine, batch, length)
        assert 0.4 * estimate < used <= estimate, f"{used / 2**20:.0f} MiB used, {estimate / 2**20:.0f} estimated"
    assert not workload.prepare(engine, 64, 1024, 200_000)  # a cache that cannot fit is refused, not tried
    assert engine.caches == []


def test_only_one_gpu_works_in_pp(tmp_path):
    launch(workers.one_at_a_time, 4, str(tmp_path))
    counts = [torch.load(tmp_path / str(r)) for r in range(4)]
    assert counts == [[5, 0, 0, 5], [0, 5, 0, 5], [0, 0, 5, 5], [0, 0, 0, 5]]


def test_allreduce_is_a_ring_and_moves_the_bytes_of_eq_2(tmp_path):
    for gpus in (2, 4):
        launch(workers.allreduce_kernels, gpus, str(tmp_path))
        for rank in range(gpus):
            names, sent, received, expected = torch.load(tmp_path / f"{gpus}.{rank}")
            assert names and all("allreduce" in n.lower() and "ring" in n.lower() for n in names), names[:2]
            if sent is not None:  # the PCIe byte counters exist
                assert expected <= sent < 1.25 * expected and expected <= received < 1.25 * expected, (sent, received, expected)


def test_the_profiler_loses_no_transfer_in_a_long_program():
    launch(workers.recordings_after_a_while, 2)


@pytest.mark.parametrize("gpus", [2, 4])
def test_repeated_allreduce_never_overflows(gpus):
    launch(workers.repeated_allreduce, gpus)
