"""Waiting and transition times from made-up kernel times (ns), and that a lost kernel is noticed."""
import argparse
import csv
import json

from experiments.run_inside import COLUMNS, finished, neighbours, pp_rows, tp_rows

F, C = False, True


def test_allreduce_waiting():
    gpu0 = [(F, 0, 1000), (C, 1000, 9000), (F, 9500, 9900)]
    gpu1 = [(F, 0, 4000), (C, 4000, 9000), (F, 9100, 9900)]
    row, = tp_rows([gpu0, gpu1], 1, 1)
    assert row["transfer_us"] == 5 and row["waiting_us"] == 1.5 and row["observed_us"] == 6.5
    assert row["gap_us"] == ((9500 - 1000) + (9100 - 4000)) / 2 / 1000 and row["per_gpu_us"] == "8.00 5.00"
    assert row["observed_us"] == row["transfer_us"] + row["waiting_us"]
    assert tp_rows([gpu0, gpu1[:1]], 1, 1) is None


def test_drifting_clocks_do_not_matter():
    """The profiler's clock of GPU 1 is 300 us ahead. Nothing may change."""
    gpu0 = [(F, 0, 1000), (C, 1000, 9000), (F, 9500, 9900)]
    gpu1 = [(F, 0, 4000), (C, 4000, 9000), (F, 9100, 9900)]
    ahead = [(c, start + 300_000, end + 300_000) for c, start, end in gpu1]
    assert tp_rows([gpu0, ahead], 1, 1) == tp_rows([gpu0, gpu1], 1, 1)


def test_pipeline_transitions():
    gpu0 = [(F, 0, 1000), (C, 1100, 1500), (C, 1600, 6100), (F, 6200, 7000), (C, 7100, 7500), (C, 7600, 12000)]
    gpu1 = [(C, 0, 1550), (F, 1700, 5000), (C, 5100, 6000), (C, 6100, 7600), (F, 7700, 11000), (C, 11100, 11900)]
    rows = pp_rows([gpu0, gpu1], 2)
    assert [r["operation"] for r in rows] == ["transfer", "token_return", "transfer"]  # nothing follows the last return
    assert rows[0]["observed_us"] == 0.7 and rows[0]["transfer_us"] == 0.4  # 1700 - 1000, 1500 - 1100
    assert abs(rows[1]["observed_us"] - 1.2) < 1e-9  # GPU 0 goes on at 6200, GPU 1 had finished at 5000
    assert pp_rows([gpu0, gpu1[1:]], 2) is None


def test_neighbours_at_the_ends():
    assert neighbours([(C, 5, 6)]) == [(None, 5, 6, None)]


def test_finished_settings_are_found(tmp_path):
    def folder(name, rows, changes=(), columns=COLUMNS):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(json.dumps(dict(uncommitted_changes=list(changes))))
        with open(tmp_path / name / "inside.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, columns)
            writer.writeheader()
            for phase, batch, context, number in rows:
                writer.writerow(dict(model="vicuna-7b", mode="tp", gpus=2, phase=phase, batch=batch, prompt=512, context=context, round=number))
    whole = lambda batch: [("prefill", batch, 512, i) for i in range(20)] + [("decode", batch, 512 + i, i) for i in range(10)]  # noqa: E731
    folder("a", whole(8) + whole(16)[:-1])  # batch 16 was stopped before its last decode round
    folder("b", whole(32), changes=[" M engine/layers.py"])
    folder("c", whole(64), columns=[c for c in COLUMNS if c != "per_gpu_us"])  # measured before the correction
    args = argparse.Namespace(data_dir=tmp_path, model="vicuna-7b", mode="tp", gpus=2, prefills=20, decode_steps=320, full_runs=3,
                              new_tokens=[512, 1024])
    assert finished(args) == {(8, 512)}
    args.gpus = 4
    assert finished(args) == set()
