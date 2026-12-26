"""Waiting and transition times from made-up kernel times (ns), and that a lost kernel is noticed."""
from experiments.run_inside import neighbours, pp_rows, tp_rows

F, C = False, True


def test_allreduce_waiting():
    gpu0 = [(F, 0, 1000), (C, 1000, 9000), (F, 9500, 9900)]
    gpu1 = [(F, 0, 4000), (C, 4000, 9000), (F, 9100, 9900)]
    row, = tp_rows([gpu0, gpu1], 1, 1)
    assert row["transfer_us"] == 5 and row["waiting_us"] == 1.5 and row["observed_us"] == 6.5
    assert row["gap_us"] == ((9500 - 1000) + (9100 - 4000)) / 2 / 1000
    assert row["observed_us"] == row["transfer_us"] + row["waiting_us"]
    assert tp_rows([gpu0, gpu1[:1]], 1, 1) is None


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
