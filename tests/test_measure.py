"""Energy of a window from the meter readings, and the checks that reject a window. All readings here are made up."""
import json
from unittest import mock

import pytest

from experiments.measure import Windows, has_settled, integrated_energy, mean_power, meter_problem, read_windows

STEADY = [(100 + t, 500.0) for t in range(40)]


def folder_with(tmp_path, wall, **window):
    line = dict(kind="module", start=105.0, end=111.0, seconds=6.0, gpu_energy_j=[600.0, 600.0], cpu_energy_j=300.0,
                other_gpu_processes=[])
    line.update(window)
    rows = "".join(f"{t},{p}\n" for t, p in wall)
    (tmp_path / "wall.csv").write_text("unix_time_s,wall_power_w\n" + rows)
    (tmp_path / "windows.jsonl").write_text(json.dumps(line) + "\n")
    return read_windows(tmp_path)[0]


def test_steady_load(tmp_path):
    w = folder_with(tmp_path, STEADY)
    assert w["wall_energy_j"] == pytest.approx(3000) and meter_problem(w) is None
    assert folder_with(tmp_path, STEADY, kind="model")["wall_energy_j"] == pytest.approx(3000)


def test_first_second_belongs_to_what_ran_before(tmp_path):
    wall = [(t + 0.4, 200.0 if t + 0.4 < 106 else 500.0) for t in range(100, 120)]  # idle until 105.4, so to speak
    assert folder_with(tmp_path, wall)["wall_power_w"] == 500


def test_changing_power_is_integrated():
    """A run of 10 s: 2 s at 1000 W, then 8 s at 500 W = 6000 J, repeated. The readings are not in step with the runs."""
    def reading(t):  # true mean power over the second before t
        return sum(1000 if (t - 1 + (i + .5) / 100) % 10 < 2 else 500 for i in range(100)) / 100
    errors_of_simple_mean = []
    for offset in (0.0, 0.3, 0.7):
        wall = [(t + offset, reading(t + offset)) for t in range(0, 100)]
        mean = sum(integrated_energy(wall, s, s + 10) for s in range(10, 90, 10)) / 8
        assert mean == pytest.approx(6000, rel=1e-6)
        errors_of_simple_mean.append(abs(mean_power(wall, 10, 20) * 10 - 6000))
    assert max(errors_of_simple_mean) > 200  # it loses up to a second of the first phase


@pytest.mark.parametrize("change, reason", [
    (dict(wall=STEADY[:8]), "meter readings"),                                         # meter fell silent
    (dict(wall=[(t, p / 2) for t, p in STEADY]), "below the power"),                   # one of two meters missing
    (dict(wall=[(t, 240.0 if t == 108 else p) for t, p in STEADY]), "below the power"),  # one bad reading in 5
    (dict(wall=STEADY, other_gpu_processes=[4711]), "other programs")])
def test_bad_windows_are_rejected(tmp_path, change, reason):
    assert reason in meter_problem(folder_with(tmp_path, **change))


@pytest.mark.parametrize("meters, too_low", [(2, 0), (1, 40)])
def test_low_readings_are_judged_second_by_second(tmp_path, meters, too_low):
    """A whole run on 4 GPUs: 10 s of prefill (GPUs and CPU 800 W, wall 1100 W), 30 s of decode (1280 W, 1690 W). The
    prefill's readings are below the 1160 W of the GPUs and the CPU on average, but there is nothing wrong with them.
    With one of the two meters missing, every reading is wrong."""
    rows, gpu, cpu = "unix_time_s,wall_power_w,gpu0_energy_j,cpu_energy_j\n", 0, 0
    for t in range(100, 150):
        decode = t > 115
        gpu, cpu = gpu + (1150 if decode else 680), cpu + (130 if decode else 120)
        rows += f"{t},{(1690 if decode else 1100) * meters / 2},{gpu},{cpu}\n"
    (tmp_path / "wall.csv").write_text(rows)
    (tmp_path / "windows.jsonl").write_text(json.dumps(dict(
        kind="model", start=105.0, end=145.0, seconds=40.0, gpu_energy_j=[10 * 680 + 30 * 1150], cpu_energy_j=10 * 120 + 30 * 130,
        other_gpu_processes=[])) + "\n")
    w = read_windows(tmp_path)[0]
    assert w["wall_readings_too_low"] == too_low and bool(meter_problem(w)) == bool(too_low)


def test_warm_up_rule():
    assert not has_settled([900], 0.01) and not has_settled([900, 950], 0.01) and not has_settled([900, None], 0.01)
    assert has_settled([900, 950, 955], 0.01)


def test_half_written_line_is_skipped(tmp_path):
    (tmp_path / "x_wall.csv").write_text("unix_time_s,wall_power_w\n1,500\n2,\n3")
    from experiments.measure import read_wall
    assert read_wall(tmp_path) == [(1.0, 500.0)]


def test_starting_a_sample_does_not_count_as_calls():
    """PP hands over between the GPUs once per sample. With a call of 0.1 ms and a hand-over of 5 ms, 6 s are 60,000 calls."""
    windows, now = Windows.__new__(Windows), [0.0]
    windows.barrier, windows._same_on_all = lambda: None, lambda value: value

    def run(n):
        now[0] += 0.005 + 0.0001 * n
    with mock.patch("experiments.measure.time.perf_counter", lambda: now[0]):
        assert 0.98 * 60000 < windows.sample_calls(run, 5, 6) <= 60000
