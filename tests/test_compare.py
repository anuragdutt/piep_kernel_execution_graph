"""The comparison of two data folders notices a change of the energy, and settings without a counterpart."""
import sys

import pytest

from experiments import compare_samples

from .test_dataset import make_run


@pytest.mark.parametrize("watts, failed", [(801, False), (820, True)])
def test_a_change_is_noticed(tmp_path, monkeypatch, capsys, watts, failed):
    make_run(tmp_path / "old", "a", [800] * 4)
    make_run(tmp_path / "new", "b", [watts] * 3)
    monkeypatch.setattr(sys, "argv", ["x", "--old", str(tmp_path / "old"), "--new", str(tmp_path / "new"), "--limit", "0.5"])
    assert compare_samples.main() == failed
    assert f"{100 * (watts / 800 - 1):+.2f}%" in capsys.readouterr().out


def test_a_setting_without_a_counterpart_fails(tmp_path, monkeypatch):
    make_run(tmp_path / "new", "b", [800])
    monkeypatch.setattr(sys, "argv", ["x", "--old", str(tmp_path / "old"), "--new", str(tmp_path / "new"), "--limit", "0.5"])
    assert compare_samples.main()
