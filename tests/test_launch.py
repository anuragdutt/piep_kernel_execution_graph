"""Starting the GPU processes: the memory setting reaches them, and a failure on one GPU ends the run at once."""
import time

import pytest

from engine.launch import launch

from . import workers


def test_memory_setting_is_used():
    launch(workers.memory_setting, 2)


def test_failure_on_one_gpu_is_reported_at_once(capfd):
    start = time.monotonic()
    with pytest.raises(Exception, match="made-up failure"):  # launch() is given the error too
        launch(workers.one_gpu_fails, 2)
    assert "made-up failure" in capfd.readouterr().err
    assert time.monotonic() - start < 60  # the other GPU would wait for 5 minutes
