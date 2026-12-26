"""The run log records finished, failed, stopped and killed runs, with their full output."""
import os
import signal
import subprocess
import sys
import time
from unittest import mock

from launchers.runs import Log


def program(folder, name, text):
    (folder / f"{name}.py").write_text(text)
    return name


def test_finished_and_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    log = Log(tmp_path / "logs")
    good = program(tmp_path, "good_program", "import sys\nprint('hello', sys.argv[1])")
    bad = program(tmp_path, "bad_program", "print('before')\nraise ValueError('the reason')")
    assert log.run("good run", good, "--x") == 0
    assert log.run("bad run", bad) == 1
    first, second = log.rows()
    assert (first["result"], first["exit_code"]) == ("finished", "0")
    assert (second["result"], second["exit_code"]) == ("FAILED", "1")
    assert first["command"] == "python -m good_program --x" and len(first["commit"]) == 7
    text = (tmp_path / "logs" / first["log"]).read_text()
    assert "hello --x" in text and "GPUs before" in text and "RTX A6000" in text
    text = (tmp_path / "logs" / second["log"]).read_text()
    assert "before" in text and "ValueError: the reason" in text and "Traceback" in text


LAUNCHER = """
import sys
from launchers.runs import Log, stop_on_terminate
stop_on_terminate()
Log(sys.argv[1]).run("long run", "sleeper")
"""


def start(tmp_path):
    program(tmp_path, "sleeper", "import os, time\nprint('pid', os.getpid(), flush=True)\ntime.sleep(60)")
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}:{os.getcwd()}"}
    launcher = subprocess.Popen([sys.executable, "-c", LAUNCHER, str(tmp_path / "logs")], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return launcher, int(launcher.stdout.readline().split()[1])


def test_stopped_launcher_stops_its_program(tmp_path):
    launcher, pid = start(tmp_path)
    launcher.terminate()
    launcher.wait(30)
    assert not os.path.exists(f"/proc/{pid}")
    assert Log(tmp_path / "logs").rows()[0]["result"] == "stopped"


def test_killed_launcher_is_noticed_later(tmp_path):
    launcher, pid = start(tmp_path)
    launcher.send_signal(signal.SIGKILL)
    launcher.wait(30)
    os.kill(pid, signal.SIGKILL)
    time.sleep(0.2)
    assert Log(tmp_path / "logs").rows()[0]["result"] == "ended without a result"


def test_launchers_at_the_same_time_keep_all_rows(tmp_path):
    program(tmp_path, "quick", "print('done')")
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}:{os.getcwd()}"}
    code = "import sys; from launchers.runs import Log; log = Log(sys.argv[1]); [log.run(sys.argv[2], 'quick') for _ in range(3)]"
    launchers = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "logs"), f"launcher{i}"], env=env,
                                  stdout=subprocess.DEVNULL) for i in range(4)]
    assert [p.wait(60) for p in launchers] == [0] * 4
    rows = Log(tmp_path / "logs").rows()
    assert len(rows) == 12 and all(r["result"] == "finished" for r in rows)


def test_training_launcher_passes_arguments_on(monkeypatch):
    from launchers import predictors
    calls = []
    monkeypatch.setattr(predictors, "Log", lambda: mock.Mock(run=lambda *a: calls.append(a) or 0))
    monkeypatch.setattr(sys, "argv", "predictors train --modes tp dp -- --datasets d --depths 4 none --hidden 64,64".split())
    assert predictors.main() == 0
    rest = "--datasets d --depths 4 none --hidden 64,64".split()
    assert calls == [("train " + m, "predict.train", "--mode", m, "--out", f"results/{m}", *rest) for m in ("tp", "dp")]
