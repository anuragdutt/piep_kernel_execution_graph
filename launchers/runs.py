"""The run log. Every launcher starts its programs through Log.run(), so that logs/ shows everything that was run.

  logs/<date>_<time>_<label>.log   command, commit, settings, GPU state, all output with times, result
  logs/runs.csv                    one row per run: running, finished, FAILED, stopped, or "ended without a result" if
                                   the launcher itself was killed
"""
import csv
import fcntl
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from experiments.measure import REPO, code_state

COLUMNS = ["started", "label", "result", "seconds", "exit_code", "commit", "uncommitted_changes", "command", "log", "launcher_pid"]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def gpu_state():
    return subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu,temperature.gpu,power.draw,"
                           "clocks.sm,clocks.mem", "--format=csv"], capture_output=True, text=True).stdout.strip()


class Log:
    def __init__(self, folder=REPO / "logs"):
        self.folder, self.table = Path(folder), Path(folder) / "runs.csv"
        self.folder.mkdir(exist_ok=True)
        with self._locked():
            rows = self.rows()
            for row in rows:  # a launcher that was killed could not write the result of its run
                if row["result"] == "running" and not Path(f"/proc/{row['launcher_pid']}").exists():
                    row["result"] = "ended without a result"
            self._write(rows)

    @contextmanager
    def _locked(self):
        """Two launchers may run at the same time; only one of them may change the table at a time."""
        with open(self.folder / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def rows(self):
        for _ in range(50):  # on a network drive a file that was just replaced can seem missing for a moment
            if self.table.exists():
                break
            if not any(self.folder.glob("*.log")):
                return []  # nothing has been run yet
            time.sleep(0.1)
        with open(self.table, newline="") as f:
            return list(csv.DictReader(f))

    def _write(self, rows):
        temporary = self.table.with_suffix(".tmp")
        with open(temporary, "w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(self.table)  # in one step, so the table is never half written

    def _result(self, log, **values):
        with self._locked():
            rows = self.rows()
            next(r for r in rows if r["log"] == log).update(values)
            self._write(rows)

    def run(self, label, module, *arguments):
        """Run `python -m module arguments` and wait. Returns the exit code; the output also goes to the screen."""
        name = f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{re.sub(r'[^A-Za-z0-9.-]+', '-', label)}.log"
        while (self.folder / name).exists():  # two short runs within one second
            time.sleep(0.2)
            name = f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{re.sub(r'[^A-Za-z0-9.-]+', '-', label)}.log"
        command = ["python", "-m", module, *map(str, arguments)]
        state, begin = code_state(), time.monotonic()
        row = dict(started=now(), label=label, result="running", commit=state["commit"][:7],
                   uncommitted_changes="; ".join(state["uncommitted_changes"]), command=" ".join(command), log=name,
                   launcher_pid=os.getpid())
        with self._locked():
            self._write([*self.rows(), row])
        with open(self.folder / name, "w", buffering=1) as log:
            log.write(f"command   {' '.join(command)}\nstarted   {now()}\ncommit    {state['commit']}\n"
                      f"changes   {state['uncommitted_changes'] or 'none'}\nGPUs before\n{gpu_state()}\n\n")
            process = subprocess.Popen([sys.executable, "-u", *command[1:]], cwd=REPO, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
            result = "stopped"
            try:
                for line in process.stdout:
                    line = line.rstrip("\n").split("\r")[-1]  # of a progress bar, only the last state
                    log.write(f"{datetime.now():%H:%M:%S}  {line}\n")
                    print(line, flush=True)
                process.wait()
                result = "finished" if process.returncode == 0 else "FAILED"
            finally:
                if process.poll() is None:  # the launcher was interrupted: stop the program and its GPU processes
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(20)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                seconds = time.monotonic() - begin
                log.write(f"\nGPUs after\n{gpu_state()}\nended     {now()}, {seconds:.0f} s, exit code "
                          f"{process.returncode}: {result}\n")
                self._result(name, result=result, seconds=round(seconds, 1), exit_code=process.returncode)
        return process.returncode


def save_to_git(paths, message, trailers=(), repo=REPO):
    """Commit and push these paths and nothing else. A failure only gets printed: a collection must not end because the
    network is down, and what could not be pushed goes along with the next push. Returns whether everything arrived."""
    def git(*arguments):
        return subprocess.run(["git", "-C", str(repo), *map(str, arguments)], capture_output=True, text=True)
    git("add", "--", *paths)
    if git("diff", "--cached", "--quiet", "--", *paths).returncode:
        ends = [x for t in trailers for x in ("--trailer", t)]
        committed = git("commit", "-q", "-m", message, *ends, "--", *paths)
        if committed.returncode:
            print("NOT COMMITTED:", committed.stderr.strip() or committed.stdout.strip(), flush=True)
            return False
    pushed = git("push", "-q", "origin", "HEAD")
    print(f"pushed: {message}" if not pushed.returncode else f"NOT PUSHED: {pushed.stderr.strip()}", flush=True)
    return not pushed.returncode


def stop_on_terminate():
    """Let SIGTERM end a launcher like Ctrl-C, so that the run it started is stopped and logged."""
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
