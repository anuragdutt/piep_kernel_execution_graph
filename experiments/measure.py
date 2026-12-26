"""Shared measurement code: one folder per run, holding everything a dataset row needs.

data/<date>_<time>_<label>/
  run.json        command, settings, code commit, package versions, machine
  wall.csv        whole-server power, one row per second, written by the C++ logger in its own process. With
                  resources=True it is written by power_logger.py instead, with GPU, CPU and memory use in every row
  windows.jsonl   one line per measured window: what ran, start and end time, energy counters at both ends

Inside a window nothing is measured or logged by the process that runs the model. The GPU and CPU energy counters are
read once before and once after it.
"""
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pynvml as nvml
import torch
import torch.distributed as dist

from power_measurement.cpu_energy import CpuEnergy

REPO = Path(__file__).resolve().parent.parent
LOGGER = REPO / "power_measurement" / "wattsup_logger"
PYTHON_LOGGER = REPO / "power_measurement" / "power_logger.py"


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def code_state():
    """Commit of the code, and whether files differ from it. Dataset rows are only built from committed code.
    Measurements, logs and other output are not code: they change while a run is going on."""
    output = [f":(exclude){folder}" for folder in ("data", "logs", "datasets", "results")]
    return {"commit": git("rev-parse", "HEAD"),
            "uncommitted_changes": git("status", "--porcelain", "--", ".", *output).splitlines()}


class Run:
    """A run folder with the wall-power logger running. Used by the parent process, not by the GPU processes."""

    def __init__(self, label, settings, resources=False, data_dir=REPO / "data"):
        self.folder = Path(data_dir) / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{re.sub(r'[^A-Za-z0-9.-]+', '-', label)}"
        self.settings, self.resources = settings, resources

    def __enter__(self):
        import transformers
        if not LOGGER.exists():
            sys.exit(f"{LOGGER} is not compiled, see README.md")
        self.folder.mkdir(parents=True)
        info = {"label": self.folder.name, "command": sys.argv, "settings": self.settings, **code_state(),
                "host": platform.node(), "kernel": platform.release(), "python": platform.python_version(),
                "torch": torch.__version__, "cuda": torch.version.cuda, "nccl": list(torch.cuda.nccl.version()),
                "transformers": transformers.__version__, "driver": driver_version(),
                "meters": {p.name: os.path.basename(os.readlink(p)) for p in Path("/dev/serial/by-id").glob("*")},
                "nccl_environment": {k: v for k, v in os.environ.items() if k.startswith(("NCCL_", "TORCH_NCCL_"))},
                "started": datetime.now().astimezone().isoformat(timespec="seconds")}
        (self.folder / "run.json").write_text(json.dumps(info, indent=1) + "\n")
        program = [sys.executable, str(PYTHON_LOGGER)] if self.resources else [str(LOGGER)]
        self.logger = subprocess.Popen([*program, "--data-dir", str(self.folder), "--label", "wall"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 10
        while not self._meter_rows():
            if self.logger.poll() is not None or time.monotonic() > deadline:
                self.logger.kill()
                raise RuntimeError("the Watts Up logger did not start: " + self.logger.stderr.read())
            time.sleep(0.1)
        return self

    def _meter_rows(self):
        files = list(self.folder.glob("*_wall.csv"))
        return len(files[0].read_text().splitlines()) - 1 if files else 0

    def check(self):
        if self.logger.poll() is not None:
            raise RuntimeError("the Watts Up logger stopped: " + self.logger.stderr.read())

    def __exit__(self, exc_type, exc, tb):
        time.sleep(1.5)  # so that the last window's final reading is in the file
        stopped_early = self.logger.poll() is not None
        if not stopped_early:
            self.logger.terminate()  # not SIGINT: programs started in the background ignore that one
            try:
                self.logger.wait(10)
            except subprocess.TimeoutExpired:
                self.logger.kill()  # never leave the meter's port locked
                raise
        shutil.move(next(self.folder.glob("*_wall.csv")), self.folder / "wall.csv")
        if exc_type is None and not stopped_early:
            (self.folder / "complete").touch()  # the dataset builder ignores folders without this file
        bad = [p for p in map(meter_problem, read_windows(self.folder)) if p] if exc_type is None else []
        if bad:
            print(f"WARNING: wall power is unusable in {len(bad)} windows, for example: {bad[0]}", file=sys.stderr)
        if stopped_early and exc_type is None:
            raise RuntimeError("the Watts Up logger stopped during the run: " + self.logger.stderr.read())


def driver_version():
    nvml.nvmlInit()
    try:
        return nvml.nvmlSystemGetDriverVersion()
    finally:
        nvml.nvmlShutdown()


class Windows:
    """Writes windows.jsonl. Every GPU process creates one; only rank 0 reads the counters and writes."""

    def __init__(self, folder, rank=0, gpus=1):
        self.path, self.rank, self.gpus = Path(folder) / "windows.jsonl", rank, gpus
        if rank == 0:
            nvml.nvmlInit()
            self.handles = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]
            self.cpu = CpuEnergy()

    def barrier(self):
        """All GPUs idle and all processes at the same point."""
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        if self.gpus > 1:
            dist.barrier()
            torch.cuda.synchronize()

    def _counters(self):
        return time.time(), [nvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1000 for h in self.handles], self.cpu.joules()

    def _other_processes(self):
        """GPU processes that do not belong to this run. The meters cover the whole server, so they spoil a window."""
        def ours(pid):
            try:
                return os.getpgid(pid) == os.getpgid(0)
            except ProcessLookupError:
                return True  # already gone
        return sorted({p.pid for h in self.handles for p in nvml.nvmlDeviceGetComputeRunningProcesses(h) if not ours(p.pid)})

    @contextmanager
    def window(self, kind, **what):
        self.barrier()
        if self.rank == 0:
            others = self._other_processes()
            t0, gpu0, cpu0 = self._counters()
        yield
        self.barrier()
        if self.rank == 0:
            t1, gpu1, cpu1 = self._counters()
            line = dict(kind=kind, **what, start=t0, end=t1, seconds=t1 - t0,
                        gpu_energy_j=[b - a for a, b in zip(gpu0, gpu1)], cpu_energy_j=cpu1 - cpu0,
                        other_gpu_processes=sorted({*others, *self._other_processes()}))
            with open(self.path, "a") as f:
                f.write(json.dumps(line) + "\n")

    def idle(self, kind, seconds):
        with self.window(kind):
            time.sleep(seconds)

    def repeats(self, function, seconds):
        """How often to call function() to fill `seconds`; the same number on every GPU."""
        function()  # the first call includes one-time setup
        n = 1
        while True:
            self.barrier()
            start = time.perf_counter()
            for _ in range(n):
                function()
            self.barrier()
            took = torch.tensor([time.perf_counter() - start], dtype=torch.float64, device="cuda")
            if self.gpus > 1:
                dist.broadcast(took, 0)
            per_call = took.item() / n
            if took.item() >= min(1.0, seconds):
                return max(1, math.ceil(seconds / per_call))
            n = max(2 * n, math.ceil(1.2 * min(1.0, seconds) / per_call))


def read_wall(folder):
    """[(unix time, watts), ...] of a run."""
    import csv
    with open(Path(folder) / "wall.csv") as f:
        return [(float(r["unix_time_s"]), float(r["wall_power_w"])) for r in csv.DictReader(f) if r["wall_power_w"]]


def read_windows(folder):
    """The windows of a run, each with its mean wall power and wall energy added.

    A meter reading describes the second before it arrives, so readings from the first second are left out.
    """
    wall, windows = read_wall(folder), []
    for line in open(Path(folder) / "windows.jsonl"):
        w = json.loads(line)
        watts = [p for t, p in wall if w["start"] + 1 <= t <= w["end"]]
        w["wall_readings"] = len(watts)
        w["wall_power_w"] = sum(watts) / len(watts) if watts else None
        w["wall_energy_j"] = w["wall_power_w"] * w["seconds"] if watts else None
        inside = (sum(w["gpu_energy_j"]) + w["cpu_energy_j"]) / w["seconds"]  # mean power of the GPUs and the CPU
        w["wall_readings_too_low"] = sum(p <= inside for p in watts)
        windows.append(w)
    return windows


def meter_problem(w):
    """Why the wall power of this window cannot be right, or None.

    The server always draws more than its GPUs and CPU together. guppy has two power supplies, each with its own meter:
    above roughly 900 W the second supply takes over half of the load, so one meter alone then shows half of the real
    power. The loggers add both meters; this check catches it if one is missing or on the wrong cable. When the second
    supply switches on or off, the two meters disagree for a second or two, so up to 3 low readings are allowed.
    """
    if w["wall_readings"] < 0.9 * (w["seconds"] - 1):
        return f"only {w['wall_readings']} meter readings in {w['seconds']:.0f} s"
    if w["wall_readings_too_low"] > 3:
        return f"{w['wall_readings_too_low']} wall readings are below the power of the GPUs and the CPU"
    if w.get("other_gpu_processes"):
        return f"other programs were using the GPUs: {w['other_gpu_processes']}"
    return None
