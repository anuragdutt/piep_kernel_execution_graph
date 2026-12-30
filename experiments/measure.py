"""Shared measurement code: one folder per run, holding everything a dataset row needs.

data/<date>_<time>_<label>/
  run.json        command, settings, code commit, package versions, machine
  wall.csv        whole-server power, one row per second, written by the C++ logger in its own process. With
                  resources=True it is written by power_logger.py instead, with GPU, CPU and memory use in every row
  windows.jsonl   one line per measured window: what ran, start and end time, energy counters at both ends

Inside a window nothing is measured or logged by the process that runs the model. The GPU and CPU energy counters are
read once before and once after it.

A program that is stopped, or even killed, leaves a folder whose finished windows can still be used.
"""
import csv
import ctypes
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pynvml as nvml
import torch
import torch.distributed as dist

from engine.launch import memory_setting
from power_measurement.cpu_energy import CpuEnergy

from .settings import SAMPLE_SECONDS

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

    def __init__(self, label, settings, data_dir, resources=True, clock_interval=None):
        self.folder = Path(data_dir) / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{re.sub(r'[^A-Za-z0-9.-]+', '-', label)}"
        self.settings, self.resources, self.clock_interval = settings, resources, clock_interval

    def __enter__(self):
        import transformers
        signal.signal(signal.SIGTERM, _stop)  # end like Ctrl-C, so that the logger is stopped and the files are closed
        if not LOGGER.exists():
            sys.exit(f"{LOGGER} is not compiled, see README.md")
        self.folder.mkdir(parents=True)
        info = {"label": self.folder.name, "command": sys.argv, "settings": self.settings, **code_state(),
                "host": platform.node(), "kernel": platform.release(), "python": platform.python_version(),
                "torch": torch.__version__, "cuda": torch.version.cuda, "nccl": list(torch.cuda.nccl.version()),
                "transformers": transformers.__version__, "driver": driver_version(),
                "meters": {p.name: os.path.basename(os.readlink(p)) for p in Path("/dev/serial/by-id").glob("*")},
                "nccl_environment": {k: v for k, v in os.environ.items() if k.startswith(("NCCL_", "TORCH_NCCL_"))},
                "cuda_memory_setting": memory_setting(),
                "started": datetime.now().astimezone().isoformat(timespec="seconds")}
        (self.folder / "run.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
        program = [sys.executable, str(PYTHON_LOGGER)] if self.resources else [str(LOGGER)]
        if self.resources and self.clock_interval:
            program += ["--clock-interval", str(self.clock_interval)]
        self.logger = subprocess.Popen([*program, "--data-dir", str(self.folder), "--label", "wall"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                       preexec_fn=_own_group_and_stop_with_parent)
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
        for file in self.folder.glob("*_wall_clocks.csv"):
            shutil.move(file, self.folder / "clocks.csv")
        if exc_type is None and not stopped_early:
            (self.folder / "complete").touch()  # finished windows are used without it too
        bad = [p for p in map(meter_problem, read_windows(self.folder)) if p] if exc_type is None else []
        if bad:
            print(f"WARNING: wall power is unusable in {len(bad)} windows, for example: {bad[0]}", file=sys.stderr)
        if stopped_early and exc_type is None:
            raise RuntimeError("the Watts Up logger stopped during the run: " + self.logger.stderr.read())


def _stop(*_):
    raise KeyboardInterrupt


def _own_group_and_stop_with_parent():
    """For the logger: a stop signal to the program must not end the logger first, but if the program is killed, the
    logger has to end too, or it would keep the meters' ports locked."""
    os.setpgid(0, 0)
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # 1: PR_SET_PDEATHSIG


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
            self._write(line)

    def _write(self, line):
        with open(self.path, "a") as f:
            f.write(json.dumps(line) + "\n")

    def idle(self, kind, seconds):
        with self.window(kind):
            time.sleep(seconds)

    def note(self, kind, **what):
        """A line without a measurement, for example a setting that does not fit in memory."""
        if self.rank == 0:
            self._write(dict(kind=kind, **what))

    def largest_on_all(self, value):
        value = torch.tensor([value], dtype=torch.int64, device="cuda")
        if self.gpus > 1:
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return value.item()

    def _same_on_all(self, value):
        """The value of GPU 0, on every GPU."""
        value = torch.tensor([value], dtype=torch.float64, device="cuda")
        if self.gpus > 1:
            dist.broadcast(value, 0)
        return value.item()

    def sample_calls(self, run, shortest, longest):
        """Calls for one sample of `shortest` to `longest` seconds; run(n) makes n calls. One call may take longer."""
        per_call = self.seconds_per_call(run)
        return max(math.ceil(shortest / per_call), math.floor(longest / per_call), 1)

    def warm_up(self, function, calls, change, stretch, longest, **what):
        """Repeat `calls` x function() until the mean wall power of one stretch of `stretch` seconds differs by less
        than `change` (0.01 = 1 %) from the stretch before. Gives up after `longest` seconds and says so in the file."""
        watts, begin, settled = [], time.time(), False
        while not settled and self._same_on_all(time.time() - begin) < longest:
            start = time.time()
            while self._same_on_all(time.time() - start) < stretch:
                for _ in range(calls):
                    function()
                torch.cuda.synchronize()
            if self.rank == 0:
                watts.append(mean_power(read_wall(self.path.parent), start, time.time()))
            settled = bool(self._same_on_all(self.rank == 0 and has_settled(watts, change)))
        if self.rank == 0:
            self._write(dict(kind="warm_up", **what, start=begin, end=time.time(), seconds=time.time() - begin,
                             stretch_s=stretch, stretches_w=watts, settled=settled))
        return settled

    def repeats(self, function, seconds):
        """How often to call function() to fill at least `seconds`; the same number on every GPU."""
        def run(n):
            for _ in range(n):
                function()
        return max(1, math.ceil(seconds / self.seconds_per_call(run)))

    def seconds_per_call(self, run):
        """Of run(n), which makes n calls, with n large enough that starting and ending it do not count."""
        run(1)  # the first call includes one-time setup
        n = 1
        while True:
            self.barrier()
            start = time.perf_counter()
            run(n)
            self.barrier()
            took = self._same_on_all(time.perf_counter() - start)
            if took >= 1:
                return took / n
            n = max(2 * n, math.ceil(1.2 * n / took))


def has_settled(watts, change):
    return len(watts) > 1 and None not in watts[-2:] and abs(watts[-1] / watts[-2] - 1) < change


def read_wall(folder):
    """[(unix time, watts), ...] of a run, also while it is still going on."""
    file = next(iter([*Path(folder).glob("wall.csv"), *Path(folder).glob("*_wall.csv")]))
    out = []
    with open(file) as f:
        for r in csv.DictReader(f):
            try:
                out.append((float(r["unix_time_s"]), float(r["wall_power_w"])))
            except (TypeError, ValueError):
                pass  # meter silent, or the last line is only half written
    return out


def read_own_power(folder):
    """{unix time: watts that the GPUs and the CPU drew since the reading before}, from their energy counters in the same
    file. Empty if only the meters were logged."""
    file = next(iter([*Path(folder).glob("wall.csv"), *Path(folder).glob("*_wall.csv")]))
    out, before = {}, None
    with open(file) as f:
        rows = csv.DictReader(f)
        counters = [name for name in rows.fieldnames or [] if name.endswith("_energy_j")]
        for r in rows if counters else []:
            try:
                time_s, joules = float(r["unix_time_s"]), sum(float(r[name]) for name in counters)
            except (TypeError, ValueError):
                continue
            if before and time_s > before[0]:
                out[time_s] = (joules - before[1]) / (time_s - before[0])
            before = time_s, joules
    return out


def mean_power(wall, start, end):
    """Mean of the readings that describe only this time: each one covers the second before it arrives."""
    watts = [p for t, p in wall if start + 1 <= t <= end]
    return sum(watts) / len(watts) if watts else None


def integrated_energy(wall, start, end):
    """Every reading counts for as much of its second as lies inside. For runs whose power changes, where leaving out
    the first second would leave out the prefill. The runs before and after must be of the same kind."""
    return sum(p * max(0.0, min(end, t) - max(start, before)) for (before, _), (t, p) in zip(wall, wall[1:]))


def read_windows(folder):
    """The windows of a run, each with its wall power and energy added. Steady load: mean of the readings inside times
    the length. Kind "model" (whole runs, prefill and decode): integrated over the readings."""
    if not (Path(folder) / "windows.jsonl").exists():
        return []  # a program that measures no energy, or one that was stopped before its first window
    wall, own, windows = read_wall(folder), read_own_power(folder), []
    for line in open(Path(folder) / "windows.jsonl"):
        w = json.loads(line)
        if w["kind"] in ("warm_up", "skipped"):
            windows.append(w)
            continue
        if w["kind"] in ("model", "prefill") and "prompt" in w:
            w.setdefault("cache", w["prompt"] + w["new_tokens"])  # runs before 30 December 2026 did not note it
        watts = [p for t, p in wall if w["start"] + 1 <= t <= w["end"]]
        w["wall_readings"], w["wall_power_w"], w["wall_energy_j"] = len(watts), None, None
        if watts and w["kind"] == "model":
            w["wall_energy_j"] = integrated_energy(wall, w["start"], w["end"])
            w["wall_power_w"] = w["wall_energy_j"] / w["seconds"]
        elif watts:
            w["wall_power_w"] = sum(watts) / len(watts)
            w["wall_energy_j"] = w["wall_power_w"] * w["seconds"]
        # Each reading is compared with the GPUs and the CPU in the same second. Their mean over the window would be wrong
        # for whole runs: with 4 GPUs a prefill draws less at the wall than the GPUs and the CPU do on average.
        inside = (sum(w["gpu_energy_j"]) + w["cpu_energy_j"]) / w["seconds"]  # only for runs that logged just the meters
        w["wall_readings_too_low"] = sum(p <= own.get(t, inside) for t, p in wall if w["start"] + 1 <= t <= w["end"])
        windows.append(w)
    return windows


def good_samples(data_dir, kind, keys):
    """{setting: number of samples in data_dir that pass the checks}, over all runs made with committed code."""
    found = Counter()
    for info in sorted(Path(data_dir).glob("*/run.json")):
        if not json.loads(info.read_text())["uncommitted_changes"] and (info.parent / "windows.jsonl").exists():
            for w in read_windows(info.parent):
                if w["kind"] == kind and not meter_problem(w):
                    found[tuple(w[k] for k in keys)] += 1
    return found


def add_common_arguments(parser, samples=True):
    """Arguments of all measuring programs. Those without a default have not been agreed on and must be given."""
    if samples:
        parser.add_argument("--samples", type=int, required=True, help="samples per setting")
    parser.add_argument("--sample-seconds", type=float, nargs=2, default=SAMPLE_SECONDS, metavar=("SHORTEST", "LONGEST"))
    parser.add_argument("--warm-up", choices=["setting", "start", "none"], required=True,
                        help="before every setting, once per program, or (only for spot tests) not at all")
    parser.add_argument("--change", type=float, default=0.01, help="warm-up ends below this change of the wall power")
    parser.add_argument("--stretch", type=float, default=30, help="seconds over which the warm-up averages the wall power")
    parser.add_argument("--longest-warm-up", type=float, required=True, help="seconds after which a warm-up gives up")
    parser.add_argument("--idle-seconds", type=float, required=True, help="length of the two idle measurements")
    parser.add_argument("--clock-interval", type=float, required=True, help="seconds between two readings of the GPU clocks")
    parser.add_argument("--data-dir", type=Path, required=True)


def meter_problem(w):
    """Why the wall power of this window cannot be right, or None.

    The server always draws more than its GPUs and CPU together. guppy has two power supplies, each with its own meter:
    above roughly 900 W the second supply takes over half of the load, so one meter alone then shows half of the real
    power. The loggers add both meters; this check catches it if one is missing or on the wrong cable. When the second
    supply switches on or off, the two meters disagree for a second or two, so in long windows up to 3 low readings are
    allowed, and at most one in ten. In a sample of 5 to 6 s that means none.
    """
    if w["kind"] in ("warm_up", "skipped"):
        return None
    expected = w["seconds"] - 1
    if w["wall_readings"] < 1 or expected - w["wall_readings"] > max(1, 0.1 * expected):
        return f"only {w['wall_readings']} meter readings in {w['seconds']:.1f} s"
    if w["wall_readings_too_low"] > min(3, w["wall_readings"] // 10):
        return f"{w['wall_readings_too_low']} wall readings are below the power of the GPUs and the CPU"
    if w.get("other_gpu_processes"):
        return f"other programs were using the GPUs: {w['other_gpu_processes']}"
    return None
