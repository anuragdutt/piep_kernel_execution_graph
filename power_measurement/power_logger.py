#!/usr/bin/env python3
"""Log whole-server power (Watts Up Pro) and GPU/CPU readings to one CSV file on one clock.

For whole-server power alone, wattsup_logger.cpp does the same job with far less load on the server.

guppy has two power supplies with a meter on each cable. Server power is the sum of both, so the program uses every
/dev/ttyUSB* port and refuses to start unless it finds two (--meters).

Every run writes a new file, data/power_<date>_<time>[_<label>].csv, with one row each time all meters have sent a
new reading (one per second) plus one row at the moment a phase starts and one at the end.

Reading the GPUs costs power: every 0.1 s it raised guppy's idle power by about 40 W, once a second by about 2 W.
Do not sample faster. Nothing is lost at one row per second, because the GPU energy counters are cumulative.

  Log for 60 seconds:            python power_measurement/power_logger.py --duration 60
  Log until Ctrl-C:              python power_measurement/power_logger.py
  Log idle power, then a run:    python power_measurement/power_logger.py --label tp2 --idle-before 30 -- python run.py

  From Python:                   with PowerLogger(label="tp2") as log:
                                     log.phase("idle");  time.sleep(30)
                                     log.phase("run");   run_model()

Columns
  time, unix_time_s, elapsed_s   when the row was sampled
  phase                          what was running (log, idle_before, run, idle_after, or the name given to phase())
  wall_power_w                   whole-server power: the latest readings of all meters added up
  wall_energy_wh                 sum of the meters' own running energy counters (0.1 Wh steps, not reset by this program)
  meter_reading, meter_age_s     number of readings that every meter has sent, and age of the oldest one used. A row
                                 written at a phase start repeats the last readings. If a meter is silent for 3 s the
                                 wall columns are left empty.
  meter<i>_power_w               each meter on its own, in the order of the ports
  gpu_power_total_w              sum of gpu<i>_power_w
  gpu<i>_power_w                 NVML power, averaged by the driver over the last second
  gpu<i>_energy_j                GPU energy since the start of this file, from the GPU's own counter (0.1 s updates).
                                 Energy of a phase = first row of the next phase minus first row of the phase.
  gpu<i>_util_pct, _mem_util_pct, _mem_used_mib, _sm_clock_mhz, _mem_clock_mhz, _temp_c (as nvidia-smi)
  cpu_energy_j                   CPU package energy since the start of this file, from the CPU's own counter (cpu_energy.py)
  cpu_util_pct, cpu_clock_mhz, ram_used_mib, ram_used_pct      whole server; the clock is the mean over all CPUs
"""
import argparse
import csv
import re
import signal
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import psutil
import pynvml as nvml
import serial

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpu_energy import CpuEnergy

REPO = Path(__file__).resolve().parent.parent
METERS = 2  # guppy: one for each power supply
METER_STALE_S = 3.0


class WattsUp(threading.Thread):
    """Reads a Watts Up Pro. A record is '#d,-,18,W*10,V*10,A*1000,Wh*10,...;', with '_' for disabled fields."""

    RECORD = re.compile(rb"#d,([^;#]*);")
    START_LOGGING = b"#L,W,3,E,,1;"  # send one record per second over the serial port

    def __init__(self, port, new_reading=None):
        super().__init__(daemon=True)
        self.serial = serial.Serial(port, 115200, timeout=0.2, exclusive=True)  # exclusive: a second logger fails
        self.latest = None  # (reading number, monotonic arrival time, watts, watt-hours or None)
        self.error = None
        self.new_reading = new_reading or threading.Event()  # shared by all meters of the server
        self._stop_event = threading.Event()

    @classmethod
    def parse(cls, buffer):
        """Return ([(watts, watt-hours or None), ...], unread rest of the buffer)."""
        readings, end = [], 0
        for match in cls.RECORD.finditer(buffer):
            end = match.end()
            fields = match.group(1).decode("ascii", "replace").split(",")
            if len(fields) > 5 and fields[2].isdigit():
                readings.append((int(fields[2]) / 10, int(fields[5]) / 10 if fields[5].isdigit() else None))
        return readings, buffer[end:][-4096:]

    def run(self):
        buffer, count = b"", 0
        try:
            self.serial.reset_input_buffer()
            while not self._stop_event.is_set():
                buffer += self.serial.read(self.serial.in_waiting or 1)
                readings, buffer = self.parse(buffer)
                for watts, watt_hours in readings:
                    count += 1
                    self.latest = (count, time.monotonic(), watts, watt_hours)
                    self.new_reading.set()
        except Exception as error:  # e.g. the USB cable was pulled; PowerLogger reports it
            self.error = error

    def wait_for_reading(self):
        """The meter normally streams already. If it does not, switch its streaming on."""
        for command in (None, self.START_LOGGING):
            if command:
                self.serial.write(command)
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline and not self.error:
                if self.latest:
                    return
                time.sleep(0.05)
        raise RuntimeError(f"no reading from the Watts Up on {self.serial.port}: {self.error or 'meter is silent'}")

    def close(self):
        self._stop_event.set()
        if self.is_alive():
            self.join()
        self.serial.close()


def find_ports(expected=METERS):
    """Every USB serial port; an error unless there are exactly as many as this server has meters."""
    ports = sorted(str(p) for p in Path("/dev").glob("ttyUSB*"))
    if len(ports) != expected:
        raise RuntimeError(f"found {len(ports)} meter port(s): {' '.join(ports)}, but this server needs {expected}. "
                           "Check the USB cables, or choose the number with --meters.")
    return ports


class Gpus:
    def __init__(self):
        nvml.nvmlInit()
        self.handles = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]
        self.start_mj = [nvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.handles]

    def sample(self):
        row, total = OrderedDict(gpu_power_total_w=0.0), 0.0
        for i, h in enumerate(self.handles):
            power = nvml.nvmlDeviceGetPowerUsage(h) / 1000
            util = nvml.nvmlDeviceGetUtilizationRates(h)
            total += power
            row[f"gpu{i}_power_w"] = round(power, 3)
            row[f"gpu{i}_energy_j"] = (nvml.nvmlDeviceGetTotalEnergyConsumption(h) - self.start_mj[i]) / 1000
            row[f"gpu{i}_util_pct"] = util.gpu
            row[f"gpu{i}_mem_util_pct"] = util.memory
            memory = nvml.nvmlDeviceGetMemoryInfo(h, version=nvml.nvmlMemory_v2)  # v2: without driver-reserved memory
            row[f"gpu{i}_mem_used_mib"] = round(memory.used / 2**20)
            row[f"gpu{i}_sm_clock_mhz"] = nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_SM)
            row[f"gpu{i}_mem_clock_mhz"] = nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_MEM)
            row[f"gpu{i}_temp_c"] = nvml.nvmlDeviceGetTemperature(h, nvml.NVML_TEMPERATURE_GPU)
        row["gpu_power_total_w"] = round(total, 3)
        return row

    def close(self):
        nvml.nvmlShutdown()


CPU_CLOCK_FILES = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"))


def cpu_clock_mhz():
    """Mean over all CPUs. Read from the kernel (kHz) because psutil.cpu_freq() returns GHz on some versions."""
    if not CPU_CLOCK_FILES:
        return ""
    return round(sum(int(f.read_text()) for f in CPU_CLOCK_FILES) / len(CPU_CLOCK_FILES) / 1000, 1)


def sample_cpu():
    memory = psutil.virtual_memory()
    return OrderedDict(cpu_util_pct=psutil.cpu_percent(), cpu_clock_mhz=cpu_clock_mhz(),
                       ram_used_mib=memory.used // 2**20, ram_used_pct=memory.percent)


class PowerLogger:
    def __init__(self, label="", data_dir=REPO / "data", ports=None, phase="log", meters=METERS, clock_interval=None):
        self.label, self.data_dir = label, Path(data_dir)
        self.ports = [ports] if isinstance(ports, str) else ports or find_ports(meters)
        self.current_phase = phase
        self.clock_interval = clock_interval
        self.path = None
        self.error = None
        self.phases = []  # one dict per phase, for summary()
        self._writer = None
        self._lock = threading.Lock()  # rows come from the logging thread and from phase()
        self._stop_event = threading.Event()

    def __enter__(self):
        self.meters, self._new_reading = [], threading.Event()
        try:
            for port in self.ports:
                self.meters.append(WattsUp(port, self._new_reading))
            for meter in self.meters:
                meter.start()
            for meter in self.meters:
                meter.wait_for_reading()
            self.gpus = Gpus()
            self.cpu_energy = CpuEnergy()
        except BaseException:
            for meter in self.meters:
                meter.close()
            raise
        psutil.cpu_percent()  # the first call only sets the reference point
        self.data_dir.mkdir(parents=True, exist_ok=True)
        label = "_" + re.sub(r"[^\w.-]+", "-", self.label) if self.label else ""
        self.path = self.data_dir / f"power_{datetime.now():%Y-%m-%d_%H-%M-%S}{label}.csv"
        self._file = open(self.path, "x", newline="", buffering=1)  # "x": never overwrite an earlier run
        self._start = time.monotonic()
        self._new_reading.clear()  # the first row below already holds these readings
        self._used = [meter.latest[0] for meter in self.meters]
        self._write_row(self.current_phase)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._clock_thread = threading.Thread(target=self._track_clocks, daemon=True)
        if self.clock_interval:
            self._clock_thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop_event.set()
        self._thread.join()
        if self.clock_interval:
            self._clock_thread.join()
        if not self.error:
            self._write_row()
        self._file.close()
        for meter in self.meters:
            meter.close()
        self.gpus.close()
        self.cpu_energy.close()
        if exc_type is None:
            self.check()

    def phase(self, name):
        """Start a new phase: write a row now, under the new name."""
        self.check()
        self._write_row(name)
        self.check()

    def check(self):
        if self.error:
            raise RuntimeError(f"power logging stopped early, {self.path} is incomplete") from self.error

    def _run(self):
        while not self._stop_event.is_set() and not self.error:
            if self._new_reading.wait(0.2):
                self._new_reading.clear()
            numbers = [meter.latest[0] for meter in self.meters]
            if all(new > used for new, used in zip(numbers, self._used)):
                self._used = numbers
                self._write_row()
            elif any(meter.error for meter in self.meters) or time.monotonic() - self._last_row > METER_STALE_S:
                self._write_row()

    def _track_clocks(self):
        """GPU clocks only, every clock_interval seconds, in <name>_clocks.csv."""
        clocks = {"sm": nvml.NVML_CLOCK_SM, "mem": nvml.NVML_CLOCK_MEM}
        try:
            with open(self.path.with_name(self.path.stem + "_clocks.csv"), "x", newline="", buffering=1) as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(["unix_time_s", *(f"gpu{i}_{c}_clock_mhz" for i in range(len(self.gpus.handles)) for c in clocks)])
                next_time = time.monotonic()
                while not self._stop_event.is_set():
                    writer.writerow([f"{time.time():.3f}", *(nvml.nvmlDeviceGetClockInfo(h, kind) for h in self.gpus.handles
                                                             for kind in clocks.values())])
                    next_time = max(next_time + self.clock_interval, time.monotonic())
                    self._stop_event.wait(next_time - time.monotonic())
        except Exception as error:
            self.error = self.error or error

    def _write_row(self, new_phase=None):
        with self._lock:
            try:
                if new_phase is not None:
                    self.current_phase = new_phase
                row = self._sample()
                if self._writer is None:
                    self._writer = csv.DictWriter(self._file, fieldnames=list(row))
                    self._writer.writeheader()
                self._writer.writerow(row)
                self._last_row = time.monotonic()
                self._add_to_summary(row, new_phase is not None)
            except Exception as error:
                self.error = self.error or error

    def _sample(self):
        for meter in self.meters:
            if meter.error:
                raise meter.error
        now, unix = time.monotonic(), time.time()
        numbers, arrivals, watts, watt_hours = zip(*(meter.latest for meter in self.meters))
        stale = now - min(arrivals) > METER_STALE_S
        row = OrderedDict(
            time=datetime.fromtimestamp(unix).astimezone().isoformat(timespec="milliseconds"),
            unix_time_s=round(unix, 3), elapsed_s=round(now - self._start, 3), phase=self.current_phase,
            wall_power_w="" if stale else round(sum(watts), 1),
            wall_energy_wh="" if stale or None in watt_hours else round(sum(watt_hours), 1),
            meter_reading=min(numbers), meter_age_s=round(max(0.0, now - min(arrivals)), 3))
        row.update({f"meter{i}_power_w": "" if stale else w for i, w in enumerate(watts, 1)})
        row.update(self.gpus.sample())
        row["cpu_energy_j"] = round(self.cpu_energy.joules(), 3)
        row.update(sample_cpu())
        return row

    def _add_to_summary(self, row, starts_phase):
        gpu_j = sum(v for k, v in row.items() if k.endswith("_energy_j"))
        if self.phases:  # the row that starts a phase also ends the one before
            self.phases[-1].update(end=row["elapsed_s"], gpu_j_end=gpu_j)
        if starts_phase:
            self.phases.append(dict(name=row["phase"], start=row["elapsed_s"], end=row["elapsed_s"], gpu_j=gpu_j,
                                    gpu_j_end=gpu_j, readings={}, last_number=row["meter_reading"], gaps=0))
        phase = self.phases[-1]
        if row["wall_power_w"] == "":
            phase["gaps"] += 1
        elif row["meter_reading"] != phase["last_number"]:  # leave out the reading that arrived before the phase
            phase["readings"][row["meter_reading"]] = row["wall_power_w"]

    def summary(self):
        lines = [f"{'phase':<14}{'seconds':>9}{'readings':>10}{'wall W':>9}{'GPUs W':>9}{'GPUs J':>11}"]
        for p in self.phases:
            seconds, joules, watts = p["end"] - p["start"], p["gpu_j_end"] - p["gpu_j"], list(p["readings"].values())
            wall = f"{sum(watts) / len(watts):.1f}" if watts else "-"
            gpu = f"{joules / seconds:.1f}" if seconds else "-"
            lines.append(f"{p['name']:<14}{seconds:>9.1f}{len(watts):>10}{wall:>9}{gpu:>9}{joules:>11.0f}"
                         + (f"   WARNING: meter silent in {p['gaps']} rows" if p["gaps"] else ""))
        return "\n".join(lines)


def wait(log, seconds=None, process=None):
    """Wait for the given time or for the process to end; stop at once if logging fails."""
    deadline = None if seconds is None else time.monotonic() + seconds
    while (deadline is None or time.monotonic() < deadline) and (process is None or process.poll() is None):
        log.check()
        time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration", type=float, help="seconds to log; without it, log until Ctrl-C")
    parser.add_argument("--label", default="", help="added to the file name")
    parser.add_argument("--idle-before", type=float, default=30, help="idle seconds before the command (default 30)")
    parser.add_argument("--idle-after", type=float, default=0, help="idle seconds after the command (default 0)")
    parser.add_argument("--data-dir", default=REPO / "data", help="default: data/ in this repository")
    parser.add_argument("--meters", type=int, default=METERS, help=f"how many meters must be connected (default {METERS})")
    parser.add_argument("--port", action="append", help="use this serial port; repeat it for several meters")
    parser.add_argument("--clock-interval", type=float, metavar="SECONDS",
                        help="also read the GPU clocks this often, into a second file <name>_clocks.csv")
    parser.add_argument("command", nargs="*", help="after '--': a command to run while logging")
    args = parser.parse_args()
    if args.command and args.duration is not None:
        parser.error("--duration cannot be combined with a command")

    def on_terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_terminate)
    try:
        log = PowerLogger(args.label, args.data_dir, args.port, "idle_before" if args.command else "log", args.meters,
                          args.clock_interval)
    except RuntimeError as error:
        sys.exit(f"ERROR: {error}")
    process, status = None, 0
    try:
        with log:
            print(f"logging to {log.path}", flush=True)
            if args.command:
                wait(log, args.idle_before)
                log.phase("run")
                process = subprocess.Popen(args.command)
                wait(log, process=process)
                status = process.returncode
                if args.idle_after > 0:
                    log.phase("idle_after")
                    wait(log, args.idle_after)
            else:
                wait(log, args.duration)
    except KeyboardInterrupt:
        status = 130 if args.command or args.duration is not None else 0
    finally:
        if process and process.poll() is None:
            process.terminate()
            process.wait()
        if log.phases:
            print(log.summary())
            print(f"saved {log.path}", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
