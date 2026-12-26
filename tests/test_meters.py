"""Both power loggers against simulated Watts Up meters: normal use, and every fault that would spoil a measurement.

The meters are pseudo terminals that send what a real one sends, twice as fast to save time. No real meter is touched.
"""
import csv
import os
import pty
import select
import signal
import subprocess
import sys
import threading
import time
import tty

import pytest

from experiments.measure import LOGGER, PYTHON_LOGGER

PROGRAMS = {"cpp": [str(LOGGER)], "python": [sys.executable, str(PYTHON_LOGGER)]}
SWITCH_ON = b"#L,W,3,E,,1;"  # what a logger sends to a silent meter


def record(tenth_watts, watt_hours=b"51421"):
    return b"#d,-,18,%d,_,_,%s,_,_,_,_,_,_,_,_,_,_,_,_,_,_;\r\n" % (tenth_watts, watt_hours)


class Meter:
    def __init__(self):
        self.master, self.slave = pty.openpty()
        tty.setraw(self.slave)
        self.port, self.stopped, self.thread = os.ttyname(self.slave), False, None

    def stream(self, first, count=10**9, delay=0.0):
        """`count` readings, first/10 W and then 1 W more each time."""
        def send():
            time.sleep(delay)
            for i in range(count):
                if self.stopped:
                    return
                r = record(first + 10 * i)
                os.write(self.master, r[:9])  # in two pieces, as over a real cable
                time.sleep(0.02)
                os.write(self.master, r[9:])
                time.sleep(0.48)
        self.thread = threading.Thread(target=send, daemon=True)
        self.thread.start()

    def received(self):
        return os.read(self.master, 999) if select.select([self.master], [], [], 0)[0] else b""

    def wait_for_command(self):
        got = b""
        while SWITCH_ON not in got:
            got += os.read(self.master, 64)

    def unplug(self):
        self.stopped = True
        if self.thread:
            self.thread.join()
        for end in (self.slave, self.master):
            try:
                os.close(end)
            except OSError:
                pass


@pytest.fixture
def meters():
    made = [Meter(), Meter()]
    yield made
    for m in made:
        m.unplug()


@pytest.fixture(params=list(PROGRAMS))
def logger(request, tmp_path, meters):
    """start(arguments, meters=...) runs the logger and returns once it listens to the meters."""
    def start(*arguments, ports=meters, wait=True):
        command = [*PROGRAMS[request.param], *(x for m in ports for x in ("--port", m.port)), "--data-dir", str(tmp_path), *arguments]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if wait:
            time.sleep(0.3 if request.param == "cpp" else 1.5)
        return process
    return start


def rows(folder):
    file, = folder.glob("*.csv")
    with open(file) as f:
        return list(csv.DictReader(f))


def test_sum_of_both_meters(logger, meters, tmp_path):
    p = logger("--duration", "4", "--label", "a b/c")
    meters[0].stream(3000)
    meters[1].stream(2000, delay=0.2)
    out, _ = p.communicate(timeout=20)
    table = rows(tmp_path)
    assert p.returncode == 0 and next(tmp_path.glob("*.csv")).name.endswith("_a-b-c.csv"), out
    assert 6 <= len(table) <= 10
    for r in table:
        one, two = float(r["meter1_power_w"]), float(r["meter2_power_w"])
        assert abs(float(r["wall_power_w"]) - one - two) < 0.051 and abs(one - two - 100) < 1.01
    assert float(table[0]["wall_energy_wh"]) == pytest.approx(2 * 5142.1)
    assert meters[0].received() == b""  # a meter that already sends is left alone


def test_one_meter_falls_silent(logger, meters, tmp_path):
    p = logger("--duration", "8")
    meters[0].stream(3000)
    meters[1].stream(2000, count=6)
    out, _ = p.communicate(timeout=20)
    empty = [r["wall_power_w"] == "" for r in rows(tmp_path)]
    assert p.returncode == 0 and "WARNING" in out
    assert not empty[0] and any(empty) and all(empty[empty.index(True):])  # never half of the power


def test_sleeping_meter_is_switched_on(logger, meters, tmp_path):
    def wake():
        meters[1].wait_for_command()
        meters[1].stream(2000)
    threading.Thread(target=wake, daemon=True).start()
    p = logger("--duration", "2", wait=False)
    time.sleep(0.1)
    meters[0].stream(3000)
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 0 and float(rows(tmp_path)[0]["wall_power_w"]) >= 500, out


def test_unplugged_meter_ends_the_run(logger, meters, tmp_path):
    p = logger()
    meters[0].stream(3000)
    meters[1].stream(2000)
    time.sleep(2.5)
    meters[1].unplug()
    out, _ = p.communicate(timeout=20)
    assert p.returncode != 0 and len(rows(tmp_path)) >= 2, out


def test_missing_meter(logger, tmp_path):
    p = logger("--duration", "2", "--meters", "9", ports=())
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 1 and "needs 9" in out and not list(tmp_path.iterdir())


def test_meter_that_never_answers(logger, meters, tmp_path):
    p = logger(ports=meters[:1])
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 1 and "no reading" in out and not list(tmp_path.iterdir())


def test_damaged_records(logger, meters, tmp_path):
    p = logger("--duration", "4", ports=meters[:1])
    os.write(meters[0].master, b"#d,-,18,#d,-,18,3001,_,_,_,_;\r\n#h,-,18,W,V;\r\n#d,-,18,_,_,_,5,_;\r\n#d;#d,;;;\r\n" + b"x" * 6000 + b";")
    time.sleep(0.7)
    os.write(meters[0].master, record(12345))
    p.communicate(timeout=20)
    assert {float(r["wall_power_w"]) for r in rows(tmp_path) if r["wall_power_w"]} == {300.1, 1234.5}


def test_second_logger_cannot_take_the_port(logger, meters):
    p = logger(ports=meters[:1])
    meters[0].stream(3000)
    time.sleep(1)
    second = logger(ports=meters[:1], wait=False)
    second.communicate(timeout=20)
    assert second.returncode != 0
    p.send_signal(signal.SIGTERM)
    assert p.communicate(timeout=20) and p.returncode == 0  # and the first one ends cleanly


def test_gpu_clocks_in_their_own_file(meters, tmp_path):
    command = [*PROGRAMS["python"], "--port", meters[0].port, "--data-dir", str(tmp_path), "--duration", "2", "--clock-interval", "0.2"]
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(1.5)
    meters[0].stream(3000)
    out, _ = p.communicate(timeout=20)
    file, = tmp_path.glob("*_clocks.csv")
    with open(file) as f:
        table = list(csv.DictReader(f))
    assert p.returncode == 0 and 9 <= len(table) <= 12, (out, len(table))
    assert all(0 <= float(r["gpu0_sm_clock_mhz"]) < 3000 for r in table) and "gpu0_mem_clock_mhz" in table[0]
