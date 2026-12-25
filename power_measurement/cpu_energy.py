"""CPU package energy from the processor's own counter (RAPL), without root.

The files under /sys/class/powercap are readable only by root. The same counter is also offered by the kernel's perf
interface, which guppy allows for normal users (/proc/sys/kernel/perf_event_paranoid is 0). This reads it there.
It covers the CPU package only, not the memory modules. Nothing runs between two reads.

    counter = CpuEnergy();  start = counter.joules();  ...;  used = counter.joules() - start
"""
import ctypes
import os
import platform
import struct
from pathlib import Path

PMU = Path("/sys/bus/event_source/devices/power")
PERF_EVENT_OPEN = {"x86_64": 298, "aarch64": 241}[platform.machine()]


class CpuEnergy:
    def __init__(self):
        text = (PMU / "events/energy-pkg").read_text().strip()  # "event=0x02"
        config = int(text.split("=")[1], 16)
        self.scale = float((PMU / "events/energy-pkg.scale").read_text())
        assert (PMU / "events/energy-pkg.unit").read_text().strip() == "Joules"
        # struct perf_event_attr: type, size, config, and zeros for the rest (64 bytes = PERF_ATTR_SIZE_VER0)
        attr = ctypes.create_string_buffer(struct.pack("IIQ", int((PMU / "type").read_text()), 64, config), 64)
        libc = ctypes.CDLL(None, use_errno=True)
        self.files = []
        for cpu in (PMU / "cpumask").read_text().strip().split(","):  # one CPU per package
            fd = libc.syscall(PERF_EVENT_OPEN, attr, -1, int(cpu), -1, 0)
            if fd < 0:
                raise OSError(ctypes.get_errno(), "cannot open the CPU energy counter: "
                              + os.strerror(ctypes.get_errno()) + " (needs perf_event_paranoid <= 0)")
            self.files.append(fd)

    def joules(self):
        """Energy since this object was created."""
        return sum(struct.unpack("Q", os.read(fd, 8))[0] for fd in self.files) * self.scale

    def close(self):
        for fd in self.files:
            os.close(fd)
        self.files = []


if __name__ == "__main__":
    import sys
    import time
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 5
    counter, t = CpuEnergy(), time.monotonic()
    start = counter.joules()
    time.sleep(seconds)
    joules, elapsed = counter.joules() - start, time.monotonic() - t
    print(f"{joules:.1f} J in {elapsed:.2f} s = {joules / elapsed:.1f} W")
