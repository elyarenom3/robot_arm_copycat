import os
import pty
import select
import threading
import time
import tty

import pytest

from roarm_hand.sim import FakeArm


class Clock:
    """Stands in for the real clock, so motion tests run instantly."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(time, "monotonic", c.monotonic)
    monkeypatch.setattr(time, "sleep", c.sleep)
    return c


# What a real arm (firmware with voltage checks) printed with its 12 V power off.
NO_POWER_LINES = b"".join(b"Servo ID:%d status: failed.\r\n" % i for i in range(11, 18)) + (
    b"Low operating voltage detected. The servo cannot operate properly. UI controls have been disabled. "
    b"Please use the device's operating voltage for power supply.\r\n")


class PtyArm:
    """A fake arm on a virtual serial port."""

    def __init__(self):
        self.arm = FakeArm()
        self.silent = False
        self.powered = True
        self.fd, slave = pty.openpty()
        tty.setraw(self.fd)
        tty.setraw(slave)
        self.port = os.ttyname(slave)
        self.slave = slave
        self.running = True
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        data = b""
        warned = 0.0
        while self.running:
            if not self.powered and time.monotonic() - warned > 0.8:
                warned = time.monotonic()
                os.write(self.fd, NO_POWER_LINES)
            if not select.select([self.fd], [], [], 0.05)[0]:
                continue
            data += os.read(self.fd, 4096)
            while b"\n" in data:
                line, data = data.split(b"\n", 1)
                if line.strip() and not self.silent:
                    reply = self.arm.handle(line.decode())
                    if reply:
                        os.write(self.fd, b"boot noise\r\n" + reply.encode() + b"\r\n")

    def close(self):
        self.running = False
        self.thread.join(timeout=1)
        os.close(self.slave)
        os.close(self.fd)


@pytest.fixture
def pty_arm():
    arm = PtyArm()
    yield arm
    arm.close()
