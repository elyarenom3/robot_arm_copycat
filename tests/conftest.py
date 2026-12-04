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


class PtyArm:
    """A fake arm on a virtual serial port."""

    def __init__(self):
        self.arm = FakeArm()
        self.silent = False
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
        while self.running:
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
