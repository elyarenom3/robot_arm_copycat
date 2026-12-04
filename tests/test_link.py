import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from roarm_hand.kinematics import HOME
from roarm_hand.link import ArmError, HttpLink, SerialLink, grip_cmd, joints_cmd, parse_joints
from roarm_hand.sim import FakeArm


def test_commands_match_the_firmware_format():
    assert joints_cmd([0, 0.1, 1.5, 0.2, 0.3, 3.14]) == {
        "T": 102, "base": 0, "shoulder": 0.1, "elbow": 1.5, "wrist": 0.2, "roll": 0.3, "hand": 3.14,
        "spd": 0, "acc": 0}
    assert grip_cmd(1.3) == {"T": 106, "cmd": 1.3, "spd": 0, "acc": 0}


def test_only_position_reports_are_parsed():
    good = {"T": 1051, "b": 0, "s": 1, "e": 2, "t": 3, "r": 4, "g": 5, "tB": -12}
    assert parse_joints(json.dumps(good)) == [0, 1, 2, 3, 4, 5]
    for junk in ("", "boot noise", "{}", "null", "[1]", '{"T":1051,"b":0}', '{"T":1001}'):
        assert parse_joints(junk) is None


def test_usb(pty_arm):
    link = SerialLink(pty_arm.port)
    assert link.read_joints() == pytest.approx(HOME)
    link.send(grip_cmd(1.3))
    threading.Event().wait(0.8)
    assert link.read_joints()[5] == pytest.approx(1.3, abs=0.01)
    link.close()


def test_usb_explains_a_silent_arm(pty_arm):
    pty_arm.silent = True
    link = SerialLink(pty_arm.port)
    with pytest.raises(ArmError, match="other USB-C port"):
        link.read_joints(timeout=0.5)
    link.close()


def test_usb_notices_motors_without_power(pty_arm):
    pty_arm.arm.joints = [3.14, -3.14, -1.57, -3.14, 3.14, 0.0]     # what some firmware reports then
    pty_arm.arm.goal = list(pty_arm.arm.joints)
    link = SerialLink(pty_arm.port)
    with pytest.raises(ArmError, match="no 12 V power"):
        link.read_joints()
    link.close()


def test_usb_hears_the_low_voltage_warning(pty_arm):
    """Without power the arm still answers, with its last known positions, so those can't be trusted."""
    pty_arm.powered = False
    link = SerialLink(pty_arm.port)
    with pytest.raises(ArmError, match="no 12 V power"):
        link.read_joints()
    pty_arm.powered = True
    threading.Event().wait(2.1)
    assert link.read_joints() == pytest.approx(HOME)
    link.close()


def test_usb_notices_motors_switched_off(pty_arm):
    pty_arm.arm.motors_on = False
    link = SerialLink(pty_arm.port)
    with pytest.raises(ArmError, match="switched off"):
        link.read_joints()
    link.close()


def test_usb_explains_a_missing_port():
    with pytest.raises(ArmError, match="Couldn't open"):
        SerialLink("/dev/does-not-exist")


def test_opening_the_port_does_not_reset_the_arm(monkeypatch):
    """RTS on with DTR off is the reset signal, so that combination must never happen."""
    import serial

    class Port:
        def __init__(self):
            self.lines, self.open_lines = {"dtr": True, "rts": True}, []
            self.is_open = False

        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)
            if name in ("dtr", "rts") and self.is_open:
                self.apply(name, value)

        def apply(self, name, value):
            self.lines[name] = value
            assert self.lines["dtr"] or not self.lines["rts"], "this would reset the arm"

        def open(self):     # pyserial sets DTR, then RTS
            self.is_open = True
            self.apply("dtr", self.dtr)
            self.apply("rts", self.rts)

        def write(self, data):
            pass

        def read_until(self, end):
            threading.Event().wait(0.01)
            return b""

        def close(self):
            pass

    monkeypatch.setattr(serial, "Serial", Port)
    link = SerialLink("COM1")
    assert link.ser.lines == {"dtr": False, "rts": False}
    link.close()


def test_wifi():
    arm = FakeArm()

    class Server(BaseHTTPRequestHandler):
        def do_GET(self):
            reply = arm.handle(parse_qs(urlparse(self.path).query)["json"][0]) or "null"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(reply.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    link = HttpLink(f"127.0.0.1:{server.server_port}")
    assert link.read_joints() == pytest.approx(HOME)
    link.send(joints_cmd(HOME[:5] + [1.5]))
    assert arm.commands[-1]["hand"] == 1.5
    server.shutdown()
    server.server_close()
    with pytest.raises(ArmError, match="WiFi"):
        link.poll()
