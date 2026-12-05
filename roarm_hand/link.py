"""Connections to the arm. All of them speak Waveshare's JSON commands:

    T:102  move every joint        T:105  ask for the current joint angles
    T:106  move only the gripper      T:114  set the torch's brightness
    T:108  set a motor's strength
"""

import http.client
import json
import threading
import time
import urllib.parse
import urllib.request

JOINT_KEYS = ("b", "s", "e", "t", "r", "g")


RESTART = ("Unplug the USB cable, switch the 12 V power off and on again, wait for the arm to stop moving, "
           "then plug USB back in.")
NO_POWER = "The arm's motors have no 12 V power. Check the plug and the switch. " + RESTART
MOTORS_OFF = "The arm's motors are switched off, which happens if it starts on USB power alone. " + RESTART

# The arm repeats these about once a second while something is wrong. Without motor power it still
# answers, but with the last positions it knew.
WARNINGS = {
    "Low operating voltage": NO_POWER,
    "voltage is too high": "The arm's power supply voltage is too high. Use the 12 V supply it came with.",
    "overcurrent": "One of the arm's motors is straining, so it's paused. Check that nothing is blocking it.",
}


class ArmError(Exception):
    pass


def joints_cmd(joints, acc=0, spd=0):
    """spd is how fast the motors may go, in steps a second (4096 steps a turn), and acc how hard they may speed
    up and slow down, in 100 steps/s². 0 means as fast and as hard as they can."""
    names = ("base", "shoulder", "elbow", "wrist", "roll", "hand")
    return {"T": 102, **{n: round(q, 4) for n, q in zip(names, joints)}, "spd": spd, "acc": acc}


def grip_cmd(grip):
    return {"T": 106, "cmd": round(grip, 4), "spd": 0, "acc": 0}


def strength_cmd(joint, strength):
    """How hard a joint's motor pushes when it's off target: 16 when the arm starts, 32 is the motor's own default."""
    return {"T": 108, "joint": joint, "p": strength, "i": 0}


def light_cmd(on):
    return {"T": 114, "led": 255 if on else 0}


def parse_joints(text):
    """Joint angles from one of the arm's position reports, or None if it's anything else."""
    try:
        report = json.loads(text)
        if report["T"] != 1051:
            return None
        return [float(report[k]) for k in JOINT_KEYS]
    except (ValueError, KeyError, TypeError):
        return None


class Link:
    """Keeps the latest reported joint angles in self.joints."""

    no_reply = "The arm didn't report its position."

    def __init__(self):
        self.joints = None
        self.joints_time = 0.0
        self.report = ""
        self.warning, self.warning_time = "", 0.0
        self.heard = []             # everything else the arm said, with when, for the drawing log

    def received(self, text):
        for sign, meaning in WARNINGS.items():
            if sign in text:
                self.warning, self.warning_time = meaning, time.monotonic()
        joints = parse_joints(text)
        if joints:
            self.joints, self.joints_time, self.report = joints, time.monotonic(), text
        elif text.strip() and len(self.heard) < 1000:
            self.heard.append((round(time.monotonic(), 3), text.strip()[:200]))

    def check(self):
        """Raise an error if the arm has complained in the last two seconds."""
        if self.warning and time.monotonic() - self.warning_time < 2:
            raise ArmError(self.warning)

    def poll(self):
        """Ask the arm for its joint angles; the answer lands in self.joints."""
        self.send({"T": 105})

    def read_joints(self, timeout=3.0):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            self.poll()
            asked = time.monotonic()
            while time.monotonic() - asked < 0.3:
                if self.joints_time > start:
                    if abs(self.joints[1]) > 2:     # unpowered motors read as an impossible shoulder angle
                        raise ArmError(NO_POWER)
                    self.check()
                    if json.loads(self.report).get("torswitchS") == 0:      # not all firmware reports this
                        raise ArmError(MOTORS_OFF)
                    return self.joints
                time.sleep(0.005)
        raise ArmError(self.no_reply)

    def close(self):
        pass


class SerialLink(Link):
    """USB cable."""

    no_reply = ("The arm didn't answer over USB. Check that its 12 V power is on, then try the other "
                "USB-C port on the arm: only one of the two controls it.")

    def __init__(self, port=None):
        super().__init__()
        import serial
        self.port = port or find_port()
        self.ser = serial.Serial()
        self.ser.port = self.port
        self.ser.baudrate = 115200
        self.ser.timeout = 0.1
        self.ser.write_timeout = 1
        self.ser.exclusive = True
        # RTS on with DTR off resets the arm, and a reset makes it move. So RTS has to go off first.
        self.ser.dtr = True
        self.ser.rts = False
        try:
            self.ser.open()
        except (OSError, ValueError) as e:
            raise ArmError(f"Couldn't open {self.port}: {e}. Is another program using it?") from e
        try:
            self.ser.dtr = False
        except OSError:
            pass    # not a real serial port (the tests use a virtual one)
        self.ser.write(b"\n")   # ends any half-sent command left over from before
        self.error = None
        self.open = True
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.opened = time.monotonic()

    def read_joints(self, timeout=3.0):
        # Listen long enough to hear any warnings before trusting the first answer.
        while time.monotonic() - self.opened < 2:
            time.sleep(0.02)
        return super().read_joints(timeout)

    def _read(self):
        line = b""
        while self.open:
            try:
                line += self.ser.read_until(b"\n")
            except Exception as e:
                if self.open:
                    self.error = e
                return
            if line.endswith(b"\n"):
                self.received(line.decode(errors="replace").strip())
                line = b""

    def send(self, cmd):
        if self.error:
            raise ArmError(f"Lost the USB connection: {self.error}")
        try:
            self.ser.write((json.dumps(cmd, separators=(",", ":")) + "\n").encode())
        except OSError as e:
            raise ArmError(f"Lost the USB connection: {e}") from e

    def close(self):
        self.open = False
        self.reader.join(timeout=1)
        self.ser.close()


class HttpLink(Link):
    """The arm's WiFi network."""

    no_reply = ("The arm didn't report its position over WiFi. Some firmware versions can't do this; "
                "use the USB cable instead.")

    def __init__(self, ip):
        super().__init__()
        self.url = f"http://{ip}/js?json="
        # Talk to the arm directly even if this computer has a proxy configured.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def send(self, cmd):
        text = json.dumps(cmd, separators=(",", ":"))
        try:
            with self.opener.open(self.url + urllib.parse.quote(text, safe=""), timeout=1) as reply:
                self.received(reply.read().decode(errors="replace"))
        except (OSError, http.client.HTTPException) as e:
            raise ArmError(f"Couldn't reach the arm over WiFi: {e}") from e


def find_port():
    """The serial port of the arm's USB chip (a Silicon Labs CP210x)."""
    from serial.tools import list_ports
    ports = [p.device for p in list_ports.comports() if p.vid == 0x10C4]
    if not ports:
        raise ArmError("No arm found on USB. Check the cable, or give the port with --serial.")
    if len(ports) > 1:
        raise ArmError("Found more than one possible arm. Choose one with --serial: " + ", ".join(ports))
    return ports[0]
