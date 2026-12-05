"""A pretend arm, for --dry-run and the tests."""

import json
import math
import time

from .kinematics import HOME, pose_of
from .link import JOINT_KEYS, Link

NAMES = ("base", "shoulder", "elbow", "wrist", "roll", "hand")
LIMITS = ((-3.14, 3.14), (-1.57, 1.57), (-0.78, 3.14), (-1.57, 1.57), (-3.14, 3.14), (1.08, 3.14))
MAX_SPEED = 4.0     # rad/s


class FakeArm:
    """Answers the commands we use the way the firmware does, and moves at a limited speed."""

    def __init__(self, joints=HOME):
        self.joints = list(joints)
        self.goal = list(joints)
        self.motors_on = True
        self.light = 0
        self.friction = [0.0] * 6   # how far short of that each joint stops, whichever way it came from
        self.sag = [0.0] * 6    # how far each joint stops from where it's sent
        self.stuck = set()      # joint numbers that refuse to move
        self.commands = []
        self.time = time.monotonic()

    def handle(self, text):
        self.advance()
        cmd = json.loads(text)
        self.commands.append(cmd)
        if cmd["T"] == 102:
            self.goal = [min(hi, max(lo, cmd[n])) for n, (lo, hi) in zip(NAMES, LIMITS)]
        elif cmd["T"] == 106:
            self.goal[5] = min(LIMITS[5][1], max(LIMITS[5][0], cmd["cmd"]))
        elif cmd["T"] == 114:
            self.light = cmd["led"]
        elif cmd["T"] == 105:
            pose = pose_of(self.joints)
            return json.dumps({"T": 1051, "x": pose["r"] * math.cos(pose["base"]),
                               "y": pose["r"] * math.sin(pose["base"]), "z": pose["z"],
                               "torswitchS": int(self.motors_on),
                               **dict(zip(JOINT_KEYS, self.joints))})
        return None

    def advance(self):
        now = time.monotonic()
        step = MAX_SPEED * (now - self.time)
        self.time = now
        for i, goal in enumerate(self.goal):
            error = goal + self.sag[i] - self.joints[i]
            error -= min(self.friction[i], max(-self.friction[i], error))
            if i not in self.stuck:
                self.joints[i] += min(step, max(-step, error))


class SimLink(Link):
    def __init__(self, arm=None):
        super().__init__()
        self.arm = arm or FakeArm()
        self.delay = 0.0        # how long position reports take to arrive
        self.replies = []

    def send(self, cmd):
        reply = self.arm.handle(json.dumps(cmd))
        now = time.monotonic()
        if reply:
            self.replies.append((now + self.delay, reply))
        while self.replies and self.replies[0][0] <= now:
            self.received(self.replies.pop(0)[1])
