"""A pretend arm that sticks and slips like the real one, with a pen that drags on the paper.

With the first version of the plotter it made the same mistakes as a real arm: small letters collapsed
into single lines because the base couldn't drag the pen sideways.
"""

import json
import math
import time

import numpy as np

from roarm_hand.kinematics import points
from roarm_hand.sim import FakeArm

PUSH = 2865.0       # a motor's push for each radian it's off target, at strength 16 (1000 is its most)
SPEED = 213.0       # push needed for each rad/s
NM = np.array([0.003, 0.006, 0.003, 0.003, 0.003, 0.003])      # newton-metres per unit of push


# Fitted to a real arm's log (the base was at strength 32): it matches the reported joints within 0.2-0.6 degrees.
MEASURED = dict(friction=(130, 90, 60, 20, 25, 20), weight=(0, 120, 60, 0, 0, 0))


class StickyArm(FakeArm):
    def __init__(self, paper, friction=(100, 60, 45, 25, 25, 20), grip=0.35, weight=(0, 31, 130, 11, 0, 0)):
        super().__init__()
        self.paper = paper                  # height of the gripper when the pen touches
        self.friction = friction
        self.grip = grip                    # how much the pen drags for how hard it's pressed
        self.weight = weight
        self.strength = [16] * 6
        self.moving = [False] * 6
        self.ink, self.force = [], []

    def handle(self, text):
        cmd = json.loads(text)
        if cmd["T"] == 108:
            self.advance()
            self.strength[cmd["joint"] - 1] = cmd["p"]
        return super().handle(text)

    def advance(self):
        left = time.monotonic() - self.time
        self.time += left
        q = self.joints
        while left > 1e-9:
            dt = min(left, 0.002)
            left -= dt
            elbow, wrist, (r, z) = points(q)
            force = max(0.0, (self.paper - z) * 3)      # newtons
            arm = np.array([0, r, r - elbow[0], r - wrist[0], 0, 0]) / 1000
            side = np.array([r, abs(z), abs(z - elbow[1]), abs(z - wrist[1]), 0, 0]) / 1000
            for i in range(6):
                push = max(-1000, min(1000, PUSH * self.strength[i] / 16 * (self.goal[i] - q[i])))
                push += self.weight[i] - force * arm[i] / NM[i]
                drag = self.friction[i] + self.grip * force * side[i] / NM[i]
                if i in self.stuck or abs(push) <= drag * (1 if self.moving[i] else 1.3):
                    self.moving[i] = False      # it takes more to get a still joint moving
                    continue
                self.moving[i] = True
                q[i] += math.copysign(abs(push) - drag, push) / SPEED * dt
            if force > 0.02:
                self.ink.append((r * math.cos(q[0]), r * math.sin(q[0])))
                self.force.append(force)
