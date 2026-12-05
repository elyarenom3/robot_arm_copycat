"""Draws on paper with a pen held in the jaws, gripper pointing straight down.

Friction and weight make every joint stop short of where it's sent, by an amount that depends on
which way it's moving. The arm reports where its joints really are, so the plotter learns that
amount for both directions and aims ahead by it.

On the paper, the pen's drag adds to that, mostly for the base. So there the plotter learns a second
amount, and waits for the pen whenever it hangs back.

Points are (x, y, z) of the gripper in mm: x away from the base, y to the arm's left, z up.
"""

import math
import time
from collections import deque

import numpy as np

from . import config as cfg
from .follower import clamp, lowest_point
from .kinematics import points, solve
from .link import ArmError, joints_cmd, strength_cmd

PERIOD = 0.04
STEPS = 4096 / (2 * math.pi)    # motor steps in a radian
TURN = 0.001        # a joint has changed direction once it's this far back (radians)
READY = (sum(cfg.PAPER_X) / 2, 0.0, 15.0)   # above the middle of the paper, with room to put a pen in
DOWN = math.pi / 2
ALL = (0, 1, 2, 3, 4)


def pace(path, speed, accel=100.0, bend=None):
    """Points along path, one per PERIOD: smooth starts and stops, and stopping at sharp corners. Given bend,
    the most sideways acceleration in mm/s², it slows for tight curves too, as a car does."""
    path = np.array(path, float)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    path = path[np.append(True, steps > 1e-6)]
    steps = steps[steps > 1e-6]
    if len(steps) == 0:
        return path
    along = np.append(0, np.cumsum(steps))
    way = np.diff(path, axis=0) / steps[:, None]
    sharp = np.sum(way[1:] * way[:-1], axis=1) < 0.6
    at = np.concatenate(([0], along[1:-1][sharp], [along[-1]]))     # where it must stop...
    most = np.zeros(len(at))                                        # ...or slow down to this
    if bend and len(path) > 2:
        # How much the path turns over 3 mm around each point, so that a little shake doesn't count.
        here = along[1:-1]
        a, b, c = (np.array([np.interp(here + d, along, path[:, k]) for k in range(path.shape[1])]).T
                   for d in (-1.5, 0.0, 1.5))
        u, v = b - a, c - b
        cos = np.sum(u * v, axis=1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-9)
        curve = np.arccos(np.clip(cos, -1, 1)) / 1.5               # 1 / radius
        tight = curve > bend / speed ** 2
        at = np.concatenate((at, here[tight]))
        most = np.concatenate((most, np.sqrt(bend / curve[tight])))
    out, s = [path[0]], 0.0
    while s < along[-1]:
        fastest = math.sqrt(np.min(most ** 2 + 2 * accel * np.abs(at - s)))
        s += clamp(fastest, 4.0, speed) * PERIOD
        out.append([np.interp(min(s, along[-1]), along, path[:, k]) for k in range(path.shape[1])])
    return np.array(out)


def off_segment(point, a, b=None):
    """How far a point is from the straight line between a and b."""
    if b is None:
        return math.dist(point, a)
    ab, ap = b - a, np.asarray(point) - a
    t = clamp(float(np.dot(ap, ab)) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0)
    return math.dist(point, a + t * ab)


class Plotter:
    """Every movement is a generator that does one small step at a time, so the window stays alive."""

    def __init__(self, link):
        self.link = link
        self.target = list(link.read_joints())
        self.grip = self.target[5]
        self.lag = [[0.0, 0.0] for _ in range(5)]   # learned for each joint, moving down and up
        self.way = [0] * 5
        self.turn = self.target[:5]                 # the furthest each joint has gone that way
        self.slew = 0.5                             # how fast the extra push may change (rad/s)
        self.acc = cfg.PEN_ACC
        self.polling = True                         # ask the arm where it is every other step
        # Given a speed, the motors move under their own speed control instead of jumping to each step and
        # sticking. pace is how much faster than needed they may go; 0 means as fast as they can.
        self.pace = 0.0
        self.sent = None
        self.lead = [0.0] * 5                       # what's being added now
        self.history = deque(maxlen=50)
        self.heard = time.monotonic()
        self.ticks = 0
        self.off_since = None
        self.paper = (0.0, 0.0, None)               # height of the gripper when the pen touches: a*x + b*y + c
        self.paper_shift = 0.0                      # how much higher the paper turned out to be
        self.press = cfg.PEN_PRESS
        self.drag = [[0.0, 0.0], [0.0, 0.0]]        # mm to aim ahead on the paper: x and y, each moving down and up
        self.down = False                           # the pen is drawing
        self.log = []
        self.next = time.monotonic()

    # ---- moving

    def joints(self, x, y, z):
        # Turning the jaws with the base keeps them pointing the same way, so a pen that isn't
        # exactly in the middle of them still draws the right shape.
        turn = math.atan2(y, x)
        return solve({"base": turn, "r": math.hypot(x, y), "z": z, "tilt": DOWN, "roll": turn, "grip": self.grip},
                     floor=cfg.JAW_FLOOR)

    def position(self):
        """Where the gripper really is, from the arm's last report."""
        q = self.link.joints
        r, z = points(q)[2]
        return r * math.cos(q[0]), r * math.sin(q[0]), z

    def step(self, joints, learn=()):
        now = time.monotonic()
        if now - self.next > 0.5:       # starting again after a rest, so old reports mean nothing
            self.heard, self.off_since = now, None
            self.history.clear()
        for i in range(5):
            change = (joints[i] - self.turn[i]) * (1 if self.way[i] else -1)
            if change < -TURN:
                self.way[i] = 1 - self.way[i]
            if change > 0 or change < -TURN:
                self.turn[i] = joints[i]
            self.lead[i] += clamp(self.lag[i][self.way[i]] - self.lead[i], -self.slew * PERIOD, self.slew * PERIOD)
        self.target = list(joints)
        self.history.append((now, self.target, list(self.way)))
        sent = [q + d for q, d in zip(joints, self.lead + [0.0])]
        spd = 0
        if self.pace and self.sent:
            fastest = max(abs(a - b) for a, b in zip(sent, self.sent)) / PERIOD
            spd = min(3000, max(20, round(fastest * STEPS * self.pace)))
        self.sent = sent
        self.link.send(joints_cmd(sent, self.acc, spd))
        self.log.append([round(v, 4) for v in (now, *joints, *sent, self.link.joints_time, *self.link.joints, spd)])
        self.ticks += 1
        if self.polling:
            if self.ticks % max(1, round(0.08 / PERIOD)) == 0:      # it can only answer about this often
                self.link.poll()
            self.link.check()
            self.learn(now, learn)
        else:
            self.heard = now        # so that it doesn't think the arm stopped answering
        self.next = max(self.next + PERIOD, now)
        time.sleep(max(0.0, self.next - time.monotonic()))

    def learn(self, now, which):
        if self.link.joints_time <= self.heard:
            if now - self.heard > 2:
                raise ArmError("The arm stopped answering.")
            return
        self.heard = self.link.joints_time
        seen = self.heard - cfg.REPORT_DELAY
        past = [h for h in self.history if h[0] <= seen]
        if len(past) < 6:
            return
        _, wanted, way = past[-1]
        errors = [a - b for a, b in zip(wanted[:5], self.link.joints[:5])]
        if max(map(abs, errors)) < 0.2:
            self.off_since = None
        elif self.off_since is None:
            self.off_since = now
        elif now - self.off_since > 0.5:
            self.target[:5] = self.link.joints[:5]
            self.link.send(joints_cmd(self.target))         # stop pushing, but keep hold of the pen
            self.off_since = None
            self.history.clear()
            raise ArmError("The arm seems blocked, so it stopped.")
        for i in which:
            if all(h[2][i] == way[i] for h in past[-6:]):   # only while it keeps moving the same way
                lag = self.lag[i][way[i]] + 0.2 * errors[i]
                self.lag[i][way[i]] = clamp(lag, -cfg.SAG_LIMIT, cfg.SAG_LIMIT)

    def along(self, path, speed, learn=ALL, accel=100.0):
        """Move through a list of points. Nothing moves unless all of them can be reached."""
        steps = [self.joints(*p) for p in pace(path, speed, accel)]
        if None in steps:
            raise ArmError("That's out of the arm's reach.")
        if max(abs(a - b) for a, b in zip(steps[0], self.target)) > 0.1:
            raise ArmError("The arm isn't where it should be. Press P to set it up again.")
        for joints in steps:
            self.step(joints, learn)
            yield

    def to(self, x, y, z, speed=None, learn=ALL, accel=None):
        """Straight line from wherever the last move ended, at travel speed unless told. Near the paper, use
        learn=(): otherwise the arm takes the paper for friction and learns to push harder."""
        if accel is None:
            accel = cfg.TRAVEL_ACCEL if speed is None else cfg.PEN_ACCEL
        yield from self.along([self.end(), (x, y, z)], speed or cfg.TRAVEL_SPEED, learn, accel)

    def end(self):
        r, z = points(self.target)[2]
        return r * math.cos(self.target[0]), r * math.sin(self.target[0]), z

    def get_ready(self):
        """From any pose to above the middle of the paper, moving all joints together."""
        now = self.link.read_joints()
        if max(abs(a - b) for a, b in zip(now[:5], self.target)) > 0.15:    # moved or restarted since last time
            self.target[:5] = now[:5]
        for strength in (24, cfg.BASE_STRENGTH):
            self.link.send(strength_cmd(1, strength))
            yield from self.hold(0.2)
        start, goal = list(self.target), self.joints(*READY)
        path = [[a + (b - a) * f * f * (3 - 2 * f) for a, b in zip(start, goal)] for f in np.linspace(0, 1, 30)]
        if min(map(lowest_point, path)) < min(lowest_point(start), cfg.JAW_FLOOR) - 5:
            raise ArmError("Can't get into position safely from here. Run python check.py move first.")
        count = max(2, int(1.5 * max(abs(a - b) for a, b in zip(start, goal)) / (cfg.HOME_SPEED * PERIOD)))
        for k in range(1, count + 1):
            f = k / count
            self.step([a + (b - a) * f * f * (3 - 2 * f) for a, b in zip(start, goal)])
            yield

    def hold(self, seconds):
        for _ in range(round(seconds / PERIOD)):
            self.step(self.target)
            yield

    def jaws(self, goal):
        """Open or close slowly. When closing, stop once something is held firmly."""
        closing = goal > self.grip
        while self.grip != goal:
            self.grip += clamp(goal - self.grip, -0.6 * PERIOD, 0.6 * PERIOD)
            self.step(self.target[:5] + [self.grip])
            yield
            if closing and self.grip - self.link.joints[5] > cfg.PEN_HOLD:
                return

    # ---- drawing

    def set_paper(self, touches):
        """touches: three positions where the pen just touches the paper."""
        a = np.array([[x, y, 1] for x, y, _ in touches])
        self.paper = tuple(np.linalg.solve(a, [z for _, _, z in touches]))
        self.paper_shift = 0.0
        corners = [(x, y) for x in cfg.PAPER_X for y in cfg.PAPER_Y]
        spare = min(self.height(x, y, -cfg.MAX_PRESS) for x, y in corners) - cfg.JAW_FLOOR
        if spare < 0:
            raise ArmError("The pen is too far into the jaws. Press P and let it stick out more.")
        above = [d for d in range(6) if all(self.joints(x, y, self.height(x, y, cfg.PEN_LIFT + d)) for x, y in corners)]
        if not above:
            raise ArmError("The pen sticks out too far. Press P and push it further into the jaws.")
        self.shifts = (-min(5, spare), above[-1])       # how far the paper may turn out lower or higher

    def height(self, x, y, above):
        a, b, c = self.paper
        return a * x + b * y + c + self.paper_shift + above

    def practice(self):
        """Circles in the air, both ways round, to learn how much each joint lags."""
        x, y, _ = READY
        laps = np.linspace(0, 2 * math.pi * 1.5, 120)
        for turn in (1, -1):
            ring = [(x + 30 * math.cos(turn * a), y + 30 * math.sin(turn * a)) for a in laps]
            path = [(px, py, self.height(px, py, cfg.PEN_LIFT)) for px, py in ring]
            yield from self.to(*path[0][:2], self.height(*path[0][:2], cfg.PEN_LIFT))
            yield from self.along(path, cfg.PEN_SPEED * 1.5)

    def lift(self):
        x, y, z = self.end()
        if z < self.height(x, y, cfg.PEN_LIFT):
            yield from self.to(x, y, self.height(x, y, cfg.PEN_LIFT))

    def draw(self, line):
        """Draw one line, a list of (x, y) on the paper, then lift the pen."""
        x, y = line[0]
        # A run-up in the air, so that the joints already push the right way when the pen lands.
        ahead = next((q for q in line if math.dist(q, line[0]) > 3), line[-1])
        before_x = clamp(2 * x - ahead[0], *cfg.PAPER_X)
        before_y = clamp(2 * y - ahead[1], *cfg.PAPER_Y)
        yield from self.to(before_x, before_y, self.height(before_x, before_y, cfg.PEN_LIFT))
        yield from self.to(x, y, self.height(x, y, cfg.PEN_LIFT), cfg.PEN_SPEED)
        # Down quickly, then only the last few mm slowly, so it lands gently.
        yield from self.to(x, y, self.height(x, y, 3), cfg.PEN_SPEED, accel=cfg.AIR_ACCEL)
        yield from self.to(x, y, self.height(x, y, -self.press), cfg.LAND_SPEED, learn=())
        # The pen stops at the paper, which shows how high it really is. Aim to press half as deep as allowed.
        yield from self.hold(0.25)
        found = self.position()[2] - self.height(x, y, -self.press / 2)
        self.paper_shift = clamp(self.paper_shift + clamp(found / 2, -2, 2), *self.shifts)
        self.down = True
        # Changing the push suddenly jolts the pen, so on the paper it changes slowly.
        self.slew = cfg.PEN_SLEW
        try:
            yield from self.trace(line)
        finally:
            self.down = False
            self.slew = 0.5
        x, y, _ = self.end()
        yield from self.to(x, y, self.height(x, y, cfg.PEN_LIFT), cfg.PEN_SPEED, learn=(), accel=cfg.AIR_ACCEL)

    def trace(self, line):
        """Follow a line with the pen on the paper."""
        path = pace([(x, y, self.height(x, y, -self.press)) for x, y in line], cfg.PEN_SPEED, cfg.PEN_ACCEL, cfg.PEN_BEND)
        if None in [self.joints(*p) for p in path]:
            raise ArmError("That's out of the arm's reach.")
        ahead = next((q for q in line if math.dist(q, line[0]) > 1.5), line[-1])
        way = [int(ahead[k] > line[0][k]) for k in (0, 1)]
        turn = list(path[0][:2])            # the furthest the line has gone that way
        aim = np.zeros(2)                   # what's being added now
        past = deque(maxlen=50)
        heard, off = self.link.joints_time, 0.0
        flat = path[:, :2]
        for i, (x, y, z) in enumerate(path):
            for k, v in enumerate((x, y)):
                change = (v - turn[k]) * (1 if way[k] else -1)
                if change < -0.15:
                    way[k] = 1 - way[k]
                if change > 0 or change < -0.15:
                    turn[k] = v
            for _ in range(round(cfg.PEN_WAIT / PERIOD)):
                goal = np.array([self.drag[k][way[k]] for k in (0, 1)])
                aim += np.clip(goal - aim, -cfg.AIM_SLEW * PERIOD, cfg.AIM_SLEW * PERIOD)
                self.step(self.joints(x + aim[0], y + aim[1], z) or self.joints(x, y, z))
                past.append((time.monotonic(), (x, y), tuple(way), i))
                yield
                if self.link.joints_time > heard:
                    heard = self.link.joints_time
                    seen = [p for p in past if p[0] <= heard - cfg.REPORT_DELAY][-3:]
                    if len(seen) == 3:
                        here = self.position()[:2]
                        miss = [a - b for a, b in zip(seen[-1][1], here)]
                        # Up to a step behind is still on the line, so it doesn't stop to wait; the end it must reach.
                        j = seen[-1][3]
                        off = math.hypot(*miss) if i == len(path) - 1 else off_segment(here, *flat[max(0, j - 1):j + 1])
                        for k in (0, 1):
                            if all(p[2][k] == way[k] for p in seen):    # only while it keeps going the same way
                                # Chasing the last half mm would make it stick, jump and wobble.
                                more = 0.15 * (miss[k] - clamp(miss[k], -0.5, 0.5))
                                self.drag[k][way[k]] = clamp(self.drag[k][way[k]] + more, -15, 15)
                if off < cfg.PEN_OFF:
                    break

    def finish(self):
        self.link.send(strength_cmd(1, 16))     # the arm's usual setting
