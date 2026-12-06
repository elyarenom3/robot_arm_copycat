"""The arm moving by itself: picking a marked thing up, and the moves that set that up. Each routine gives
the joint angles to send, one for each of the follower's ticks (Follower.perform runs it), and works out
where things are from what the table camera sees.

Positions are of the jaws' tips (x, y, z, in mm), as in table.py.
"""

import math
import time

import numpy as np

from . import config as cfg
from .follower import lowest_point
from .kinematics import pose_of, solve, tilt_at
from .link import ArmError
from .table import DOWN, SIDE, across_yaw, gripper_frame, reach, roll_for, turned, wrap

LATE = 0.15         # the table camera's pictures show the arm this long ago (seconds)
SETTLE = 0.5        # time for the arm to stop swaying before it looks (seconds)
LOOK = 1.5          # the longest it waits for the table camera to see the gripper's marker (seconds)
MEASURE = 0.5       # how long it watches the gripper's marker at each place it measures from (seconds)
TRIES = 3           # times it lines up before going on anyway
FAR_OFF = 40.0      # if the camera sees the gripper further off than this (mm), something is wrong
UP_CLOSE = 4.0      # close enough up and down (mm): the camera judges height from how big the marker looks, less exactly
TEACH_AT = (230.0, 0.0)     # where it teaches a grip
FLOOR = cfg.PICK_FLOOR - 2 * SIDE   # the arm's own idea of the jaws' tips is off their axis, by up to SIDE


def smooth(f):
    return f * f * (3 - 2 * f)


class Routine:
    """Moves the arm by itself. Iterating it gives the joint angles to send at each tick. Afterwards held says
    whether the jaws have hold of something."""

    title = "MOVING BY ITSELF"

    def __init__(self, start, period, link):
        self.at = list(start)       # the joint angles last sent
        self.period = period
        self.link = link
        self.message = ""
        self.held = False
        self.off = None             # how far off the table camera last saw the gripper (mm)

    def __iter__(self):
        return self.steps()

    def steps(self):
        yield from ()

    def go(self, goal, speed=None):
        """To goal (joint angles), starting and stopping smoothly. The gripper's pose changes evenly where it
        can, so it turns without dipping; otherwise the joints glide there together."""
        speed = speed or cfg.PICK_SPEED
        start, end = pose_of(self.at), pose_of(goal)
        far = max(abs(a - b) for a, b in zip(self.at[:5], goal[:5]))
        count = max(1, math.ceil(max(1.5 * far / speed, abs(goal[5] - self.at[5]) / cfg.JAW_SPEED) / self.period))
        path = [solve({k: start[k] + (end[k] - start[k]) * smooth(i / count) for k in end}, floor=FLOOR)
                for i in range(1, count + 1)]
        if None in path:
            path = [[a + (b - a) * smooth(i / count) for a, b in zip(self.at, goal)] for i in range(1, count + 1)]
            if min(map(lowest_point, path)) < min(lowest_point(self.at), lowest_point(goal)) - 10:
                raise ArmError("Can't get there safely from here. Move the arm up, then try again.")
        for joints in path:
            self.at = joints
            yield joints

    def straight(self, start, end, tilt, roll, grip, speed=None):
        """The jaws' tips in a straight line, starting and stopping smoothly."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        speed = speed or cfg.PICK_DOWN
        count = max(1, math.ceil(1.5 * np.linalg.norm(end - start) / speed / self.period))
        path = [reach(*(start + (end - start) * smooth(k / count)), tilt, roll, grip) for k in range(1, count + 1)]
        if None in path:
            raise ArmError("That's out of the arm's reach.")
        for joints in path:
            self.at = joints
            yield joints

    def hold(self, seconds):
        for _ in range(max(1, round(seconds / self.period))):
            yield self.at

    def look(self, table, cal):
        """Hold still and measure how far the gripper is from where it was sent (mm: x, y, z), as the table
        camera sees its marker. None if it can't see it."""
        since = time.monotonic() + LATE
        while time.monotonic() < since + LOOK and table.gripper_since(since)[1] < 8:
            yield self.at
        corners, count = table.gripper_since(since)
        return cal.gripper_off(self.at, corners) if count >= 3 else None

    def line_up(self, table, cal, where, fix, tilt, roll, grip):
        """Move until the table camera sees the jaws' tips at where, and return what has to be added to where to
        send them there. Goes by the arm alone if the camera can't see the gripper's marker."""
        for _ in range(TRIES):
            yield from self.hold(SETTLE)
            off = yield from self.look(table, cal)      # from where they were sent: where + fix
            if off is None:
                self.message = "can't see the gripper's marker, so going by the arm alone"
                return fix
            if np.linalg.norm(off) > FAR_OFF:
                raise ArmError(f"The table camera sees the gripper {np.linalg.norm(off):.0f} mm from where the arm "
                               "says it is. If the camera or its marker moved, run python check.py table again.")
            self.off = fix + off                        # from where
            self.message = f"lining up: {np.linalg.norm(self.off[:2]):.1f} mm off"
            if np.linalg.norm(self.off[:2]) < cfg.PICK_CLOSE and abs(self.off[2]) < UP_CLOSE:
                return fix
            fix = -off
            joints = reach(*(np.asarray(where) + fix), tilt, roll, grip)
            if joints is None:
                raise ArmError("That's out of the arm's reach.")
            yield from self.go(joints, cfg.PICK_SPEED / 2)
        return fix


def plan(cal, thing):
    """Where the jaws' tips go to grip a thing, and how far to turn the jaws: as taught, or else straight down
    onto its marker. Of the two ways round the jaws can grip it, the one they turn less for."""
    dx, dy, dz, dyaw = cal.grip or (0.0, 0.0, -cfg.PICK_DEPTH, 0.0)
    ways = []
    for flip in (0.0, math.pi):
        yaw = thing.yaw + flip
        x, y, _ = np.array([thing.x, thing.y, 0.0]) + turned(yaw) @ [dx, dy, 0.0]
        roll = roll_for(math.atan2(y, x), yaw + dyaw, cal.turn)
        ways.append((abs(roll), (x, y, max(thing.z + dz, cfg.PICK_FLOOR)), roll))
    _, where, roll = min(ways)
    return np.array(where), roll


def nearest(things, joints, cal):
    """The thing nearest the jaws' tips, sideways."""
    tips, _ = gripper_frame(joints, cal.turn)
    return min(things, key=lambda t: math.hypot(t.x - tips[0], t.y - tips[1]), default=None)


def ready_to_follow(joints):
    """A pose near these joint angles from which following your hand can carry on: in its reach, at its tilt."""
    pose = pose_of(joints)
    z = max(pose["z"], cfg.HEIGHT[0] + 20)
    return {**pose, "r": min(max(pose["r"], cfg.REACH[0]), cfg.REACH[1]), "z": z, "tilt": tilt_at(z),
            "roll": max(-cfg.ROLL_LIMIT, min(cfg.ROLL_LIMIT, pose["roll"]))}


class Pick(Routine):
    """Picks up a marked thing: lines up over it, as the table camera sees the gripper, goes down, closes
    the jaws, lifts it, and leaves the arm where following your hand can carry on."""

    def __init__(self, start, period, link, table, cal, thing):
        super().__init__(start, period, link)
        self.table, self.cal, self.thing = table, cal, thing
        self.title = f"PICKING UP #{thing.id}"

    def steps(self):
        target, roll = plan(self.cal, self.thing)
        near, above = target + [0, 0, cfg.PICK_NEAR], target + [0, 0, cfg.PICK_ABOVE]
        opened = cfg.PICK_OPEN
        if any(reach(*p, DOWN, roll, opened) is None for p in (target, near, above)):
            raise ArmError(f"#{self.thing.id} is out of the arm's reach.")
        self.message = "going over it"
        yield from self.go(reach(*above, DOWN, roll, opened))
        fix = yield from self.line_up(self.table, self.cal, above, np.zeros(3), DOWN, roll, opened)
        self.message = "going down" + (f", lined up within {np.linalg.norm(self.off[:2]):.1f} mm"
                                       if self.off is not None else "")
        yield from self.straight(above + fix, near + fix, DOWN, roll, opened)
        fix = yield from self.line_up(self.table, self.cal, near, fix, DOWN, roll, opened)
        yield from self.straight(near + fix, target + fix, DOWN, roll, opened)
        self.message = "gripping"
        self.held = yield from self.close()
        self.message = "lifting it" if self.held else "missed it"
        lifted = target + fix + [0, 0, max(cfg.PICK_ABOVE, cfg.HEIGHT[0] + 20 - target[2])]
        yield from self.straight(target + fix, lifted, DOWN, roll, self.at[5])
        ready = solve(ready_to_follow(self.at))
        if ready:
            yield from self.go(ready)
        if not self.held:
            raise ArmError(f"The jaws closed without getting hold of #{self.thing.id}.")

    def close(self):
        """Close the jaws on it, and say whether they got hold of it: they stop short when they do."""
        grip = self.at[5]
        while grip < cfg.GRIP_SQUEEZE:
            grip = min(cfg.GRIP_SQUEEZE, grip + cfg.JAW_SPEED * self.period)
            self.at = self.at[:5] + [grip]
            yield self.at
        yield from self.hold(0.6)
        return self.link.joints[5] < cfg.GRIP_CLOSED - 0.1


def survey_places():
    """Where the arm takes the gripper's marker to measure where the table camera is: jaws' tips (x, y, z),
    tilt and roll. In an order that keeps each move short."""
    places = []
    for i, z in enumerate((-90.0, -30.0)):
        for j, base in enumerate(np.linspace(-0.6, 0.6, 5)[:: 1 if i % 2 == 0 else -1]):
            for k, r in enumerate((160.0, 230.0, 300.0)[:: 1 if j % 2 == 0 else -1]):
                tilt = DOWN - (0.3 if (j + k) % 2 else 0.0)
                roll = base + (-0.4, 0.0, 0.4)[(i + j + k) % 3]
                places.append((r * math.cos(base), r * math.sin(base), z, tilt, roll))
    return places


class Survey(Routine):
    """Takes the gripper's marker to each of survey_places and records where the table camera sees it, with
    the joint angles the arm reports, in samples."""

    title = "MEASURING WHERE THE TABLE CAMERA IS"

    def __init__(self, start, period, link, table, places=None):
        super().__init__(start, period, link)
        self.table = table
        self.places = survey_places() if places is None else places
        self.samples = []
        self.missed = 0

    def steps(self):
        start = list(self.at)
        grip = cfg.GRIP_CLOSED
        for n, (x, y, z, tilt, roll) in enumerate(self.places, 1):
            joints = reach(x, y, z, tilt, roll, grip)
            if joints is None:
                continue
            self.message = f"place {n} of {len(self.places)}"
            yield from self.go(joints)
            yield from self.hold(SETTLE)
            since = time.monotonic() + LATE
            yield from self.hold(LATE + MEASURE)
            corners, count = self.table.gripper_since(since)
            if count >= 3:
                self.samples.append((list(self.link.joints), corners))
            else:
                self.missed += 1
        self.message = "going back"
        yield from self.go(start)


class Teach(Routine):
    """Shows it how the jaws should grip a thing: it holds the jaws open, low down, while you put a thing with a
    marker between them where they should close on it, and set ready. Then it moves out of the way, looks
    where the thing is, and puts in grip: where the jaws' tips were, from the thing's marker."""

    title = "TEACHING A GRIP"

    def __init__(self, start, period, link, table, cal):
        super().__init__(start, period, link)
        self.table, self.cal = table, cal
        self.ready = False          # set once the thing is in place
        self.waiting = False        # for that
        self.grip = None

    def steps(self):
        start = list(self.at)
        x, y = TEACH_AT
        roll = 0.0
        spot = np.array([x, y, cfg.PICK_FLOOR + 10])
        above = spot + [0, 0, cfg.PICK_ABOVE]
        self.message = "getting into place"
        yield from self.go(reach(*above, DOWN, roll, cfg.PICK_OPEN))
        fix = yield from self.line_up(self.table, self.cal, above, np.zeros(3), DOWN, roll, cfg.PICK_OPEN)
        yield from self.straight(above + fix, spot + fix, DOWN, roll, cfg.PICK_OPEN)
        fix = yield from self.line_up(self.table, self.cal, spot, fix, DOWN, roll, cfg.PICK_OPEN)
        off = yield from self.look(self.table, self.cal)
        tips = spot + fix + (off if off is not None else 0.0)       # where they really are
        jaws = across_yaw(self.at[0], self.at[4], self.cal.turn)
        self.message = "put a thing between the jaws where they should grip it, then press SPACE"
        self.waiting = True
        while not self.ready:
            yield self.at
        self.waiting = False
        self.message = "moving out of the way to look at it"
        yield from self.straight(spot + fix, above + fix + [0, 0, 40], DOWN, roll, cfg.PICK_OPEN)
        away = reach(*(above + [0, 0, 40]), DOWN, roll, cfg.PICK_OPEN)
        away[0] += 0.7
        yield from self.go(away)
        since = time.monotonic() + LATE
        yield from self.hold(LATE + 1.0)
        things = self.table.things(time.monotonic(), since)
        thing = min(things, key=lambda t: math.hypot(t.x - tips[0], t.y - tips[1]), default=None)
        if thing is None or math.hypot(thing.x - tips[0], thing.y - tips[1]) > 60:
            self.message = "couldn't see a marked thing where the jaws were"
        else:
            dx, dy, _ = turned(-thing.yaw) @ (tips - [thing.x, thing.y, thing.z])
            self.grip = [float(dx), float(dy), float(tips[2] - thing.z), float(wrap(jaws - thing.yaw))]
            self.message = (f"the jaws' tips were {math.hypot(dx, dy):.0f} mm from the middle of #{thing.id}'s "
                            f"marker and {thing.z - tips[2]:.0f} mm below it")
        yield from self.go(start)
