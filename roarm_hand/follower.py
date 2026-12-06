"""Moves the arm smoothly toward a target that keeps changing."""

import math
import threading
import time
from collections import deque

from . import config as cfg
from .kinematics import HOME, points, pose_of, solve, tilt_at
from .link import ArmError, grip_cmd, joints_cmd, light_cmd, strength_cmd

PAUSED, FOLLOWING, HOMING, ROUTINE = "paused", "following", "going home", "moving by itself"
JOINT_NAMES = ("base", "shoulder", "elbow", "wrist", "jaws' turning")
MOVING = ("base", "r", "z", "roll")     # what follows the hand's own speed as well as where it is
LIMITS = {"base": (-cfg.BASE, cfg.BASE), "r": cfg.REACH, "z": cfg.HEIGHT, "roll": (-cfg.ROLL_LIMIT, cfg.ROLL_LIMIT)}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def deg(q):
    return f"{math.degrees(q):.0f}°"


def lowest_point(joints):
    return min(z for _, z in points(joints))


class Motion:
    """The arm's pose, moved step by step with limited speed and acceleration.

    "tilt" here is relative to the usual tilt for the current height, so the gripper keeps
    tilting naturally as it goes up and down.
    """

    def __init__(self, joints, speed=1.0):
        self.pose = pose_of(joints)
        self.pose["tilt"] -= tilt_at(self.pose["z"])
        self.velocity = dict.fromkeys(self.pose, 0.0)
        self.last = list(joints)
        self.speed = speed

    def joints(self, pose=None):
        pose = pose or self.pose
        return solve({**pose, "tilt": pose["tilt"] + tilt_at(pose["z"])})

    def step(self, target, dt, ahead=None):
        """Move one step toward target (any of the pose's values) and return the joint angles.
        ahead: how fast the target itself is moving, for any of them."""
        new = dict(self.pose)
        ahead = ahead or {}
        for k, top in cfg.SPEED.items():
            if k != "grip":
                top *= self.speed
            error = target.get(k, self.pose[k]) - self.pose[k]
            change = top / cfg.RAMP * dt
            # Slow down in time to stop on the target, at the speed it's moving itself.
            catch_up = min(abs(error) * cfg.GAIN, math.sqrt(2 * top / cfg.RAMP * abs(error)))
            wanted = clamp(ahead.get(k, 0.0) + math.copysign(catch_up, error), -top, top)
            self.velocity[k] += clamp(wanted - self.velocity[k], -change, change)
            new[k] += self.velocity[k] * dt
        # At the edge of what the arm can reach, keep whichever movements still work.
        for hold in ((), ("tilt",), ("r",), ("z",), ("r", "tilt"), ("z", "tilt"), ("r", "z"), ("r", "z", "tilt")):
            trial = {**new, **{k: self.pose[k] for k in hold}}
            joints = self.joints(trial)
            if joints:
                for k in hold:
                    self.velocity[k] = 0.0
                return self.accept(trial, joints, cfg.JOINT_SPEED * self.speed * dt)
        return None

    def accept(self, new, joints, limit):
        """Take the step, shortened if a joint would have to move too fast (the elbow does when
        the arm is nearly straight)."""
        f = 1.0
        while (biggest := max(abs(a - b) for a, b in zip(joints[:5], self.last[:5]))) > limit:
            f *= 0.9 * limit / biggest
            if f < 0.01:
                return None
            part = {k: v + (new[k] - v) * f for k, v in self.pose.items()}
            part["grip"] = new["grip"]
            joints = self.joints(part)
            if not joints:
                return None
        if f < 1:
            new = part
            for k in self.velocity:
                if k != "grip":
                    self.velocity[k] *= f
        self.pose, self.last = new, joints
        return joints


class Follower(threading.Thread):
    """Background thread that owns the arm. Call set_target() for every frame with a hand in it."""

    def __init__(self, link, speed=1.0, gripper_only=False, hz=25):
        super().__init__(daemon=True)
        self.link = link
        self.speed = speed
        self.gripper_only = gripper_only
        self.period = 1 / hz
        self.lock = threading.Lock()
        self.state = PAUSED
        self.request = None
        self.message = ""
        self.target = {}
        self.target_time = 0.0
        self.offsets = {"tilt": 0.0, "roll": 0.0}   # added with the keys
        self.motion = None
        self.after_home = PAUSED
        self.sent = None            # where the joints were last sent, without the correction for sag
        self.out = None             # and with it
        self.trim = [0.0] * 5       # the correction
        self.way = [0] * 5          # which way each joint is being corrected; None once it's done
        self.still = 0              # reports in a row with the arm holding still
        self.was = None
        self.light = self.light_now = False
        self.blocked_since = None
        self.history = deque(maxlen=round(hz))     # (when, joints) sent in the last second
        self.anchor = None          # added to the hand's position to give the gripper's (mm: forward, left, up)
        self.make, self.routine, self.steps, self.after = None, None, None, PAUSED    # see perform
        self.holding = False        # it picked something up: the jaws stay shut until your hand makes a fist
        self.seen, self.seen_time = {}, None    # the last target, and when it was set
        self.ahead = dict.fromkeys(MOVING, 0.0)     # how fast the target is moving
        self.strong = False
        self.next_poll = 0.0
        self.running = True

    # ---- called from the main thread

    def set_target(self, target):
        with self.lock:
            self.target, self.target_time = dict(target), time.monotonic()

    def nudge(self, key, amount, limit):
        with self.lock:
            self.offsets[key] = clamp(self.offsets[key] + amount, -limit, limit)

    def ask(self, state):
        """Switch to PAUSED, FOLLOWING or HOMING. The newest request always wins."""
        with self.lock:
            self.request = state

    def perform(self, make, then=PAUSED):
        """Move by itself: make(start, period) gives a routine (see pick.py) for the joint angles it starts from
        and the time between ticks. Afterwards go on as then: FOLLOWING or PAUSED."""
        with self.lock:
            self.make, self.after = make, then
            self.request = ROUTINE

    def toggle(self):
        self.ask(FOLLOWING if (self.request or self.state) == PAUSED else PAUSED)

    def toggle_light(self):
        self.light = not self.light

    def stop(self):
        self.running = False
        self.join(timeout=3)

    # ---- background thread

    def run(self):
        last = time.monotonic()
        while self.running:
            now = time.monotonic()
            try:
                self.tick(now, min(now - last, 0.1))
            except ArmError as e:
                self.fail(str(e))
            last = now
            time.sleep(max(0.0, self.period - (time.monotonic() - now)))
        self.release()

    def release(self):
        """Torch off and the motors back to how the arm starts."""
        try:
            if self.light_now:
                self.link.send(light_cmd(False))
            if self.strong:
                for joint in range(1, 6):
                    self.link.send(strength_cmd(joint, 16))
                self.strong = False
        except ArmError:
            pass

    def fail(self, message):
        self.state, self.message = PAUSED, message
        print(f"[arm] {message}")

    def tick(self, now, dt):
        if self.light != self.light_now:
            self.light_now = self.light
            self.link.send(light_cmd(self.light))
        with self.lock:
            request, self.request = self.request, None
        if request == PAUSED:
            self.state = PAUSED
        elif request:
            self.begin(request)
            return
        if self.state == PAUSED:
            return
        if self.state == HOMING:
            self.home_step(dt)
        elif self.state == ROUTINE:
            self.routine_step()
        else:
            self.follow_step(now, dt)
        self.check_blocked(now)

    def begin(self, request):
        """Start from where the arm really is, so it never jumps."""
        measured = self.link.read_joints()
        start = measured
        if self.sent and max(abs(a - b) for a, b in zip(self.sent[:5], measured[:5])) < 0.15:
            start = self.sent       # the arm sags slightly; starting from its sagged pose would add up
        self.message, self.blocked_since = "", None
        self.motion = Motion(start, self.speed)
        self.anchor = None
        if self.gripper_only:
            if request == FOLLOWING:
                self.state = FOLLOWING
            return
        if not self.strong:
            for joint in range(1, 6):
                self.link.send(strength_cmd(joint, cfg.STRENGTH))
            self.strong = True
        if request == ROUTINE:
            self.routine = self.make(start, self.period)
            self.steps = iter(self.routine)
            self.state = ROUTINE
            return
        solved = self.motion.joints()
        usable = solved and max(abs(a - b) for a, b in zip(solved[:5], start[:5])) < 0.02
        if request == HOMING or not usable:
            self.after_home = request
            self.home_from = list(start)
            self.home_progress = 0.0
            lowest = min(lowest_point(self.blend(i / 20)) for i in range(21))
            if lowest < min(lowest_point(start), cfg.HEIGHT[0]) - 10:
                raise ArmError("Can't move home safely from here. Lift the arm up, then try again.")
            self.state = HOMING
        else:
            self.state = FOLLOWING

    def blend(self, f):
        f = f * f * (3 - 2 * f)
        goal = HOME[:5] + [self.home_from[5]]   # leave the gripper as it is, it may be holding something
        return [a + (b - a) * f for a, b in zip(self.home_from, goal)]

    def home_step(self, dt):
        distance = max(abs(a - b) for a, b in zip(self.home_from[:5], HOME[:5]))
        # The blend's fastest moment is 1.5 times its average speed.
        self.home_progress += dt * cfg.HOME_SPEED * self.speed / max(1.5 * distance, 0.01)
        joints = self.blend(min(1.0, self.home_progress))
        self.send(joints)
        if self.home_progress >= 1.0:
            self.motion = Motion(joints, self.speed)
            self.anchor = None
            self.state = self.after_home if self.after_home == FOLLOWING else PAUSED

    def routine_step(self):
        try:
            joints = next(self.steps)
        except StopIteration:
            self.holding = self.routine.held
            if self.after == FOLLOWING:
                self.begin(FOLLOWING)
            else:
                self.state = PAUSED
            return
        self.send(joints)

    def follow_step(self, now, dt):
        with self.lock:
            fresh = now - self.target_time < cfg.TARGET_TIMEOUT
            target = {**self.target, "tilt": self.offsets["tilt"]} if fresh else {}
            stamp = self.target_time
            if "roll" in target:
                target["roll"] = clamp(target["roll"] + self.offsets["roll"], -cfg.ROLL_LIMIT, cfg.ROLL_LIMIT)
        if self.holding and "grip" in target:     # until your hand makes a fist and so takes over
            if target["grip"] >= cfg.GRIP_CLOSED:
                self.holding = False
            else:
                del target["grip"]
        if self.gripper_only:
            target = {k: v for k, v in target.items() if k == "grip"}
        if "hand" in target:
            target.update(self.place(*target.pop("hand")))
        self.lead(target, stamp, now)
        joints = self.motion.step(target, dt, self.ahead)
        if self.gripper_only:
            joints = (self.sent or self.link.joints)[:5] + [self.motion.pose["grip"]]
        if joints:
            self.send(joints)

    def place(self, forward, left, up):
        """Where the gripper should be for a hand position: as far from where it was when following began
        as the hand is from where it was then. Past the edge of where the gripper may go, it waits at the
        edge, and comes back as soon as the hand does."""
        if self.anchor is None:
            p = self.motion.pose
            self.anchor = (p["r"] * math.cos(p["base"]) - forward, p["r"] * math.sin(p["base"]) - left, p["z"] - up)
        x, y, z = (a + b for a, b in zip(self.anchor, (forward, left, up)))
        base, r, z_in = clamp(math.atan2(y, x), *LIMITS["base"]), clamp(math.hypot(x, y), *cfg.REACH), clamp(z, *cfg.HEIGHT)
        moved = (r * math.cos(base) - x, r * math.sin(base) - y, z_in - z)
        self.anchor = tuple(a + m for a, m in zip(self.anchor, moved))
        return {"base": base, "r": r, "z": z_in}

    def lead(self, target, stamp, now):
        """Work out how fast the target moves, and aim where it will be by the time the arm gets there."""
        if not target:
            self.ahead = dict.fromkeys(MOVING, 0.0)
            return
        if stamp != self.seen_time:
            gap = stamp - self.seen_time if self.seen_time else 1.0
            for k in MOVING:
                speed = (target[k] - self.seen[k]) / gap if k in target and k in self.seen and gap < 0.25 else 0.0
                self.ahead[k] += (speed - self.ahead[k]) * min(1.0, gap / 0.04)
            self.seen, self.seen_time = {k: target[k] for k in MOVING if k in target}, stamp
        for k in MOVING:
            if k in target:
                target[k] = clamp(target[k] + self.ahead[k] * (now - stamp + cfg.LEAD), *LIMITS[k])

    def send(self, joints):
        out = [q + t for q, t in zip(joints, self.trim + [0.0])]
        if self.out and max(abs(a - b) for a, b in zip(out, self.out)) < 0.001:
            return
        self.link.send(grip_cmd(joints[5]) if self.gripper_only else joints_cmd(out))
        self.sent, self.out = list(joints), out
        self.history.append((time.monotonic(), self.sent[:5]))

    def correct_sag(self):
        """Called with each position report. Once the arm has settled, nudge each joint that stopped
        short until it arrives, then leave it alone so it can't rock back and forth."""
        sent, self.was = self.was, list(self.sent)
        if not sent or max(abs(a - b) for a, b in zip(sent[:5], self.sent[:5])) > 0.02:
            self.still, self.way = 0, [0] * 5
            return
        self.still += 1
        if self.still < 2:
            return
        for i in range(5):
            error = sent[i] - self.link.joints[i]       # where it was sent when it made the report
            way = math.copysign(1, error)
            if self.way[i] is None:
                continue
            if abs(error) < cfg.SAG_SLACK or self.way[i] == -way:
                self.way[i] = None
                continue
            self.way[i] = way
            self.trim[i] = clamp(self.trim[i] + 0.4 * error, -cfg.SAG_LIMIT, cfg.SAG_LIMIT)

    def check_blocked(self, now):
        """Pause if the arm isn't getting where it's sent. The gripper is exempt: it stops on objects."""
        if now >= self.next_poll:
            self.next_poll = now + 0.2
            if self.sent and not self.gripper_only and self.link.joints:
                self.correct_sag()      # with the report from last time; the next one takes a moment
            self.link.poll()
        self.link.check()
        if self.gripper_only or not self.sent:
            return
        if now - self.link.joints_time > 2:
            raise ArmError("The arm stopped answering, so it's paused.")
        # Compare where the arm was when it reported with anywhere it was sent a little before then.
        then = self.link.joints_time - cfg.REPORT_DELAY
        recent = [j for t, j in self.history if then - cfg.BLOCKED_LAG <= t <= then]
        earlier = [j for t, j in self.history if t < then - cfg.BLOCKED_LAG][-1:]
        error = min((max(abs(a - b) for a, b in zip(j, self.link.joints[:5])) for j in earlier + recent), default=0.0)
        if error < cfg.BLOCKED_ERROR:
            self.blocked_since = None
        elif self.blocked_since is None:
            self.blocked_since = now
        elif now - self.blocked_since > cfg.BLOCKED_TIME:
            sent, seen = self.sent, list(self.link.joints)
            self.history.clear()
            measured = self.link.read_joints()
            self.link.send(joints_cmd(measured[:5] + [sent[5]]))   # stop pushing
            self.sent = self.out = self.was = None
            self.trim = [0.0] * 5
            i = max(range(5), key=lambda k: abs(sent[k] - seen[k]))
            print(f"[arm] The {JOINT_NAMES[i]} was sent to {deg(sent[i])} but stayed at {deg(seen[i])}. "
                  f"All five, sent: {' '.join(map(deg, sent[:5]))}  reported: {' '.join(map(deg, seen[:5]))}")
            raise ArmError(f"The {JOINT_NAMES[i]} seems blocked, so it's paused. Clear the way, then press SPACE.")
