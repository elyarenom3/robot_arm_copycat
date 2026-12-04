"""Moves the arm smoothly toward a target that keeps changing."""

import threading
import time

from . import config as cfg
from .kinematics import HOME, points, pose_of, solve, tilt_at
from .link import ArmError, grip_cmd, joints_cmd

PAUSED, FOLLOWING, HOMING = "paused", "following", "going home"


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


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

    def step(self, target, dt):
        """Move one step toward target (any of the pose's values) and return the joint angles."""
        new = dict(self.pose)
        for k, top in cfg.SPEED.items():
            if k != "grip":
                top *= self.speed
            error = target.get(k, self.pose[k]) - self.pose[k]
            wanted = clamp(error * cfg.GAIN, -top, top)
            change = 2 * top * cfg.GAIN * dt    # reaches top speed in about 0.1 s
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
        self.sent = None            # joint angles last sent
        self.blocked_since = None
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

    def toggle(self):
        self.ask(FOLLOWING if (self.request or self.state) == PAUSED else PAUSED)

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

    def fail(self, message):
        self.state, self.message = PAUSED, message
        print(f"[arm] {message}")

    def tick(self, now, dt):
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
        if self.gripper_only:
            if request == FOLLOWING:
                self.state = FOLLOWING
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
            self.state = self.after_home if self.after_home == FOLLOWING else PAUSED

    def follow_step(self, now, dt):
        with self.lock:
            fresh = now - self.target_time < cfg.TARGET_TIMEOUT
            target = {**self.target, "tilt": self.offsets["tilt"]} if fresh else {}
            if "roll" in target:
                target["roll"] = clamp(target["roll"] + self.offsets["roll"], -cfg.ROLL_LIMIT, cfg.ROLL_LIMIT)
        if self.gripper_only:
            target = {k: v for k, v in target.items() if k == "grip"}
        joints = self.motion.step(target, dt)
        if self.gripper_only:
            joints = (self.sent or self.link.joints)[:5] + [self.motion.pose["grip"]]
        if joints:
            self.send(joints)

    def send(self, joints):
        if self.sent and max(abs(a - b) for a, b in zip(joints, self.sent)) < 0.001:
            return
        self.link.send(grip_cmd(joints[5]) if self.gripper_only else joints_cmd(joints))
        self.sent = list(joints)

    def check_blocked(self, now):
        """Pause if the arm isn't getting where it's sent. The gripper is exempt: it stops on objects."""
        if now >= self.next_poll:
            self.next_poll = now + 0.2
            self.link.poll()
        self.link.check()
        if self.gripper_only or not self.sent:
            return
        if now - self.link.joints_time > 2:
            raise ArmError("The arm stopped answering, so it's paused.")
        error = max(abs(a - b) for a, b in zip(self.sent[:5], self.link.joints[:5]))
        if error < cfg.BLOCKED_ERROR:
            self.blocked_since = None
        elif self.blocked_since is None:
            self.blocked_since = now
        elif now - self.blocked_since > cfg.BLOCKED_TIME:
            measured = self.link.read_joints()
            self.link.send(joints_cmd(measured[:5] + [self.sent[5]]))   # stop pushing
            self.sent = None
            raise ArmError("The arm seems blocked, so it's paused. Clear the way, then press SPACE.")
