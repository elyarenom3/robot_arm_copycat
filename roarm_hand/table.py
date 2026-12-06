"""A camera above the table, looking down at the arm and at printed markers: one on the gripper, and one on
top of each thing to pick up. python check.py table measures where the camera is from the gripper's marker,
as the arm carries it around; after that, where each marked thing is is known in the arm's own mm.

Positions are (x, y, z) in mm: x away from the arm's base, y to the arm's left, z up from its shoulder joint.
"""

import json
import math
import threading
import time
from collections import deque, namedtuple
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np

from . import config as cfg
from .kinematics import FOREARM, HAND, HAND_ANGLE, UPPER_ARM, UPPER_ARM_ANGLE, points, solve

PATH = Path(__file__).resolve().parent.parent / "table_calibration.json"
GRIPPER = 0                 # the gripper's marker; things have 1 to 49
DICTIONARY = cv2.aruco.DICT_4X4_50
AXIS = HAND * math.cos(HAND_ANGLE)  # from the wrist to the jaws' tips, along the axis the jaws turn about
SIDE = HAND * math.sin(HAND_ANGLE)  # how far off that axis the arm's own idea of the tips is
DOWN = math.pi / 2          # tilt with the gripper pointing straight down
THING_WINDOW = 0.5          # a thing's position is averaged over this long (seconds)...
THING_STILL = 2.0           # ...if its marker's corners moved less than this in the picture (pixels)
THING_KEEP = 60.0           # where a thing was is remembered this long after it was last seen (seconds)
TABLE = -126.0              # the table's height (see config.py)

Thing = namedtuple("Thing", "id x y z yaw time")    # where a marked thing is; yaw: which way its marker faces


def square(size):
    """A marker's corners in its own frame, in the order they're found: x right, y up, z out of the paper."""
    h = size / 2
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


def rotation(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def turned(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG     # the least biased: sizes come out right
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), params)


def find_markers(frame, finder):
    """{marker number: its 4 corners in the picture}."""
    corners, ids, _ = finder.detectMarkers(frame)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.ravel(), corners)}


# ---- the gripper

def gripper_frame(joints, turn=1):
    """Where the jaws' tips are, on the axis the jaws turn about, and the gripper's directions as columns:
    across (in the arm's plane, down when the gripper is level and the jaws aren't turned), left, and out along
    the axis. turn: which way joint 5 turns the jaws about that axis (1 or -1)."""
    base, s, e, w, roll = joints[:5]
    wrist_r, wrist_z = points(joints)[1]
    angle = s + e + w       # of the axis from straight up
    cb, sb = math.cos(base), math.sin(base)
    out = np.array([math.sin(angle) * cb, math.sin(angle) * sb, math.cos(angle)])
    across = np.array([math.cos(angle) * cb, math.cos(angle) * sb, -math.sin(angle)])
    frame = np.column_stack([across, np.cross(out, across), out])
    tips = np.array([wrist_r * cb, wrist_r * sb, wrist_z]) + AXIS * out
    return tips, rotation(out * turn * roll) @ frame


def gripper_frames(joints, turn=1):
    """gripper_frame for many sets of joint angles (rows) at once: (tips, frames)."""
    q = np.asarray(joints, float)
    base, s, e, w, roll = q[:, 0], q[:, 1], q[:, 2], q[:, 3], q[:, 4]
    wrist_r = UPPER_ARM * np.sin(s + UPPER_ARM_ANGLE) + FOREARM * np.sin(s + e)
    wrist_z = UPPER_ARM * np.cos(s + UPPER_ARM_ANGLE) + FOREARM * np.cos(s + e)
    angle = s + e + w
    cb, sb = np.cos(base), np.sin(base)
    out = np.stack([np.sin(angle) * cb, np.sin(angle) * sb, np.cos(angle)], axis=-1)
    across = np.stack([np.cos(angle) * cb, np.cos(angle) * sb, -np.sin(angle)], axis=-1)
    frame = np.stack([across, np.cross(out, across), out], axis=-1)
    tips = np.stack([wrist_r * cb, wrist_r * sb, wrist_z], axis=-1) + AXIS * out
    th = (turn * roll)[:, None, None]
    skew = np.zeros((len(q), 3, 3))
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -out[:, 2], out[:, 1], -out[:, 0]
    skew -= skew.transpose(0, 2, 1)
    turning = np.cos(th) * np.eye(3) + np.sin(th) * skew + (1 - np.cos(th)) * out[:, :, None] * out[:, None, :]
    return tips, turning @ frame


def reach(x, y, z, tilt, roll, grip, floor=None):
    """Joint angles that put the jaws' tips at (x, y, z), or None if the arm can't."""
    angle = tilt + math.pi / 2
    r = math.hypot(x, y)
    floor = cfg.PICK_FLOOR - 2 * SIDE if floor is None else floor
    return solve({"base": math.atan2(y, x), "r": r + SIDE * math.cos(angle), "z": z - SIDE * math.sin(angle),
                  "tilt": tilt, "roll": roll, "grip": grip}, floor=floor)


def across_yaw(base, roll, turn=1):
    """Which way the gripper's "across" points, pointing straight down: the jaws close along it."""
    return wrap(base + math.pi - turn * roll)


def roll_for(base, yaw, turn=1):
    """How far to turn the jaws, pointing straight down, for "across" to point at yaw."""
    return wrap(turn * (base + math.pi - yaw))


# ---- fitting

def fit(residuals, start, steps=100):
    """The parameters that make residuals(parameters) smallest (Levenberg-Marquardt), and those residuals."""
    x = np.array(start, float)
    r = residuals(x)
    cost, damping = r @ r, 1e-3
    for _ in range(steps):
        jac = np.empty((len(r), len(x)))
        for i in range(len(x)):
            dx = 1e-6 * max(1.0, abs(x[i]))
            moved = x.copy()
            moved[i] += dx
            jac[:, i] = (residuals(moved) - r) / dx
        a, g = jac.T @ jac, jac.T @ r
        while True:
            step = np.linalg.solve(a + damping * np.diag(np.diag(a) + 1e-9), -g)
            trial = residuals(x + step)
            if np.all(np.isfinite(trial)) and trial @ trial < cost:
                x, r, cost = x + step, trial, trial @ trial
                damping = max(damping / 3, 1e-9)
                break
            damping *= 4
            if damping > 1e9:
                return x, r
        if np.linalg.norm(step) < 1e-10 * (1 + np.linalg.norm(x)):
            break
    return x, r


def rigid(a, b):
    """R, t with b ≈ R a + t, for two sets of matching points."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ d @ u.T
    return r, cb - r @ ca


# ---- the camera

@dataclass
class TableCalibration:
    camera: str = "0"
    size: tuple = (1280, 720)       # the picture's width and height
    focal: float = 1000.0           # pixels
    bend: float = 0.0               # how much the lens bends straight lines (k1)
    place: list = field(default_factory=lambda: [0.0] * 6)  # turns and moves the arm's mm into the camera's
    mount: list = field(default_factory=lambda: [0.0] * 6)  # where the gripper's marker is on the gripper
    turn: int = 1                   # see gripper_frame
    grip: list = None               # taught: where the jaws' tips go from a thing's marker (mm, in its directions:
                                    # along its x, its y, up), and which way the jaws close, from its x (radians)
    error: float = 0.0              # how far off the gripper's marker it measured was, on average (pixels)
    mm: float = 0.0                 # about that in mm
    when: str = ""

    def project(self, pts):
        """Where points (mm, in the arm's directions) appear in the picture."""
        r, t = rotation(self.place[:3]), np.array(self.place[3:])
        c = np.asarray(pts, float) @ r.T + t
        x, y = c[:, 0] / c[:, 2], c[:, 1] / c[:, 2]
        bent = 1 + self.bend * (x * x + y * y)
        return np.column_stack([self.focal * x * bent + self.size[0] / 2, self.focal * y * bent + self.size[1] / 2])

    def lens(self):
        k = np.array([[self.focal, 0, self.size[0] / 2], [0, self.focal, self.size[1] / 2], [0, 0, 1.0]])
        return k, np.array([self.bend, 0.0, 0.0, 0.0])

    def gripper_corners(self, joints):
        """Where the corners of the gripper's marker are for these joint angles."""
        tips, frame = gripper_frame(joints, self.turn)
        marker = square(cfg.GRIPPER_MARKER) @ rotation(self.mount[:3]).T + self.mount[3:]
        return tips + marker @ frame.T

    def gripper_off(self, joints, corners):
        """How far the gripper is from where these joint angles should put it (mm), from its marker's corners."""
        expected = self.gripper_corners(joints)
        off, _ = fit(lambda d: (self.project(expected + d) - corners).ravel(), np.zeros(3), 30)
        return off

    def thing(self, number, corners, when=0.0):
        """Where a thing is from the corners of its marker, which lies flat on top of it."""
        k, bend = self.lens()
        ok, rvec, tvec = cv2.solvePnP(square(cfg.MARKER), np.asarray(corners, float), k, bend,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        r, t = rotation(self.place[:3]), np.array(self.place[3:])
        where = r.T @ (tvec.ravel() - t)
        facing = r.T @ rotation(rvec.ravel())
        start = [*where, math.atan2(facing[1, 0], facing[0, 0])]
        v, _ = fit(lambda v: (self.project(v[:3] + square(cfg.MARKER) @ turned(v[3]).T) - corners).ravel(), start, 30)
        return Thing(number, *v[:3], wrap(v[3]), when)

    def describe(self):
        fov = math.degrees(2 * math.atan(self.size[0] / 2 / self.focal))
        r, t = rotation(self.place[:3]), np.array(self.place[3:])
        where = -r.T @ t
        return (f"the camera is {where[2] - TABLE:.0f} mm above the table and sees {fov:.0f}° wide; it found the "
                f"gripper's marker within {self.error:.1f} pixels, about {self.mm:.1f} mm")


def load(path=None):
    try:
        saved = json.loads(Path(path or PATH).read_text())
        cal = TableCalibration(**{f.name: saved[f.name] for f in fields(TableCalibration) if f.name in saved})
        cal.size = tuple(cal.size)
        return cal
    except (OSError, ValueError, TypeError, KeyError):
        return None


def save(cal, path=None):
    cal.when = time.strftime("%d %b %H:%M")
    Path(path or PATH).write_text(json.dumps(asdict(cal), indent=2))


def calibrate(samples, size, camera="0", fovs=(50.0, 65.0, 80.0)):
    """Where the camera is, from where it saw the gripper's marker with the arm's joints at various angles.
    samples: (joints, the marker's 4 corners in the picture). Returns a TableCalibration and how far off each
    sample came out (pixels): ones well out are left out of the fit."""
    joints = np.array([j for j, _ in samples], float)
    seen = np.array([c for _, c in samples], float)
    # From a few guesses at how wide the camera sees, and both ways the jaws might turn. (Fitting how the arm
    # bends as well made it worse: that went into where the camera is, and was wrong away from where it measured.)
    tries = [attempt(joints, seen, size, turn, fov) for turn in (1, -1) for fov in fovs]
    tries = [t for t in tries if t]
    if not tries:
        raise ValueError("Couldn't make sense of where the camera saw the gripper's marker.")
    rms, p, turn, each = min(tries, key=lambda t: t[0])
    cal = TableCalibration(camera=str(camera), size=tuple(size), focal=float(math.exp(p[6])), bend=float(p[7]),
                           place=[float(v) for v in p[:6]], mount=[float(v) for v in p[8:14]], turn=turn,
                           error=float(rms))
    tips, _ = gripper_frames(joints, turn)
    r, t = rotation(cal.place[:3]), np.array(cal.place[3:])
    cal.mm = float(rms * np.mean((tips @ r.T + t)[:, 2]) / cal.focal)
    return cal, each


def attempt(joints, seen, size, turn, fov):
    """Fit from a first guess with the camera seeing fov wide. Returns (how far off on average, parameters, turn,
    how far off each sample was), or None."""
    tips, frames = gripper_frames(joints, turn)
    start = first_guess(seen, list(zip(tips, frames)), size, size[0] / 2 / math.tan(math.radians(fov) / 2))
    if start is None:
        return None
    keep = np.ones(len(seen), bool)
    for _ in range(3):      # again without samples that were well out
        params, _ = fit(lambda p: off(p, joints[keep], seen[keep], size, turn), start, 200)
        each = np.sqrt((off(params, joints, seen, size, turn).reshape(len(seen), 4, 2) ** 2).sum(axis=2).mean(axis=1))
        good = each < max(3 * np.median(each[keep]), 0.5)
        if (good == keep).all() or good.sum() < 6:
            break
        keep, start = good, params
    return float(np.sqrt(np.mean(each[keep] ** 2))), params, turn, each


def off(p, joints, seen, size, turn):
    """How far from where it was seen each corner of the gripper's marker would appear (pixels). p: the camera's
    place (6), log focal, bend, and the marker's mount (6)."""
    cal = TableCalibration(size=size, focal=math.exp(p[6]), bend=p[7], place=p[:6], mount=p[8:14], turn=turn)
    tips, frames = gripper_frames(joints, turn)
    marker = square(cfg.GRIPPER_MARKER) @ rotation(p[8:11]).T + p[11:14]
    corners = tips[:, None, :] + np.einsum("nij,kj->nki", frames, marker)
    return (cal.project(corners.reshape(-1, 3)) - seen.reshape(-1, 2)).ravel()


def first_guess(seen, frames, size, focal):
    """Parameters to start fitting from, taking each sample's marker on its own, as if it were at the jaws'
    tips."""
    k = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.0]])
    at_camera, turns = [], []
    for corners in seen:
        ok, rvec, tvec = cv2.solvePnP(square(cfg.GRIPPER_MARKER), np.asarray(corners, float), k, np.zeros(4),
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        at_camera.append(tvec.ravel())
        turns.append(rotation(rvec.ravel()))
    tips = np.array([t for t, _ in frames])
    r, t = rigid(tips, np.array(at_camera))
    # Where the marker is on the gripper, from each sample, averaged.
    offsets = [f.T @ (r.T @ (c - t) - tip) for (tip, f), c in zip(frames, at_camera)]
    turn_sum = sum(f.T @ r.T @ m for (_, f), m in zip(frames, turns))
    u, _, vt = np.linalg.svd(turn_sum)
    mount_turn = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return np.concatenate([cv2.Rodrigues(r)[0].ravel(), t, [math.log(focal), 0.0],
                           cv2.Rodrigues(mount_turn)[0].ravel(), np.mean(offsets, axis=0)])


# ---- what the camera sees

class Table:
    """The markers the camera has seen lately. Safe to use from several threads."""

    def __init__(self, cal=None):
        self.cal = cal
        self.finder = detector()
        self.lock = threading.Lock()
        self.sightings = {}     # marker number: deque of (time, corners)
        self.found = {}         # in the latest picture
        self.known = {}         # marker number: Thing, where it last stood still in view
        self.thinking = threading.Lock()

    def see(self, frame, when):
        found = find_markers(frame, self.finder)
        with self.lock:
            self.found = found
            for number, corners in found.items():
                self.sightings.setdefault(number, deque(maxlen=60)).append((when, corners))

    def gripper_since(self, since):
        """The gripper marker's corners, averaged over the pictures since then, and how many there were."""
        with self.lock:
            seen = [c for t, c in self.sightings.get(GRIPPER, ()) if t >= since]
        return (np.mean(seen, axis=0) if seen else None), len(seen)

    def things(self, now, since=None):
        """Where each marked thing is, as it was when it last stood still in view (since then, if given)."""
        with self.lock:
            recent = {n: list(s) for n, s in self.sightings.items() if n != GRIPPER}
        with self.thinking:
            return self.update(recent, now, since)

    def update(self, recent, now, since):
        for number, seen in recent.items():
            last = seen[-1][0]
            known = self.known.get(number)
            if known and known.time >= last:
                continue
            corners = np.array([c for t, c in seen if t > last - THING_WINDOW])
            if np.abs(corners - corners.mean(axis=0)).max() < THING_STILL and self.cal:
                thing = self.cal.thing(number, corners.mean(axis=0), last)
                if thing:
                    self.known[number] = thing
        return [t for t in self.known.values() if now - t.time < THING_KEEP and (since is None or t.time >= since)]

    def latest(self):
        with self.lock:
            return dict(self.found)


class TableCamera(threading.Thread):
    """Reads the camera above the table on its own, so the main camera never waits for it."""

    def __init__(self, cap, table):
        super().__init__(daemon=True)
        self.cap, self.table = cap, table
        self.frame = None
        self.fps = 0.0
        self.error = ""
        self.running = True

    def run(self):
        missed, last = 0, time.monotonic()
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                missed += 1
                if missed > 30:
                    self.error = "The table camera stopped sending pictures."
                    return
                time.sleep(0.03)
                continue
            missed = 0
            now = time.monotonic()
            self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-3)
            last = now
            self.table.see(frame, now)
            self.frame = frame

    def stop(self):
        self.running = False
        self.join(timeout=2)
