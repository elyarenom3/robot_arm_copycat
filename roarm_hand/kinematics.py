"""Where the gripper is for given joint angles, and which joint angles put it somewhere.

The geometry matches Waveshare's RoArm-M3 firmware. The arm is solved here instead of on the arm
because the firmware's own coordinate commands don't check that a point is reachable.

A pose is a dict: base (turn, + is the arm's left), r (reach), z (height), tilt (gripper angle,
+ is down), roll and grip. Joint lists are in firmware order: base, shoulder, elbow, wrist, roll,
gripper.
"""

import math

from . import config as cfg

UPPER_ARM = math.hypot(236.82, 30.0)
UPPER_ARM_ANGLE = math.atan2(30.0, 236.82)
FOREARM = 144.49
HAND = math.hypot(171.67, 13.69)
HAND_ANGLE = math.atan2(13.69, 171.67)

# Firmware joint limits, pulled in by 0.1 rad for the joints solved here.
SHOULDER = (-1.47, 1.47)
ELBOW = (0.1, 2.9)
WRIST = (-1.47, 1.47)
MIN_WRIST_REACH = 80.0      # keeps the wrist clear of the arm's own base

HOME = [0.0, 0.0, math.pi / 2, 0.0, 0.0, cfg.GRIP_CLOSED]   # the pose the arm takes at power-on


def points(joints):
    """(reach, height) of the elbow, wrist and gripper tip."""
    _, s, e, w = joints[:4]
    out, r, z = [], 0.0, 0.0
    for length, angle in ((UPPER_ARM, s + UPPER_ARM_ANGLE), (FOREARM, s + e), (HAND, s + e + w + HAND_ANGLE)):
        r += length * math.sin(angle)
        z += length * math.cos(angle)
        out.append((r, z))
    return out


def pose_of(joints):
    base, s, e, w, roll, grip = joints
    r, z = points(joints)[2]
    return {"base": base, "r": r, "z": z, "tilt": s + e + w - math.pi / 2, "roll": roll, "grip": grip}


def solve(pose, floor=None):
    """Joint angles for a pose, or None if the arm can't or shouldn't go there."""
    floor = cfg.HEIGHT[0] if floor is None else floor
    wrist_r = pose["r"] - HAND * math.cos(HAND_ANGLE + pose["tilt"])
    wrist_z = pose["z"] + HAND * math.sin(HAND_ANGLE + pose["tilt"])
    if wrist_r < MIN_WRIST_REACH or wrist_z < floor or pose["z"] < floor - 1:
        return None
    dist = math.hypot(wrist_r, wrist_z)
    a = (UPPER_ARM**2 + dist**2 - FOREARM**2) / (2 * UPPER_ARM * dist)
    b = (FOREARM**2 + dist**2 - UPPER_ARM**2) / (2 * FOREARM * dist)
    if abs(a) > 1 or abs(b) > 1:
        return None
    bend = math.acos(a) + UPPER_ARM_ANGLE
    s = math.pi / 2 - math.atan2(wrist_z, wrist_r) - bend
    e = bend + math.acos(b)
    w = math.pi / 2 + pose["tilt"] - s - e
    for angle, (lo, hi) in ((s, SHOULDER), (e, ELBOW), (w, WRIST)):
        if not lo <= angle <= hi:
            return None
    return [pose["base"], s, e, w, pose["roll"], pose["grip"]]


def tilt_at(z):
    """The gripper's usual tilt at a height: level when high, pointing down when low."""
    f = min(1.0, max(0.0, (z - cfg.HEIGHT[0]) / (cfg.HEIGHT[1] - cfg.HEIGHT[0])))
    return cfg.TILT[0] + (cfg.TILT[1] - cfg.TILT[0]) * f
