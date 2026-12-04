import math

import pytest

from roarm_hand import config as cfg
from roarm_hand.kinematics import HOME, pose_of, points, solve, tilt_at
from roarm_hand.sim import LIMITS


def grid(lo, hi, n):
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


def test_home_matches_the_firmware():
    # x and z the firmware works out for its own power-on pose.
    pose = pose_of(HOME)
    assert pose["r"] == pytest.approx(346.16, abs=0.1)
    assert pose["z"] == pytest.approx(223.13, abs=0.1)
    assert pose["tilt"] == pytest.approx(0)


def test_arm_can_reach_the_whole_workspace():
    for r in grid(*cfg.REACH, 25):
        for z in grid(*cfg.HEIGHT, 40):
            pose = {"base": 0.3, "r": r, "z": z, "tilt": tilt_at(z), "roll": 0.1, "grip": 2.0}
            joints = solve(pose)
            assert joints, f"can't reach r={r:.0f} z={z:.0f}"
            assert all(lo <= q <= hi for q, (lo, hi) in zip(joints, LIMITS))
            back = pose_of(joints)
            assert all(back[k] == pytest.approx(pose[k], abs=1e-6) for k in pose)


@pytest.mark.parametrize("r, z", [(600, 200), (150, 200), (350, -200), (400, 450)])
def test_unreachable_points_are_refused(r, z):
    assert solve({"base": 0, "r": r, "z": z, "tilt": 0, "roll": 0, "grip": 3}) is None


def test_gripper_tilt_moves_the_tip_down():
    down = list(HOME)
    down[3] += 0.3
    assert points(down)[2][1] < points(HOME)[2][1]
    assert pose_of(down)["tilt"] == pytest.approx(0.3)
    assert math.isclose(tilt_at(cfg.HEIGHT[0]), cfg.TILT[0])
