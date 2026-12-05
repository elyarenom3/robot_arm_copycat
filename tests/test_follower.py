import math
import random

import numpy as np
import pytest

from roarm_hand import config as cfg
from roarm_hand.follower import FOLLOWING, HOMING, PAUSED, Follower, lowest_point
from roarm_hand.kinematics import HOME, pose_of, solve, tilt_at
from roarm_hand.link import ArmError
from roarm_hand.sim import LIMITS, FakeArm, SimLink
from sticky import MEASURED, StickyArm

DT = 0.04


@pytest.fixture
def follower(clock):
    f = Follower(SimLink(FakeArm()))
    f.clock = clock
    return f


def run(f, seconds, target=None):
    """Run the control loop on the fake clock, as if the hand stayed put."""
    for _ in range(round(seconds / DT)):
        if target is not None:
            f.set_target(target)
        try:
            f.tick(f.clock.now, DT)
        except ArmError as e:
            f.fail(str(e))
        f.clock.sleep(DT)


def moves(f):
    return [c for c in f.link.arm.commands if c["T"] not in (105, 108)]


def where(f):
    """The gripper's position in mm: forward, left, up."""
    pose = arm_pose(f)
    return np.array([pose["r"] * math.cos(pose["base"]), pose["r"] * math.sin(pose["base"]), pose["z"]])


def arm_pose(f):
    f.link.poll()
    return pose_of(f.link.joints)


GOAL = {"base": 0.5, "r": 300.0, "z": 50.0, "grip": 1.3}


def test_does_nothing_until_started(follower):
    run(follower, 2, GOAL)
    assert moves(follower) == []


def test_reaches_the_target(follower):
    follower.ask(FOLLOWING)
    run(follower, 5, GOAL)
    pose = arm_pose(follower)
    for k, v in GOAL.items():
        assert pose[k] == pytest.approx(v, rel=0.01, abs=0.01)


def test_never_jumps_and_never_leaves_the_safe_area(follower):
    """Wild targets, keys and interruptions. Every command must be a small, legal step."""
    rng = random.Random(1)
    follower.ask(FOLLOWING)
    for _ in range(300):
        target = {"base": rng.uniform(-cfg.BASE, cfg.BASE), "r": rng.uniform(*cfg.REACH),
                  "z": rng.uniform(*cfg.HEIGHT), "grip": rng.uniform(cfg.GRIP_OPEN, cfg.GRIP_CLOSED),
                  "roll": rng.uniform(-cfg.ROLL_LIMIT, cfg.ROLL_LIMIT)}
        follower.nudge("tilt", rng.uniform(-0.3, 0.3), cfg.TILT_LIMIT)
        if rng.random() < 0.1:
            follower.ask(rng.choice([FOLLOWING, HOMING]))
        run(follower, rng.uniform(0.04, 2), target)
    names = ("base", "shoulder", "elbow", "wrist", "roll", "hand")
    last = HOME
    sent = [[c[n] for n in names] for c in moves(follower)]
    assert len(sent) > 1000
    for joints in sent:
        assert all(lo <= q <= hi for q, (lo, hi) in zip(joints, LIMITS))
        assert max(abs(a - b) for a, b in zip(joints[:5], last[:5])) < cfg.JOINT_SPEED * DT + 0.001
        assert lowest_point(joints) > cfg.HEIGHT[0] - 12
        last = joints


def test_holds_still_when_the_hand_disappears(follower):
    follower.speed = 0.3        # slow enough not to have got there anyway
    follower.ask(FOLLOWING)
    run(follower, 0.15, GOAL)
    run(follower, 1)
    count = len(moves(follower))
    run(follower, 3)
    assert len(moves(follower)) == count
    assert arm_pose(follower)["z"] > GOAL["z"] + 20    # it stopped on the way, it didn't carry on


def test_pausing_always_wins(follower):
    follower.ask(FOLLOWING)
    follower.ask(PAUSED)
    run(follower, 1, GOAL)
    assert moves(follower) == []
    follower.toggle()
    run(follower, 1, GOAL)
    assert follower.state == FOLLOWING
    follower.toggle()
    run(follower, 0.1, GOAL)
    count = len(moves(follower))
    run(follower, 1, GOAL)
    assert follower.state == PAUSED and len(moves(follower)) == count


def test_starts_from_where_the_arm_is(follower):
    start = solve({"base": -0.6, "r": 300, "z": 0, "tilt": tilt_at(0), "roll": 0, "grip": 2.0})
    follower.link.arm.joints = list(start)
    follower.link.arm.goal = list(start)
    follower.ask(FOLLOWING)
    run(follower, 0.12, GOAL)
    first = moves(follower)[0]
    assert first["base"] == pytest.approx(-0.6, abs=0.05)
    assert first["elbow"] == pytest.approx(start[2], abs=0.05)


def test_home_keeps_hold_of_whatever_is_in_the_gripper(follower):
    follower.ask(FOLLOWING)
    run(follower, 4, {**GOAL, "grip": 2.2})
    follower.ask(HOMING)
    run(follower, 8)
    assert follower.state == PAUSED
    assert follower.link.arm.joints[:5] == pytest.approx(HOME[:5], abs=0.01)
    assert follower.link.arm.joints[5] == pytest.approx(2.2, abs=0.02)


def test_pauses_when_blocked(follower):
    follower.link.arm.stuck = {0}
    follower.ask(FOLLOWING)
    run(follower, 4, {**GOAL, "base": 0.9})
    assert follower.state == PAUSED and "The base seems blocked" in follower.message
    assert moves(follower)[-1]["base"] == pytest.approx(0, abs=0.01)     # stopped pushing


def test_gripper_stopping_on_an_object_is_fine(follower):
    follower.link.arm.joints[5] = follower.link.arm.goal[5] = 1.3
    follower.link.arm.stuck = {5}
    follower.ask(FOLLOWING)
    run(follower, 4, {**GOAL, "grip": 3.14})
    assert follower.state == FOLLOWING


def test_gripper_only_moves_nothing_else(follower):
    follower.gripper_only = True
    follower.ask(FOLLOWING)
    run(follower, 2, GOAL)
    assert {c["T"] for c in moves(follower)} == {106}
    assert follower.link.arm.joints[5] == pytest.approx(1.3, abs=0.01)
    assert follower.link.arm.joints[:5] == HOME[:5]
    run(follower, 2, {**GOAL, "grip": 3.14})
    assert follower.link.arm.joints[5] == pytest.approx(3.14, abs=0.01)


def test_pauses_if_the_arm_stops_answering(follower):
    follower.ask(FOLLOWING)
    run(follower, 1, GOAL)
    follower.link.received = lambda text: None
    run(follower, 4, GOAL)
    assert follower.state == PAUSED and "stopped answering" in follower.message


def test_never_gets_stuck(follower):
    """Whatever the keys did before, the arm can still get to any target afterwards."""
    rng = random.Random(2)
    follower.ask(FOLLOWING)
    for _ in range(60):
        for _ in range(3):
            follower.nudge("tilt", rng.uniform(-0.8, 0.8), cfg.TILT_LIMIT)
            run(follower, 1, {"r": rng.uniform(*cfg.REACH), "z": rng.uniform(*cfg.HEIGHT)})
        follower.offsets["tilt"] = 0.0
        goal = {"r": rng.uniform(*cfg.REACH), "z": rng.uniform(*cfg.HEIGHT)}
        run(follower, 8, goal)
        pose = arm_pose(follower)
        assert (pose["r"], pose["z"]) == pytest.approx((goal["r"], goal["z"]), abs=3)


def test_unfolds_before_following(follower):
    folded = [0.3, -1.0, 2.95, -1.2, 0.0, 3.14]
    follower.link.arm.joints = list(folded)
    follower.link.arm.goal = list(folded)
    follower.ask(FOLLOWING)
    run(follower, 0.2, GOAL)
    assert follower.state == HOMING
    run(follower, 15, GOAL)
    assert follower.state == FOLLOWING
    assert arm_pose(follower)["base"] == pytest.approx(GOAL["base"], abs=0.02)


def test_jaws_turn_with_the_hand_plus_the_keys(follower):
    follower.ask(FOLLOWING)
    run(follower, 3, {**GOAL, "roll": 0.6})
    assert arm_pose(follower)["roll"] == pytest.approx(0.6, abs=0.01)
    follower.nudge("roll", 0.2, cfg.ROLL_LIMIT)
    run(follower, 3, {**GOAL, "roll": 0.6})
    assert arm_pose(follower)["roll"] == pytest.approx(0.8, abs=0.01)
    run(follower, 3, {**GOAL, "roll": cfg.ROLL_LIMIT})
    assert arm_pose(follower)["roll"] == pytest.approx(cfg.ROLL_LIMIT, abs=0.01)


@pytest.mark.parametrize("gripper_only", [False, True])
def test_pauses_if_the_motors_lose_power(follower, gripper_only):
    follower.gripper_only = gripper_only
    follower.ask(FOLLOWING)
    run(follower, 1, GOAL)
    assert follower.state == FOLLOWING
    follower.link.received("Low operating voltage detected. The servo cannot operate properly.")
    run(follower, 0.1, GOAL)
    assert follower.state == PAUSED and "12 V" in follower.message


def test_torch_works_even_when_paused(follower):
    follower.toggle_light()
    run(follower, 0.2)
    assert follower.link.arm.light == 255 and moves(follower)[-1] == {"T": 114, "led": 255}
    follower.toggle_light()
    run(follower, 0.2)
    assert follower.link.arm.light == 0
    assert {c["T"] for c in moves(follower)} == {114}


@pytest.mark.parametrize("friction", [0.0, 0.01, 0.03])
def test_makes_up_for_sag_without_rocking(follower, friction, monkeypatch):
    def error():
        pose = arm_pose(follower)
        return math.hypot(pose["r"] - GOAL["r"], pose["z"] - GOAL["z"])

    follower.link.arm.sag = [-0.043, 0.011, 0.052, 0.002, 0.015, 0.0]      # measured on a real arm
    follower.link.arm.friction = [friction] * 6
    follower.ask(FOLLOWING)
    with monkeypatch.context() as off:
        off.setattr(cfg, "SAG_LIMIT", 0)
        run(follower, 6, GOAL)
    uncorrected = error()
    run(follower, 1, {**GOAL, "r": 330.0})
    run(follower, 8, GOAL)
    print(f"friction {friction}: {uncorrected:.1f} mm -> {error():.1f} mm")
    assert error() < uncorrected * 0.4
    before = list(follower.link.arm.joints)
    run(follower, 10, GOAL)
    assert follower.link.arm.joints == pytest.approx(before, abs=0.002)     # settled, not rocking


def test_sag_correction_is_limited(follower):
    follower.link.arm.sag = [0, 0, 0.4, 0, 0, 0]
    follower.ask(FOLLOWING)
    run(follower, 10, GOAL)
    assert max(abs(t) for t in follower.trim) <= cfg.SAG_LIMIT


def test_follows_the_hand_from_where_the_arm_is(follower):
    start = where(follower)
    follower.ask(FOLLOWING)
    run(follower, 1, {"hand": (500.0, 20.0, -30.0)})       # wherever the hand is, the arm stays put...
    assert where(follower) == pytest.approx(start, abs=1)
    run(follower, 2, {"hand": (480.0, 70.0, -60.0)})       # ...then moves as the hand moves
    assert where(follower) - start == pytest.approx([-20, 50, -30], abs=1.5)


def test_waits_at_the_edge_and_comes_back_at_once(follower):
    follower.ask(FOLLOWING)
    run(follower, 1, {"hand": (0.0, 0.0, 0.0)})
    run(follower, 3, {"hand": (0.0, 2000.0, 0.0)})         # far past the arm's left
    assert arm_pose(follower)["base"] == pytest.approx(cfg.BASE, abs=0.01)
    edge = where(follower)
    run(follower, 2, {"hand": (0.0, 1900.0, 0.0)})         # 10 cm back is 10 cm back
    assert where(follower) - edge == pytest.approx([0, -100, 0], abs=1.5)


def test_keeps_up_with_a_moving_hand(follower):
    """At a steady 1 rad/s it isn't behind: it moves at the hand's speed, not only towards where it is. It aims
    where the hand will be once the camera's delay and the next step are over."""
    follower.ask(FOLLOWING)
    run(follower, 1, {"base": -0.5, "r": 330.0, "z": 100.0})
    for i in range(30):
        t = follower.clock.now
        follower.set_target({"base": -0.5 + i * 0.04, "r": 330.0, "z": 100.0})
        follower.tick(t, DT)
        follower.clock.sleep(DT)
    ahead = follower.sent[0] - (-0.5 + 29 * 0.04)
    assert ahead == pytest.approx(cfg.LEAD + DT, abs=0.01)     # 0.2 behind when it only chased where the hand was


def test_moving_fast_isnt_mistaken_for_being_blocked(clock):
    """A real arm lags behind when it moves fast, and tells where it is a moment late."""
    link = SimLink(StickyArm(paper=-1e6, **MEASURED))
    link.delay = cfg.REPORT_DELAY
    f = Follower(link)
    f.clock = clock
    rng = random.Random(3)
    f.ask(FOLLOWING)
    for _ in range(40):
        target = {"base": rng.uniform(-cfg.BASE, cfg.BASE), "r": rng.uniform(*cfg.REACH),
                  "z": rng.uniform(*cfg.HEIGHT), "roll": rng.uniform(-cfg.ROLL_LIMIT, cfg.ROLL_LIMIT)}
        run(f, rng.uniform(0.3, 1.5), target)
        assert f.state == FOLLOWING, f.message


def test_motors_are_stronger_while_following_then_put_back(follower):
    follower.ask(FOLLOWING)
    run(follower, 0.2, GOAL)
    stronger = [c for c in follower.link.arm.commands if c["T"] == 108]
    assert sorted((c["joint"], c["p"]) for c in stronger) == [(j, cfg.STRENGTH) for j in range(1, 6)]
    follower.release()
    usual = [c for c in follower.link.arm.commands if c["T"] == 108][5:]
    assert sorted((c["joint"], c["p"]) for c in usual) == [(j, 16) for j in range(1, 6)]
