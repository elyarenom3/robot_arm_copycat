import math

import numpy as np
import pytest
from scene import Scene, looking_down

from roarm_hand import config as cfg
from roarm_hand import table
from roarm_hand.kinematics import points
from roarm_hand.pick import plan, survey_places
from roarm_hand.sim import FakeArm
from roarm_hand.table import (DOWN, GRIPPER, SIDE, Table, Thing, across_yaw, calibrate, detector, find_markers,
                              gripper_frame, gripper_frames, reach, wrap)

THINGS = [(3, 200.0, 60.0, -96.0, 0.5), (7, 290.0, -90.0, -100.0, -1.0), (5, 150.0, -40.0, -100.0, 0.0)]


def random_joints(rng, n):
    return np.column_stack([rng.uniform(-1, 1, n), rng.uniform(-0.5, 0.8, n), rng.uniform(0.5, 2, n),
                            rng.uniform(-1, 1, n), rng.uniform(-1.5, 1.5, n), np.full(n, 2.0)])


def test_the_gripper_is_where_the_arm_thinks_its_tips_are():
    rng = np.random.default_rng(1)
    joints = random_joints(rng, 20)
    for turn in (1, -1):
        tips, frames = gripper_frames(joints, turn)
        for j, t, f in zip(joints, tips, frames):
            r, z = points(j)[2]
            level = gripper_frame([*j[:4], 0.0, 2.0])[1][:, 0]     # across, before the jaws turn
            assert t + SIDE * level == pytest.approx([r * math.cos(j[0]), r * math.sin(j[0]), z])
            assert f.T @ f == pytest.approx(np.eye(3))
            assert np.linalg.det(f) == pytest.approx(1)
            assert (t, f) == (pytest.approx(gripper_frame(j, turn)[0]), pytest.approx(gripper_frame(j, turn)[1]))


def test_reach_puts_the_jaws_tips_where_asked():
    for x, y, z, tilt, roll in survey_places():
        joints = reach(x, y, z, tilt, roll, 3.0)
        assert gripper_frame(joints)[0] == pytest.approx([x, y, z])
    # Pointing straight down, turning the jaws as far as the base turns keeps them the same way round.
    yaws = [across_yaw(base, base) for base in (-0.6, 0.0, 0.6)]
    assert yaws == pytest.approx([yaws[0]] * 3)
    joints = reach(200, 100, -50, DOWN, 0.6, 2.0)
    assert gripper_frame(joints)[1][:, 2] == pytest.approx([0, 0, -1], abs=1e-9)     # pointing straight down
    across = gripper_frame(joints)[1][:, 0]
    assert math.atan2(across[1], across[0]) == pytest.approx(across_yaw(joints[0], joints[4]))


def test_finds_where_marked_things_are():
    camera = looking_down()
    seen = Table(camera)
    arm = FakeArm()
    arm.joints = reach(150, 150, 40, DOWN, 0, 2.0)
    seen.see(Scene(arm, camera, THINGS).picture(), 1.0)
    assert sorted(seen.latest()) == [GRIPPER, 3, 5, 7]
    for thing in seen.things(1.0):
        number, x, y, z, yaw = next(t for t in THINGS if t[0] == thing.id)
        assert [thing.x, thing.y, thing.z] == pytest.approx([x, y, z], abs=1.0)
        assert wrap(thing.yaw - yaw) == pytest.approx(0, abs=math.radians(1))


def survey(camera, bend=(0.0, 0.0, 0.0)):
    """What python check.py table would collect, with the arm exactly where it's sent."""
    arm = FakeArm()
    scene = Scene(arm, camera, bend=bend)
    finder = detector()
    samples = []
    for x, y, z, tilt, roll in survey_places():
        arm.joints = reach(x, y, z, tilt, roll, 3.0)
        found = find_markers(scene.picture(), finder)
        if GRIPPER in found:
            samples.append((list(arm.joints), found[GRIPPER]))
    return arm, scene, samples


@pytest.mark.parametrize("turn", [1, -1])
@pytest.mark.parametrize("how", ["over the arm", "off to one side"])
def test_calibration_finds_where_the_camera_is(turn, how):
    camera = looking_down(turn=turn) if how == "over the arm" else looking_down(
        height=550, at=(230, -20), spot=(260, 260), spin=-1.0, fov=60, bend=0.03, turn=turn)
    arm, scene, samples = survey(camera)
    assert len(samples) >= len(survey_places()) - 3      # a camera off to one side may not see them all
    cal, each = calibrate(samples, camera.size)
    print(cal.describe())
    assert cal.turn == turn
    assert cal.error < 0.3 and each.max() < 0.6
    assert cal.focal == pytest.approx(camera.focal, rel=0.01)
    # Where it says things are, and where it says the gripper is, are where they really are.
    arm.joints = reach(150, 150, 20, DOWN, 0, 2.0)     # out of the way
    seen = Table(cal)
    scene.things = THINGS
    seen.see(scene.picture(), 1.0)
    sideways = 1.0 if how == "over the arm" else 2.5     # looking at a slant, height errors move things sideways
    for thing in seen.things(1.0):
        number, x, y, z, yaw = next(t for t in THINGS if t[0] == thing.id)
        assert [thing.x, thing.y] == pytest.approx([x, y], abs=sideways)
        assert thing.z == pytest.approx(z, abs=4)
    for place in ((240, -20, -60, DOWN, 0.2), (180, 80, -100, DOWN, -0.5)):
        arm.joints = reach(*place, 2.0)
        corners = find_markers(scene.picture(), detector())[GRIPPER]
        off = cal.gripper_off(arm.joints, corners)
        assert off[:2] == pytest.approx([0, 0], abs=0.5)
        assert off[2] == pytest.approx(0, abs=4)       # height, from how big the marker looks, is less exact


def test_measures_how_far_off_the_gripper_is():
    camera = looking_down()
    arm = FakeArm()
    scene = Scene(arm, camera, bend=(4.0, -3.0, -6.0))
    arm.joints = reach(240, -20, -60, DOWN, 0.2, 2.0)
    corners = find_markers(scene.picture(), detector())[GRIPPER]
    off = camera.gripper_off(arm.joints, corners)
    assert off[:2] == pytest.approx([4, -3], abs=0.5)
    assert off[2] == pytest.approx(-6, abs=4)


def test_grips_the_way_round_the_jaws_turn_least():
    cal = looking_down()
    for yaw in np.linspace(-3, 3, 13):
        thing = Thing(3, 250.0, 50.0, -95.0, yaw, 0.0)
        where, roll = plan(cal, thing)
        assert where == pytest.approx([250, 50, -95 - cfg.PICK_DEPTH])
        assert abs(roll) <= math.pi / 2 + 1e-9
        jaws = across_yaw(math.atan2(where[1], where[0]), roll)
        assert wrap(2 * (jaws - yaw)) == pytest.approx(0, abs=1e-9)    # along the marker's x, one way or the other
    # As taught: 10 mm along the marker's x from its middle, 20 mm below it, the jaws closing along its y.
    cal.grip = [10.0, 0.0, -20.0, math.pi / 2]
    where, roll = plan(cal, Thing(3, 250.0, 50.0, -85.0, math.pi / 2, 0.0))
    assert where in (pytest.approx([250, 60, -105]), pytest.approx([250, 40, -105]))
    # Never lower than the floor, however tall the thing.
    cal.grip = [0.0, 0.0, -80.0, 0.0]
    assert plan(cal, Thing(3, 250.0, 50.0, -95.0, 0.0, 0.0))[0][2] == cfg.PICK_FLOOR


def test_saves_and_loads(tmp_path):
    cal = looking_down()
    cal.grip = [1.0, 2.0, -3.0, 0.5]
    table.save(cal, tmp_path / "t.json")
    again = table.load(tmp_path / "t.json")
    assert again.when and again.size == cal.size
    assert (again.place, again.mount, again.grip, again.focal) == (cal.place, cal.mount, cal.grip, cal.focal)
    assert table.load(tmp_path / "missing.json") is None
