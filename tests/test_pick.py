"""Picking things up by itself, with a pretend arm and a pretend camera above the table, on a fake clock."""

import math

import numpy as np
import pytest
from scene import Scene, looking_down

from roarm_hand import config as cfg
from roarm_hand.follower import FOLLOWING, PAUSED, ROUTINE, Follower
from roarm_hand.kinematics import pose_of
from roarm_hand.link import ArmError
from roarm_hand.pick import Pick, Survey, Teach
from roarm_hand.sim import FakeArm, SimLink
from roarm_hand.table import Table, Thing, calibrate, turned

DT = 0.04
THINGS = [(3, 200.0, 60.0, -96.0, 0.5), (7, 290.0, -90.0, -100.0, -1.0)]
STOPPED = 2.6       # where the jaws stop on a thing


def droop(tips):
    """The arm bends more the further out it reaches, and isn't quite where its joints say."""
    out = math.hypot(tips[0], tips[1]) - 230
    turn = math.atan2(tips[1], tips[0])
    return np.array([0.02 * out * math.cos(turn) + 3, 0.02 * out * math.sin(turn) - 2, -0.04 * out - 4])


class GrippingArm(FakeArm):
    """Its jaws stop on a thing if they close round it: their tips below its top, and within 6 mm sideways of
    where they should grip it (offset from its marker's middle, in the marker's directions, either way round)."""

    def __init__(self):
        super().__init__()
        self.sag = [0.0, 0.02, -0.015, 0.01, 0.0, 0.0]
        self.scene = None
        self.offset = (0.0, 0.0)

    def advance(self):
        super().advance()
        if self.scene:
            tips = self.scene.tips()[0]
            for _, x, y, z, yaw in self.scene.things:
                if tips[2] < z - 3 and min(self.miss(tips, x, y, yaw + flip) for flip in (0, math.pi)) < 6:
                    self.joints[5] = min(self.joints[5], STOPPED)

    def miss(self, tips, x, y, yaw):
        gx, gy, _ = np.array([x, y, 0.0]) + turned(yaw) @ [*self.offset, 0.0]
        return math.hypot(tips[0] - gx, tips[1] - gy)


class World:
    def __init__(self, clock, bend=droop, things=THINGS):
        self.clock = clock
        self.arm = GrippingArm()
        self.camera = looking_down()
        self.scene = Scene(self.arm, self.camera, things, bend)
        self.arm.scene = self.scene
        self.link = SimLink(self.arm)
        self.follower = Follower(self.link)
        self.table = Table(self.camera)
        self.ticks = 0
        self.gripped_at = None      # where the jaws' tips really were when they started to close

    def run(self, seconds, until=None):
        for _ in range(round(seconds / DT)):
            f = self.follower
            try:
                f.tick(self.clock.now, DT)
            except ArmError as e:
                f.fail(str(e))
            if self.ticks % 2 == 0:
                self.table.see(self.scene.picture(), self.clock.now)
            self.ticks += 1
            if f.state == ROUTINE and f.routine.message == "gripping" and self.gripped_at is None:
                self.gripped_at = self.scene.tips()[0]
            self.clock.sleep(DT)
            if until and until():
                return True
        return False

    def thing(self, number):
        self.run(1.0)
        return next(t for t in self.table.things(self.clock.now) if t.id == number)

    def perform(self, make, then=PAUSED, seconds=60):
        self.follower.perform(make, then)
        self.run(0.2)
        assert self.run(seconds, until=lambda: self.follower.state != ROUTINE)
        return self.follower.routine

    def pick(self, number, then=PAUSED):
        thing = self.thing(number)
        self.gripped_at = None
        return self.perform(lambda start, period: Pick(start, period, self.link, self.table, self.table.cal, thing),
                            then)

    def off(self, number):
        """How far from where they should grip a thing the jaws' tips were (mm sideways), and how far below its
        marker."""
        _, x, y, z, yaw = next(t for t in self.scene.things if t[0] == number)
        tips = self.gripped_at
        return min(self.arm.miss(tips, x, y, yaw + flip) for flip in (0, math.pi)), z - tips[2]


@pytest.fixture
def world(clock):
    return World(clock)


def test_measures_where_the_camera_is_then_picks_things_up(clock):
    world = World(clock)
    world.table.cal = None
    survey = world.perform(lambda start, period: Survey(start, period, world.link, world.table), seconds=200)
    assert len(survey.samples) == 30 and survey.missed == 0
    assert world.follower.state == PAUSED and world.follower.message == ""
    cal, each = calibrate(survey.samples, world.camera.size)
    print(cal.describe())
    assert cal.error < 2 and cal.focal == pytest.approx(world.camera.focal, rel=0.02)
    world.table.cal = cal
    for number in (3, 7):
        routine = world.pick(number)
        sideways, depth = world.off(number)
        print(f"#{number}: the jaws' tips were {sideways:.1f} mm off sideways and {depth:.1f} mm below the marker")
        assert routine.held and world.follower.holding
        assert world.follower.state == PAUSED and world.follower.message == ""
        assert sideways < 3
        assert depth == pytest.approx(cfg.PICK_DEPTH, abs=5)


def test_lines_up_by_what_the_camera_sees(world):
    # The camera is calibrated, but the arm is 5-10 mm from where its joints say: it lines up by the camera.
    routine = world.pick(7)
    sideways, depth = world.off(7)
    assert routine.held
    assert sideways < 1.5
    assert depth == pytest.approx(cfg.PICK_DEPTH, abs=4)
    assert np.linalg.norm(routine.off[:2]) < cfg.PICK_CLOSE      # as the camera saw it


def test_without_seeing_the_gripper_it_goes_by_the_arm_alone(clock):
    world = World(clock, bend=(0.0, 0.0, 0.0))
    world.scene.hidden = True
    routine = world.pick(3)
    assert routine.held
    assert world.off(3)[0] < 4


def test_says_when_it_misses(clock):
    world = World(clock, bend=(0.0, 0.0, 0.0))
    thing = world.thing(3)
    world.scene.things[0] = (3, 220.0, 60.0, -96.0, 0.5)       # moved while the arm was in the way
    routine = world.perform(lambda start, period: Pick(start, period, world.link, world.table, world.camera, thing))
    assert not routine.held and not world.follower.holding
    assert world.follower.state == PAUSED
    assert "without getting hold" in world.follower.message
    assert pose_of(world.arm.joints)["z"] > cfg.HEIGHT[0]           # lifted up again, out of the way


def test_says_when_a_thing_is_out_of_reach(world):
    sent = len(world.arm.commands)
    far = Thing(9, 500.0, 0.0, -96.0, 0.0, world.clock.now)
    world.perform(lambda start, period: Pick(start, period, world.link, world.table, world.camera, far))
    assert world.follower.state == PAUSED
    assert "out of the arm's reach" in world.follower.message
    assert not [c for c in world.arm.commands[sent:] if c["T"] == 102]     # nothing moved


def test_stops_when_asked(world):
    thing = world.thing(3)
    world.follower.perform(lambda start, period: Pick(start, period, world.link, world.table, world.camera, thing))
    world.run(2.0)
    world.follower.ask(PAUSED)
    world.run(0.2)
    where = list(world.arm.joints)
    world.run(2.0)
    assert world.follower.state == PAUSED
    assert world.arm.joints == pytest.approx(where, abs=0.01)


def test_after_picking_something_up_your_hand_carries_on_and_a_fist_takes_over_the_jaws(world):
    world.pick(3, then=FOLLOWING)
    f = world.follower
    assert f.state == FOLLOWING and f.holding
    start = pose_of(world.arm.joints)
    assert cfg.REACH[0] <= start["r"] and start["z"] >= cfg.HEIGHT[0]   # where following can carry on from

    def hand(grip, moved=0.0):
        f.set_target({"hand": (moved, 0.0, 0.0), "grip": grip})
        world.run(0.04)

    for _ in range(25):     # an open hand: the jaws stay shut
        hand(cfg.GRIP_OPEN)
    assert f.sent[5] >= cfg.GRIP_CLOSED
    assert pose_of(world.arm.joints)["r"] == pytest.approx(start["r"], abs=5)    # and nothing jumped
    for k in range(25):     # your hand moves the arm as usual
        hand(cfg.GRIP_OPEN, 2.0 * k)
    assert pose_of(world.arm.joints)["r"] > start["r"] + 20
    hand(cfg.GRIP_SQUEEZE)  # a fist takes over...
    assert not f.holding
    for _ in range(50):     # ...and opening your hand lets go
        hand(cfg.GRIP_OPEN)
    assert world.arm.joints[5] == pytest.approx(cfg.GRIP_OPEN, abs=0.05)


def test_learns_how_to_grip_from_being_shown(world):
    shown = (6.0, -4.0, -12.0)      # the jaws' tips from the marker's middle, in its directions
    yaw = 0.3

    def put_it_in():
        if world.follower.routine.message.startswith("put a thing"):
            tips = world.scene.tips()[0]
            x, y, z = tips - turned(yaw) @ shown
            world.scene.things.append((11, x, y, z, yaw))
            world.follower.routine.ready = True
        return world.follower.state != ROUTINE

    world.follower.perform(lambda start, period: Teach(start, period, world.link, world.table, world.camera))
    world.run(0.2)
    assert world.run(60, until=put_it_in)
    teach = world.follower.routine
    print(teach.message)
    assert world.follower.state == PAUSED and world.follower.message == ""
    assert teach.grip[:2] == pytest.approx(shown[:2], abs=1.5)
    assert teach.grip[2] == pytest.approx(shown[2], abs=4)     # height, from how big the markers look, is less exact
    # Now it grips other things the same way.
    world.camera.grip = teach.grip
    world.arm.offset = shown[:2]
    world.scene.things = [t for t in world.scene.things if t[0] != 11]
    routine = world.pick(3)
    sideways, depth = world.off(3)
    assert routine.held
    assert sideways < 2
    assert depth == pytest.approx(-shown[2], abs=6)
