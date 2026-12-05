import json
import math
from pathlib import Path

import numpy as np
import pytest

from roarm_hand import config as cfg
from roarm_hand.kinematics import points
from roarm_hand.link import ArmError
from roarm_hand.plotter import READY, Plotter, pace
from roarm_hand.sim import FakeArm, SimLink
from sticky import MEASURED, StickyArm

PAPER = -60.0       # height of the gripper when the pen touches
TOUCHES = [(200, -55, PAPER), (200, 55, PAPER), (270, 0, PAPER)]


def realistic_arm():
    """Sags and sticks about as much as a real one was measured to."""
    arm = FakeArm()
    arm.sag = [-0.010, 0.011, 0.045, 0.004, 0.0, 0.0]
    arm.friction = [0.015, 0.011, 0.011, 0.015, 0.015, 0.0]
    return arm


def tip(arm):
    r, z = points(arm.joints)[2]
    return np.array([r * math.cos(arm.joints[0]), r * math.sin(arm.joints[0]), z])


def run(job, look=lambda: None):
    for _ in job:
        look()


@pytest.fixture
def plotter(clock):
    link = SimLink(realistic_arm())
    link.delay = cfg.REPORT_DELAY
    p = Plotter(link)
    run(p.get_ready())
    p.set_paper(TOUCHES)
    return p


def test_pace_is_smooth_and_hits_both_ends():
    steps = pace([(0, 0), (50, 0), (50, 50)], 20)
    speeds = np.linalg.norm(np.diff(steps, axis=0), axis=1) / 0.04
    assert tuple(steps[0]) == (0, 0) and tuple(steps[-1]) == (50, 50)
    assert speeds.max() <= 20.1
    corner = np.argmin(np.linalg.norm(steps - (50, 0), axis=1))
    assert speeds[corner - 1] < 10
    assert len(pace([(1, 1), (1, 1)], 20)) == 1


def test_pace_slows_for_tight_curves_only():
    def fastest(path):
        steps = pace(path, 30, bend=60)
        return np.percentile(np.linalg.norm(np.diff(steps, axis=0), axis=1) / 0.04, 90)
    letter = [(4 * math.cos(a), 4 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 60)]
    face = [(40 * math.cos(a), 40 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 300)]
    assert fastest(letter) == pytest.approx(math.sqrt(60 * 4), rel=0.15)      # a 4 mm curve at 15 mm/s
    assert fastest(face) == pytest.approx(30, rel=0.02)
    assert fastest([(0, 0), (100, 0)]) == pytest.approx(30, rel=0.02)


def test_draws_accurately_despite_sag_and_friction(plotter):
    arm = plotter.link.arm
    heights = []
    run(plotter.practice(), lambda: heights.append(tip(arm)[2] - PAPER))
    assert min(heights) > 1                     # practising never marks the paper
    circle = [(235 + 30 * math.cos(a), 30 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 100)]
    ink = []
    run(plotter.draw(circle), lambda: ink.append(tip(arm)))
    ink = np.array([t for t in ink if t[2] <= PAPER])
    off = np.abs(np.linalg.norm(ink[:, :2] - (235, 0), axis=1) - 30)
    assert np.percentile(off, 95) < 1.5
    around = np.unwrap(np.arctan2(ink[:, 1], ink[:, 0] - 235))
    assert np.ptp(around) > 1.95 * math.pi      # the pen stayed down all the way round
    assert ink[:, 2].min() > PAPER - cfg.PEN_PRESS - 2
    assert tip(arm)[2] > PAPER + cfg.PEN_LIFT - 3


@pytest.mark.parametrize("too_low", [0, 4])
@pytest.mark.parametrize("arm", [dict(), dict(friction=(150, 70, 60, 30, 25, 20), grip=0.6)], ids=["sticky", "stickier"])
def test_small_letters_keep_their_shape_on_a_sticky_arm(clock, arm, too_low):
    """Even if the paper is higher than the set-up said, so that the pen presses too hard."""
    link = SimLink(StickyArm(PAPER, **arm))
    link.delay = 0.05
    p = Plotter(link)
    run(p.get_ready())
    p.set_paper([(x, y, PAPER - too_low) for x, y, _ in TOUCHES])
    run(p.practice())
    link.arm.ink.clear()
    letters = []
    for y in (45, 20, -5, -30):     # o and u, 8 mm wide
        ring = [(235 + 6 * math.cos(a), y + 4 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40)]
        cup = [(255 - 7 * math.sin(a), y + 4 * math.cos(a)) for a in np.linspace(0, math.pi, 30)]
        letters += [ring, cup]
    for letter in letters:
        run(p.draw(letter))
    wanted, ink = np.vstack(letters), np.array(link.arm.ink)[::5]
    off = np.linalg.norm(ink[:, None] - wanted[None], axis=2)
    # Drawing at 15 mm/s rather than 50 got these to under 1.2 and 3 mm, but a real arm shook at that speed.
    assert np.median(off.min(axis=1)) < 1.4 and np.percentile(off.min(axis=1), 95) < 3.3
    assert np.percentile(off.min(axis=0), 95) < 2.5         # nothing missing
    assert np.median(link.arm.force[-5000:]) < 1.5          # and it doesn't press harder and harder
    p.finish()
    assert link.arm.strength[0] == 16


def test_draws_without_jolting_on_a_measured_arm(clock):
    """A drawing someone made, on a pretend arm fitted to the log of their real one. Changing the push on the
    joints suddenly made the real arm jolt, which zig-zagged the lines and broke them up."""
    link = SimLink(StickyArm(PAPER, **MEASURED))
    link.delay = 0.035
    p = Plotter(link)
    run(p.get_ready())
    p.set_paper(TOUCHES)
    run(p.practice())
    link.arm.ink.clear()
    changes, start = [], clock.now
    for line in json.loads((Path(__file__).parent / "data" / "face.json").read_text()):
        def look():
            if p.down:
                changes.append(max(abs(a - b) for a, b in zip(lead, p.lead)))
            lead[:] = p.lead
        lead = list(p.lead)
        run(p.draw(line), look)
    assert max(changes) < 0.01                      # radians per step: about half a degree
    assert clock.now - start < 120
    lines = json.loads((Path(__file__).parent / "data" / "face.json").read_text())
    wanted = np.vstack([np.linspace(a, b, 10) for line in lines for a, b in zip(line, line[1:])])
    ink = np.array(link.arm.ink)[::4]
    off = np.linalg.norm(ink[:, None] - wanted[None], axis=2)
    assert np.median(off.min(axis=1)) < 1.2 and np.percentile(off.min(axis=1), 95) < 3
    assert np.percentile(off.min(axis=0), 95) < 2.3             # nothing missing: 2 at 30 mm/s rather than 50


def test_refuses_what_it_cannot_reach_before_moving(plotter):
    before = len(plotter.link.arm.commands)
    with pytest.raises(ArmError, match="reach"):
        run(plotter.along([plotter.end(), (500, 0, 0)], 50))
    with pytest.raises(ArmError, match="set it up"):
        run(plotter.along([(200, -50, -40), (200, 50, -40)], 50))      # doesn't start where the arm is
    assert len(plotter.link.arm.commands) == before


@pytest.mark.parametrize("height, problem", [(-115.0, "stick out more"), (0.0, "sticks out too far")])
def test_refuses_a_pen_that_cannot_reach_the_whole_paper(plotter, height, problem):
    with pytest.raises(ArmError, match=problem):
        plotter.set_paper([(x, y, height) for x, y, _ in TOUCHES])


@pytest.mark.parametrize("height", [-103.0, -60.0, -26.0])
def test_every_part_of_the_paper_can_be_drawn_on(clock, height):
    """With long and short pens. Getting back to the middle never lowers the pen."""
    p = Plotter(SimLink())
    run(p.get_ready())
    p.set_paper([(x, y, height) for x, y, _ in TOUCHES])
    for x in (*cfg.PAPER_X, READY[0]):
        for y in (*cfg.PAPER_Y, 0):
            run(p.draw([(x, y)]))
            heights = []
            run(p.get_ready(), lambda: heights.append(p.end()[2]))
            # The pretend arm has no paper, so each landing makes the plotter think it's a little lower.
            assert min(heights) > p.height(x, y, cfg.PEN_LIFT) - 1


def test_moves_after_a_long_rest(plotter, clock):
    clock.now += 120        # while you draw on the screen
    run(plotter.draw([(220, 0), (230, 0)]))


def test_stops_when_blocked_or_not_answering(plotter):
    plotter.link.arm.stuck = {0}
    with pytest.raises(ArmError, match="blocked"):
        run(plotter.draw([(220, -70), (220, 70)]))
    plotter.link.arm.stuck = set()
    run(plotter.get_ready())
    plotter.link.received = lambda text: None
    with pytest.raises(ArmError, match="stopped answering"):
        run(plotter.practice())


def test_jaws_stop_on_a_pen_without_straining(plotter):
    arm = plotter.link.arm
    run(plotter.jaws(cfg.GRIP_OPEN))
    assert arm.joints[5] == pytest.approx(cfg.GRIP_OPEN, abs=0.03)

    def pen():
        if arm.joints[5] >= 2.8:
            arm.stuck = {5}
    run(plotter.jaws(cfg.GRIP_SQUEEZE), pen)
    assert 0.1 < plotter.target[5] - arm.joints[5] < 0.3
