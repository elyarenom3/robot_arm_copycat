"""Runs the real hand-tracking model on photos of a fist and an open hand."""

import math
import os
import random

import cv2
import numpy as np
import pytest

from roarm_hand import config as cfg
from roarm_hand.follower import Follower, Motion
from roarm_hand.hand import SEEN, Hand, HandTracker, Mapper, PeaceSwitch, framing, mm_across
from roarm_hand.kinematics import HOME
from roarm_hand.sim import SimLink

DATA = os.path.join(os.path.dirname(__file__), "data")


def camera_picture(name, x=320, y=240, height=300):
    """The photo on a plain 640x480 picture, centred at x, y."""
    photo = cv2.imread(os.path.join(DATA, name))
    photo = cv2.resize(photo, None, fx=height / photo.shape[0], fy=height / photo.shape[0])
    big = np.full((960, 1280, 3), 235, np.uint8)
    h, w = photo.shape[:2]
    top, left = 240 + y - h // 2, 320 + x - w // 2
    big[top:top + h, left:left + w] = photo
    return big[240:720, 320:960].copy()


def see(*pictures):
    tracker = HandTracker()
    hands = [tracker.find(p, i / 30) for i, p in enumerate(pictures)]
    tracker.close()
    return hands[-1]


@pytest.mark.parametrize("flip", [False, True], ids=["one hand", "other hand"])
@pytest.mark.parametrize("name, grip", [("fist.jpg", cfg.GRIP_SQUEEZE), ("open_hand.jpg", cfg.GRIP_OPEN)])
def test_open_hand_opens_and_fist_closes(name, grip, flip):
    picture = camera_picture(name)
    if flip:
        picture = cv2.flip(picture, 1)
    hand = see(picture, picture)
    assert hand, "no hand found"
    assert Mapper().target(hand)["grip"] == pytest.approx(grip)


def test_empty_picture_has_no_hand():
    assert see(np.full((480, 640, 3), 235, np.uint8)) is None


def test_moving_the_hand_in_the_picture():
    left = see(camera_picture("open_hand.jpg", x=200))
    right = see(camera_picture("open_hand.jpg", x=440))
    assert left.x < right.x - 0.2
    small = see(camera_picture("open_hand.jpg", height=200))
    big = see(camera_picture("open_hand.jpg", height=300))
    assert big.size / small.size == pytest.approx(1.5, abs=0.15)


def hand(x=0.5, y=0.5, size=0.2, openness=1.7, lean=0.0, time=0.0, peace=False):
    """A hand as the tracker would report it. All at the same time, nothing is smoothed."""
    return Hand([], x, y, size, openness, lean, peace, 4 / 3, time)


def place(mapper, **kw):
    return np.array(mapper.target(hand(**kw))["hand"])     # forward, left, up


def test_directions():
    m = Mapper()
    middle = place(m)
    assert place(m, x=0.6)[1] < middle[1]       # your right -> the arm's right
    assert place(Mapper(facing_me=True), x=0.6)[1] > middle[1]
    assert place(m, y=0.4)[2] > middle[2]       # up
    assert place(m, size=0.25)[0] > middle[0]   # towards the camera -> reaches out


def test_moves_as_far_as_the_hand():
    # A palm 20% of the picture's height: the picture is 475 mm high there, and about 50 cm away.
    m = Mapper(scale=1)
    middle = place(m)
    assert place(m, x=0.6) - middle == pytest.approx([0, -0.1 * 4 / 3 * 475, 0], abs=0.1)
    assert place(m, y=0.6) - middle == pytest.approx([0, 0, -0.1 * 475], abs=0.1)
    # A quarter bigger is four fifths as far away: 10 cm closer.
    assert place(m, size=0.25)[0] - middle[0] == pytest.approx(0.2 * 497, abs=1)
    half = Mapper(scale=0.5)
    assert place(half, x=0.6) - place(half) == pytest.approx([0, -0.05 * 4 / 3 * 475, 0], abs=0.1)



def test_fine_moves_the_arm_less_without_jumping_it():
    m = Mapper(scale=2)
    middle = place(m)
    right = place(m, x=0.6)
    m.fine = True
    assert m.moves() == 2 * cfg.FINE
    assert place(m, x=0.6) == pytest.approx(right)          # it carries on from where it is
    fine = place(m, x=0.7)
    assert fine - right == pytest.approx((right - middle) * cfg.FINE, abs=0.1)
    m.fine = False
    assert place(m, x=0.7) == pytest.approx(fine)
    assert place(m, x=0.8) - fine == pytest.approx(right - middle, abs=0.1)
    assert Mapper().moves() is None         # worked out once it sees your hand

def test_says_when_your_hand_is_badly_placed_in_the_picture():
    def at(x, y, size=0.2):
        """An open hand with its knuckles at x, y: the wrist below them and the fingertips above."""
        points = [(x, y)] * 21
        points[0] = (x, y + size)
        for tip in (8, 12, 16, 20):
            points[tip] = (x, y - 0.9 * size)
        return Hand(points, x, y + size / 5, size, 1.7)

    assert framing(at(0.5, 0.45)) == ""
    assert "bottom" in framing(at(0.5, 0.74, size=0.17))     # as in a real run, with the palm 77% down
    assert "top" in framing(at(0.5, 0.15))
    assert "edge" in framing(at(0.99, 0.45))
    assert "close" in framing(at(0.5, 0.5, size=0.4))
    assert framing(Hand([], 0.5, 0.95, 0.2, 1.7)) == ""     # nothing to go by


@pytest.mark.parametrize("away", [0.35, 0.5, 0.8])
def test_crossing_the_picture_swings_the_arm_from_side_to_side(away):
    """However far your hand is from the camera when you press SPACE."""
    size = 0.2 * 0.5 / away         # a palm 20% of the picture's height is 50 cm away
    m = Mapper()
    m.target(hand(size=size))
    left, right = (place(m, x=0.5 + side * SEEN / 2, size=size)[1] for side in (-1, 1))
    assert left - right == pytest.approx(cfg.SWEEP)
    assert m.gain == pytest.approx(cfg.SWEEP / (SEEN * 4 / 3 * mm_across(size)))
    m.reset()                       # SPACE: worked out again, from where your hand is now
    m.target(hand(size=size * 2))
    assert m.gain == pytest.approx(min(3, 2 * cfg.SWEEP / (SEEN * 4 / 3 * mm_across(size))))


def test_the_arm_turns_as_far_as_it_can_when_your_hand_crosses_the_picture():
    follower = Follower(SimLink())
    follower.motion = Motion(HOME, 1.0)
    m = Mapper()
    m.target(hand())
    turned = [follower.place(*place(m, x=0.5 + side * SEEN / 2))["base"] for side in (-1, 1, -1)]
    assert turned[1:] == pytest.approx([-cfg.BASE, cfg.BASE])


def test_without_depth_only_the_first_distance_counts():
    m = Mapper(use_depth=False, scale=1)
    middle = place(m)
    assert place(m, size=0.3)[0] == middle[0]
    assert place(m, x=0.6, size=0.3) - middle == pytest.approx([0, -0.1 * 4 / 3 * 475, 0], abs=0.1)


def test_opening_and_closing_the_hand_doesnt_move_it_in_or_out():
    """The palm looks a little bigger as a fist, which would otherwise look like reaching out."""
    m = Mapper(scale=1)
    t = iter(np.arange(0, 10, 1 / 30))
    for _ in range(15):
        before = place(m, time=next(t))
    for f in np.linspace(0, 1, 8):      # a quarter of a second to close
        place(m, openness=1.7 - 0.9 * f, size=0.2 * (1 + 0.08 * f), time=next(t))
    for _ in range(30):
        fist = place(m, openness=0.8, size=0.216, time=next(t))
    assert fist == pytest.approx(before, abs=2)
    for _ in range(30):
        closer = place(m, openness=0.8, size=0.216 * 1.25, time=next(t))
    assert closer[0] - fist[0] == pytest.approx(0.2 * 497, abs=5)      # still reaches out when you do


def closing(m, rng, seconds=1.0, start=0.0, shut=True):
    """A still hand closing (or opening) as the cameras see it: the middle of the palm drops a tenth of the
    picture and the palm looks 8% bigger as a fist, with the readings' usual shake and an odd one well out."""
    out = []
    for t in np.arange(0, seconds, 1 / 30):
        f = min(1.0, max(0.0, (t - 0.3) / 0.3))          # closes between 0.3 and 0.6 s
        f = f if shut else 1 - f
        size = 0.2 * (1 + 0.08 * f) * (1 + rng.normal(0, 0.02)) * (0.75 if rng.random() < 0.05 else 1)
        out.append(place(m, y=0.5 + 0.1 * f + rng.normal(0, 0.003), size=size,
                         openness=1.7 - 0.8 * f + rng.normal(0, 0.05), time=start + t))
    return np.array(out)


def test_closing_a_still_hand_hardly_moves_it():
    rng = np.random.default_rng(1)
    m = Mapper(scale=1)
    places = closing(m, rng)
    shut = places[-8:].mean(axis=0) - places[:8].mean(axis=0)
    assert np.abs(shut).max() < 10          # it would be 48 mm down and 37 mm in otherwise
    places = closing(m, rng, start=1.0, shut=False)
    assert np.abs(places[-8:].mean(axis=0) - places[:8].mean(axis=0)).max() < 10
    assert np.abs(m.still.shift).max() < 0.04   # back about where it started, and the rest fades


def test_a_still_hand_stays_put_whatever_the_readings_do():
    """Shaky readings, with some well out, used to add up to the arm drifting away."""
    rng = np.random.default_rng(2)
    m = Mapper(scale=1)
    places = np.array([place(m, size=0.2 * (1 + rng.normal(0, 0.03)) * (0.75 if rng.random() < 0.05 else 1),
                             openness=1.45 + rng.normal(0, 0.08), y=0.5 + rng.normal(0, 0.003), time=t)
                       for t in np.arange(0, 60, 1 / 30)])
    off = np.abs(places - places[:30].mean(axis=0))
    assert off[:, 2].max() < 10                 # up and down
    assert np.median(off[:, 0]) < 15            # in and out, which the old way had typically 10 cm out, or more


def test_smooths_out_shake_without_much_delay():
    rng = np.random.default_rng(1)
    m = Mapper(scale=1)
    times = np.arange(0, 3, 1 / 30)
    shaky = [place(m, x=0.5 + rng.normal(0, 1 / 640), y=0.5 + rng.normal(0, 1 / 480),
                   size=0.2 * (1 + rng.normal(0, 0.01)), time=t) for t in times]
    shake = np.std(shaky[30:], axis=0)
    print("shake left in mm (forward, left, up):", np.round(shake, 2))
    assert max(shake[1:]) < 0.4     # was 1 mm
    assert shake[0] < 1.5           # was 5 mm
    # Moving at 30 cm a second, it's at most a frame or so behind.
    m = Mapper(scale=1)
    speed = 0.3 / (4 / 3 * 0.475)   # picture widths a second
    moved = [place(m, x=0.2 + speed * t, time=t)[1] for t in times[:30]]
    exact = -(speed * times[29] - 0.3) * 4 / 3 * 475
    assert abs(moved[-1] - exact) < 15


def test_gripper_follows_gradually():
    grips = [Mapper().target(hand(openness=o))["grip"] for o in (1.0, 1.35, 1.4, 1.45, 1.7)]
    assert grips == sorted(grips, reverse=True)
    assert len(set(grips)) == 5


@pytest.mark.parametrize("name, grip", [("fist.jpg", cfg.GRIP_SQUEEZE), ("open_hand.jpg", cfg.GRIP_OPEN)])
def test_tilting_the_hand_turns_the_jaws(name, grip):
    """Also checks that tilting doesn't open or close the gripper by accident."""
    picture = camera_picture(name, height=260)
    upright = see(picture).lean
    for degrees in (-50, -25, 25, 50):      # + is clockwise on screen, towards your right
        turn = cv2.getRotationMatrix2D((320, 240), -degrees, 1)
        hand = see(cv2.warpAffine(picture, turn, (640, 480), borderValue=(235, 235, 235)))
        assert np.degrees(hand.lean - upright) == pytest.approx(degrees, abs=6)
        assert Mapper().target(hand)["grip"] == pytest.approx(grip)


def test_jaw_directions():
    assert Mapper().target(hand(lean=0.7))["roll"] == pytest.approx(0.6)
    assert Mapper().target(hand(lean=-0.7))["roll"] == pytest.approx(-0.6)
    assert Mapper(facing_me=True).target(hand(lean=0.7))["roll"] == pytest.approx(-0.6)
    assert Mapper().target(hand(lean=0.08))["roll"] == 0        # small tilts keep the jaws level
    assert Mapper().target(hand(lean=1.9))["roll"] == cfg.ROLL_LIMIT
    assert "roll" not in Mapper().target(hand(lean=3.0))        # upside down


def test_a_fist_stays_closed_until_the_hand_clearly_opens():
    m = Mapper()
    grips = [m.target(hand(openness=o))["grip"] for o in (1.7, 1.2, 1.35, 1.4, 1.2, 1.45)]
    assert grips[0] == cfg.GRIP_OPEN
    assert grips[1:5] == [cfg.GRIP_SQUEEZE] * 4
    assert grips[5] < 2


def test_peace_sign_is_recognised_and_leaves_the_gripper_alone():
    peace = see(camera_picture("peace.jpg"))
    assert peace.peace
    assert not see(camera_picture("fist.jpg")).peace
    assert not see(camera_picture("open_hand.jpg")).peace
    m = Mapper()
    assert "grip" not in m.target(peace)
    m.target(hand(openness=0.8))
    assert m.target(peace)["grip"] == cfg.GRIP_SQUEEZE      # still holding what the fist held


def test_torch_switches_once_per_peace_sign():
    def switches(frames):
        switch = PeaceSwitch()
        return [i for i, peace in enumerate(frames) if switch.update(peace, i / 30)]

    assert len(switches([True] * 90)) == 1                              # held for 3 s
    assert switches([True] * 10 + [False] * 30) == []                   # too short
    assert len(switches([True] * 10 + [False] * 3 + [True] * 20)) == 1  # a glitch in the middle
    assert len(switches(([True] * 30 + [False] * 30) * 2)) == 2


def test_a_side_camera_sees_in_and_out():
    """Moving towards the Mac is moving across the side camera's picture."""
    m = Mapper(side=True, scale=1)
    start = m.target(hand(), [hand()])["hand"]
    moved = m.target(hand(size=0.3), [hand(x=0.6)])["hand"]   # how big the palm looks to the Mac doesn't count
    assert moved[0] - start[0] == pytest.approx(0.1 * 4 / 3 * 475, abs=0.1)
    flipped = Mapper(side=True, side_flip=True, scale=1)
    start = flipped.target(hand(), [hand()])["hand"]
    assert flipped.target(hand(), [hand(x=0.6)])["hand"][0] - start[0] == pytest.approx(-0.1 * 4 / 3 * 475, abs=0.1)


def test_when_the_side_camera_loses_the_hand_the_front_camera_fills_in():
    m = Mapper(side=True, scale=1)
    assert m.target(hand(), [])["hand"][0] == 0               # not seen yet
    first = m.target(hand(), [hand(x=0.6)])["hand"][0]
    assert first == 0                                         # no jump when it first sees the hand
    # Lost, then the palm looks a quarter bigger to the front camera: about 10 cm closer.
    assert m.target(hand(), [])["hand"][0] == 0
    assert m.target(hand(size=0.25), [])["hand"][0] == pytest.approx(0.2 * 497, abs=1)
    # Seen again 0.1 further across: exactly that far from where it was first seen, whatever the guess was.
    assert m.target(hand(size=0.25), [hand(x=0.7)])["hand"][0] == pytest.approx(0.1 * 4 / 3 * 475, abs=0.1)


def in_and_out(seconds, y=0.5, other=None, misjudged=1.0, shake=0.0, every=1.5, late=0.0):
    """What the cameras see, 30 times a second, while your hand moves 10 cm towards the Mac and back from 50 cm
    away: (how far forward it is, the front camera's hand, the side camera's hands). other: where another hand
    is in the side camera's picture; it stays put. misjudged: how many times too far the front camera thinks
    your hand moves. shake: how much it misjudges the palm's size from one picture to the next. every: seconds
    to move there and back. late: how much later the side camera's pictures arrive."""
    focal = 4 / 3 / 2 / math.tan(math.radians(cfg.CAMERA_FOV) / 2)
    noise = random.Random(1)
    for i in range(int(seconds * 30)):
        t = i / 30
        forward = 100 * math.sin(2 * math.pi * t / every)
        size = cfg.PALM * focal / (500 - misjudged * forward) * (1 + noise.gauss(0, shake))
        side = hand(x=0.5 + 100 * math.sin(2 * math.pi * (t - late) / every) / (4 / 3 * 475), time=t)
        yield forward, hand(y=y, size=size, time=t), ([hand(*other, size=0.13, time=t)] if other else []) + [side]


def test_the_side_camera_goes_by_the_hand_that_moves_with_yours():
    """As when your other hand rests in its view. The hand still at first looks more like yours, being about
    as high as it, so it goes by that until your hand moves."""
    m = Mapper(side=True)
    for i, (forward, front, sides) in enumerate(in_and_out(3, y=0.7, other=(0.44, 0.73))):
        m.target(front, sides)
        if i == 0:
            assert m.judged(sides) == ["yours", ""]
        if i >= 30:     # then it follows your hand, and makes up for how it moved meanwhile, as the front camera saw
            assert m.judged(sides) == ["not yours", "yours"]
            assert m.forward == pytest.approx(forward, abs=30)      # the front camera's guess is 2 pictures behind


def test_with_only_something_that_doesnt_move_with_your_hand_it_goes_by_the_front_camera():
    m = Mapper(side=True)
    for i, (forward, front, sides) in enumerate(in_and_out(3, other=(0.44, 0.73))):
        m.target(front, sides[:1])
        if i == 60:
            assert m.judged(sides[:1]) == ["not yours"]
            offset = m.forward - forward
        if i > 60:      # the front camera judges how far by how big your palm looks: exactly, 2 pictures late
            assert m.forward - forward == pytest.approx(offset, abs=60)     # it moves 200 mm


@pytest.mark.parametrize("how", [dict(misjudged=3, shake=0.03), dict(every=0.5, late=0.15)],
                         ids=["front camera misjudges it", "side camera's pictures come late"])
def test_your_hand_stays_yours(how):
    m = Mapper(side=True)
    for forward, front, sides in in_and_out(6, **how):
        m.target(front, sides)
        assert m.judged(sides) == ["yours"]
        assert m.pick.tracks[0].mine is not False
