"""Runs the real hand-tracking model on photos of a fist and an open hand."""

import os

import cv2
import numpy as np
import pytest

from roarm_hand import config as cfg
from roarm_hand.hand import Hand, HandTracker, Mapper, PeaceSwitch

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
    m = Mapper()
    middle = place(m)
    assert place(m, x=0.6) - middle == pytest.approx([0, -0.1 * 4 / 3 * 475, 0], abs=0.1)
    assert place(m, y=0.6) - middle == pytest.approx([0, 0, -0.1 * 475], abs=0.1)
    # A quarter bigger is four fifths as far away: 10 cm closer.
    assert place(m, size=0.25)[0] - middle[0] == pytest.approx(0.2 * 497, abs=1)
    half = Mapper(scale=0.5)
    assert place(half, x=0.6) - place(half) == pytest.approx([0, -0.05 * 4 / 3 * 475, 0], abs=0.1)


def test_without_depth_only_the_first_distance_counts():
    m = Mapper(use_depth=False)
    middle = place(m)
    assert place(m, size=0.3)[0] == middle[0]
    assert place(m, x=0.6, size=0.3) - middle == pytest.approx([0, -0.1 * 4 / 3 * 475, 0], abs=0.1)


def test_opening_and_closing_the_hand_doesnt_move_it_in_or_out():
    """The palm looks a little bigger as a fist, which would otherwise look like reaching out."""
    m = Mapper()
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


def test_smooths_out_shake_without_much_delay():
    rng = np.random.default_rng(1)
    m = Mapper()
    times = np.arange(0, 3, 1 / 30)
    shaky = [place(m, x=0.5 + rng.normal(0, 1 / 640), y=0.5 + rng.normal(0, 1 / 480),
                   size=0.2 * (1 + rng.normal(0, 0.01)), time=t) for t in times]
    shake = np.std(shaky[30:], axis=0)
    print("shake left in mm (forward, left, up):", np.round(shake, 2))
    assert max(shake[1:]) < 0.4     # was 1 mm
    assert shake[0] < 1.5           # was 5 mm
    # Moving at 30 cm a second, it's at most a frame or so behind.
    m = Mapper()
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
    m = Mapper(side=True)
    start = m.target(hand(), hand())["hand"]
    moved = m.target(hand(size=0.3), hand(x=0.6))["hand"]     # how big the palm looks to the Mac doesn't count
    assert moved[0] - start[0] == pytest.approx(0.1 * 4 / 3 * 475, abs=0.1)
    flipped = Mapper(side=True, side_flip=True)
    start = flipped.target(hand(), hand())["hand"]
    assert flipped.target(hand(), hand(x=0.6))["hand"][0] - start[0] == pytest.approx(-0.1 * 4 / 3 * 475, abs=0.1)


def test_when_the_side_camera_loses_the_hand_in_and_out_stays_put():
    m = Mapper(side=True)
    assert m.target(hand(), None)["hand"][0] == 0             # not seen yet
    first = m.target(hand(), hand(x=0.6))["hand"][0]
    assert first == 0                                         # no jump when it first sees the hand
    assert m.target(hand(size=0.3), None)["hand"][0] == first
    again = m.target(hand(), hand(x=0.3))["hand"][0]          # seen somewhere else: carries on from there
    assert again == first
    assert m.target(hand(), hand(x=0.4))["hand"][0] - again == pytest.approx(0.1 * 4 / 3 * 475, abs=0.1)
