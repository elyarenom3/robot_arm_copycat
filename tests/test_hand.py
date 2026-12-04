"""Runs the real hand-tracking model on photos of a fist and an open hand."""

import os

import cv2
import numpy as np
import pytest

from roarm_hand import config as cfg
from roarm_hand.hand import Hand, HandTracker, Mapper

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
@pytest.mark.parametrize("name, grip", [("fist.jpg", cfg.GRIP_CLOSED), ("open_hand.jpg", cfg.GRIP_OPEN)])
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


def hand(x=0.5, y=0.5, size=0.3, openness=1.0, lean=0.0):
    return Hand([], x, y, size, openness, lean)


def test_directions():
    m = Mapper()
    assert m.target(hand(x=0.9))["base"] < -0.8      # your right -> the arm's right
    assert m.target(hand(x=0.1))["base"] > 0.8
    assert Mapper(facing_me=True).target(hand(x=0.9))["base"] > 0.8
    assert m.target(hand(y=0.1))["z"] == pytest.approx(cfg.HEIGHT[1])
    assert m.target(hand(y=0.9))["z"] == pytest.approx(cfg.HEIGHT[0])


def test_reach():
    m = Mapper()
    middle = m.target(hand(size=0.3))["r"]
    assert middle == pytest.approx(sum(cfg.REACH) / 2)
    assert m.target(hand(size=0.31))["r"] == pytest.approx(middle)      # small changes are ignored
    assert m.target(hand(size=0.6))["r"] == pytest.approx(cfg.REACH[1])
    assert m.target(hand(size=0.1))["r"] == pytest.approx(cfg.REACH[0])
    flat = Mapper(use_depth=False)
    flat.target(hand(size=0.3))
    assert flat.target(hand(size=0.6))["r"] == pytest.approx(middle)


def test_gripper_follows_gradually():
    grips = [Mapper().target(hand(openness=o))["grip"] for o in (1.0, 1.3, 1.37, 1.44, 1.7)]
    assert grips == sorted(grips, reverse=True)
    assert len(set(grips)) == 5


@pytest.mark.parametrize("name, grip", [("fist.jpg", cfg.GRIP_CLOSED), ("open_hand.jpg", cfg.GRIP_OPEN)])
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
    assert Mapper().target(hand(lean=0.7))["roll"] == pytest.approx(0.75)
    assert Mapper().target(hand(lean=-0.7))["roll"] == pytest.approx(-0.75)
    assert Mapper(facing_me=True).target(hand(lean=0.7))["roll"] == pytest.approx(-0.75)
    assert Mapper().target(hand(lean=0.15))["roll"] == 0        # small tilts keep the jaws level
    assert Mapper().target(hand(lean=1.9))["roll"] == cfg.ROLL_LIMIT
    assert "roll" not in Mapper().target(hand(lean=3.0))        # upside down
