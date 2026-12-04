"""Everything drawn on the video picture."""

import math

import cv2

from . import config as cfg
from .follower import FOLLOWING, HOMING
from .hand import scale
from .kinematics import points

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
WHITE, GREY, GREEN, ORANGE, RED = (255, 255, 255), (170, 170, 170), (0, 220, 0), (0, 170, 255), (60, 60, 255)


def text(frame, words, x, y, color=WHITE, size=0.5, thick=1):
    cv2.putText(frame, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def shade(frame, x0, y0, x1, y1):
    frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1] * 0.4).astype(frame.dtype)


def draw_hand(frame, hand):
    h, w = frame.shape[:2]
    dots = [(int(x * w), int(y * h)) for x, y in hand.points]
    for a, b in BONES:
        cv2.line(frame, dots[a], dots[b], WHITE, 2, cv2.LINE_AA)
    for dot in dots:
        cv2.circle(frame, dot, 4, ORANGE, -1, cv2.LINE_AA)


def draw_arm(frame, joints, x0, y0, side):
    """The arm seen from the side and from above, in two squares."""
    shade(frame, x0, y0, x0 + 2 * side, y0 + side)
    mm = side / 620
    path = [(0, -126), (0, 0)] + points(joints)
    ox, oy = x0 + int(60 * mm), y0 + int(side * 0.75)
    cv2.line(frame, (x0, oy + int(126 * mm)), (x0 + side, oy + int(126 * mm)), GREY, 1)
    dots = [(ox + int(r * mm), oy - int(z * mm)) for r, z in path]
    for a, b in zip(dots, dots[1:]):
        cv2.line(frame, a, b, GREEN, 3, cv2.LINE_AA)
    cx, cy = x0 + side + side // 2, y0 + int(side * 0.85)
    tip = [(cx - int(r * mm * math.sin(joints[0])), cy - int(r * mm * math.cos(joints[0]))) for r, _ in path]
    cv2.line(frame, (cx, cy), tip[-1], GREEN, 3, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 5, GREY, -1)
    text(frame, "side", x0 + 6, y0 + 16, GREY, 0.4)
    text(frame, "above", x0 + side + 6, y0 + 16, GREY, 0.4)


def draw(frame, follower, hand, fps, gripper_only=False):
    h, w = frame.shape[:2]
    m = cfg.FRAME_MARGIN
    cv2.rectangle(frame, (int(m * w), int(m * h)), (int((1 - m) * w), int((1 - m) * h)), GREY, 1)
    if hand:
        draw_hand(frame, hand)
    shade(frame, 0, 0, w, 84)
    shade(frame, 0, h - 26, w, h)
    if follower.state == FOLLOWING:
        text(frame, "GRIPPER FOLLOWING" if gripper_only else "FOLLOWING", 10, 28, GREEN, 0.75, 2)
    elif follower.state == HOMING:
        text(frame, "MOVING TO START", 10, 28, ORANGE, 0.75, 2)
    else:
        text(frame, "PAUSED - press SPACE to start", 10, 28, ORANGE, 0.75, 2)
    if hand:
        opened = scale(hand.openness, cfg.FIST, cfg.OPEN)
        words = "open" if opened == 1 else "closed" if opened == 0 else f"{100 * opened:.0f}% open"
        text(frame, f"hand: {words}  ({hand.openness:.2f}; closed below {cfg.FIST}, open above {cfg.OPEN})", 10, 52)
    else:
        text(frame, "no hand in view, so the arm holds still", 10, 52, ORANGE)
    text(frame, follower.message or f"{fps:.0f} fps", 10, 74, RED if follower.message else GREY, 0.45)
    if follower.link.joints:
        draw_arm(frame, follower.link.joints, w - 250, h - 26 - 125, 125)
    text(frame, "SPACE start/pause   H home   W/S tilt   A/D roll   Q quit", 10, h - 9, GREY, 0.45)
