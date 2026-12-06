"""Everything drawn on the video picture."""

import math

import cv2

from . import config as cfg
from .follower import FOLLOWING, HOMING
from .hand import distance, framing, scale
from .kinematics import points

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
WHITE, GREY, GREEN, ORANGE, RED = (255, 255, 255), (170, 170, 170), (0, 220, 0), (0, 170, 255), (60, 60, 255)


def text(frame, words, x, y, color=WHITE, size=0.5, thick=1):
    cv2.putText(frame, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def shade(frame, x0, y0, x1, y1):
    frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1] * 0.4).astype(frame.dtype)


def draw_hand(frame, hand, dim=False):
    h, w = frame.shape[:2]
    dots = [(int(x * w), int(y * h)) for x, y in hand.points]
    for a, b in BONES:
        cv2.line(frame, dots[a], dots[b], GREY if dim else WHITE, 2, cv2.LINE_AA)
    for dot in dots:
        cv2.circle(frame, dot, 4, GREY if dim else ORANGE, -1, cv2.LINE_AA)


def draw_arm(frame, joints, x0, y0, side, facing_me=False):
    """The arm in three squares: from the side, from above, and its jaws.

    The last two are drawn the way you see them from where you sit.
    """
    shade(frame, x0, y0, x0 + 3 * side, y0 + side)
    mm = side / 620
    path = [(0, -126), (0, 0)] + points(joints)

    ox, oy = x0 + int(60 * mm), y0 + int(side * 0.75)
    cv2.line(frame, (x0, oy + int(126 * mm)), (x0 + side, oy + int(126 * mm)), GREY, 1)
    dots = [(ox + int(r * mm), oy - int(z * mm)) for r, z in path]
    for a, b in zip(dots, dots[1:]):
        cv2.line(frame, a, b, GREEN, 3, cv2.LINE_AA)
    for dot in dots[1:-1]:
        cv2.circle(frame, dot, 4, ORANGE, -1, cv2.LINE_AA)

    # An arm facing you starts at the far side, so its drawing is turned around.
    way = -1 if facing_me else 1
    cx, cy = x0 + side + side // 2, y0 + int(side * (0.2 if facing_me else 0.85))
    reach = path[-1][0] * mm * way
    tip = (cx - int(reach * math.sin(joints[0])), cy - int(reach * math.cos(joints[0])))
    cv2.line(frame, (cx, cy), tip, GREEN, 3, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 5, ORANGE, -1, cv2.LINE_AA)

    cx, cy = x0 + 2 * side + side // 2, y0 + int(side * 0.55)
    gap = side * (0.04 + 0.24 * scale(joints[5], cfg.GRIP_CLOSED, cfg.GRIP_OPEN))
    cos, sin = math.cos(joints[4] * way), math.sin(joints[4] * way)
    for x in (-gap, gap):
        ends = [(int(cx + x * cos - y * sin), int(cy + x * sin + y * cos)) for y in (-side * 0.2, side * 0.2)]
        cv2.line(frame, *ends, GREEN, 5, cv2.LINE_AA)

    for i, name in enumerate(("side", "above", "jaws")):
        text(frame, name, x0 + i * side + 6, y0 + 16, GREY, 0.4)


def draw_side(frame, hands, judged, picture, fps, width=192, top=92):
    """What the side camera sees, small, in the top right corner. judged: for each of its hands, "yours",
    "not yours" (greyed out) or "" (not known)."""
    h, w = frame.shape[:2]
    if picture is not None:
        picture = picture.copy()
        for hand, whose in zip(hands, judged):
            draw_hand(picture, hand, dim=whose == "not yours")
        small = cv2.resize(picture, (width, round(width * picture.shape[0] / picture.shape[1])))
        frame[top:top + small.shape[0], w - width - 8:w - 8] = small
        top += small.shape[0]
    if "yours" in judged:
        words, color = "side: sees your hand", GREEN
    elif "not yours" in judged:
        words, color = "side: not your hand", ORANGE
    else:
        words, color = ("side: sees a hand", GREEN) if hands else ("side: no hand", ORANGE)
    words += f", {fps:.0f} fps"
    shade(frame, w - width - 8, top, w - 8, top + 20)
    text(frame, words, w - width - 4, top + 15, color, 0.45)


def draw(frame, follower, hand, fps, gripper_only=False, facing_me=False, side=None, gain=None, fine=False):
    """side: (hands, judged, picture, fps) from the side camera, if there is one; see draw_side. gain: how many
    times as far as your hand the gripper moves. fine: it's been cut down for picking things up."""
    h, w = frame.shape[:2]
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
        words = "peace sign" if hand.peace else "open" if opened == 1 else "closed" if opened == 0 else f"{100 * opened:.0f}% open"
        away = distance(hand.size, hand.aspect) / 10
        text(frame, f"hand: {words}  ({hand.openness:.2f}; closed below {cfg.FIST}, open above {cfg.OPEN})"
                    f"   {away:.0f} cm away" + (f", arm moves x{gain:.1f}" if gain else ""), 10, 52)
    if fine:
        text(frame, "FINE", w - 200, 28, GREEN, 0.7, 2)
    else:
        text(frame, "no hand in view, so the arm holds still", 10, 52, ORANGE)
    if follower.light:
        text(frame, "TORCH ON", w - 130, 28, (0, 255, 255), 0.7, 2)
    advice = framing(hand) if hand else ""
    text(frame, follower.message or advice or f"{fps:.0f} fps", 10, 74,
         RED if follower.message else ORANGE if advice else GREY, 0.45)
    if side:
        draw_side(frame, *side)
    if follower.link.joints:
        draw_arm(frame, follower.link.joints, w - 375, h - 26 - 125, 125, facing_me)
    text(frame, "SPACE start/pause   F fine   H home   W/S tilt   A/D turn jaws   L torch   Q quit", 10, h - 9, GREY,
         0.45)
