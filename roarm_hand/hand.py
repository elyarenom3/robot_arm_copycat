"""Finds your hand in a picture with MediaPipe and turns it into a target for the arm."""

import math
import os
import statistics
import urllib.request
from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp

from . import config as cfg
from .calibration import Calibration

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hand_landmarker.task")

PALM = (0, 5, 9, 13, 17)        # landmark numbers: wrist and knuckles
FINGERTIPS = (8, 12, 16, 20)


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH
    print("Downloading the hand-tracking model (8 MB, one time only)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH + ".part")
        os.replace(MODEL_PATH + ".part", MODEL_PATH)
    except OSError as e:
        raise SystemExit(f"Couldn't download the model ({e}).\nDownload {MODEL_URL}\n"
                         f"yourself and save it as {MODEL_PATH}")
    return MODEL_PATH


@dataclass
class Hand:
    points: list        # 21 (x, y) landmarks, 0..1 across the picture
    x: float            # palm centre
    y: float
    size: float         # palm size compared with the picture height; bigger is closer
    openness: float     # about 0.7-1.05 for a fist, 1.5-1.8 for an open hand
    lean: float = 0.0   # sideways tilt in the picture: 0 is upright, + is towards your right
    peace: bool = False # a peace sign: first two fingers up, the other two curled in
    aspect: float = 4 / 3   # the picture's width over its height
    time: float = 0.0   # when the picture was taken, in seconds


EDGE = 0.02         # any part of your hand this close to the picture's edge is out of it, or nearly
WRIST_LOW = 0.88    # your wrist this far down the picture: the camera misjudges your palm


def framing(hand):
    """Short advice if your hand is badly placed in the picture, else "". """
    if not hand.points:
        return ""
    xs, ys = zip(*hand.points)
    if distance(hand.size, hand.aspect) < 250:
        return "hand very close to the camera: move it back"
    if hand.points[0][1] > WRIST_LOW:
        return "wrist at the bottom edge: raise your hand or tilt the screen back"
    if min(ys) < EDGE:
        return "fingers past the top edge: lower your hand or tilt the screen forward"
    if min(xs) < EDGE or max(xs) > 1 - EDGE:
        return "hand at the edge: move it towards the middle"
    return ""


def mm_across(size):
    """How many mm one picture-height spans where a palm looks this big."""
    return cfg.PALM / max(size, 1e-3)


def distance(size, aspect):
    """Roughly how far a palm that looks this big is from the camera, in mm."""
    return mm_across(size) * aspect / 2 / math.tan(math.radians(cfg.CAMERA_FOV) / 2)


def measure(landmarks, world, aspect, seconds=0.0):
    """landmarks: 2D points in the picture. world: the same points in 3D, in metres."""
    def flat(i, j):
        return math.hypot((landmarks[i].x - landmarks[j].x) * aspect, landmarks[i].y - landmarks[j].y)

    def solid(i, j):
        a, b = world[i], world[j]
        return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))

    palm = max(solid(0, 9), 1e-6)
    fingers = [solid(0, tip) / palm for tip in FINGERTIPS]
    return Hand(
        points=[(p.x, p.y) for p in landmarks],
        x=sum(landmarks[i].x for i in PALM) / len(PALM),
        y=sum(landmarks[i].y for i in PALM) / len(PALM),
        # Palm length or width, whichever looks bigger, so tilting your hand matters less.
        size=max(flat(0, 9), flat(5, 17) / 0.75),
        openness=sum(fingers) / len(fingers),
        peace=min(fingers[:2]) > 1.5 and max(fingers[2:]) < 1.3,
        lean=math.atan2((landmarks[9].x - landmarks[0].x) * aspect, landmarks[0].y - landmarks[9].y),
        aspect=aspect,
        time=seconds,
    )


class HandTracker:
    def __init__(self, hands=1):
        """hands: the most hands it looks for in one picture."""
        vision = mp.tasks.vision
        self.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=hands,
            min_hand_detection_confidence=0.6,
        ))
        self.last_ms = -1

    def find_all(self, frame, seconds):
        """The hands in a camera picture. seconds must not go backwards."""
        self.last_ms = max(self.last_ms + 1, int(seconds * 1000))
        picture = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        found = self.landmarker.detect_for_video(picture, self.last_ms)
        h, w = frame.shape[:2]
        return [measure(flat, solid, w / h, seconds)
                for flat, solid in zip(found.hand_landmarks, found.hand_world_landmarks)]

    def find(self, frame, seconds):
        """The hand in a mirrored camera picture, or None."""
        hands = self.find_all(frame, seconds)
        return hands[0] if hands else None

    def close(self):
        self.landmarker.close()


def scale(v, a, b):
    """Where v sits between a and b, as 0..1 (works when a > b too)."""
    return min(1.0, max(0.0, (v - a) / (b - a)))


def mix(a, b, f):
    return a + (b - a) * f


def smoothing(cutoff, dt):
    """How far to move towards a new reading, for a filter that lets through changes slower than cutoff (Hz)."""
    return 1 / (1 + 1 / (2 * math.pi * cutoff * dt))


class Smooth:
    """Takes the shake out of a reading but hardly delays it when it changes quickly: a "one euro filter"
    (Casiez, Roussel and Vogel, 2012). still: Hz let through when the reading holds still. quick: how much
    more for each unit a second it changes."""

    def __init__(self, still, quick):
        self.still, self.quick = still, quick
        self.value = self.speed = self.time = None

    def __call__(self, value, now):
        if self.time is None or not 0 < now - self.time < 0.5:     # nothing recent to smooth it with
            self.value, self.speed, self.time = value, 0.0, now
            return value
        dt, self.time = now - self.time, now
        self.speed += ((value - self.value) / dt - self.speed) * smoothing(1.0, dt)
        self.value += (value - self.value) * smoothing(self.still + self.quick * abs(self.speed), dt)
        return self.value


GRIP_WINDOW = 0.25  # seconds of readings it looks at to tell whether your hand is opening or closing
GRIP_NOTICE = 0.1   # how long that takes to notice (seconds)
SHIFT_FADE = 2.0    # once your hand is open, what was made up for that fades over about this long (seconds)


class Still:
    """Readings of where the hand is, held while it opens or closes, and carried on after from where they
    were held: curling your fingers moves where the cameras think your palm is, by 5 cm or so, and makes it
    look bigger. What that moved is made up for while the hand stays closed, and let go over a few seconds
    once it's open again, so misreadings can't add up."""

    def __init__(self, most):
        """most: for each reading, the most that opening or closing the hand is taken to change it."""
        self.most = most
        self.shift = None       # added to each reading, to make up for what opening and closing moved
        self.held = None
        self.recent = deque()   # (time, reading) for the last GRIP_WINDOW, since it last changed shift
        self.time = None

    def __call__(self, where, hold, opened, now):
        """opened: the hand is open, so whatever was made up for can be let go."""
        self.shift = self.shift or (0.0,) * len(where)
        if opened and not hold and self.time is not None:
            fade = math.exp(-max(0.0, now - self.time) / SHIFT_FADE)
            self.shift = tuple(s * fade for s in self.shift)
        self.time = now
        self.recent.append((now, where))
        while self.recent[0][0] < now - GRIP_WINDOW:
            self.recent.popleft()
        if hold:
            if self.held is None:   # from just before your hand began to change: noticing it takes a moment
                before = [w for t, w in self.recent if t <= now - GRIP_NOTICE] or [self.recent[0][1]]
                self.held = tuple(m + s for m, s in zip(middle(before[-3:]), self.shift))
            return self.held
        if self.held is not None:
            after = tuple(m + s for m, s in zip(middle([w for t, w in self.recent][-3:]), self.shift))
            self.shift = tuple(s + min(most, max(-most, h - a))
                               for s, h, a, most in zip(self.shift, self.held, after, self.most))
            self.held = None
            self.recent.clear()
            self.recent.append((now, where))
        return tuple(w + s for w, s in zip(where, self.shift))


def middle(readings):
    """The median of each part of some readings: one reading that's well out doesn't count."""
    return tuple(statistics.median(parts) for parts in zip(*readings))


def across(hand, size):
    """How far right of the middle of its picture the hand is, in mm, for a palm that looks this big."""
    return (hand.x - 0.5) * hand.aspect * mm_across(size)


SEEN = 0.75     # how much of the picture's width the middle of your palm can cross with your whole hand in view


def sweep_scale(hand, size):
    """How many mm the gripper should move for each mm the hand does, for the hand crossing the picture to send
    the gripper cfg.SWEEP mm sideways, with a palm that looks this big."""
    return min(3.0, max(0.5, cfg.SWEEP / (SEEN * hand.aspect * mm_across(size))))


# Telling your hand from others the side camera sees.
SIDE_WINDOW = 1.0   # seconds of movement it compares
SIDE_MOVED = 40.0   # it only judges once the front camera's hand has moved this much in them (mm, from its average)
SIDE_APART = 0.2    # a hand this far across the side camera's picture from one moment to the next is another hand
SIDE_KEEP = 0.5     # how long it remembers a hand it has lost sight of (seconds)
SIDE_JUMP = 100.0   # mm: your hand seeming to jump this far in or out when the side camera sees it again
SIDE_LAG = 0.2      # the side camera's pictures can arrive up to this much later than the front camera's (seconds)


def compare(front, side):
    """How far two lists of (forward, up) positions spread out from their average (typically, in mm), and how
    closely they move together: 1 is exactly, 0 not at all and -1 the opposite way."""
    def spread(points):
        n = len(points)
        mx, my = sum(p[0] for p in points) / n, sum(p[1] for p in points) / n
        return [(x - mx, y - my) for x, y in points]

    a, b = spread(front), spread(side)
    aa = sum(x * x + y * y for x, y in a)
    bb = sum(x * x + y * y for x, y in b)
    ab = sum(x1 * x2 + y1 * y2 for (x1, y1), (x2, y2) in zip(a, b))
    n = len(a)
    return math.sqrt(aa / n), math.sqrt(bb / n), ab / math.sqrt(aa * bb) if aa * bb > 0 else 0.0


class Track:
    """One hand the side camera sees, followed from picture to picture."""

    def __init__(self, hand):
        self.hand = hand
        self.history = deque()      # (time, where the front camera's hand was, where this one was)
        self.mine = None            # whether it moves with your hand: True, False, or None until that's clear
        self.agree = 0.0            # how closely it does
        self.time = 0.0             # when it was last seen


class SidePick:
    """Which of the hands the side camera sees is yours: the one that moves with the hand the front camera
    follows. It can also see your other hand, or something it takes for a hand, and those don't."""

    def __init__(self, where, lag=SIDE_LAG):
        """where: where a hand is in the side camera's picture, as (forward, up) in mm. lag: how much later
        its pictures can arrive than the front camera's (seconds)."""
        self.where = where
        self.lag = lag
        self.tracks = []
        self.picked = None

    def __call__(self, now, front, hands):
        """now: the front camera's time. front: (forward, up) of the hand it sees, in mm. hands: the hands the
        side camera sees. Returns the Track of yours, or None if none of them is."""
        seen, free = [], list(self.tracks)
        for hand in hands:
            near = min(free, key=lambda t: math.dist((t.hand.x, t.hand.y), (hand.x, hand.y)), default=None)
            if near and math.dist((near.hand.x, near.hand.y), (hand.x, hand.y)) < SIDE_APART:
                free.remove(near)
            else:
                near = Track(hand)
                self.tracks.append(near)
            near.hand, near.time = hand, now
            near.history.append((now, front, self.where(hand)))
            self.judge(near, now)
            seen.append(near)
        self.tracks = [t for t in self.tracks if now - t.time < SIDE_KEEP]

        picked = self.picked if self.picked in seen else None
        mine = [t for t in seen if t.mine]
        if picked and (picked.mine or (picked.mine is None and not mine)):
            return picked
        if mine:
            self.picked = max(mine, key=lambda t: t.agree)
        else:           # nothing's clear yet: the one level with your hand, as the side camera stands
            unsure = [t for t in seen if t.mine is None]
            self.picked = min(unsure, key=lambda t: abs(self.where(t.hand)[1] - front[1]), default=None)
        return self.picked

    def judge(self, track, now):
        while track.history[0][0] < now - SIDE_WINDOW:
            track.history.popleft()
        times, front, side = zip(*track.history)
        if len(times) < 8 or times[-1] <= times[0]:
            return
        moved, side_moved, _ = compare(front, side)
        if moved < SIDE_MOVED:
            return      # your hand has hardly moved: no telling
        most = round(self.lag * (len(times) - 1) / (times[-1] - times[0]))
        track.agree = max(compare(front[:len(front) - late], side[late:])[2] for late in range(most + 1))
        if side_moved >= SIDE_MOVED / 4 and track.agree >= 0.6:
            track.mine = True
        elif side_moved < SIDE_MOVED / 4 or track.agree < 0.3:
            track.mine = False


class Mapper:
    """Turns hands into targets for the arm: where the hand is (mm, in the arm's directions: forward, left,
    up) and how the gripper should be. The arm follows how the hand moves from wherever it starts.

    With side=True a second camera looks at the hand from the side, square on to the first. In its picture,
    moving towards or away from the first camera is moving across, which it sees far more exactly than
    the first camera can judge from how big the palm looks. side_flip: towards the first camera is to the
    left in the side camera's picture, as when it stands on your left. calibration: how the side camera stands,
    as python check.py side measured it, which overrides side_flip."""

    def __init__(self, facing_me=False, use_depth=True, scale=cfg.SCALE, side=False, side_flip=False,
                 calibration=None):
        self.facing_me = facing_me
        self.use_depth = use_depth
        self.scale = scale
        self.side = side
        self.cal = calibration or Calibration(flip=side_flip)
        self.gain = scale           # the scale in use
        self.fine = False           # moving cfg.FINE times as far, for picking things up
        # Kept when you pause: which hand is yours stays known.
        self.pick = SidePick(self.side_place, max(SIDE_LAG, self.cal.delay + 0.1))
        self.fist = False
        self.reset()

    def reset(self):
        """Start afresh, as when the hand comes back after a while."""
        depth = cfg.SMOOTH if self.side else cfg.SMOOTH_DEPTH
        self.gain = self.scale      # None until it sees the hand, with the scale worked out from how far it is
        self.smooth = [Smooth(*cfg.SMOOTH), Smooth(*cfg.SMOOTH), Smooth(*depth)]
        self.smooth_lean = Smooth(*cfg.SMOOTH_ROLL)
        self.recent = deque()       # (time, openness) for the last GRIP_WINDOW
        self.still = Still((0.15, 0.15, 0.25))     # the palm's middle in the picture, and its size (log)
        self.still_side = Still((80.0,))            # how far forward the side camera sees it, in mm
        self.sizes = []             # (time, the palm's size) for the last few pictures
        self.flat = None            # without depth: the palm's size when first seen
        self.forward = 0.0          # with a side camera: how far forward the hand is, before smoothing
        self.offset = None          # added to what the side camera sees, from when it first saw the hand
        self.lost = None            # while it can't see the hand: (forward, the front camera's guess) then
        self.side_mm = Smooth(0.3, 0.0)     # mm across its picture; changes only as the hand nears or leaves it
        self.track = None           # the side camera's hand it went by last
        self.sure = None            # (forward, the front camera's guess) when it last knew it went by your hand
        self.labels = []            # (side camera's hand, "yours", "not yours" or "")
        self.origin = (0.0, 0.0, 0.0)   # added to the target, so that changing how far it moves doesn't jump it
        self.used = None            # how far it moved for the last target

    def moves(self):
        """How many times as far as your hand the gripper moves, or None until that's known."""
        return self.gain and self.gain * (cfg.FINE if self.fine else 1.0)

    def gripping(self, hand):
        """Whether the hand is opening or closing, or making a peace sign: cameras misjudge where it is and how
        big it looks then. It compares the middle one of the first three and of the last three openness
        readings in GRIP_WINDOW, as any one reading can be well out."""
        self.recent.append((hand.time, hand.openness))
        while self.recent[0][0] < hand.time - GRIP_WINDOW:
            self.recent.popleft()
        times, openness = zip(*self.recent)
        then, now = statistics.median(times[:3]), statistics.median(times[-3:])
        change = statistics.median(openness[-3:]) - statistics.median(openness[:3])
        return hand.peace or (now > then and abs(change) / (now - then) > cfg.GRIP_HOLD)

    def side_place(self, side, mm=None):
        """Where a hand is in the side camera's picture, as (forward, up) in mm from its middle, made up for
        how the side camera stands. mm: how many mm its picture's height spans there."""
        c = self.cal
        mm = (mm or mm_across(side.size)) * c.side_scale
        across, up = (side.x - 0.5) * side.aspect * (-1 if c.flip else 1), 0.5 - side.y
        cos, sin = math.cos(c.roll), math.sin(c.roll)
        return (across * cos + up * sin) * mm, (up * cos - across * sin) * mm

    def reach(self, hand, sides, size, up, right):
        """How far forward the hand is, in mm. While the side camera can't see the hand, it goes by how much
        bigger or smaller the palm looks to the front camera since it lost it."""
        if not self.use_depth:
            return 0.0
        guess = -distance(size, hand.aspect)
        if not self.side:
            return guess
        track = self.pick(hand.time, (guess, up), sides)
        self.labels = [(t.hand, "yours" if t is track else "not yours" if t.mine is False else "")
                       for t in self.pick.tracks if any(t.hand is h for h in sides)]
        if self.sure is None:
            self.sure = (self.forward, guess)
        if self.offset is not None and self.track.mine is False:
            # What it went by turned out not to be your hand: go back to where it last knew your hand was, and
            # on by how much nearer or further it has looked to the front camera since.
            self.forward = self.sure[0] + guess - self.sure[1]
            self.offset = self.lost = None
        if track is None:
            if self.lost is None:
                self.lost = (self.forward, guess)
            self.forward = self.lost[0] + guess - self.lost[1]
        else:
            if track is not self.track:     # another hand from before: how big it looks is judged afresh
                self.side_mm = Smooth(0.3, 0.0)
            side = track.hand
            mm = self.side_mm(mm_across(side.size), side.time)
            seen = self.side_place(side, mm)[0] - self.cal.cross * right
            # The side camera stays put, so the offset from when it first saw your hand is exact even after
            # losing it. But if your hand seems to have jumped, it went by something else: start from here.
            back = self.lost is not None or track is not self.track
            if self.offset is None or (back and abs(seen + self.offset - self.forward) > SIDE_JUMP):
                self.offset = self.forward - seen
            self.lost, self.track = None, track
            self.forward = seen + self.offset
        if track is None or track.mine:
            self.sure = (self.forward, guess)
        return self.forward

    def judged(self, sides):
        """For each hand the side camera sees: "yours" if the arm goes by it, "not yours" if it doesn't move with
        yours, or "" if that isn't known."""
        return [next((label for seen, label in self.labels if seen is hand), "") for hand in sides]

    def target(self, hand, sides=()):
        """sides: the hands the side camera sees, if there is one."""
        hold = self.gripping(hand)
        if self.use_depth:
            # The middle one of the last five: now and then one is a quarter out, which would jump the arm.
            self.sizes = [(t, v) for t, v in self.sizes[-4:] if 0 < hand.time - t < 0.25] + [(hand.time, hand.size)]
            size = statistics.median(v for _, v in self.sizes)
        else:
            size = self.flat = self.flat or hand.size
        opened = not self.fist
        x, y, size = self.still((hand.x, hand.y, math.log(size)), hold, opened, hand.time)
        size = math.exp(size)
        if self.gain is None:
            self.gain = sweep_scale(hand, size)
        right = (x - 0.5) * hand.aspect * mm_across(size)
        down = (y - 0.5) * mm_across(size)
        forward = self.reach(hand, sides, size, -down, right)
        if self.side:
            forward, = self.still_side((forward,), hold, opened, hand.time)
        right, down, forward = (f(v, hand.time) for f, v in zip(self.smooth, (right, down, forward)))
        # Your right is the arm's right when it faces the same way as you. Towards the camera is forward.
        where, s = (forward, right if self.facing_me else -right, -down), self.moves()
        if self.used is not None and s != self.used:    # carries on from where it is, at the new scale
            self.origin = tuple(o + w * (self.used - s) for o, w in zip(self.origin, where))
        self.used = s
        target = {"hand": tuple(o + w * s for o, w in zip(self.origin, where))}
        if hand.openness <= cfg.FIST:
            self.fist = True
        elif hand.openness >= cfg.LET_GO and not hand.peace:
            self.fist = False
        if self.fist:
            target["grip"] = cfg.GRIP_SQUEEZE
        elif not hand.peace:        # a peace sign leaves the gripper as it is
            target["grip"] = mix(cfg.GRIP_CLOSED, cfg.GRIP_OPEN, scale(hand.openness, cfg.FIST, cfg.OPEN))
        if abs(hand.lean) < 2 and not hold:     # with the hand upside down or changing, leave the jaws as they are
            lean = self.smooth_lean(hand.lean, hand.time)
            roll = math.copysign(max(0.0, abs(lean) - cfg.ROLL_SLACK) * cfg.ROLL_GAIN, lean)
            roll = min(cfg.ROLL_LIMIT, max(-cfg.ROLL_LIMIT, roll))
            target["roll"] = -roll if self.facing_me else roll
        return target


class PeaceSwitch:
    """Says when to switch the torch: once each time a peace sign is held for a moment."""

    def __init__(self):
        self.start = self.last = None
        self.done = False

    def update(self, peace, now):
        if peace:
            self.start = now if self.start is None else self.start
            self.last = now
            if not self.done and now - self.start >= cfg.PEACE_TIME:
                self.done = True
                return True
        elif self.start is not None and now - self.last > 0.3:     # shorter gaps are tracking glitches
            self.start, self.done = None, False
        return False
