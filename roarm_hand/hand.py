"""Finds your hand in a picture with MediaPipe and turns it into a target for the arm."""

import math
import os
import urllib.request
from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp

from . import config as cfg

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
    def __init__(self):
        vision = mp.tasks.vision
        self.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
        ))
        self.last_ms = -1

    def find(self, frame, seconds):
        """The hand in a mirrored camera picture, or None. seconds must not go backwards."""
        self.last_ms = max(self.last_ms + 1, int(seconds * 1000))
        picture = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        found = self.landmarker.detect_for_video(picture, self.last_ms)
        if not found.hand_landmarks:
            return None
        h, w = frame.shape[:2]
        return measure(found.hand_landmarks[0], found.hand_world_landmarks[0], w / h, seconds)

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


class Steady:
    """A palm's size, held while the hand opens or closes (cameras misjudge it then) and carried on smoothly
    after, so that doesn't look like the hand moving."""

    def __init__(self):
        self.fix = 1.0      # corrects the size for how opening or closing the hand misread it
        self.held = None    # the size held meanwhile
        self.size = None    # the last size given

    def __call__(self, size, hold):
        size *= self.fix
        if hold:
            self.held = self.held or self.size or size
            return self.held
        if self.held:
            self.fix *= self.held / size
            size, self.held = self.held, None
        self.size = size
        return size


def across(hand, size):
    """How far right of the middle of its picture the hand is, in mm, for a palm that looks this big."""
    return (hand.x - 0.5) * hand.aspect * mm_across(size)


class Mapper:
    """Turns hands into targets for the arm: where the hand is (mm, in the arm's directions: forward, left,
    up) and how the gripper should be. The arm follows how the hand moves from wherever it starts.

    With side=True a second camera looks at the hand from the side, square on to the first. In its picture,
    moving towards or away from the first camera is moving across, which it sees far more exactly than
    the first camera can judge from how big the palm looks. side_flip: towards the first camera is to the
    left in the side camera's picture, as when it stands on your left."""

    def __init__(self, facing_me=False, use_depth=True, scale=cfg.SCALE, side=False, side_flip=False):
        self.facing_me = facing_me
        self.use_depth = use_depth
        self.scale = scale
        self.side = side
        self.side_flip = side_flip
        self.fist = False
        self.reset()

    def reset(self):
        """Start afresh, as when the hand comes back after a while."""
        depth = cfg.SMOOTH if self.side else cfg.SMOOTH_DEPTH
        self.smooth = [Smooth(*cfg.SMOOTH), Smooth(*cfg.SMOOTH), Smooth(*depth)]
        self.smooth_lean = Smooth(*cfg.SMOOTH_ROLL)
        self.recent = deque()       # (time, openness) for the last tenth of a second
        self.front, self.from_side = Steady(), Steady()
        self.flat = None            # without depth: the palm's size when first seen
        self.forward = 0.0          # with a side camera: how far forward the hand is, before smoothing
        self.offset = None          # added to what the side camera sees; None while it can't see the hand

    def gripping(self, hand):
        """Whether the hand is opening or closing, or making a peace sign: cameras misjudge its size then."""
        self.recent.append((hand.time, hand.openness))
        while self.recent[0][0] < hand.time - 0.1:
            self.recent.popleft()
        then, was = self.recent[0]
        return hand.peace or (hand.time > then and abs(hand.openness - was) / (hand.time - then) > cfg.GRIP_HOLD)

    def reach(self, hand, side, size, hold):
        """How far forward the hand is, in mm. When the side camera can't see it, it stays where it was."""
        if not self.use_depth:
            return 0.0
        if not self.side:
            return -distance(size, hand.aspect)
        if side is None:
            self.offset = None
            return self.forward
        seen = across(side, self.from_side(side.size, hold)) * (-1 if self.side_flip else 1)
        if self.offset is None:         # just seen again: carry on from where it was
            self.offset = self.forward - seen
        self.forward = seen + self.offset
        return self.forward

    def target(self, hand, side=None):
        """side: the same hand seen by the side camera, if it sees it."""
        hold = self.gripping(hand)
        if self.use_depth:
            size = self.front(hand.size, hold)
        else:
            size = self.flat = self.flat or hand.size
        right = across(hand, size)
        down = (hand.y - 0.5) * mm_across(size)
        forward = self.reach(hand, side, size, hold)
        right, down, forward = (f(v, hand.time) for f, v in zip(self.smooth, (right, down, forward)))
        s = self.scale
        # Your right is the arm's right when it faces the same way as you. Towards the camera is forward.
        target = {"hand": (forward * s, (right if self.facing_me else -right) * s, -down * s)}
        if hand.openness <= cfg.FIST:
            self.fist = True
        elif hand.openness >= cfg.LET_GO and not hand.peace:
            self.fist = False
        if self.fist:
            target["grip"] = cfg.GRIP_SQUEEZE
        elif not hand.peace:        # a peace sign leaves the gripper as it is
            target["grip"] = mix(cfg.GRIP_CLOSED, cfg.GRIP_OPEN, scale(hand.openness, cfg.FIST, cfg.OPEN))
        if abs(hand.lean) < 2:      # with the hand upside down, leave the jaws as they are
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
