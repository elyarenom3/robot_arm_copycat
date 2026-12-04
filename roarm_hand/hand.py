"""Finds your hand in a picture with MediaPipe and turns it into a target for the arm."""

import math
import os
import urllib.request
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


def measure(landmarks, world, aspect):
    """landmarks: 2D points in the picture. world: the same points in 3D, in metres."""
    def flat(i, j):
        return math.hypot((landmarks[i].x - landmarks[j].x) * aspect, landmarks[i].y - landmarks[j].y)

    def solid(i, j):
        a, b = world[i], world[j]
        return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))

    return Hand(
        points=[(p.x, p.y) for p in landmarks],
        x=sum(landmarks[i].x for i in PALM) / len(PALM),
        y=sum(landmarks[i].y for i in PALM) / len(PALM),
        # Palm length or width, whichever looks bigger, so tilting your hand matters less.
        size=max(flat(0, 9), flat(5, 17) / 0.75),
        openness=sum(solid(0, tip) for tip in FINGERTIPS) / len(FINGERTIPS) / max(solid(0, 9), 1e-6),
        lean=math.atan2((landmarks[9].x - landmarks[0].x) * aspect, landmarks[0].y - landmarks[9].y),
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
        return measure(found.hand_landmarks[0], found.hand_world_landmarks[0], w / h)

    def close(self):
        self.landmarker.close()


def scale(v, a, b):
    """Where v sits between a and b, as 0..1 (works when a > b too)."""
    return min(1.0, max(0.0, (v - a) / (b - a)))


def mix(a, b, f):
    return a + (b - a) * f


class Mapper:
    """Turns hands into arm targets."""

    def __init__(self, facing_me=False, use_depth=True):
        self.facing_me = facing_me
        self.use_depth = use_depth
        self.reset()

    def reset(self):
        """Make the hand's next distance from the camera the middle of the arm's reach."""
        self.start_size = None
        self.depth = 0.0

    def target(self, hand):
        u = scale(hand.x, cfg.FRAME_MARGIN, 1 - cfg.FRAME_MARGIN)   # 0 = left of the picture
        v = scale(hand.y, cfg.FRAME_MARGIN, 1 - cfg.FRAME_MARGIN)   # 0 = top
        if self.start_size is None:
            self.start_size = hand.size
        if self.use_depth:
            # Log, so moving your hand closer or further has an even effect.
            depth = math.log(max(hand.size, 1e-3) / self.start_size)
            slack = math.log(1 + cfg.DEPTH_SLACK)
            self.depth = min(max(self.depth, depth - slack), depth + slack)
        # Your right is the arm's right when it faces the same way as you.
        turn = mix(-cfg.BASE, cfg.BASE, u)
        limit = math.log(cfg.DEPTH_RATIO)
        target = {
            "base": turn if self.facing_me else -turn,
            "r": mix(*cfg.REACH, scale(self.depth, -limit, limit)),
            "z": mix(*cfg.HEIGHT, 1 - v),
            "grip": mix(cfg.GRIP_CLOSED, cfg.GRIP_OPEN, scale(hand.openness, cfg.FIST, cfg.OPEN)),
        }
        if abs(hand.lean) < 2:      # with the hand upside down, leave the jaws as they are
            roll = math.copysign(max(0.0, abs(hand.lean) - cfg.ROLL_SLACK) * cfg.ROLL_GAIN, hand.lean)
            roll = min(cfg.ROLL_LIMIT, max(-cfg.ROLL_LIMIT, roll))
            target["roll"] = -roll if self.facing_me else roll
        return target
