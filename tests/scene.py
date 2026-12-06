"""A pretend camera above the table, for the table camera's tests: it draws the markers where a real one would
see them, on the things and on the pretend arm's gripper."""

import math

import cv2
import numpy as np

from roarm_hand import config as cfg
from roarm_hand.table import DICTIONARY, GRIPPER, TABLE, TableCalibration, gripper_frame, rotation, square, turned

# The gripper's marker: 60 mm back from the jaws' tips along their axis and 25 mm across, facing back up it.
MOUNT = [*cv2.Rodrigues(np.diag([1.0, -1.0, -1.0]) @ turned(0.4))[0].ravel(), -25.0, 10.0, -60.0]


def looking_down(height=650.0, at=(220.0, 0.0), spot=(150.0, 60.0), spin=0.3, fov=70.0, bend=-0.04,
                 size=(1280, 720), mount=MOUNT, turn=1):
    """How a camera stands that's this high above the table (mm), straight above spot, looking at a point on
    the table; spin turns its picture."""
    eye = np.array([*spot, TABLE + height])
    ahead = np.array([*at, TABLE]) - eye
    ahead /= np.linalg.norm(ahead)
    hint = np.array([math.cos(spin), math.sin(spin), 0.0])
    right = np.cross(ahead, hint)
    right /= np.linalg.norm(right)
    down = np.cross(ahead, right)
    r = np.array([right, down, ahead])
    return TableCalibration(size=size, focal=size[0] / 2 / math.tan(math.radians(fov) / 2), bend=bend,
                            place=[*cv2.Rodrigues(r)[0].ravel(), *(-r @ eye)], mount=list(mount), turn=turn)


class Scene:
    def __init__(self, arm, cal, things=(), bend=(0.0, 0.0, 0.0)):
        """cal: how the camera really stands. things: (number, x, y, z, yaw) of each marked thing. bend: how far
        the gripper really is from where its joint angles put it (mm), as the arm bends under its own weight; or
        a function giving that for where they put it."""
        self.arm, self.cal = arm, cal
        self.things = list(things)
        self.bend = bend if callable(bend) else (lambda tips, b=np.array(bend, float): b)
        self.hidden = False         # the gripper's marker is covered up
        self.images = {}

    def tips(self):
        tips, frame = gripper_frame(self.arm.joints, self.cal.turn)
        return tips + self.bend(tips), frame

    def picture(self):
        w, h = self.cal.size
        img = np.full((h, w), 150, np.uint8)
        for number, x, y, z, yaw in self.things:
            self.paste(img, number, cfg.MARKER, np.array([x, y, z]) + square(cfg.MARKER) @ turned(yaw).T)
        # The gripper hides what's under it: a dark shape from its tips to its marker, 25 mm round.
        tips, frame = self.tips()
        corners = self.cal.gripper_corners(self.arm.joints) + self.bend(gripper_frame(self.arm.joints)[0])
        ring = [frame @ [25 * math.cos(a), 25 * math.sin(a), 0.0] for a in np.linspace(0, 2 * math.pi, 12)]
        body = np.array([p + c for p in (tips, corners.mean(axis=0)) for c in ring])
        cv2.fillConvexPoly(img, np.round(self.cal.project(body)).astype(np.int32), 40)
        if not self.hidden:
            self.paste(img, GRIPPER, cfg.GRIPPER_MARKER, corners)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def paste(self, img, number, size, corners):
        """Draw a marker with a white edge round it, its corners at these points."""
        if number not in self.images:
            self.images[number] = cv2.copyMakeBorder(
                cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICTIONARY), number, 60, borderBits=1),
                12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        picture = self.images[number]
        to = self.cal.project(corners).astype(np.float32)
        x0, y0 = np.floor(to.min(axis=0) - 30).astype(int)
        x1, y1 = np.ceil(to.max(axis=0) + 30).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, img.shape[1]), min(y1, img.shape[0])
        if x1 <= x0 or y1 <= y0:
            return
        edge = np.float32([[11.5, 11.5], [71.5, 11.5], [71.5, 71.5], [11.5, 71.5]])
        warp = cv2.getPerspectiveTransform(edge, (to - [x0, y0]).astype(np.float32))
        part = cv2.warpPerspective(picture, warp, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(picture, 255), warp, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        region = img[y0:y1, x0:x1].astype(np.float32)
        a = mask.astype(np.float32) / 255
        img[y0:y1, x0:x1] = np.round(region * (1 - a) + part * a).astype(np.uint8)
