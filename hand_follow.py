#!/usr/bin/env python3
"""Steer a Waveshare RoArm-M3 with your hand, using your webcam. See README.md."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2

from roarm_hand import calibration
from roarm_hand import config as cfg
from roarm_hand.display import draw
from roarm_hand.follower import FOLLOWING, HOMING, Follower
from roarm_hand.hand import HandTracker, Mapper, PeaceSwitch
from roarm_hand.link import ArmError, HttpLink, SerialLink
from roarm_hand.side import SideCamera
from roarm_hand.sim import SimLink

WINDOW = "RoArm-M3 hand follow"
LOG = Path(__file__).with_name("last_follow.json")   # what the cameras saw in the last 2 minutes, to find problems with


def open_camera(source, side=False):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)       # less delay, on cameras that can
    if not cap.isOpened():
        if side:
            raise SystemExit(f"Couldn't open camera {source} for the side view. Lock the iPhone and stand it still "
                             "near the Mac, then run python check.py cameras to see which number it is.")
        raise SystemExit("Couldn't open the camera. Allow camera access for your terminal in System Settings > "
                         "Privacy & Security > Camera, then restart the terminal. Or try --camera 1.")
    return cap


def run(link, cap, args, side_cap=None):
    """side_cap: a second camera looking at your hand from the side, if there is one."""
    tracker = HandTracker()
    cal = calibration.load()
    if cal and cal.fov and cal.camera == args.camera:
        cfg.CAMERA_FOV = cal.fov        # measured by python check.py side
    if side_cap is not None and cal:
        print(f"Using the cameras' calibration from {cal.when}: {cal.describe()}.\n"
              "If you've moved the iPhone or the Mac since, run python check.py side again.")
        if args.side_flip and not cal.flip:
            print("--side-flip disagrees with the calibration, which found the iPhone on your right. "
                  "Going by the calibration.")
    elif side_cap is not None:
        print("Run python check.py side first, so in and out makes up for how the iPhone stands.")
    mapper = Mapper(args.facing_me, not args.no_depth, args.scale, side_cap is not None, args.side_flip,
                    cal if side_cap is not None else None)
    peace = PeaceSwitch()
    follower = Follower(link, args.speed, args.gripper_only)
    follower.start()
    cv2.namedWindow(WINDOW)
    print("Ready. Click the video window, show your hand, and press SPACE to start.")
    start = last = time.monotonic()
    side = SideCamera(side_cap, start) if side_cap else None
    if side:
        side.start()
    fps, missed, warned, told = 0.0, 0, False, False
    log = deque(maxlen=3600)
    try:
        while True:
            ok, frame = cap.read()
            now = time.monotonic()
            if not ok:
                missed += 1
                if missed > 30:
                    print("The camera stopped sending pictures.")
                    break
                time.sleep(0.03)
                continue
            missed = 0
            frame = cv2.flip(frame, 1)      # like a mirror: your right is on the right
            hand = tracker.find(frame, now - start)
            sides, side_picture = side.latest(now) if side else ([], None)
            if follower.state != FOLLOWING:
                mapper.gain = mapper.scale      # worked out afresh until you start, so the video shows what it'll be
            target = mapper.target(hand, sides) if hand else None
            if target:
                follower.set_target(target)
            judged = mapper.judged(sides) if hand else [""] * len(sides)
            log.append([round(now - start, 3), seen(hand), [seen(h) + [j] for h, j in zip(sides, judged)],
                        [round(v, 1) for v in target["hand"]] if target else None, follower.state,
                        round(side.fps) if side else None])
            if side and side.error and not warned:
                print(side.error + " In and out goes by the Mac's camera only.")
                warned = True
            if "not yours" in judged and not told:
                print("The side camera sees a hand that doesn't move with yours, probably your other hand, and goes "
                      "by the Mac's camera instead. Keep anything hand-shaped out of the side camera's view.")
                told = True
            if peace.update(bool(hand and hand.peace), now):
                follower.toggle_light()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
            last = now
            draw(frame, follower, hand, fps, args.gripper_only, args.facing_me,
                 (sides, judged, side_picture, side.fps) if side else None, mapper.moves(), mapper.fine)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == ord(" "):
                mapper.reset()
                follower.toggle()
            elif key == ord("f"):
                mapper.fine = not mapper.fine
            elif key == ord("l"):
                follower.toggle_light()
            elif key == ord("h"):
                follower.ask(HOMING)
            elif key in (ord("w"), ord("s")):
                follower.nudge("tilt", -0.1 if key == ord("w") else 0.1, cfg.TILT_LIMIT)
            elif key in (ord("a"), ord("d")):
                follower.nudge("roll", -0.1 if key == ord("a") else 0.1, cfg.ROLL_LIMIT)
    finally:
        follower.stop()
        tracker.close()
        cap.release()
        if side:
            side.stop()
            side_cap.release()
        LOG.write_text(json.dumps({"args": vars(args),
                                   "columns": ["time", "front", "side", "target", "state", "side fps"],
                                   "hand": ["x", "y", "size", "openness", "aspect", "side: whose"],
                                   "frames": list(log)}))
        cv2.destroyAllWindows()
        print("Stopped. The arm holds its position.")


def seen(hand):
    return [round(v, 4) for v in (hand.x, hand.y, hand.size, hand.openness, hand.aspect)] if hand else None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Steer a RoArm-M3 with your hand.")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--serial", metavar="PORT", help="USB port of the arm (default: find it automatically)")
    how.add_argument("--ip", help="use WiFi instead of USB, e.g. 192.168.4.1")
    how.add_argument("--dry-run", action="store_true", help="use a pretend arm, shown on screen")
    ap.add_argument("--gripper-only", action="store_true", help="only the gripper follows your hand")
    ap.add_argument("--speed", type=float, default=1.0, help="0.3 is slow and careful, 1 is normal")
    ap.add_argument("--scale", type=lambda text: None if text == "auto" else float(text), default=cfg.SCALE,
                    help="mm the gripper moves for each mm your hand moves, such as 0.5 for fine work. The default, "
                         "auto, works it out when you press SPACE so that moving your hand across the picture swings "
                         "the arm from one side to the other")
    ap.add_argument("--camera", default="0", help="camera number (default 0) or a video file")
    ap.add_argument("--facing-me", action="store_true", help="the arm faces you instead of the way you face")
    ap.add_argument("--no-depth", action="store_true", help="don't reach in and out with hand distance")
    ap.add_argument("--side-camera", metavar="NUMBER",
                    help="a second camera, such as an iPhone, looking at your hand from the side, for exact depth")
    ap.add_argument("--side-flip", action="store_true",
                    help="the side camera is on your left; not needed once python check.py side has measured it")
    args = ap.parse_args(argv)
    if not 0.1 <= args.speed <= 1.5:
        ap.error("--speed must be between 0.1 and 1.5")
    if args.scale is not None and not 0.1 <= args.scale <= 5:
        ap.error("--scale must be between 0.1 and 5")
    if args.side_camera and args.no_depth:
        ap.error("--side-camera is for reaching in and out, which --no-depth turns off")
    if args.side_camera and args.side_camera == args.camera:
        ap.error("--side-camera must be a different camera from --camera")
    return args


def main():
    args = parse_args()
    cap = open_camera(args.camera)
    side_cap = open_camera(args.side_camera, side=True) if args.side_camera else None
    try:
        link = SimLink() if args.dry_run else HttpLink(args.ip) if args.ip else SerialLink(args.serial)
    except ArmError as e:
        raise SystemExit(str(e))
    try:
        if not args.dry_run:
            link.read_joints()
        else:
            link.poll()
        run(link, cap, args, side_cap)
    except ArmError as e:
        raise SystemExit(str(e))
    finally:
        link.close()


if __name__ == "__main__":
    main()
