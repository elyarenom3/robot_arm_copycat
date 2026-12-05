#!/usr/bin/env python3
"""Steer a Waveshare RoArm-M3 with your hand, using your webcam. See README.md."""

import argparse
import time

import cv2

from roarm_hand import config as cfg
from roarm_hand.display import draw
from roarm_hand.follower import HOMING, Follower
from roarm_hand.hand import HandTracker, Mapper, PeaceSwitch
from roarm_hand.link import ArmError, HttpLink, SerialLink
from roarm_hand.side import SideCamera
from roarm_hand.sim import SimLink

WINDOW = "RoArm-M3 hand follow"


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
    mapper = Mapper(args.facing_me, not args.no_depth, args.scale, side_cap is not None, args.side_flip)
    peace = PeaceSwitch()
    follower = Follower(link, args.speed, args.gripper_only)
    follower.start()
    cv2.namedWindow(WINDOW)
    print("Ready. Click the video window, show your hand, and press SPACE to start.")
    start = last = time.monotonic()
    side = SideCamera(side_cap, start) if side_cap else None
    if side:
        side.start()
    fps, missed, warned = 0.0, 0, False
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
            seen_side = side.latest(now) if side else (None, None)
            if hand:
                follower.set_target(mapper.target(hand, seen_side[0]))
            if side and side.error and not warned:
                print(side.error + " In and out stays where it is.")
                warned = True
            if peace.update(bool(hand and hand.peace), now):
                follower.toggle_light()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
            last = now
            draw(frame, follower, hand, fps, args.gripper_only, args.facing_me, seen_side if side else None)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == ord(" "):
                mapper.reset()
                follower.toggle()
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
        cv2.destroyAllWindows()
        print("Stopped. The arm holds its position.")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Steer a RoArm-M3 with your hand.")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--serial", metavar="PORT", help="USB port of the arm (default: find it automatically)")
    how.add_argument("--ip", help="use WiFi instead of USB, e.g. 192.168.4.1")
    how.add_argument("--dry-run", action="store_true", help="use a pretend arm, shown on screen")
    ap.add_argument("--gripper-only", action="store_true", help="only the gripper follows your hand")
    ap.add_argument("--speed", type=float, default=1.0, help="0.3 is slow and careful, 1 is normal")
    ap.add_argument("--scale", type=float, default=cfg.SCALE,
                    help="mm the gripper moves for each mm your hand moves; 0.5 for fine work")
    ap.add_argument("--camera", default="0", help="camera number (default 0) or a video file")
    ap.add_argument("--facing-me", action="store_true", help="the arm faces you instead of the way you face")
    ap.add_argument("--no-depth", action="store_true", help="don't reach in and out with hand distance")
    ap.add_argument("--side-camera", metavar="NUMBER",
                    help="a second camera, such as an iPhone, looking at your hand from the side, for exact depth")
    ap.add_argument("--side-flip", action="store_true",
                    help="use this if the side camera is on your left (python check.py side tells you)")
    args = ap.parse_args(argv)
    if not 0.1 <= args.speed <= 1.5:
        ap.error("--speed must be between 0.1 and 1.5")
    if not 0.1 <= args.scale <= 5:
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
