#!/usr/bin/env python3
"""Checks to run before following your hand for the first time, in this order:

    python check.py camera      your webcam sees your hand opening and closing (no arm needed)
    python check.py cameras     every camera with its number, to find your iPhone's
    python check.py side        measures how a side camera (--side-camera N) stands, for hand_follow.py
    python check.py arm         the arm answers; nothing is told to move
    python check.py gripper     only the gripper moves
    python check.py move        the whole arm makes small, slow moves

And for drawing with a pen:

    python check.py circles     circles in the air, each with different motor settings, to see which is smoothest
    python check.py slow        slow moves, timed by the motors themselves or sent in small steps, to see which jitter
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from hand_follow import open_camera
from roarm_hand import calibration
from roarm_hand import config as cfg
from roarm_hand.calibration import Calibration
from roarm_hand.display import draw_hand, text
from roarm_hand.follower import FOLLOWING, PAUSED, Follower
from roarm_hand.hand import HandTracker, Mapper, distance, framing, mm_across
from roarm_hand.kinematics import points, pose_of
from roarm_hand.link import ArmError, HttpLink, SerialLink, grip_cmd, joints_cmd, strength_cmd
from roarm_hand.plotter import ALL, PERIOD, READY, Plotter, pace

WINDOW = "Hand check"
MOVE_TIME = 3.0     # seconds for each move in check_move
SIDE_READY = 2.0    # seconds to get ready for each part of check_side
SIDE_STEPS = [      # the parts of check_side: (name, what to do, seconds)
    ("still", "hold your open hand still, palm towards the Mac", 3.0),
    ("in_out", "move your hand to the Mac and back, 3 times", 6.0),
    ("sideways", "move your hand left and right, 3 times", 6.0),
    ("up_down", "move your hand up and down, 3 times", 6.0),
]
PAUSE = 1.5         # seconds between announcing a move and making it
CIRCLES_LOG = Path(__file__).with_name("circles_log.json")
SLOW_LOG = Path(__file__).with_name("slow_log.json")
STEPS = 4096 / (2 * math.pi)    # motor steps in a radian
SLOW = 3.0                      # seconds for each move in check_slow

# Each circle changes one thing from the first, so whichever looks smoother shows what fixes the jitter.
# On one arm, the jitter only came while moving, and only moving faster made it less: slowly, the shoulder and
# elbow stick and slip. Neither the extra push, the strength of any motor, gentle starts and stops (with or
# without a speed), holding the wrist or the jaws still, nor asking where the arm is less often made a difference.
# Steps twice as often fill the arm's queue of commands ("Queue full"), so it drops some.
#   push      the extra push to beat friction, learned during a first lap
#   base      the base motor's strength: its push for how far off it is. 16 is the arm's own setting
#   strength  other motors' strengths (2 shoulder, 3 elbow, 4 wrist, 5 jaws' turning), 16 if not given
#   pace      give each step a speed, this much faster than needed, so the motors' own speed control moves them
#   still     joints held where they are (0 base ... 3 wrist, 4 jaws' turning)
#   poll      ask the arm where it is while moving, 12.5 times a second
#   acc       how gently the motors start and stop: 0 is as hard as they can, 10 is 1000 steps/s²
#   speed     how many times faster than the practice circles
USUAL = dict(push=True, base=cfg.BASE_STRENGTH, strength={}, pace=0.0, still=(), poll=True, acc=0, speed=1.0)
CIRCLES = [
    ("as the arm practises now", {}),
    ("half as fast", dict(speed=0.5)),
    ("half as fast again", dict(speed=1.5)),
]


def result(ok, words):
    print(("  PASS  " if ok else "  FAIL  ") + words)
    return ok


def confirm(question):
    if input(f"{question} [y/N] ").strip().lower() != "y":
        raise SystemExit("Stopped. Nothing was moved.")


# ---- camera

def watch(cap, tracker, start, words, seconds=3.0):
    """Show the camera with an instruction and return the hand seen in each frame."""
    seen, began = [], None
    while began is None or time.monotonic() - began < seconds + 1:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("The camera stopped sending pictures.")
        frame = cv2.flip(frame, 1)
        hand = tracker.find(frame, time.monotonic() - start)
        if hand:
            draw_hand(frame, hand)
            began = began or time.monotonic()
            if time.monotonic() - began > 1:      # a second to get into position
                seen.append(hand)
        text(frame, words if hand else words + " (show your hand)", 10, 34, (0, 170, 255), 0.8, 2)
        if hand:
            text(frame, f"{hand.openness:.2f}   {distance(hand.size, hand.aspect) / 10:.0f} cm away", 10, 66,
                 size=0.7)
            text(frame, framing(hand), 10, 96, (0, 170, 255), 0.6)
        cv2.imshow(WINDOW, frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            raise SystemExit("Stopped.")
    return seen


def check_camera(args):
    cap, tracker = open_camera(args.camera), HandTracker()
    start = time.monotonic()
    print("Follow the instructions in the video window.")
    try:
        opened = watch(cap, tracker, start, "Hold your hand OPEN")
        closed = watch(cap, tracker, start, "Now make a FIST")
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
    if not result(len(opened) > 10 and len(closed) > 10, "your hand was tracked steadily"):
        print("        Try better light, a plain background, or --camera 1.")
        return False
    advice = [framing(h) for h in opened]
    worst = max(set(advice), key=advice.count)
    ok = result(not worst, "your hand is well inside the picture" if not worst else worst)
    shake = float(np.std([math.log(h.size) for h in opened]))
    ok &= result(shake < 0.03, f"your palm's size reads steadily (±{100 * shake:.1f}%)" if shake < 0.03 else
                 f"your palm's size reads unsteadily (±{100 * shake:.0f}%): the arm would jump in and out. Use "
                 "more light and a plain background, with all your hand, wrist included, in view")
    away = distance(statistics.median(h.size for h in opened), opened[0].aspect) / 10
    print(f"        Your hand was about {away:.0f} cm from the camera; anywhere from 35 to 80 cm works.")
    o, c = (statistics.median(h.openness for h in hands) for hands in (opened, closed))
    ok &= result(o >= cfg.OPEN, f"open hand reads {o:.2f} (needs {cfg.OPEN} or more)")
    ok &= result(c <= cfg.FIST, f"fist reads {c:.2f} (needs {cfg.FIST} or less)")
    if o < cfg.OPEN or c > cfg.FIST:
        print(f"        In roarm_hand/config.py set OPEN to about {o - 0.1:.2f} and FIST to about {c + 0.1:.2f}.")
    return ok


def check_cameras(args):
    """Shows every camera with its number. An iPhone only appears while it's locked and standing still."""
    found = []
    for i in range(5):
        cap = cv2.VideoCapture(i)
        began = time.monotonic()
        while cap.isOpened() and time.monotonic() - began < 2:     # an iPhone takes a moment to start
            if cap.read()[0]:
                found.append((i, cap))
                break
        else:
            cap.release()
    if not found:
        return result(False, "no cameras found. Allow camera access for your terminal in System Settings > "
                             "Privacy & Security > Camera")
    print(f"Found camera {', '.join(str(i) for i, _ in found)}. Each picture shows its number. "
          "Press any key in the window to finish.")
    try:
        while True:
            tiles = []
            for i, cap in found:
                ok, frame = cap.read()
                tile = cv2.resize(frame, (round(240 * frame.shape[1] / frame.shape[0]), 240)) if ok else \
                    np.zeros((240, 320, 3), np.uint8)
                text(tile, str(i), 12, 56, (0, 170, 255), 1.8, 4)
                tiles.append(tile)
            cv2.imshow(WINDOW, np.hstack(tiles))
            if cv2.waitKey(1) != -1:
                break
    finally:
        for _, cap in found:
            cap.release()
        cv2.destroyAllWindows()
    return True


def watch_both(front_cap, side_cap, trackers, start, words, seconds):
    """Show both cameras with an instruction, and return what they saw while it was carried out: (time, the
    Mac's camera's hand or None, the side camera's hands)."""
    seen, began = [], time.monotonic()
    while time.monotonic() - began < SIDE_READY + seconds:
        (ok, front), (ok_side, side) = front_cap.read(), side_cap.read()
        if not (ok and ok_side):
            raise SystemExit("A camera stopped sending pictures.")
        front = cv2.flip(front, 1)
        now = time.monotonic()
        hands = [tracker.find_all(picture, now - start) for tracker, picture in zip(trackers, (front, side))]
        doing = now - began > SIDE_READY
        if doing:
            seen.append((now, hands[0][0] if hands[0] else None, hands[1]))
        tiles = []
        for picture, found, name in zip((front, side), hands, ("Mac", "side")):
            for hand in found:
                draw_hand(picture, hand)
            tile = cv2.resize(picture, (round(360 * picture.shape[1] / picture.shape[0]), 360))
            advice = framing(found[0]) if found and name == "Mac" else ""
            text(tile, f"{name}: {advice}" if advice else name if found else name + ": can't see your hand",
                 10, 345, (0, 170, 255), 0.6 if advice else 0.7, 2)
            tiles.append(tile)
        picture = np.hstack(tiles)
        text(picture, ("Now: " if doing else "Get ready: ") + words, 10, 32, (0, 170, 255), 0.75, 2)
        cv2.imshow(WINDOW, picture)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            raise SystemExit("Stopped.")
    return seen


def mac_place(hand):
    """Where the Mac's camera sees a hand: (right, up) from the middle of its picture, and how far forward it
    guesses it is, all in mm."""
    mm = mm_across(hand.size)
    return (hand.x - 0.5) * hand.aspect * mm, (0.5 - hand.y) * mm, -distance(hand.size, hand.aspect)


def judge_side(steps, camera="0"):
    """From what both cameras saw in each of SIDE_STEPS: whether they're set up well, what to say, and how
    the side camera stands (a Calibration), or None if that couldn't be measured."""
    said = []

    def say(good, words):
        said.append((good, words))
        return good

    for seen in steps.values():
        two = sum(1 for _, _, sides in seen if len(sides) > 1) / max(1, len(seen))
        if two > 0.2:
            say(False, f"the side camera saw two hands {100 * two:.0f}% of the time. Keep your other hand, and "
                       "anything that looks like a hand, out of its view")
            return False, None, said
    both = {name: [(t, f, s[0]) for t, f, s in seen if f and len(s) == 1] for name, seen in steps.items()}
    for name, seen in steps.items():
        share = len(both[name]) / max(1, sum(1 for _, f, _ in seen if f))
        if share < 0.6:
            say(False, f"the side camera saw your hand only {100 * share:.0f}% of the time. Stand it level with "
                       "your hand, 40 to 60 cm away, with your hand in the middle of its picture")
            return False, None, said
    ok = say(True, "the side camera sees your hand")

    # Holding still: where your hand is in each picture, and how steadily the Mac's camera reads it.
    still = both["still"]
    if len(still) >= 10:
        advice = [framing(f) for _, f, _ in still]
        worst = max(set(advice), key=advice.count)
        ok &= say(not worst, "the Mac's camera sees your whole hand" if not worst else f"the Mac's camera: {worst}")
        shake = float(np.std([math.log(f.size) for _, f, _ in still]))
        ok &= say(shake < 0.03, f"the Mac's camera reads your palm's size steadily (±{100 * shake:.1f}%)" if
                  shake < 0.03 else f"the Mac's camera reads your palm's size unsteadily (±{100 * shake:.0f}%): "
                                    "use more light and a plain background, with all your hand in view")
        x, y = (float(np.median([getattr(s, k) for _, _, s in still])) for k in "xy")
        ok &= say(abs(y - 0.5) < 0.2, "the iPhone is level with your hand" if abs(y - 0.5) < 0.2 else
                  f"your hand is near the {'bottom' if y > 0.5 else 'top'} of the iPhone's picture: "
                  f"{'lower' if y > 0.5 else 'raise'} the iPhone to the height of your hand")
        ok &= say(abs(x - 0.5) < 0.25, "your hand starts near the middle of the iPhone's picture" if
                  abs(x - 0.5) < 0.25 else "move the iPhone so your hand is in the middle of its picture: "
                                           "reaching moves your hand across it")
        size = float(np.median([s.size for _, _, s in still]))
        ok &= say(size >= 0.07, "the iPhone is close enough" if size >= 0.07 else
                  "your hand looks small to the iPhone: move it closer")

    # Towards the Mac and back: which way that goes across the side camera's picture.
    moving = both["in_out"]
    guess = np.array([mac_place(f)[2] for _, f, _ in moving])
    across = np.array([mac_place(s)[:2] for _, _, s in moving])     # as the side camera sees it, unturned
    if len(moving) < 10 or np.ptp(guess) < 60 or np.ptp(across[:, 0]) < 30 and np.ptp(across[:, 1]) < 30:
        say(False, "your hand didn't move far enough towards the Mac and back: move it 15 cm or so")
        return False, None, said
    across -= across.mean(axis=0)
    way = np.linalg.svd(across, full_matrices=False)[2][0]        # the way it moved across the side picture
    along = across @ way
    # The side camera's pictures arrive late: compare each of the Mac's with the side camera's from then.
    step = float(np.median(np.diff([t for t, _, _ in moving]))) or 1 / 30

    def agreement(k):
        return np.corrcoef(guess[:len(guess) - k], along[k:])[0, 1]

    late = max(range(min(int(0.4 / step), len(guess) - 5) + 1), key=lambda k: abs(agreement(k)))
    agree = agreement(late)
    if abs(agree) < 0.7:
        say(False, "the two cameras disagree about your hand moving in and out. Stand the side camera level "
                   "with your hand, looking straight across at it")
        return False, None, said
    if agree < 0:
        way, along = -way, -along
    cal = Calibration(flip=bool(way[0] < 0), roll=math.atan2(way[1], abs(way[0])), camera=camera)
    turned = math.degrees(cal.roll)
    words = f"moving towards the Mac is to the {'left' if cal.flip else 'right'} in the side camera's picture"
    if abs(turned) >= 20:
        ok &= say(False, f"{words}, but {abs(turned):.0f}° {'up' if turned > 0 else 'down'} across it: the "
                         "iPhone is turned about its lens. Stand it level")
    else:
        say(True, words + (f", {abs(turned):.0f}° {'up' if turned > 0 else 'down'} across it: the iPhone is "
                           "turned a little about its lens, which is made up for" if abs(turned) >= 3 else ""))
    cal.delay = late * step
    ok &= say(cal.delay < 0.25, f"the iPhone's picture arrives about {1000 * cal.delay:.0f} ms after the Mac's" +
              ("" if cal.delay < 0.25 else ": plug the iPhone into the Mac with a cable"))
    place = Mapper(side=True, calibration=cal).side_place

    def paired(name):
        """The Mac's camera's hand, and the side camera's at the same moment, from what they saw in a step."""
        seen = both[name]
        return [(seen[i][1], seen[i + late][2]) for i in range(len(seen) - late)]

    # Up and down: both cameras see that, so it tells how the side camera's distances compare with the Mac's.
    moving = paired("up_down")
    mac_up = np.array([mac_place(f)[1] for f, _ in moving])
    side_up = np.array([place(s)[1] for _, s in moving])
    if len(moving) < 10 or np.ptp(mac_up) < 60:
        ok &= say(False, "your hand didn't move far enough up and down: move it 15 cm or so")
    elif np.corrcoef(mac_up, side_up)[0, 1] < 0.8:
        ok &= say(False, "the two cameras disagree about your hand moving up and down. Stand the side camera "
                         "level, looking straight across at your hand")
    else:
        scale = float(np.polyfit(side_up, mac_up, 1)[0])
        if 0.6 < scale < 1.6:
            cal.side_scale = scale
            say(True, f"the side camera's distances are {scale:.2f} times the Mac's camera's, which is made up for")
        else:
            ok &= say(False, f"the side camera's distances are {scale:.1f} times the Mac's camera's. Check it "
                             "sees the side of your hand, with your palm towards the Mac")

    # Left and right: the side camera shouldn't see that as in and out.
    moving = paired("sideways")
    right = np.array([mac_place(f)[0] for f, _ in moving])
    forward = np.array([place(s)[0] for _, s in moving])        # place takes side_scale into account
    if len(moving) < 10 or np.ptp(right) < 60:
        ok &= say(False, "your hand didn't move far enough left and right: move it 15 cm or so")
    else:
        cross = float(np.polyfit(right, forward, 1)[0])
        off = math.degrees(math.atan(cross))
        if abs(off) < 25:
            cal.cross = cross
            say(True, f"the side camera is {abs(off):.0f}° off square to the Mac's" +
                      (", which is made up for" if abs(off) >= 3 else ""))
        else:
            ok &= say(False, f"the side camera is {abs(off):.0f}° off square to the Mac's: moving your hand "
                             "sideways looks like moving it in and out. Turn it to look straight across, square "
                             "on to the Mac's camera")

    # How far the Mac's camera guessed your hand moved in and out, against what the side camera measured.
    moving = paired("in_out")
    forward = np.array([place(s)[0] - cal.cross * mac_place(f)[0] for f, s in moving])
    much = float(np.polyfit(forward, guess[:len(forward)], 1)[0])
    fov = 2 * math.degrees(math.atan(math.tan(math.radians(cfg.CAMERA_FOV) / 2) * much))
    if 40 <= fov <= 120:
        cal.fov = fov
        say(True, f"the Mac's camera sees about {fov:.0f}° wide (CAMERA_FOV says {cfg.CAMERA_FOV:.0f}°), which "
                  "is used from now on")
    else:
        ok &= say(False, f"the Mac's camera guessed your hand moved in and out {much:.1f} times as far as the "
                         "side camera saw: keep your palm towards the Mac")
    return ok, cal, said


def check_side(args):
    if not args.side_camera:
        raise SystemExit("Give the side camera's number, as in: python check.py side --side-camera 1\n"
                         "python check.py cameras shows the numbers.")
    front_cap, side_cap = open_camera(args.camera), open_camera(args.side_camera, side=True)
    trackers = [HandTracker(), HandTracker(hands=2)]      # to notice your other hand in the side camera's view
    start = time.monotonic()
    print("Follow the instructions in the video window. Hold your hand up with your palm towards the Mac.")
    try:
        steps = {name: watch_both(front_cap, side_cap, trackers, start, words, seconds)
                 for name, words, seconds in SIDE_STEPS}
    finally:
        for tracker in trackers:
            tracker.close()
        front_cap.release()
        side_cap.release()
        cv2.destroyAllWindows()
    ok, cal, said = judge_side(steps, args.camera)
    for good, words in said:
        result(good, words)
    if cal:
        calibration.save(cal)
        extra = f" --camera {args.camera}" if args.camera != "0" else ""
        print(f"\n        Saved in {calibration.PATH.name}: hand_follow.py makes up for how the cameras stand.\n"
              "        Run this again whenever you move the iPhone or the Mac."
              + ("" if ok else " Fix what failed first, for the best result.") +
              f"\n        Use it with:  python hand_follow.py --side-camera {args.side_camera}{extra}")
    return ok


# ---- arm

def check_arm(link, args):
    joints = link.read_joints()
    result(True, "the arm answers")
    names = ("base", "shoulder", "elbow", "wrist", "roll", "gripper")
    print("        " + "  ".join(f"{n} {math.degrees(q):.0f}°" for n, q in zip(names, joints)))
    pose = pose_of(joints)
    here = (pose["r"] * math.cos(pose["base"]), pose["r"] * math.sin(pose["base"]), pose["z"])
    report = json.loads(link.report)
    reported = [report.get(k) for k in "xyz"]
    if None in reported:
        return result(False, "the arm's report has no x, y, z")
    off = math.dist(here, reported)
    return result(off < 15, f"our geometry matches the arm's to {off:.0f} mm (needs under 15)")


def check_gripper(link, args):
    link.read_joints()
    confirm("The gripper will open and close twice. Keep fingers clear. Ready?")
    ok = True
    for name, goal in (("open", cfg.GRIP_OPEN), ("closed", cfg.GRIP_CLOSED)) * 2:
        link.send(grip_cmd(goal))
        time.sleep(1.5)
        got = link.read_joints()[5]
        ok &= result(abs(got - goal) < 0.25, f"gripper {name}: sent {goal:.2f}, reached {got:.2f}")
    return ok


def check_move(link, args):
    print("The arm will go to its start pose if it's far from it, then make seven small slow moves.\n"
          "Each one is announced before it happens, and the arm goes back to the middle after it.\n"
          "Clear about 50 cm around the arm and keep a hand on its power switch. Ctrl+C stops it.")
    confirm("Ready?")
    follower = Follower(link, speed=0.4)
    follower.start()
    centre = {"base": 0.0, "r": sum(cfg.REACH) / 2, "z": 200.0, "roll": 0.0}
    moves = [("LEFT (the arm's own left)", {"base": 0.25}), ("RIGHT (the arm's own right)", {"base": -0.25}),
             ("UP", {"z": 240.0}), ("DOWN", {"z": 130.0}),
             ("FORWARD, away from its base", {"r": centre["r"] + 50}),
             ("BACK, towards its base", {"r": centre["r"] - 50}),
             ("JAWS CLOCKWISE, seen from behind the arm", {"roll": 0.8})]

    def go(goal):
        began = time.monotonic()
        while time.monotonic() - began < MOVE_TIME:
            if follower.state != FOLLOWING:
                raise ArmError(follower.message or "The arm didn't start.")
            follower.set_target(goal)
            time.sleep(0.05)

    ok = True
    try:
        follower.ask(FOLLOWING)
        deadline = time.monotonic() + 20
        while follower.state != FOLLOWING and not follower.message and time.monotonic() < deadline:
            time.sleep(0.05)
        print("\nGoing to the middle first.")
        go(centre)
        for name, change in moves:
            print(f"\nNow moving {name}")
            time.sleep(PAUSE)
            goal = {**centre, **change}
            go(goal)
            pose = pose_of(link.read_joints())
            # The arm sags 2 cm or so, but every move is bigger than these limits.
            off = math.hypot(pose["r"] - goal["r"], pose["z"] - goal["z"])
            turned, rolled = abs(pose["base"] - goal["base"]), abs(pose["roll"] - goal["roll"])
            ok &= result(off < 35 and turned < 0.12 and rolled < 0.15,
                         f"ended within {off:.0f} mm, {math.degrees(turned):.0f}° of turn and "
                         f"{math.degrees(rolled):.0f}° of jaw rotation")
            print("        going back to the middle")
            go(centre)
    except ArmError as e:
        return result(False, str(e))
    finally:
        follower.ask(PAUSED)
        follower.stop()
    print("\nDid it go the way each line said? If not, don't go further.")
    return ok


def check_circles(link, args):
    print(f"The arm will go above the middle of the paper and draw {len(CIRCLES)} circles in the air, 6 cm across.\n"
          "A pen can stay in the jaws: it stays well above the paper. Watch the jaws closely and note\n"
          "which numbers jitter less than the first. Where a circle goes round twice, watch the second\n"
          "time round: the first is for learning. Ctrl+C stops it.")
    confirm("Ready?")
    p = Plotter(link)
    log, (x, y, z) = [], READY
    z -= 10                                     # where it waits is just too high to reach all the way round
    try:
        for _ in p.get_ready():
            pass
        for number, (name, changes) in enumerate(CIRCLES, 1):
            s = {**USUAL, **changes}
            laps = 2 if s["push"] else 1        # with the extra push, the first lap learns how much
            print(f"\n{number}. {name}" + (" (it learns during the first lap)" if s["push"] else ""))
            link.send(strength_cmd(1, s["base"]))
            for joint in (2, 3, 4, 5):
                link.send(strength_cmd(joint, s["strength"].get(joint, 16)))
            p.acc, p.pace = s["acc"], s["pace"]
            for _ in p.to(x + 30, y, z, learn=()):
                pass
            p.lag = [[0.0, 0.0] for _ in range(5)]     # start each circle without any extra push
            for _ in p.hold(PAUSE):
                pass
            ring = [(x + 30 * math.cos(a), y + 30 * math.sin(a), z) for a in np.linspace(0, 2 * math.pi * laps, 60 * laps)]
            steps = [p.joints(*q) for q in pace(ring, cfg.PEN_SPEED * 1.5 * s["speed"])]
            if None in steps:
                raise ArmError("That's out of the arm's reach.")
            here, start = list(p.target), len(p.log)
            p.polling = s["poll"]
            try:
                for joints in steps:
                    p.step([here[i] if i in s["still"] else q for i, q in enumerate(joints)], ALL if s["push"] else ())
            finally:
                p.polling = True
            log.append({"name": name, **s, "steps": p.log[start:]})
        p.acc, p.pace = 0, 0.0
        for _ in p.to(x, y, z, learn=()):
            pass
    except ArmError as e:
        return result(False, str(e))
    finally:
        try:
            for joint in (2, 3, 4, 5):
                p.link.send(strength_cmd(joint, 16))
            p.finish()
        except ArmError:
            pass
        if log:
            CIRCLES_LOG.write_text(json.dumps({"circles": log, "arm said": link.heard}))
    smooth = input("\nWhich numbers jittered less than the first? (for example: 2 4, or none): ").strip()
    CIRCLES_LOG.write_text(json.dumps({"smooth": smooth, "circles": log, "arm said": link.heard}))
    print(f"Saved in {CIRCLES_LOG.name}.")
    return True


def follow_reports(link, seconds):
    """Ask where the arm is, as often as it can answer, for this long."""
    reports, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        link.poll()
        time.sleep(0.08)
        link.check()
        reports.append([round(link.joints_time, 3), *[round(q, 4) for q in link.joints]])
    return reports


def check_slow(link, args):
    print("The arm will hold still, then move its base, elbow and shoulder a little, slowly, each one twice:\n"
          "first from a single command, with the motor timing the move itself, then back again in small\n"
          "steps, 25 a second, the way drawing moves it. Watch the jaws and note which numbers jitter.\n"
          "A pen can stay in the jaws: it stays well above the paper. Ctrl+C stops it.")
    confirm("Ready?")
    p = Plotter(link)
    log, (x, y, z) = [], READY
    try:
        for _ in p.get_ready():
            pass
        for _ in p.to(x, y, z - 10, learn=()):
            pass
        for _ in p.hold(PAUSE):
            pass
        print("\n1. Holding still, with nothing sent to it")
        log.append({"name": "holding still", "reports": follow_reports(link, SLOW)})
        number = 1
        for joint, name, size in ((0, "base turns", 0.17), (2, "elbow bends", 0.12), (1, "shoulder leans", 0.1)):
            here = list(p.target)
            ways = [here[:joint] + [here[joint] + d] + here[joint + 1:] for d in (size, -size)]
            goal = max(ways, key=lambda q: points(q)[2][1])         # whichever way lifts the jaws
            spd = max(1, round(size / SLOW * STEPS))
            print(f"\n{number + 1}. The {name} {math.degrees(size):.0f}°, timed by its own motor")
            time.sleep(PAUSE)
            link.send(joints_cmd(goal, acc=10, spd=spd))
            log.append({"name": f"{name}, by its motor", "spd": spd, "goal": goal,
                        "reports": follow_reports(link, SLOW + 1)})
            p.target = goal
            print(f"\n{number + 2}. The {name} back again, in small steps like drawing")
            time.sleep(PAUSE)
            start, count = len(p.log), round(SLOW / PERIOD)
            for k in range(1, count + 1):
                p.step([a + (b - a) * k / count for a, b in zip(goal, here)])
            for _ in p.hold(1.0):
                pass
            log.append({"name": f"{name}, in small steps", "steps": p.log[start:]})
            number += 2
    except ArmError as e:
        return result(False, str(e))
    finally:
        try:
            p.finish()
        except ArmError:
            pass
        if log:
            SLOW_LOG.write_text(json.dumps({"moves": log, "arm said": link.heard}))
    jittered = input("\nWhich numbers jittered? (for example: 3 5 7, or all, or none): ").strip()
    SLOW_LOG.write_text(json.dumps({"jittered": jittered, "moves": log, "arm said": link.heard}))
    print(f"Saved in {SLOW_LOG.name}.")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=("camera", "cameras", "side", "arm", "gripper", "move", "circles", "slow"))
    ap.add_argument("--camera", default="0")
    ap.add_argument("--side-camera")
    ap.add_argument("--serial", metavar="PORT")
    ap.add_argument("--ip")
    args = ap.parse_args()
    cameras = {"camera": check_camera, "cameras": check_cameras, "side": check_side}
    if args.check in cameras:
        raise SystemExit(0 if cameras[args.check](args) else 1)
    link = None
    try:
        link = HttpLink(args.ip) if args.ip else SerialLink(args.serial)
        checks = {"arm": check_arm, "gripper": check_gripper, "move": check_move, "circles": check_circles,
                  "slow": check_slow}
        ok = checks[args.check](link, args)
    except ArmError as e:
        ok = result(False, str(e))
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. The arm holds its position.")
    finally:
        if link:
            link.close()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
