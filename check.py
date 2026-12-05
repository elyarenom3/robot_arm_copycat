#!/usr/bin/env python3
"""Checks to run before following your hand for the first time, in this order:

    python check.py camera      your webcam sees your hand opening and closing (no arm needed)
    python check.py cameras     every camera with its number, to find your iPhone's
    python check.py side        a side camera (--side-camera N) sees your hand move in and out, and which way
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
from roarm_hand import config as cfg
from roarm_hand.display import draw_hand, text
from roarm_hand.follower import FOLLOWING, PAUSED, Follower
from roarm_hand.hand import HandTracker, across, distance
from roarm_hand.kinematics import points, pose_of
from roarm_hand.link import ArmError, HttpLink, SerialLink, grip_cmd, joints_cmd, strength_cmd
from roarm_hand.plotter import ALL, PERIOD, READY, Plotter, pace

WINDOW = "Hand check"
MOVE_TIME = 3.0     # seconds for each move in check_move
SIDE_READY, SIDE_TIME = 2.0, 6.0    # seconds to get ready for each part of check_side, and to do it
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
    """Show the camera with an instruction and return the openness seen in each frame."""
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
                seen.append(hand.openness)
        text(frame, words if hand else words + " (show your hand)", 10, 34, (0, 170, 255), 0.8, 2)
        if hand:
            text(frame, f"{hand.openness:.2f}", 10, 66, size=0.7)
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
    o, c = statistics.median(opened), statistics.median(closed)
    ok = result(o >= cfg.OPEN, f"open hand reads {o:.2f} (needs {cfg.OPEN} or more)")
    ok &= result(c <= cfg.FIST, f"fist reads {c:.2f} (needs {cfg.FIST} or less)")
    if not ok:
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


def watch_both(front_cap, side_cap, trackers, start, words):
    """Show both cameras with an instruction, and return the hands they saw while it was carried out."""
    seen, began = [], time.monotonic()
    while time.monotonic() - began < SIDE_READY + SIDE_TIME:
        (ok, front), (ok_side, side) = front_cap.read(), side_cap.read()
        if not (ok and ok_side):
            raise SystemExit("A camera stopped sending pictures.")
        front = cv2.flip(front, 1)
        hands = [tracker.find_all(picture, time.monotonic() - start)
                 for tracker, picture in zip(trackers, (front, side))]
        doing = time.monotonic() - began > SIDE_READY
        if doing:
            seen.append((hands[0][0] if hands[0] else None, hands[1]))
        tiles = []
        for picture, found, name in zip((front, side), hands, ("Mac", "side")):
            for hand in found:
                draw_hand(picture, hand)
            tile = cv2.resize(picture, (round(360 * picture.shape[1] / picture.shape[0]), 360))
            text(tile, name if found else name + ": can't see your hand", 10, 345, (0, 170, 255), 0.7, 2)
            tiles.append(tile)
        picture = np.hstack(tiles)
        text(picture, ("Now: " if doing else "Get ready: ") + words, 10, 32, (0, 170, 255), 0.75, 2)
        cv2.imshow(WINDOW, picture)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            raise SystemExit("Stopped.")
    return seen


def judge_side(in_out, sideways):
    """From the hands both cameras saw while yours moved towards the Mac and back, then left and right
    (lists of the Mac's hand or None, and a list of the side camera's hands): whether the side camera works,
    whether it needs --side-flip, and what to say."""
    said = []
    for seen in (in_out, sideways):
        two = sum(1 for _, sides in seen if len(sides) > 1) / max(1, len(seen))
        if two > 0.2:
            said.append((False, f"the side camera saw two hands {100 * two:.0f}% of the time. Keep your other hand, "
                                "and anything that looks like a hand, out of its view"))
            return False, False, said
    in_out, sideways = ([(front, sides[0] if len(sides) == 1 else None) for front, sides in seen]
                        for seen in (in_out, sideways))
    for seen in (in_out, sideways):
        share = sum(1 for front, side in seen if side) / max(1, sum(1 for front, side in seen if front))
        if share < 0.6:
            said.append((False, f"the side camera saw your hand only {100 * share:.0f}% of the time. Stand it "
                                "level with your hand, 40 to 60 cm away, with your hand in the middle of its picture"))
            return False, False, said
    said.append((True, "the side camera sees your hand"))
    both = [(f, s) for f, s in in_out if f and s]
    mac = np.array([-distance(f.size, f.aspect) for f, _ in both])      # forward, as the Mac's camera guesses
    side = np.array([across(s, s.size) for _, s in both])
    if len(both) < 10 or np.ptp(mac) < 60 or np.ptp(side) < 30:
        said.append((False, "your hand didn't move far enough towards the Mac and back: move it 15 cm or so"))
        return False, False, said
    agree = np.corrcoef(mac, side)[0, 1]
    if abs(agree) < 0.7:
        said.append((False, "the two cameras disagree about your hand moving in and out. Stand the side camera "
                            "level with your hand, looking straight across at it"))
        return False, False, said
    flip = agree < 0
    said.append((True, f"moving towards the Mac is to the {'left' if flip else 'right'} in the side camera's "
                       f"picture; it saw your hand move {np.ptp(side) / 10:.0f} cm, and the Mac's camera "
                       f"guessed {np.ptp(mac) / 10:.0f} cm"))
    both = [(f, s) for f, s in sideways if f and s]
    mac = np.array([across(f, f.size) for f, _ in both])
    side = np.array([across(s, s.size) for _, s in both])
    if len(both) < 10 or np.ptp(mac) < 60:
        said.append((False, "your hand didn't move far enough left and right: move it 15 cm or so"))
        return False, flip, said
    slope = abs(np.polyfit(mac, side, 1)[0])
    if slope > 0.35:
        said.append((False, f"moving your hand sideways moved it in and out {100 * slope:.0f}% as much in the "
                            "side camera's picture. Turn it to look straight across, square on to the Mac's camera"))
        return False, flip, said
    said.append((True, "moving sideways hardly looks like moving in and out to it"))
    return True, flip, said


def check_side(args):
    if not args.side_camera:
        raise SystemExit("Give the side camera's number, as in: python check.py side --side-camera 1\n"
                         "python check.py cameras shows the numbers.")
    front_cap, side_cap = open_camera(args.camera), open_camera(args.side_camera, side=True)
    trackers = [HandTracker(), HandTracker(hands=2)]      # to notice your other hand in the side camera's view
    start = time.monotonic()
    print("Follow the instructions in the video window. Hold your hand up with your palm towards the Mac.")
    try:
        in_out = watch_both(front_cap, side_cap, trackers, start, "move your hand to the Mac and back, 3 times")
        sideways = watch_both(front_cap, side_cap, trackers, start, "move your hand left and right, 3 times")
    finally:
        for tracker in trackers:
            tracker.close()
        front_cap.release()
        side_cap.release()
        cv2.destroyAllWindows()
    ok, flip, said = judge_side(in_out, sideways)
    for good, words in said:
        result(good, words)
    if ok:
        extra = (f" --camera {args.camera}" if args.camera != "0" else "") + (" --side-flip" if flip else "")
        print(f"\n        Use it with:  python hand_follow.py --side-camera {args.side_camera}{extra}")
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
