"""Runs the real programs with a video instead of a webcam and a fake arm on a virtual USB port."""

import argparse
import json
import math
import time

import cv2
import numpy as np
import pytest

import check
import hand_follow
from roarm_hand import config as cfg
from roarm_hand.hand import Hand, distance, mm_across
from roarm_hand.kinematics import pose_of
from roarm_hand.link import SerialLink
from roarm_hand.plotter import PERIOD
from roarm_hand.sim import FakeArm, SimLink
from test_hand import camera_picture


class FakeCamera:
    """Shows an open hand, then a fist, then an open hand again."""

    def __init__(self, names, seconds):
        self.pictures = [camera_picture(n) for n in names]
        self.seconds = seconds
        self.start = None

    def read(self):
        self.start = self.start or time.monotonic()
        time.sleep(1 / 30)
        i = int((time.monotonic() - self.start) / self.seconds)
        return i < len(self.pictures), self.pictures[min(i, len(self.pictures) - 1)].copy()

    def release(self):
        pass


@pytest.fixture(autouse=True)
def no_log(monkeypatch, tmp_path):
    """Keeps the tests from replacing the log of a real run."""
    monkeypatch.setattr(hand_follow, "LOG", tmp_path / "last_follow.json")


@pytest.fixture
def screen(monkeypatch):
    """Replaces the video window. Keys put in the list are pressed one per frame."""
    keys, frames = [], []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "imshow", lambda name, frame: frames.append(frame))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: ord(keys.pop(0)) if keys else -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    return keys, frames


@pytest.mark.parametrize("extra", [[], ["--gripper-only"]], ids=["whole arm", "gripper only"])
def test_gripper_opens_and_closes_with_the_hand(pty_arm, screen, extra):
    keys, frames = screen
    keys.append(" ")
    link = SerialLink(pty_arm.port)
    link.read_joints()
    camera = FakeCamera(["open_hand.jpg", "fist.jpg", "open_hand.jpg"], seconds=2.5)
    grips = []
    original = camera.read

    def read():
        pty_arm.arm.advance()
        grips.append((time.monotonic(), pty_arm.arm.joints[5]))
        return original()

    camera.read = read
    hand_follow.run(link, camera, hand_follow.parse_args(extra))
    link.close()

    def grip_at(seconds):
        return min(grips, key=lambda g: abs(g[0] - camera.start - seconds))[1]

    assert grip_at(2.4) == pytest.approx(cfg.GRIP_OPEN, abs=0.1)
    assert grip_at(4.9) == pytest.approx(cfg.GRIP_CLOSED, abs=0.1)
    assert grip_at(7.4) == pytest.approx(cfg.GRIP_OPEN, abs=0.1)
    kinds = {c["T"] for c in pty_arm.arm.commands}
    assert kinds == ({105, 106} if extra else {105, 102, 108})
    assert frames


def test_arm_and_gripper_checks_pass_on_a_working_arm(pty_arm, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda q: "y")
    link = SerialLink(pty_arm.port)
    assert check.check_gripper(link, None)
    pty_arm.arm.stuck = {5}
    assert not check.check_gripper(link, None)
    link.close()


def test_checks_move_nothing_without_permission(pty_arm, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda q: "")
    link = SerialLink(pty_arm.port)
    for step in (check.check_gripper, check.check_move, check.check_circles, check.check_slow):
        with pytest.raises(SystemExit):
            step(link, None)
    link.close()
    assert {c["T"] for c in pty_arm.arm.commands} <= {105}


def test_circles_check_tries_each_setting_and_saves_what_happened(clock, monkeypatch, tmp_path):
    answers = iter(["y", "2 4"])
    monkeypatch.setattr("builtins.input", lambda question: next(answers))
    monkeypatch.setattr(check, "CIRCLES_LOG", tmp_path / "circles_log.json")
    monkeypatch.setattr(check, "CIRCLES", check.CIRCLES + [
        ("paced, gently, wrist and jaws still, not asked",
         dict(push=False, pace=1.25, acc=10, still=(3, 4), poll=False, strength={2: 24}))])
    link = SimLink(FakeArm())
    sent = []
    send = link.send
    link.send = lambda cmd: sent.append(cmd) or send(cmd)
    assert check.check_circles(link, None)
    saved = json.loads((tmp_path / "circles_log.json").read_text())
    assert saved["smooth"] == "2 4"
    assert [c["name"] for c in saved["circles"]] == [name for name, _ in check.CIRCLES]
    for circle in saved["circles"]:
        steps = np.array(circle["steps"])
        laps = 2 if circle["push"] else 1
        lap = 2 * math.pi * 30 / (cfg.PEN_SPEED * 1.5 * circle["speed"])          # seconds
        assert len(steps) > 0.9 * lap * laps / PERIOD
        extra = np.abs(steps[:, 1:6] - steps[:, 7:12]).max()
        assert (extra > 0) == circle["push"]                    # the extra push only where it says so
        moved = np.ptp(steps[:, 7:12], axis=0) > 0.05
        assert [i for i in range(5) if not moved[i]] == list(circle["still"])
        reports = len(set(steps[:, 13]))
        assert (reports > 50) == circle["poll"]                 # asked where it is only where it says so
        paced = steps[:, 20]
        assert (paced > 0).all() if circle["pace"] else (paced == 0).all()
        assert np.median(np.diff(steps[:, 0])) == pytest.approx(PERIOD)
        if circle["poll"]:
            seconds = steps[-1, 0] - steps[0, 0]
            assert 10 < reports / seconds < 14                  # as often as it can answer, whatever the steps
    assert {c["acc"] for c in sent if c["T"] == 102} == {0, 10}
    strengths = [(c["joint"], c["p"]) for c in sent if c["T"] == 108]
    assert (2, 24) in strengths and (3, 32) not in strengths
    assert sorted(strengths[-5:]) == [(j, 16) for j in range(1, 6)]     # the arm's own settings again


def test_slow_check_moves_each_joint_both_ways_and_saves_what_happened(clock, monkeypatch, tmp_path):
    answers = iter(["y", "3 5 7"])
    monkeypatch.setattr("builtins.input", lambda question: next(answers))
    monkeypatch.setattr(check, "SLOW_LOG", tmp_path / "slow_log.json")
    link = SimLink(FakeArm())
    sent = []
    send = link.send
    link.send = lambda cmd: sent.append(cmd) or send(cmd)
    assert check.check_slow(link, None)
    saved = json.loads((tmp_path / "slow_log.json").read_text())
    assert saved["jittered"] == "3 5 7" and len(saved["moves"]) == 7
    by_motor = [c for c in sent if c["T"] == 102 and c["spd"]]
    assert len(by_motor) == 3 and all(20 < c["spd"] < 40 for c in by_motor)
    moved = [m for m in saved["moves"] if "goal" in m]
    for move, joint in zip(moved, (0, 2, 1)):
        reports = np.array(move["reports"])[:, 1:7]
        assert np.ptp(reports[:, joint]) > 0.08                          # it moved that joint...
        assert np.ptp(np.delete(reports, joint, axis=1), axis=0).max() < 0.01     # ...and nothing else
    stepped = [np.array(m["steps"]) for m in saved["moves"] if "steps" in m]
    assert all(len(s) >= 75 for s in stepped)
    assert [c["p"] for c in sent if c["T"] == 108][-1] == 16


@pytest.mark.parametrize("stuck, passes", [(set(), True), ({0}, False), ({2}, False), ({4}, False)],
                         ids=["working", "base stuck", "elbow stuck", "roll stuck"])
def test_move_check(pty_arm, monkeypatch, stuck, passes):
    monkeypatch.setattr("builtins.input", lambda q: "y")
    monkeypatch.setattr(check, "MOVE_TIME", 1.8)
    monkeypatch.setattr(check, "PAUSE", 0)
    pty_arm.arm.sag = [-0.043, 0.011, 0.052, 0.002, 0.015, 0.0]     # measured on a real arm
    pty_arm.arm.stuck = stuck
    link = SerialLink(pty_arm.port)
    assert check.check_move(link, None) == passes
    link.close()


def test_arm_check_only_reads(pty_arm, capsys):
    link = SerialLink(pty_arm.port)
    assert check.check_arm(link, None)
    link.report = link.report.replace('"z": 2', '"z": 9')      # an arm with different geometry
    link.read_joints = lambda: link.joints
    assert not check.check_arm(link, None)
    link.close()
    assert {c["T"] for c in pty_arm.arm.commands} == {105}


@pytest.mark.parametrize("second, passes", [("fist.jpg", True), ("open_hand.jpg", False)])
def test_camera_check(screen, monkeypatch, second, passes):
    monkeypatch.setattr(check, "open_camera", lambda source: FakeCamera(["open_hand.jpg", second], seconds=4.5))
    args = argparse.Namespace(camera="0")
    assert check.check_camera(args) == passes


def test_reaches_in_and_out_with_a_side_camera(pty_arm, screen):
    keys, frames = screen
    keys.append(" ")
    link = SerialLink(pty_arm.port)
    link.read_joints()
    front = FakeCamera(["open_hand.jpg"] * 3, seconds=2.5)
    side = FakeCamera([], seconds=2.5)
    side.pictures = [camera_picture("open_hand.jpg", x=x) for x in (300, 340, 300)]
    poses = []
    original = front.read

    def read():
        pty_arm.arm.advance()
        poses.append((time.monotonic(), pose_of(pty_arm.arm.joints)))
        return original()

    front.read = read
    hand_follow.run(link, front, hand_follow.parse_args(["--side-camera", "1"]), side)
    link.close()

    def at(seconds):
        return min(poses, key=lambda p: abs(p[0] - front.start - seconds))[1]

    before, out, back = at(2.4), at(4.9), at(7.4)
    assert out["r"] > before["r"] + 20 and back["r"] < out["r"] - 20
    log = json.loads(hand_follow.LOG.read_text())
    assert log["args"]["side_camera"] == "1" and any(frame[2] for frame in log["frames"])
    assert out["base"] == pytest.approx(before["base"], abs=0.02)      # nothing else moves
    assert out["z"] == pytest.approx(before["z"], abs=2)
    assert frames


def seen(forward, right, flip=False, slant=0.0, other=False):
    """The hand the Mac's camera sees and the side camera's hands, for a hand this far forward and right of
    where it started (mm). The Mac's camera is 500 mm away and the side camera 400 mm, square on unless
    slanted. other: the side camera sees another hand too."""
    away = 500 - forward
    size = 95 * 4 / 3 / 2 / np.tan(np.radians(cfg.CAMERA_FOV) / 2) / away
    front = Hand([], 0.5 + right / (4 / 3 * mm_across(size)), 0.5, size, 1.7, aspect=4 / 3)
    across = (forward + slant * right) * (-1 if flip else 1)
    side = Hand([], 0.5 + across / (4 / 3 * mm_across(0.2)), 0.5, 0.2, 1.7, aspect=4 / 3)
    return front, [side] + ([Hand([], 0.3, 0.8, 0.15, 1.4, aspect=4 / 3)] if other else [])


def moves(flip=False, slant=0.0, missing=0.0, other=0.0):
    waves = np.sin(np.linspace(0, 6 * np.pi, 60))
    in_out = [seen(80 * w, 0, flip, slant, i < other * 60) for i, w in enumerate(waves)]
    sideways = [seen(0, 100 * w, flip, slant) for w in waves]
    for i in range(int(missing * 60)):
        in_out[i] = (in_out[i][0], [])
    return in_out, sideways


@pytest.mark.parametrize("flip", [False, True])
def test_side_check_says_which_way_round(flip):
    ok, flipped, said = check.judge_side(*moves(flip))
    assert ok and flipped == flip, said


@pytest.mark.parametrize("problem, words", [(dict(slant=0.6), "square on"), (dict(missing=0.5), "only 50%"),
                                             (dict(other=0.5), "other hand")])
def test_side_check_finds_problems(problem, words):
    ok, _, said = check.judge_side(*moves(**problem))
    assert not ok and words in said[-1][1]


def test_side_check_wants_a_big_enough_move():
    in_out, sideways = moves()
    ok, _, said = check.judge_side(in_out[:5], sideways)
    assert not ok and "far enough" in said[-1][1]


def test_cameras_check_shows_each_camera_with_its_number(screen, monkeypatch):
    keys, frames = screen
    keys.append("x")

    class Camera:
        def __init__(self, number):
            self.number = number

        def isOpened(self):
            return self.number in (0, 1)

        def read(self):
            return True, np.zeros((480, 640, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    assert check.check_cameras(argparse.Namespace())
    assert frames[0].shape[:2] == (240, 640)       # two cameras side by side
