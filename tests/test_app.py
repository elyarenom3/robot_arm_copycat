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
from roarm_hand import calibration, pick, table
from roarm_hand.follower import ROUTINE, Follower
from roarm_hand.hand import Hand, Mapper, distance, mm_across
from roarm_hand.kinematics import pose_of
from roarm_hand.link import SerialLink
from roarm_hand.plotter import PERIOD
from roarm_hand.sim import FakeArm, SimLink
from roarm_hand.table import DOWN, gripper_frame, turned
from scene import Scene, looking_down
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
    """Keeps the tests from replacing the log or the camera calibration of a real run, or using them."""
    monkeypatch.setattr(hand_follow, "LOG", tmp_path / "last_follow.json")
    monkeypatch.setattr(calibration, "PATH", tmp_path / "camera_calibration.json")
    monkeypatch.setattr(table, "PATH", tmp_path / "table_calibration.json")
    monkeypatch.setattr(cfg, "CAMERA_FOV", cfg.CAMERA_FOV)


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
    keys.extend([" ", "f"])     # F: fine, which leaves the gripper as it is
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


def test_reaches_in_and_out_with_a_side_camera(pty_arm, screen, capsys):
    keys, frames = screen
    calibration.save(calibration.Calibration(fov=70.0))     # as python check.py side would have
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
    assert "Using the cameras' calibration" in capsys.readouterr().out and cfg.CAMERA_FOV == 70


class Setup:
    """How the cameras stand, for making up what they'd see. The Mac's camera is 500 mm from the hand, the
    side camera square on unless slanted (as many mm in and out for each mm sideways), on the right unless
    flipped, turned about its lens by roll (radians), seeing distances k times too small, and late (seconds).
    The Mac's camera really sees fov degrees wide."""

    def __init__(self, flip=False, slant=0.0, roll=0.0, k=1.0, late=0.0, fov=cfg.CAMERA_FOV, shake=0.0):
        """shake: the readings shake as much as a real camera's, times this."""
        self.flip, self.slant, self.roll, self.k, self.late, self.fov = flip, slant, roll, k, late, fov
        self.shake, self.rng = shake, np.random.default_rng(1)

    def jitter(self, scale):
        return self.rng.normal(0, scale * self.shake) if self.shake else 0.0

    def mac(self, forward, right, up):
        size = cfg.PALM * 4 / 3 / 2 / np.tan(np.radians(self.fov) / 2) / (500 - forward) * (1 + self.jitter(0.02))
        mm = mm_across(size)
        return Hand([], 0.5 + right / (4 / 3 * mm) + self.jitter(1 / 640), 0.5 - up / mm + self.jitter(1 / 480),
                    size, 1.7, aspect=4 / 3)

    def side(self, forward, right, up):
        across = (forward + self.slant * right) * (-1 if self.flip else 1)
        c, s = np.cos(self.roll), np.sin(self.roll)
        x, y = across * c - up * s, across * s + up * c     # in mm, up the picture
        return Hand([], 0.5 + x / (4 / 3 * 475) + self.jitter(1 / 640), 0.5 - y / 475 + self.jitter(1 / 480),
                    0.2 * self.k * (1 + self.jitter(0.02)), 1.7, aspect=4 / 3)


def steps(setup=Setup(), missing=0.0, other=0.0, still_far=False):
    """What both cameras see in each part of check.py side, 30 times a second: (time, Mac's hand, side's hands).
    missing: how much of the time the side camera loses the hand moving in and out. other: how much of the time
    it sees another hand too."""
    waves = np.sin(np.linspace(0, 6 * np.pi, 180))        # 3 times in 6 seconds
    moves = {"still": [(0, 0, 0)] * 30, "in_out": [(80 * w, 0, 0) for w in waves],
             "sideways": [(0, 100 * w, 0) for w in waves], "up_down": [(0, 0, 80 * w) for w in waves]}
    out = {}
    for name, where in moves.items():
        seen = []
        for i, now in enumerate(where):
            then = where[max(0, i - round(setup.late * 30))]        # what the side camera shows is late
            sides = [setup.side(*then)]
            if name == "in_out" and i < missing * len(where):
                sides = []
            if name == "in_out" and i < other * len(where):
                sides.append(Hand([], 0.3, 0.8, 0.15, 1.4, aspect=4 / 3))
            seen.append((i / 30, setup.mac(*now), sides))
        out[name] = seen
    return out


@pytest.mark.parametrize("flip", [False, True])
def test_side_check_says_which_way_round(flip):
    ok, cal, said = check.judge_side(steps(Setup(flip=flip)))
    assert ok and cal.flip == flip, said


def test_side_check_measures_how_the_cameras_stand():
    setup = Setup(roll=0.15, slant=0.2, k=1.25, late=0.1, fov=75)
    ok, cal, said = check.judge_side(steps(setup))
    assert ok, said
    assert cal.roll == pytest.approx(0.15, abs=0.01)
    assert cal.cross == pytest.approx(0.2, abs=0.02)
    assert cal.side_scale == pytest.approx(1.25, abs=0.02)
    assert cal.delay == pytest.approx(0.1, abs=0.04)
    assert cal.fov == pytest.approx(75, abs=1.5)
    assert any("made up for" in words for _, words in said)


def test_side_check_copes_with_shaky_readings():
    ok, cal, said = check.judge_side(steps(Setup(roll=0.15, slant=0.2, k=1.25, late=0.1, fov=75, shake=1)))
    assert ok, said
    assert (cal.roll, cal.cross, cal.side_scale, cal.fov) == pytest.approx((0.15, 0.2, 1.25, 75), rel=0.1)


@pytest.mark.parametrize("flip", [False, True])
def test_with_its_calibration_in_and_out_is_exact_however_the_side_camera_stands(flip):
    setup = Setup(flip=flip, roll=0.15, slant=0.2, k=1.25)
    ok, cal, said = check.judge_side(steps(setup))
    m = Mapper(side=True, scale=1, calibration=cal)
    start = None
    for i, (forward, right, up) in enumerate([(f, r, u) for f in (0, 60, -40) for r in (0, 90, -70)
                                              for u in (0, 50)]):
        m.target(setup.mac(forward, right, up), [setup.side(forward, right, up)])
        start = m.forward if start is None else start
        assert m.forward - start == pytest.approx(forward, abs=2)


@pytest.mark.parametrize("problem, words", [
    (dict(setup=Setup(slant=0.6)), "square on"),
    (dict(setup=Setup(roll=0.5)), "Stand it level"),
    (dict(setup=Setup(late=0.35)), "with a cable"),
    (dict(missing=0.5), "only 50%"),
    (dict(other=0.5), "other hand"),
])
def test_side_check_finds_problems(problem, words):
    ok, _, said = check.judge_side(steps(**problem))
    assert not ok and any(words in w for good, w in said if not good), said


def test_side_check_wants_a_big_enough_move():
    seen = steps()
    seen["in_out"] = seen["in_out"][:5]
    ok, cal, said = check.judge_side(seen)
    assert not ok and cal is None and "far enough" in said[-1][1]


def test_side_check_runs_with_two_cameras(screen, monkeypatch, capsys):
    """A hand that doesn't move can't be measured, so nothing is saved."""
    keys, frames = screen
    monkeypatch.setattr(check, "open_camera", lambda source, side=False: FakeCamera(["open_hand.jpg"], seconds=60))
    monkeypatch.setattr(check, "SIDE_READY", 0.1)
    monkeypatch.setattr(check, "SIDE_STEPS", [(name, words, 0.4) for name, words, _ in check.SIDE_STEPS])
    assert not check.check_side(argparse.Namespace(camera="0", side_camera="1"))
    assert "far enough" in capsys.readouterr().out
    assert frames[0].shape[:2] == (360, 960) and not calibration.PATH.exists()


def test_the_side_check_saves_what_it_measured_for_hand_follow(monkeypatch, tmp_path):
    ok, cal, said = check.judge_side(steps(Setup(flip=True, roll=0.1)), camera="1")
    calibration.save(cal)
    again = calibration.load()
    assert again.flip and again.roll == pytest.approx(cal.roll) and again.camera == "1" and again.when
    assert "turned 6°" in again.describe()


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


# ---- picking things up with a camera above the table

class TableCamera:
    """A camera above the table, drawing what it would see of the fake arm's gripper and of marked things."""

    def __init__(self, arm, camera, things=()):
        self.scene = Scene(arm, camera, things)

    def read(self):
        time.sleep(1 / 20)
        return True, self.scene.picture()

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.scene.cal.size[0], cv2.CAP_PROP_FRAME_HEIGHT: self.scene.cal.size[1]}[prop]

    def release(self):
        pass


@pytest.fixture
def quick(monkeypatch):
    """Moving by itself, quicker than for real."""
    monkeypatch.setattr(cfg, "PICK_SPEED", 3.0)
    monkeypatch.setattr(pick, "SETTLE", 0.2)
    monkeypatch.setattr(pick, "MEASURE", 0.25)
    places = pick.survey_places()[::2]
    monkeypatch.setattr(pick, "survey_places", lambda: places)


def test_g_picks_up_the_marked_thing_nearest_the_gripper(pty_arm, screen):
    keys, frames = screen
    keys.extend(["x"] * 20 + ["g"])
    link = SerialLink(pty_arm.port)
    link.read_joints()
    camera = looking_down()
    above = TableCamera(pty_arm.arm, camera, [(3, 200.0, 60.0, -96.0, 0.5), (5, 150.0, -150.0, -96.0, 0.0)])
    front = FakeCamera(["open_hand.jpg"], seconds=8)
    tips = []
    original = front.read

    def read():
        pty_arm.arm.advance()
        tips.append(gripper_frame(pty_arm.arm.joints)[0])
        return original()

    front.read = read
    hand_follow.run(link, front, hand_follow.parse_args(["--table-camera", "2"]), None, above, camera)
    link.close()
    # It went over #3, the nearer, with the gripper pointing down and the jaws open.
    nearest = min(math.hypot(x - 200, y - 60) for x, y, z in tips)
    assert nearest < 5
    assert pose_of(pty_arm.arm.joints)["tilt"] == pytest.approx(DOWN, abs=0.05)


def test_measures_the_table_camera_and_learns_how_to_grip(pty_arm, monkeypatch, quick, capsys):
    camera = looking_down()
    above = TableCamera(pty_arm.arm, camera)
    monkeypatch.setattr(check, "open_camera", lambda *a, **k: above)
    made = []

    class Watched(Follower):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    monkeypatch.setattr(check, "Follower", Watched)
    shown = (5.0, -3.0, -12.0)

    def wait_key(ms):
        """SPACE to start, then to say the thing is between the jaws, once it is."""
        time.sleep(0.02)
        f = made[-1] if made else None
        if f and f.state == ROUTINE and getattr(f.routine, "waiting", False):
            if not above.scene.things:
                yaw = 0.4
                x, y, z = above.scene.tips()[0] - turned(yaw) @ shown
                above.scene.things.append((4, x, y, z, yaw))
            return ord(" ")
        return ord(" ") if not (f and f.state == ROUTINE) else 255

    monkeypatch.setattr(cv2, "waitKey", wait_key)
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    args = argparse.Namespace(check="table", table_camera="2")
    link = SerialLink(pty_arm.port)
    try:
        assert check.check_table(link, args)
        cal = table.load()
        assert cal.focal == pytest.approx(camera.focal, rel=0.02) and cal.camera == "2"
        assert "Saved in table_calibration.json" in capsys.readouterr().out
        args.check = "teach"
        assert check.check_teach(link, args)
    finally:
        link.close()
    grip = table.load().grip
    assert grip[:2] == pytest.approx(shown[:2], abs=2)
    assert grip[2] == pytest.approx(shown[2], abs=4)
    assert "python hand_follow.py --table-camera 2" in capsys.readouterr().out


def test_makes_a_sheet_of_markers_at_the_right_size(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "MARKERS", tmp_path / "markers.pdf")
    assert check.check_markers(argparse.Namespace())
    pdf = (tmp_path / "markers.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    assert b"/MediaBox [0 0 595.20 841.92]" in pdf          # A4, so it prints at the right size
    sheet = check.marker_sheet()
    found = table.find_markers(cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR), table.detector())
    assert sorted(found) == list(range(17))
    mm = 300 / 25.4
    assert np.linalg.norm(found[0][0] - found[0][1]) / mm == pytest.approx(cfg.GRIPPER_MARKER, abs=0.2)
    assert np.linalg.norm(found[5][0] - found[5][1]) / mm == pytest.approx(cfg.MARKER, abs=0.2)
