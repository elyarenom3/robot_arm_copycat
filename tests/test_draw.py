import math

import cv2
import numpy as np
import pytest

import draw
from draw import ENTER, SHARP, SPACE, TOP, App, H, W, smooth
from roarm_hand import config as cfg
from roarm_hand.plotter import READY, Plotter
from roarm_hand.sim import SimLink
from test_plotter import realistic_arm, tip

PEN = 70.0          # how far the pen sticks out of the jaws
TABLE = -126.0


@pytest.fixture(autouse=True)
def log_elsewhere(monkeypatch, tmp_path):
    """The real log is of someone's last drawing, kept to find out what went wrong with it."""
    monkeypatch.setattr(draw, "LOG", tmp_path / "last_drawing.json")


@pytest.fixture
def app(clock):
    link = SimLink(realistic_arm())
    link.delay = cfg.REPORT_DELAY
    return App(Plotter(link))


def scribble(app, points):
    """Draw a line with the mouse."""
    def mouse(event, point, flags):
        app.mouse(event, point[0] * SHARP, (point[1] + TOP) * SHARP, flags)
    mouse(cv2.EVENT_LBUTTONDOWN, points[0], cv2.EVENT_FLAG_LBUTTON)
    for point in points[1:]:
        mouse(cv2.EVENT_MOUSEMOVE, point, cv2.EVENT_FLAG_LBUTTON)
    mouse(cv2.EVENT_LBUTTONUP, points[-1], 0)


def pen_tip(app):
    x, y, z = tip(app.plotter.link.arm)
    return x, y, z - PEN


def person(app, look=lambda: None):
    """Does what the window says until the arm has finished."""
    for _ in range(50000):
        if not app.job:
            return
        for line in app.words.split("\n"):
            assert cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] < W - 20, line
        if "touches" in app.words:
            gap = pen_tip(app)[2] - TABLE
            app.press("S" if gap > 7 else "s" if gap > 0.5 else ENTER)
        elif "ENTER" in app.words:
            app.press(ENTER)
        app.work()
        look()
    raise AssertionError("never finished: " + app.words)


def test_draws_on_paper_what_you_drew_on_screen(app):
    ring = [(round(300 + 150 * math.cos(a)), round(250 + 150 * math.sin(a))) for a in np.linspace(0, 6.28, 60)]
    scribble(app, ring)
    scribble(app, [(600, 100), (800, 100), (800, 400)])
    app.press(ENTER)
    ink = []

    def look():
        x, y, z = pen_tip(app)
        if app.ready and z <= TABLE:
            ink.append((x, y))
    person(app, look)
    assert not app.error and app.drawn == 2 and "Done" in app.words

    wanted = np.array([app.to_paper(*p) for line in app.lines for p in app.curve(line)])
    ink = np.array(ink)
    off = [np.min(np.linalg.norm(wanted - p, axis=1)) for p in ink]
    missed = [np.min(np.linalg.norm(ink - p, axis=1)) for p in wanted]
    assert np.percentile(off, 95) < 1.5 and np.percentile(missed, 95) < 2
    assert app.plotter.end() == pytest.approx(READY, abs=0.1)

    scribble(app, [(100, 500), (200, 500)])     # adding to it draws only the new line, without another set-up
    app.press(ENTER)
    before = len(ink)
    ink = []
    person(app, look)
    assert 0 < len(ink) < before / 3 and app.drawn == 3


def test_nothing_moves_until_you_agree(app):
    scribble(app, [(100, 100), (200, 200)])
    app.press(ENTER)
    for _ in range(20):
        app.work()
    assert {c["T"] for c in app.plotter.link.arm.commands} == {105}


def test_paper_is_the_right_way_round(clock):
    (x0, x1), (y0, y1) = cfg.PAPER_X, cfg.PAPER_Y
    same = App(Plotter(SimLink()))
    assert same.to_paper(0, 0) == (x1, y1)              # top left of the screen: far away, on the arm's left
    assert same.to_paper(W, H) == (x0, y0)
    facing = App(Plotter(SimLink()), facing_me=True)
    assert facing.to_paper(0, 0) == (x0, y0)            # far from you: next to the arm, on its right
    for app in (same, facing):
        assert app.to_screen(*app.to_paper(120, 450)) == pytest.approx((120, 450))


def test_space_stops_and_lifts_the_pen(app):
    app.plotter.set_paper([(x, y, -60.0) for x, y in draw.TOUCH])
    app.ready = True
    scribble(app, [(100, 100), (800, 100)])
    scribble(app, [(100, 300), (800, 300)])
    app.press(ENTER)
    while not app.trace[0] or app.plotter.end()[2] > -60:
        app.work()
    for _ in range(10):
        app.work()
    app.press(SPACE)
    x, y, _ = app.plotter.end()
    while app.job:
        app.work()
    assert app.plotter.end() == pytest.approx((x, y, app.plotter.height(x, y, cfg.PEN_LIFT)), abs=0.1)
    assert app.drawn == 0 and app.ready and "Stopped" in app.words


def test_a_problem_is_shown_and_keeps_your_drawing(app):
    app.plotter.set_paper([(x, y, -60.0) for x, y in draw.TOUCH])
    app.ready = True
    scribble(app, [(100, 100), (800, 100)])
    app.plotter.link.arm.stuck = {0, 1, 2}
    app.press(ENTER)
    while app.job:
        app.work()
    assert "blocked" in app.error and len(app.lines) == 1


def test_mouse_and_keys(app):
    scribble(app, [(100, 100), (200, 100), (200, -50), (300, 100), (350, 100)])     # off the paper and back
    assert app.lines == [[(100, 100), (200, 100)], [(300, 100), (350, 100)]]
    app.mouse(cv2.EVENT_MOUSEMOVE, 400, 300, 0)         # moving without the button draws nothing
    app.press("u")
    assert len(app.lines) == 1
    app.press("+")
    assert app.plotter.press == cfg.PEN_PRESS + 0.5
    app.press("s")
    assert app.smoothness == cfg.SMOOTHNESS + 0.5
    app.press("c")
    assert app.lines == [] and app.press(ENTER) and app.job is None
    assert not app.press("q")


def test_smoothing_removes_shake_but_keeps_the_shape():
    rng = np.random.default_rng(0)
    angles = np.linspace(0, 2 * math.pi, 45)        # a quick circle with a shaky hand
    ring = np.stack([300 + 70 * np.cos(angles), 300 + 70 * np.sin(angles)], axis=1)
    line = smooth(ring + rng.normal(0, 1.5, ring.shape), 9)
    assert np.abs(np.hypot(*(line - 300).T) - 70).max() < 3
    way = np.unwrap(np.arctan2(*np.diff(line, axis=0).T))
    assert np.abs(np.diff(way)).max() < 0.15        # no visible corners
    assert len(smooth([(5, 5)], 9)) == 2            # a dot


def test_ink_stays_put_while_drawing():
    """What's already on screen must not visibly shift as the line gets longer."""
    t = np.arange(0, 2, 0.01)
    cursor = np.stack([100 + 200 * t, 200 - 60 * np.cos(9 * t)], axis=1).round()
    before = smooth(cursor[:100], draw.LIVE)
    for n in range(101, len(cursor)):
        after = smooth(cursor[:n], draw.LIVE, spacing=0.5)
        shift = np.linalg.norm(before[:, None] - after[None], axis=2).min(axis=1)
        assert shift.max() < 1.2
        before = smooth(cursor[:n], draw.LIVE)


def test_window(monkeypatch, clock):
    """The real main program, with a window that isn't really there."""
    frames, mouse = [], []
    script = [lambda: scribble(mouse[0].__self__, [(100, 100), (300, 200)]), ENTER]

    def wait_key(ms):
        clock.now += ms / 1000
        step = script.pop(0) if script and len(frames) > 1 else None
        if callable(step):
            step()
        elif step:
            return ord(step)
        return -1
    monkeypatch.setattr(draw, "mac", None)
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda name, f: mouse.append(f))
    monkeypatch.setattr(cv2, "imshow", lambda name, frame: frames.append(frame))
    monkeypatch.setattr(cv2, "waitKey", wait_key)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: "Done" not in mouse[0].__self__.words)
    monkeypatch.setattr("sys.argv", ["draw.py", "--dry-run"])
    draw.main()
    assert mouse[0].__self__.drawn == 1
    assert (frames[-1] == draw.ARM).all(axis=2).sum() > 100     # the arm's own line is shown
