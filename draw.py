#!/usr/bin/env python3
"""Draw or write in a window, and the arm copies it onto paper with a pen. See README.md."""

import argparse

import cv2
import numpy as np

from roarm_hand import config as cfg
from roarm_hand.display import text
from roarm_hand.link import ArmError, SerialLink
from roarm_hand.plotter import READY, Plotter
from roarm_hand.sim import SimLink

WINDOW = "Draw with the arm"
(X0, X1), (Y0, Y1) = cfg.PAPER_X, cfg.PAPER_Y
SCALE = 6                           # pixels per mm
W, H = int((Y1 - Y0) * SCALE), int((X1 - X0) * SCALE)
TOP, BOTTOM = 72, 30                # bars above and below the paper
ENTER, SPACE, ESC = "\r", " ", "\x1b"
TOUCH = ((200, -55), (200, 55), (270, 0))       # where the pen is lowered to find the paper
NUDGE = {"s": -1, "S": -5, "w": 1, "W": 5}      # mm
PAPER, BAR = (250, 250, 250), (45, 45, 45)
INK, DRAWN, ARM = (40, 40, 40), (190, 190, 190), (230, 120, 0)
WHITE, GREY, RED = (255, 255, 255), (170, 170, 170), (90, 90, 255)
START = "Draw or write here with the mouse or trackpad.\nENTER: the arm draws it on paper"


def smooth(line, spacing=0.5):
    """Even out a hand-drawn line: points every half mm, with the shake of the mouse taken out."""
    line = np.array(line, float)
    along = np.append(0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    count = max(2, round(along[-1] / spacing) + 1)
    line = np.stack([np.interp(np.linspace(0, along[-1], count), along, line[:, k]) for k in (0, 1)], axis=1)
    for _ in range(3):
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    return line


def pressed():
    """Every key pressed since last time, so that a held key has no effect once it's let go."""
    keys, key = [], cv2.waitKey(10)
    while key != -1 and len(keys) < 50:
        keys.append(chr(key & 0xFF).replace("\n", ENTER))
        key = cv2.waitKey(1)
    return keys


class App:
    def __init__(self, plotter, facing_me=False, ready=False):
        self.plotter = plotter
        self.facing_me = facing_me
        self.ready = ready          # the pen is in the jaws and the paper has been found
        self.lines = []             # what you've drawn, in pixels
        self.drawn = 0              # how many of those lines are on the paper
        self.trace = [[]]           # where the pen has really been, in pixels
        self.drawing = False        # the mouse button is down
        self.job = None             # what the arm is doing: a generator that does one small step at a time
        self.key = None
        self.words, self.error = START, ""

    # ---- paper and screen

    def to_paper(self, px, py):
        u, v = px / W, py / H
        if self.facing_me:
            u, v = 1 - u, 1 - v
        return X1 - v * (X1 - X0), Y1 - u * (Y1 - Y0)

    def to_screen(self, x, y):
        u, v = (Y1 - y) / (Y1 - Y0), (X1 - x) / (X1 - X0)
        if self.facing_me:
            u, v = 1 - u, 1 - v
        return round(u * W), round(v * H)

    def mouse(self, event, px, py, flags, _=None):
        py -= TOP
        held = event == cv2.EVENT_LBUTTONDOWN or (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON)
        if self.job or not held or not (0 <= px < W and 0 <= py < H):
            self.drawing = False
            return
        if not self.drawing:
            self.lines.append([])
            self.drawing = True
        self.lines[-1].append((px, py))

    # ---- what the arm does

    def wait(self, words, keys=ENTER):
        self.words, self.key = words, None
        while not self.key or self.key not in keys:
            yield
        return self.key

    def set_up(self):
        """Put a pen in the jaws and find the paper."""
        p = self.plotter
        self.ready = False
        yield from self.wait("The arm is about to move and open its jaws. Clear the space around it.\n"
                             "ENTER: move    SPACE: stop, now or at any time")
        self.words = "Moving above the paper...\nSPACE: stop"
        yield from p.get_ready()
        yield from p.jaws(cfg.GRIP_OPEN)
        yield from self.wait("Tape the paper down with its middle under the jaws. Then hold a pen between the jaws, "
                             "pointing straight down.\nENTER: the jaws close slowly on the pen")
        self.words = "Closing the jaws...\nSPACE: stop"
        yield from p.jaws(cfg.GRIP_SQUEEZE)
        touches = []
        for n, (x, y) in enumerate(TOUCH, 1):
            self.words = "Moving...\nSPACE: stop"
            yield from p.to(x, y, touches[-1][2] + cfg.PEN_LIFT if touches else 0)
            while True:
                key = yield from self.wait(f"Corner {n} of 3: lower the pen until it just touches the paper.\n"
                                           "S: down 1 mm    W: up 1 mm    with shift: 5 mm    ENTER: it's touching",
                                           ENTER + "sSwW")
                if key == ENTER:
                    break
                _, _, z = p.end()
                if p.joints(x, y, z + NUDGE[key]):
                    yield from p.to(x, y, z + NUDGE[key], cfg.PEN_SPEED)
            yield from p.hold(0.5)
            touches.append(p.position())
            yield from p.to(x, y, p.end()[2] + cfg.PEN_LIFT)
        p.set_paper(touches)
        self.words = "Practising circles in the air, to learn how the joints behave...\nSPACE: stop"
        yield from p.practice()
        self.ready = True

    def put_on_paper(self):
        p = self.plotter
        if not self.ready:
            yield from self.set_up()
        if self.drawn == len(self.lines):       # nothing new, so do it all again
            self.drawn, self.trace = 0, [[]]
        self.words = "Moving above the paper...\nSPACE: stop"
        yield from p.get_ready()
        for line in self.lines[self.drawn:]:
            self.words = f"Drawing line {self.drawn + 1} of {len(self.lines)}...\nSPACE: stop and lift the pen"
            yield from p.draw(smooth([self.to_paper(*point) for point in line]))
            self.drawn += 1
        yield from p.to(*READY)
        self.words = ("Done. Draw more to add to it.\n"
                      "ENTER: draw it all again    C: clear    P: change the pen or paper")

    def change_pen(self):
        yield from self.set_up()
        self.words = START

    def work(self):
        """The next small step of whatever the arm is doing."""
        if not self.job:
            return
        try:
            next(self.job)
        except StopIteration:
            self.job = None
        except ArmError as e:
            self.job, self.error, self.words = None, str(e), "Stopped.\nENTER: try again"
        self.key = None
        if self.ready and self.job:
            x, y, z = self.plotter.position()
            if z < self.plotter.height(x, y, 1):
                self.trace[-1].append(self.to_screen(x, y))
            elif self.trace[-1]:
                self.trace.append([])

    def stop(self):
        if self.job:
            self.job.close()
            self.job = self.plotter.lift() if self.ready else None
            self.words = "Stopped.\nENTER: carry on    C: clear    P: change the pen or paper"

    # ---- the window

    def press(self, key):
        """Returns False to quit."""
        if key in ("q", ESC):
            return False
        if key == SPACE:
            self.stop()
        elif self.job:
            self.key = key
        elif key == ENTER and self.lines:
            self.error, self.job = "", self.put_on_paper()
        elif key == "p":
            self.error, self.job = "", self.change_pen()
        elif key == "u" and len(self.lines) > self.drawn:
            self.lines.pop()
        elif key == "c":
            self.lines, self.drawn, self.trace, self.words, self.error = [], 0, [[]], START, ""
        elif key in "-=+":
            p = self.plotter
            p.press = min(cfg.MAX_PRESS, max(0.0, p.press + (-0.5 if key == "-" else 0.5)))
        return True

    def picture(self):
        frame = np.full((TOP + H + BOTTOM, W, 3), BAR, np.uint8)
        paper = frame[TOP:TOP + H]
        paper[:] = PAPER
        for i, line in enumerate(self.lines):
            color = DRAWN if i < self.drawn else INK
            cv2.polylines(paper, [np.array(line, np.int32)], False, color, 4, cv2.LINE_AA)
            cv2.circle(paper, line[0], 2, color, -1, cv2.LINE_AA)
        for line in self.trace:
            if line:
                cv2.polylines(paper, [np.array(line, np.int32)], False, ARM, 2, cv2.LINE_AA)
        if self.job and self.ready:
            cv2.circle(paper, self.to_screen(*self.plotter.position()[:2]), 8, ARM, 2, cv2.LINE_AA)
        first, second = self.words.split("\n")
        text(frame, first, 12, 24, WHITE, 0.5)
        text(frame, second, 12, 46, GREY, 0.45)
        text(frame, self.error, 12, 66, RED, 0.45)
        text(frame, f"U undo   C clear   P change pen or paper   - / + press lighter or harder "
                    f"({self.plotter.press:.1f} mm)   Q quit", 12, TOP + H + 20, GREY, 0.45)
        return frame

    def run(self):
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self.mouse)
        try:
            while True:
                self.work()
                cv2.imshow(WINDOW, self.picture())
                if not all([self.press(key) for key in pressed()]):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.stop()
            while self.job:
                self.work()
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Draw in a window and a RoArm-M3 copies it onto paper.")
    ap.add_argument("--serial", metavar="PORT", help="USB port of the arm (default: find it automatically)")
    ap.add_argument("--dry-run", action="store_true", help="use a pretend arm, shown on screen")
    ap.add_argument("--facing-me", action="store_true", help="the arm faces you instead of the way you face")
    args = ap.parse_args()
    try:
        link = SimLink() if args.dry_run else SerialLink(args.serial)
    except ArmError as e:
        raise SystemExit(str(e))
    try:
        plotter = Plotter(link)
        if args.dry_run:
            plotter.set_paper([(x, y, -60.0) for x, y in TOUCH])
        App(plotter, args.facing_me, ready=args.dry_run).run()
    except ArmError as e:
        raise SystemExit(str(e))
    finally:
        link.close()


if __name__ == "__main__":
    main()
