"""A second camera, such as an iPhone, looking at your hand from the side. It runs on its own, so the main
camera never waits for it."""

import threading
import time

from .hand import HandTracker

FRESH = 0.25        # a sighting older than this (seconds) doesn't count


class SideCamera(threading.Thread):
    def __init__(self, cap, start):
        """cap: an opened camera. start: the time the main camera's times count from."""
        super().__init__(daemon=True)
        self.cap = cap
        self.start_time = start
        self.lock = threading.Lock()
        self.hands, self.seen = [], 0.0
        self.frame = None
        self.fps = 0.0
        self.error = ""
        self.running = True

    def run(self):
        tracker = HandTracker(hands=2)     # your other hand may be in view too
        missed, last = 0, time.monotonic()
        try:
            while self.running:
                ok, frame = self.cap.read()
                if not ok:
                    missed += 1
                    if missed > 30:
                        self.error = "The side camera stopped sending pictures."
                        return
                    time.sleep(0.03)
                    continue
                missed = 0
                now = time.monotonic()
                self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-3)
                last = now
                hands = tracker.find_all(frame, now - self.start_time)
                with self.lock:
                    self.frame = frame
                    if hands:
                        self.hands, self.seen = hands, now
        finally:
            tracker.close()

    def latest(self, now):
        """The hands the camera saw a moment ago (none if it hasn't seen any lately), and its latest picture."""
        with self.lock:
            return (self.hands if now - self.seen < FRESH else []), self.frame

    def stop(self):
        self.running = False
        self.join(timeout=2)
