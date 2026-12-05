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
        self.hand, self.seen = None, 0.0
        self.frame = None
        self.error = ""
        self.running = True

    def run(self):
        tracker = HandTracker()
        missed = 0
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
                hand = tracker.find(frame, now - self.start_time)
                with self.lock:
                    self.frame = frame
                    if hand:
                        self.hand, self.seen = hand, now
        finally:
            tracker.close()

    def latest(self, now):
        """The hand if the camera saw it a moment ago (else None), and its latest picture."""
        with self.lock:
            return (self.hand if now - self.seen < FRESH else None), self.frame

    def stop(self):
        self.running = False
        self.join(timeout=2)
