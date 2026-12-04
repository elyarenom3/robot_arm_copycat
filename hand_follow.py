#!/usr/bin/env python3
"""
hand_follow.py - steer a Waveshare RoArm-M3 with your hand, using your laptop webcam.

  Move your hand left/right/up/down  ->  the gripper follows
  Move your hand closer / further    ->  the arm reaches forward / pulls back
  Open / close your hand             ->  the gripper opens / closes

Setup (once, while you're on normal internet):
    pip install mediapipe opencv-python pyserial
    python hand_follow.py --dry-run
        (downloads the hand-tracking model and shows tracking without moving the arm)

Run it with the arm:
    USB cable (recommended, keeps your laptop online):
        Windows:  python hand_follow.py --serial COM5
        macOS:    python hand_follow.py --serial /dev/cu.usbserial-XXXX
        Linux:    python hand_follow.py --serial /dev/ttyUSB0
    WiFi: join the arm's own WiFi network, then
        python hand_follow.py --ip 192.168.4.1

Keys (click on the video window first):
    SPACE   start / pause following        W / S   pitch the gripper
    H       pause and go back home         A / D   roll the gripper
    Q, ESC  quit (the arm holds where it is)

Options:
    --facing-me   the arm faces you (mirror mode) instead of facing the same way you do
    --no-depth    ignore hand distance and keep a fixed reach (easier at first)
    --camera N    use another camera (default 0)
"""

import argparse
import json
import math
import os
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request

import cv2
import mediapipe as mp

# ----------------------------------------------------------------------------
# Tuning: change these to taste. Distances in mm, angles in radians.
# Axes (Waveshare's): +x straight out in front of the arm, +y to the arm's left, +z up.
# ----------------------------------------------------------------------------
X_RANGE = (150.0, 320.0)    # reach: hand far from camera -> hand close to camera
Y_RANGE = (-180.0, 180.0)   # sideways
Z_RANGE = (60.0, 300.0)     # height
MAX_REACH = 430.0           # never ask for a point further than this from the base
HOME = {"x": 235.0, "y": 0.0, "z": 234.0, "t": 0.0, "r": 0.0, "g": 3.14}

GRIP_CLOSED = 3.14          # firmware range is 1.08 (widest) .. 3.14 (closed)
GRIP_OPEN = 1.30

FIST_RATIO = 1.05           # hand "openness" at or below this -> gripper fully closed
OPEN_RATIO = 1.65           # at or above this -> fully open (both shown live on screen)
HAND_FAR = 0.13             # palm size on screen when your hand is far from the camera
HAND_NEAR = 0.30            # ... and when it's close (also shown live on screen)
FRAME_MARGIN = 0.15         # outer 15% of the picture is ignored, so you don't have to reach the edges

SMOOTHING = 0.35            # 0..1: lower is smoother but laggier
SEND_HZ = 20                # commands per second sent to the arm
MAX_STEP_MM = 10.0          # biggest move per command (20 Hz x 10 mm = 200 mm/s top speed)
MAX_STEP_GRIP = 0.25        # gripper rad per command
MAX_STEP_ANGLE = 0.08       # pitch/roll rad per command
PITCH_LIMIT = 1.4
ROLL_LIMIT = 1.57
KEY_ANGLE_STEP = 0.1

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
WINDOW = "RoArm-M3 hand follow"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
PALM_POINTS = (0, 5, 9, 13, 17)
FINGERTIPS = (8, 12, 16, 20)


# ----------------------------------------------------------------------------
# Hand -> arm target
# ----------------------------------------------------------------------------
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, f):
    return a + (b - a) * f


def unlerp(v, a, b):
    """Where v sits between a and b, as 0..1 (works when a > b too)."""
    return clamp((v - a) / (b - a), 0.0, 1.0)


def palm_size(lm, w, h):
    """Palm length as a fraction of frame height; bigger means closer to the camera.
    Uses palm length or palm width, whichever is larger, so tilting your hand matters less."""
    def d(i, j):
        return math.hypot((lm[i].x - lm[j].x) * w, (lm[i].y - lm[j].y) * h) / h
    return max(d(0, 9), d(5, 17) / 0.75)


def openness(world):
    """Average fingertip-to-wrist distance divided by palm length, in 3D.
    About 0.9 for a fist and 1.8 for a flat hand, whichever way the hand faces."""
    def d(i, j):
        a, b = world[i], world[j]
        return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
    palm = d(0, 9)
    if palm < 1e-6:
        return None
    return sum(d(0, tip) for tip in FINGERTIPS) / (len(FINGERTIPS) * palm)


def limit_reach(x, y, z):
    """Pull the point in horizontally if it's beyond MAX_REACH, keeping its height."""
    if math.sqrt(x * x + y * y + z * z) <= MAX_REACH:
        return x, y, z
    horiz = math.hypot(x, y)
    allowed = math.sqrt(max(MAX_REACH ** 2 - z * z, 0.0))
    s = allowed / horiz if horiz > 1e-6 else 0.0
    return x * s, y * s, z


def hand_to_target(lm, world, w, h, facing_me=False, use_depth=True):
    """Turn one tracked hand into an arm target. lm: image landmarks (0..1 coords) of a
    mirrored (selfie-view) frame; world: 3D landmarks in metres."""
    cx = sum(lm[i].x for i in PALM_POINTS) / len(PALM_POINTS)
    cy = sum(lm[i].y for i in PALM_POINTS) / len(PALM_POINTS)
    u = unlerp(cx, FRAME_MARGIN, 1.0 - FRAME_MARGIN)   # 0 = left of screen, 1 = right
    v = unlerp(cy, FRAME_MARGIN, 1.0 - FRAME_MARGIN)   # 0 = top, 1 = bottom

    # Hand to your right -> arm to its right (-y) when it faces the same way as you.
    y = lerp(Y_RANGE[0], Y_RANGE[1], u) if facing_me else lerp(Y_RANGE[1], Y_RANGE[0], u)
    z = lerp(Z_RANGE[1], Z_RANGE[0], v)
    size = palm_size(lm, w, h)
    x = lerp(X_RANGE[0], X_RANGE[1], unlerp(size, HAND_FAR, HAND_NEAR)) if use_depth else HOME["x"]
    x, y, z = limit_reach(x, y, z)

    op = openness(world)
    grip = None if op is None else lerp(GRIP_CLOSED, GRIP_OPEN, unlerp(op, FIST_RATIO, OPEN_RATIO))
    return {"x": x, "y": y, "z": z, "g": grip}, size, op


# ----------------------------------------------------------------------------
# Talking to the arm
# ----------------------------------------------------------------------------
def to_json(cmd):
    return json.dumps(cmd, separators=(",", ":"))


class HttpLink:
    """Sends JSON commands over the arm's WiFi: http://<ip>/js?json=<command>"""

    def __init__(self, ip):
        self.base = f"http://{ip}/js?json="
        # Talk to the arm directly even if this computer has a proxy configured.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def send(self, cmd, timeout=1.0):
        url = self.base + urllib.parse.quote(to_json(cmd), safe="")
        with self.opener.open(url, timeout=timeout) as resp:
            resp.read()

    def close(self):
        pass


class SerialLink:
    """Sends newline-terminated JSON commands over USB serial at 115200 baud."""

    def __init__(self, port):
        try:
            import serial
        except ImportError:
            sys.exit("USB control needs pyserial:  pip install pyserial")
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = 115200
        self.ser.timeout = 0
        self.ser.write_timeout = 1
        self.ser.dtr = False   # keep these low so opening the port doesn't reset the ESP32
        self.ser.rts = False
        try:
            self.ser.open()
        except Exception as e:
            sys.exit(f"Couldn't open {port}: {e}")

    def send(self, cmd, timeout=None):
        self.ser.write((to_json(cmd) + "\n").encode())
        if self.ser.in_waiting:
            self.ser.reset_input_buffer()   # we don't need the arm's chatter

    def close(self):
        self.ser.close()


class DryLink:
    def send(self, cmd, timeout=None):
        pass

    def close(self):
        pass


def step_toward(cur, tgt):
    """One rate-limited step from cur toward tgt, so the arm never jumps."""
    out = dict(cur)
    d = [tgt[k] - cur[k] for k in "xyz"]
    dist = math.sqrt(sum(c * c for c in d))
    f = 1.0 if dist <= MAX_STEP_MM else MAX_STEP_MM / dist
    for k, dk in zip("xyz", d):
        out[k] = cur[k] + dk * f
    out["g"] = cur["g"] + clamp(tgt["g"] - cur["g"], -MAX_STEP_GRIP, MAX_STEP_GRIP)
    for k in "tr":
        out[k] = cur[k] + clamp(tgt[k] - cur[k], -MAX_STEP_ANGLE, MAX_STEP_ANGLE)
    return out


def differs(a, b):
    return any(abs(a[k] - b[k]) > 0.5 for k in "xyz") or any(abs(a[k] - b[k]) > 0.01 for k in "trg")


def move_cmd(p):
    # T:1041 = move the end of the arm to x,y,z with pitch t, roll r, gripper g; no easing,
    # meant for a stream of small steps (which is what step_toward produces).
    return {"T": 1041, "x": round(p["x"], 1), "y": round(p["y"], 1), "z": round(p["z"], 1),
            "t": round(p["t"], 3), "r": round(p["r"], 3), "g": round(p["g"], 3)}


def home_cmd():
    # T:104 = same move but eased by the firmware at speed spd.
    return {"T": 104, **{k: round(v, 3) for k, v in HOME.items()}, "spd": 0.25}


class ArmDriver(threading.Thread):
    """Background thread: sends small steps toward the latest target at SEND_HZ."""

    def __init__(self, link):
        super().__init__(daemon=True)
        self.link = link
        self.lock = threading.Lock()
        self.target = dict(HOME)
        self.current = dict(HOME)
        self.engaged = False
        self.home_requested = False
        self.running = True
        self.status = "ok"

    def set_target(self, **kw):
        with self.lock:
            for k, v in kw.items():
                if v is not None:
                    self.target[k] = v

    def nudge(self, key, delta, limit):
        with self.lock:
            self.target[key] = clamp(self.target[key] + delta, -limit, limit)

    def toggle(self):
        with self.lock:
            self.engaged = not self.engaged

    def go_home(self):
        with self.lock:
            self.engaged = False
            self.home_requested = True

    def _set_status(self, s):
        if s != self.status:
            print(f"[arm] {s}")
        self.status = s

    def _home(self):
        self._set_status("going home")
        with self.lock:
            self.target = dict(HOME)   # keys pressed while homing still count
        try:
            self.link.send(home_cmd(), timeout=6.0)
        except socket.timeout:
            pass   # the arm is still moving and answered slowly; that's fine
        time.sleep(1.5)
        self.current = dict(HOME)
        self._set_status("ok")

    def run(self):
        period = 1.0 / SEND_HZ
        while self.running:
            start = time.monotonic()
            with self.lock:
                home, self.home_requested = self.home_requested, False
                engaged = self.engaged
                target = dict(self.target)
            try:
                if home:
                    self._home()
                elif engaged:
                    nxt = step_toward(self.current, target)
                    if differs(nxt, self.current):
                        self.link.send(move_cmd(nxt))
                        self.current = nxt
                    self._set_status("ok")
            except Exception as e:
                self._set_status(f"link error: {e}"[:70])
                time.sleep(0.5)
            time.sleep(max(0.0, period - (time.monotonic() - start)))


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def put(frame, text, org, color=(255, 255, 255), scale=0.5, thick=1):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_hand(frame, lm, w, h):
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 4, (0, 140, 255), -1, cv2.LINE_AA)


def draw_hud(frame, arm, size, op, fps, dry_run):
    h, w = frame.shape[:2]
    m = FRAME_MARGIN
    cv2.rectangle(frame, (int(m * w), int(m * h)), (int((1 - m) * w), int((1 - m) * h)), (120, 120, 120), 1)
    shade = frame.copy()   # darken behind the text so it's readable on any background
    cv2.rectangle(shade, (0, 0), (w, 106), (0, 0, 0), -1)
    cv2.rectangle(shade, (0, h - 30), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(shade, 0.55, frame, 0.45, 0, frame)
    if arm.engaged:
        put(frame, "FOLLOWING", (10, 28), (0, 220, 0), 0.75, 2)
    else:
        put(frame, "PAUSED - press SPACE to start", (10, 28), (0, 170, 255), 0.75, 2)
    c = arm.current
    grip = round(100 * unlerp(c["g"], GRIP_CLOSED, GRIP_OPEN))
    put(frame, f"arm  x {c['x']:.0f}  y {c['y']:.0f}  z {c['z']:.0f}  grip {grip}% open"
               f"  pitch {c['t']:+.2f}  roll {c['r']:+.2f}", (10, 54))
    if size is None:
        put(frame, "no hand in view - arm holds still", (10, 76), (0, 200, 255))
    else:
        op_txt = "?" if op is None else f"{op:.2f}"
        put(frame, f"hand size {size:.2f} (far {HAND_FAR} / near {HAND_NEAR})"
                   f"   openness {op_txt} (fist {FIST_RATIO} / open {OPEN_RATIO})", (10, 76))
    link = "dry run (arm not connected)" if dry_run else f"link: {arm.status}"
    put(frame, f"{link}   {fps:.0f} fps", (10, 98))
    put(frame, "SPACE start/pause   H home   W/S pitch   A/D roll   Q quit", (10, h - 12), (200, 200, 200))


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print("Downloading the hand-tracking model (a few MB, one time only)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH + ".part")
        os.replace(MODEL_PATH + ".part", MODEL_PATH)
    except Exception as e:
        sys.exit(f"Couldn't download the model ({e}).\n"
                 f"Download it yourself from\n  {MODEL_URL}\n"
                 f"and save it next to this script as hand_landmarker.task")


def main():
    ap = argparse.ArgumentParser(description="Steer a RoArm-M3 with your hand via webcam.")
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--serial", metavar="PORT", help="USB serial port, e.g. COM5 or /dev/ttyUSB0")
    how.add_argument("--ip", help="arm IP address over WiFi, e.g. 192.168.4.1")
    how.add_argument("--dry-run", action="store_true", help="track your hand without moving the arm")
    ap.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    ap.add_argument("--facing-me", action="store_true", help="the arm faces you (mirror mode)")
    ap.add_argument("--no-depth", action="store_true", help="ignore hand distance; keep a fixed reach")
    args = ap.parse_args()

    ensure_model()

    if args.dry_run:
        link = DryLink()
    elif args.serial:
        link = SerialLink(args.serial)
        time.sleep(0.5)
    else:
        link = HttpLink(args.ip)

    arm = ArmDriver(link)
    if not args.dry_run:
        print("Moving the arm to its home position...")
        arm.go_home()
    arm.start()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit("Couldn't open the camera. Try --camera 1, or allow camera access for your terminal.")

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    print("Ready. Click the video window, show your hand, and press SPACE to start following.")
    cv2.namedWindow(WINDOW)
    smooth = None
    t0 = last_frame = time.monotonic()
    last_ts = -1
    fps = 0.0
    bad_frames = 0

    try:
        with vision.HandLandmarker.create_from_options(options) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    bad_frames += 1
                    if bad_frames > 30:
                        print("The camera stopped sending pictures.")
                        break
                    continue
                bad_frames = 0

                frame = cv2.flip(frame, 1)   # selfie view: your right is screen right
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts = max(last_ts + 1, int((time.monotonic() - t0) * 1000))
                last_ts = ts
                result = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

                size = op = None
                if result.hand_landmarks:
                    lm = result.hand_landmarks[0]
                    world = result.hand_world_landmarks[0]
                    raw, size, op = hand_to_target(lm, world, w, h, args.facing_me, not args.no_depth)
                    if smooth is None:
                        smooth = {k: (HOME[k] if v is None else v) for k, v in raw.items()}
                    else:
                        for k, v in raw.items():
                            if v is not None:
                                smooth[k] += SMOOTHING * (v - smooth[k])
                    arm.set_target(**smooth)
                    draw_hand(frame, lm, w, h)

                now = time.monotonic()
                fps = 0.9 * fps + 0.1 / max(now - last_frame, 1e-3)
                last_frame = now
                draw_hud(frame, arm, size, op, fps, args.dry_run)
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    arm.toggle()
                elif key == ord("h"):
                    arm.go_home()
                elif key == ord("w"):
                    arm.nudge("t", KEY_ANGLE_STEP, PITCH_LIMIT)
                elif key == ord("s"):
                    arm.nudge("t", -KEY_ANGLE_STEP, PITCH_LIMIT)
                elif key == ord("a"):
                    arm.nudge("r", KEY_ANGLE_STEP, ROLL_LIMIT)
                elif key == ord("d"):
                    arm.nudge("r", -KEY_ANGLE_STEP, ROLL_LIMIT)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        arm.running = False
        arm.join(timeout=2)
        cap.release()
        cv2.destroyAllWindows()
        link.close()
        print("Stopped. The arm holds its last position.")


if __name__ == "__main__":
    main()
