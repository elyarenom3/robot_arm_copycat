# Hand follow

Steer a Waveshare RoArm-M3 robot arm with your hand, using a webcam. [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) finds your hand in the picture.

| Your hand | The arm |
| --- | --- |
| opens / closes | the gripper opens / closes; a fist shuts it completely |
| peace sign ✌️, held for half a second | the torch switches on or off |
| tilts sideways, like turning a steering wheel | the jaws turn the same way |
| moves left / right | moves left / right; across the picture swings it from one side to the other |
| moves up / down | moves up / down, as many times as far |
| moves towards / away from the camera | reaches out / pulls back, as many times as far |
| leaves the picture | holds still |

With a camera above the table, it can also [pick things up by itself](#pick-things-up-by-itself): steer the gripper near a thing with a printed marker on it and press G. And it can [draw with a pen](#draw-with-a-pen): you draw or write in a window, and the arm copies it onto paper.

## Set up

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On a Mac with an Apple chip, use an Apple-chip Python. MediaPipe has no version for Intel ones. The 8 MB hand-tracking model downloads itself the first time.

Run `source .venv/bin/activate` again in each new terminal.

## Before the first run

Do these in order, and only go on when one passes.

1. **Tests.** They use a pretend arm and photos of hands, and take about 3 minutes.

   ```bash
   pytest
   ```

2. **Webcam.** Checks that your own hand is seen opening and closing, that it's well placed in the picture, and that the camera reads it steadily. No arm needed.

   ```bash
   python check.py camera
   ```

3. **Practice with a pretend arm.** It's drawn in the corner of the video, so you can check it goes the way you expect.

   ```bash
   python hand_follow.py --dry-run
   ```

4. **Connect the arm.** Unplug its USB cable, switch its 12 V power off and on again, and wait for it to finish moving to its start pose. Then plug USB back in. The order matters: an arm that starts on USB power alone leaves its motors off. This check only reads its position.

   ```bash
   python check.py arm
   ```

5. **Gripper.** Opens and closes the gripper twice. Nothing else moves.

   ```bash
   python check.py gripper
   ```

6. **Small moves.** The whole arm makes slow moves, up to about 17 cm across. Clear the space around it and keep a hand on its power switch.

   ```bash
   python check.py move
   ```

## Run it

Start with only the gripper following your hand, then the whole arm slowly, then at normal speed:

```bash
python hand_follow.py --gripper-only
python hand_follow.py --speed 0.4
python hand_follow.py
```

Click the video window, hold up your hand, and press SPACE. Nothing moves until you do. The arm stays where it is when you press SPACE, and from then on moves the way your hand moves. How far it moves for each cm your hand does depends on how far your hand is from the camera when you press SPACE. It's set so that moving your hand from one side of the picture to the other swings the arm from one side to the other. The video shows it, for example "arm moves x1.8": 1.8 cm for each cm your hand moves, and 1.8 times as fast. Press SPACE with your open hand towards the camera, where you'll steer from. If your hand goes past where the arm can reach, the arm waits at the edge and comes back as soon as your hand does. To move your hand somewhere more comfortable without moving the arm, press SPACE, move your hand, and press SPACE again.

To pick something up, swing the arm over it, then press F (fine). From then on the arm moves half as far and half as fast for each cm your hand moves, from where it is, without jumping. The video shows FINE at the top. Close your hand to grip, and press F again to move it away at full scale.

| Key | Does |
| --- | --- |
| SPACE | start or pause |
| G | with `--table-camera`, pick up the marked thing nearest the gripper; G or SPACE stops it ([see below](#pick-things-up-by-itself)) |
| F | fine: the arm moves half as far for picking things up; press again for full scale |
| H | go back to the start pose, then pause (the gripper keeps hold of anything in it) |
| W / S | tilt the gripper up / down |
| A / D | turn the jaws a bit further, on top of your hand |
| L | switch the torch on or off |
| Q or Esc | quit; the arm holds its position |

| Option | Does |
| --- | --- |
| `--facing-me` | use this if the arm faces you; normally it should face the same way you do |
| `--no-depth` | don't reach in and out with hand distance, which is easier at first |
| `--speed 0.4` | slower (0.1 to 1.5) |
| `--scale 0.5` | the gripper moves half as far as your hand; `1` exactly as far, `2` twice as far. Without it, it's worked out when you press SPACE. F halves whichever it is |
| `--camera 1` | another camera; on a Mac, camera 0 is sometimes a nearby iPhone |
| `--serial PORT` | choose the USB port if it isn't found automatically |
| `--ip 192.168.4.1` | use the arm's WiFi instead of USB |
| `--side-camera 1` | a second camera looking at your hand from the side, for exact in and out; see below |
| `--side-flip` | the side camera is on your left; not needed once `python check.py side` has measured it |
| `--table-camera 2` | a camera above the table, for picking things up with G; see below |

## Exact in and out with an iPhone

One webcam can only guess how far away your hand is from how big your palm looks. An iPhone standing to one side of your hand sees moving towards and away from the Mac as moving across its picture, which it measures as exactly as left and right. macOS lets any program use a nearby iPhone as a camera ([Continuity Camera](https://support.apple.com/en-us/102546)).

1. **Check the iPhone and Mac can do it.** You need an iPhone XR or later with iOS 16 or later, and macOS 13 or later. Both must be signed in to the same Apple Account, with two-factor authentication, and have Wi-Fi and Bluetooth on. On the iPhone, check that Settings > General > AirPlay & Continuity (or AirPlay & Handoff) > Continuity Camera is on, and that it isn't sharing its mobile data as a hotspot.
2. **Plug the iPhone into the Mac** with a USB cable, and tap Trust if it asks. It works without the cable too, but plugged in it charges and doesn't drop off Wi-Fi.
3. **Stand it beside your hand.** Put it on the side of the hand you steer with, level with your hand and 40 to 60 cm from it, in landscape, with its back cameras facing your hand. Turn it to look straight across, square on to the Mac's camera. Use a stand or prop it so it can't move: the arm's in and out follows your hand across its picture, so the iPhone moving looks like your hand moving. A plain wall behind your hand, as the iPhone sees it, helps. Keep your other hand out of its view, and anything that looks like a hand, such as a glove or a picture of one.
4. **Lock the iPhone** with its side button. It only works as a camera while locked, and unlocking it pauses the picture.
5. **Find its number.** It's usually 0 or 1, and it can change when the iPhone reconnects:

   ```bash
   python check.py cameras
   ```

6. **Turn off Center Stage.** With a camera in use (leave the window from step 5 open), open the Video menu in the Mac's menu bar and check Center Stage is off, for both cameras. It pans and zooms to follow you, which looks like your hand moving.
7. **Calibrate.** Hold your hand up with your palm towards the Mac. The window asks you to hold it still, then move it towards the Mac and back, left and right, and up and down. That takes about half a minute. From that it measures how the two cameras stand, and says what to fix:

   - whether the iPhone sees your hand, and only your hand;
   - whether your hand is well placed in both pictures, and the Mac's camera reads it steadily;
   - which side of you the iPhone is on, so you don't need `--side-flip`;
   - how far the iPhone is turned about its lens, and how far it's off square to the Mac's camera. Up to 20° and 25° are made up for; more than that, it asks you to straighten it;
   - how the two cameras' distances compare, and how wide the Mac's camera really sees;
   - how late the iPhone's picture arrives.

   It saves what it measured in `camera_calibration.json`, which `hand_follow.py` uses from then on, and prints the command to run. Calibrate again whenever you move the iPhone or the Mac.

   ```bash
   python check.py side --side-camera 1
   ```

8. **Run it** with what the calibration printed, for example:

   ```bash
   python hand_follow.py --side-camera 1
   ```

A small picture in the top right of the video shows what the iPhone sees, whether it sees your hand, and how many pictures a second it sends. If the iPhone also sees another hand, it goes by the one that moves with the hand the Mac's camera sees, and greys out the other. It can only tell them apart once you move your hand 10 to 15 cm, so until then it may go by the wrong one; then it makes up for it. If none of the hands it sees moves with yours, it says "side: not your hand". If it loses your hand, the arm goes by how big your palm looks to the Mac's camera until it sees your hand again. The iPhone's picture can arrive a little later than the Mac's, so in and out can lag a moment behind left, right, up and down.

If it often loses your hand, turn your palm a little towards the iPhone, or move it further away so your whole hand stays in its picture. What both cameras saw in the last 2 minutes is saved in `last_follow.json` when you quit, which helps to find out what went wrong.

## Pick things up by itself

A camera above the table finds printed markers: one on the gripper, and one on top of each thing to pick up. Steer the gripper near a thing and press G. The arm points the jaws down over it, lines them up by what the camera sees, goes down, grips it, lifts it, and hands back to your hand. The jaws then stay shut until you make a fist; opening your hand lets go.

1. **Put a camera above the table.** Any USB webcam will do, or an iPhone (but then not also as the side camera). Fix it 50 to 80 cm above the table, looking down at where the arm reaches in front of it, as straight down as you can: things far off to one side of its picture come out a little less exactly. It mustn't move once it's measured. `python check.py cameras` shows its number.
2. **Print the markers.**

   ```bash
   python check.py markers
   ```

   That makes `markers.pdf`. Print it at 100% (actual size, not fit to page), and check the line at the top is 100 mm long. Cut out marker 0 with its white edge, and tape it flat on the gripper where it faces up when the gripper points straight down and nothing covers it. Stick the others flat on top of the things to pick up, square with their sides, one each. Things should be at least 2 cm tall, with a flat top, and narrower than the open jaws.
3. **Measure where the camera is.** Clear the table under the arm, keep a hand on its power switch, and run:

   ```bash
   python check.py table --table-camera 2
   ```

   With the gripper pointing down, the arm takes its marker to 30 places while the camera watches, which takes about a minute and a half. From that it works out where the camera is, how wide it sees, and where the marker is on the gripper, and saves it in `table_calibration.json`. Measure again whenever the camera or the gripper's marker moves.
4. **Show it how to grip**, once:

   ```bash
   python check.py teach --table-camera 2
   ```

   The arm holds the jaws open, low over the table in front of it. Put a marked thing between them, where they should close on it, and press SPACE. The arm moves out of the way, looks where the thing is, and from then on grips every thing the same way. Without this, it puts the jaws' tips 15 mm below the middle of the marker, which may not suit your gripper.
5. **Pick things up.**

   ```bash
   python hand_follow.py --table-camera 2
   ```

   The small picture at the bottom left shows what the camera above the table sees, with the markers it finds outlined. Steer the gripper near a marked thing and press G: it picks up the nearest one. The video shows what it's doing. SPACE or G stops it, and the arm holds still. Afterwards your hand steers again, with the thing in the jaws: make a fist to take over the jaws, then open your hand to let go.

It lines up until the camera sees the jaws within 1.5 mm of where they should be, from above, and checks again 2 cm above the thing before going down the last bit. In tests with a pretend arm that sags and bends by up to a centimetre, the jaws' tips ended within 2 mm of where they should grip. Height is less exact, as the camera judges it from how big the markers look, so the jaws may grip a few mm higher or lower. The `PICK_` settings in `roarm_hand/config.py` set how wide the jaws open, how low they go and how fast.

## Draw with a pen

Try it with the pretend arm first. Draw or write in the window with the mouse or trackpad, then press ENTER. The blue line is where the arm goes.

```bash
python draw.py --dry-run
```

Then with the real arm, connected by USB. Do the checks above first.

```bash
python draw.py
```

The first time you press ENTER, the window takes you through the set-up:

1. The arm moves to a spot in front of it and opens its jaws.
2. Tape your paper down with its middle under the jaws and a long side facing the arm. The drawing is A5 size, 21 cm wide and 14.8 cm deep, so A5 paper fits it exactly; A4 works too.
3. Hold a pen between the jaws, pointing straight down, and the jaws close on it slowly. A felt-tip is best, as it needs little pressure. It should stick out 3 to 9 cm.
4. At three places, lower the pen with S until it just touches the paper.
5. The arm practises circles in the air for about 10 seconds, to learn how far its joints stop short.

After that it draws. Lines you add later are drawn on the same paper without another set-up.

| Key | Does |
| --- | --- |
| ENTER | draw it on paper, or go on to the next step |
| SPACE | stop and lift the pen |
| U / C | undo the last line / clear everything |
| S / R | make your lines smoother / rougher; smoother also rounds corners more |
| - / + | press lighter / harder |
| P | change the pen or paper, which repeats the set-up |
| Q or Esc | lift the pen and quit |

Add `--facing-me` if the arm faces you.

For neat lines, the pen should only just touch the paper. A pen pressed hard is too much for the base to drag sideways, and small letters collapse into single lines. If that happens, press `-` a few times, use a softer felt-tip, and write bigger.

What the arm did, and anything it reported, is saved in `last_drawing.json` when you quit, which helps to find out what went wrong.

Lines are drawn at 5 cm a second, slowing down only for tight curves: the motors stick and slip when they move slowly, which shakes the pen. The pen goes down quickly to just above the paper, then lands slowly. `PEN_SPEED` and `PEN_BEND` in `roarm_hand/config.py` set this; faster than 5 cm a second hardly saves any time, as most of it goes on moving between lines.

If the arm jitters or jerks, even in the air, run `python check.py circles`. The arm draws three circles in the air, well above the paper, at different speeds, and asks which jittered less. What happened is saved in `circles_log.json`.

`python check.py slow` moves the base, elbow and shoulder slowly, each once timed by its own motor and once in small steps the way drawing does, to tell whether the jitter comes from the motors or from how they're told to move. It saves `slow_log.json`.

## Getting it precise

- The arm's own weight makes it stop 2 cm or so short. When it holds still for half a second, it nudges itself the rest of the way. `python check.py move` shows how close it gets.
- The webcam judges distance by how big your palm looks, so keep your palm facing the camera: tilting it reads as moving in or out by up to a tenth of the distance. Opening and closing your hand doesn't move the arm: curling your fingers shifts where the camera thinks your palm is, so the arm holds still while your hand opens or closes, then carries on from there. Use `--no-depth` when you don't need to reach in and out, or [an iPhone](#exact-in-and-out-with-an-iphone) for exact in and out.
- `python check.py side` measures how wide the Mac's camera sees, so in and out matches left and right; it's used instead of `CAMERA_FOV` in `roarm_hand/config.py`. `PALM`, your palm's length from the crease of your wrist to the knuckle of your middle finger, only changes the distance shown on the video, and how far the arm moves with a fixed `--scale`.
- The video warns you in orange when your hand is badly placed, for example with your wrist at the bottom edge. Move your hand, or tilt the screen, until the warning goes.
- F (fine) halves your hand's shake along with its movements; `FINE` in `roarm_hand/config.py` sets how much. Use good light and a plain background.
- If moving your hand across the picture doesn't swing the arm far enough to each side, raise `SWEEP` in `roarm_hand/config.py`; if it swings it too far, lower it.
- If the arm shakes while your hand is still, lower the first number in `SMOOTH` (or `SMOOTH_DEPTH` for in and out). If it lags behind quick moves, raise the second number.
- If a fist doesn't shut the gripper, `python check.py camera` shows how your fist reads. `FIST` should be a bit above that.
- Keep your whole hand, wrist included, well inside the picture, ideally in the middle. With your wrist at the edge, the camera misjudges how big your palm looks, and the arm jumps in and out.

The torch is whatever is plugged into the arm's 12 V light port.

## Safety

- It keeps up with quick hand movements, with each joint turning up to 200° a second: fast enough to hurt. Use `--speed 0.4` until you're used to it.
- The arm only goes where it can reach, and the gripper stays about 5 cm above the surface the arm stands on, except when drawing. To pick up flatter things, lower `HEIGHT` in `roarm_hand/config.py`.
- It doesn't know about objects, walls or people. Keep half a metre clear around it, and keep your face and other hand away.
- If something blocks it, it pauses itself, but it can push hard for a moment first.
- Picking things up, it moves by itself, down to about 14 mm above the table (`PICK_FLOOR`). SPACE stops it.
- To stop it, press SPACE with the video window in front, or turn off its power. Without power the arm drops, so support it.

## If something's wrong

| Problem | Try |
| --- | --- |
| "Couldn't open the camera" | System Settings > Privacy & Security > Camera, allow your terminal or VS Code, then restart it |
| "The arm didn't answer over USB" | turn on the 12 V power, then try the arm's other USB-C port; only one controls it |
| "The arm's motors have no 12 V power" or "are switched off" | check the 12 V plug and switch, then restart the arm as in step 4 above |
| "The ... seems blocked" | it names the joint, and the terminal shows where it was sent and where it stayed. Base: a cable caught as it turns. Shoulder, elbow or wrist: the jaws, or a pen still in them, touching the table, or something leaning on the arm. Jaws' turning: the torch cable catching. If nothing is in the way, try `--speed 0.4` |
| "Couldn't open /dev/..." | close other programs using the arm |
| The arm jitters while drawing, even in the air | `python check.py circles`, see above |
| `python check.py cameras` doesn't show the iPhone | lock it and stand it still with its back cameras facing you; plug it in with USB; check Continuity Camera is on and both are signed in to the same Apple Account |
| The side picture pans or zooms by itself | turn off Center Stage in the Video menu in the menu bar |
| "the side camera saw your hand only ...%" | your hand should be in the middle of its picture, 40 to 60 cm away, with light on it and a plain background behind |
| `python check.py side` says the iPhone is turned or off square | stand it on a flat surface, upright, and turn it to look straight across your hand, at right angles to the Mac's camera; then calibrate again |
| `python check.py side` says the iPhone's picture arrives late | plug it into the Mac with a cable, and close other apps using the camera |
| The arm reaches in and out wrongly with an iPhone, after it worked | the iPhone or the Mac moved: calibrate again with `python check.py side` |
| "side: not your hand", or the arm doesn't reach in and out with an iPhone | the iPhone sees something that doesn't move with your hand, usually your other hand resting in its view. Move it out of view, or move the iPhone. The small picture shows what it takes for a hand |
| The USB disconnects partway through | plug the arm straight into the laptop, not through a hub or dock, with a short data cable, and check the 12 V supply is the arm's own |
| The gripper doesn't fully open or close | run `python check.py camera` and use the numbers it suggests |
| The arm moves the opposite way to you | add `--facing-me`, or take it off |
| "The table camera can't see anything marked to pick up" | the small picture at the bottom left outlines the markers it finds. A marker must be flat, in good light, not covered by the arm, and printed at the right size (`MARKER` in `roarm_hand/config.py`) |
| "can't see the gripper's marker, so going by the arm alone" | the arm or a shadow covers marker 0 from where the camera is; it picks things up anyway, but less exactly |
| "The table camera sees the gripper ... mm from where the arm says it is" | the camera or the gripper's marker moved: `python check.py table` again |
| "The jaws closed without getting hold of ..." | the thing moved, or the jaws went down in the wrong place: `python check.py teach` again |
| `python check.py table` says it doesn't fit the arm's movements | the gripper's marker isn't flat or firmly taped, or the camera moved while it measured |
| Lines starting with `I0000`, `W0000`, `E0000` or `INFO` | nothing, MediaPipe prints these when it starts |

## How it works

| File | Does |
| --- | --- |
| `hand_follow.py` | the main program |
| `draw.py` | the drawing window |
| `check.py` | the step-by-step checks above |
| `roarm_hand/config.py` | settings: workspace, speeds, gripper and hand thresholds |
| `roarm_hand/hand.py` | finds your hand and turns it into a target for the arm |
| `roarm_hand/follower.py` | moves the arm smoothly towards the target |
| `roarm_hand/plotter.py` | moves the pen over the paper |
| `roarm_hand/mac.py` | reads the mouse quickly on a Mac |
| `roarm_hand/kinematics.py` | works out the joint angles for a gripper position |
| `roarm_hand/link.py` | talks to the arm over USB or WiFi |
| `roarm_hand/sim.py` | the pretend arm |
| `roarm_hand/side.py` | reads a second camera looking from the side |
| `roarm_hand/calibration.py` | how the cameras stand, as `python check.py side` measured it |
| `roarm_hand/table.py` | finds the markers the camera above the table sees, where it is, and where things are |
| `roarm_hand/pick.py` | the arm picking things up by itself, and measuring the table camera |
| `roarm_hand/display.py` | draws on the video |

The joint angles are worked out here, not on the arm, because the arm's own coordinate commands don't check that a point is reachable. The hand photos in `tests/data` come from MediaPipe's public test images.
