# Hand follow

Steer a Waveshare RoArm-M3 robot arm with your hand, using a webcam. [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) finds your hand in the picture.

| Your hand | The arm |
| --- | --- |
| opens / closes | the gripper opens / closes; a fist shuts it completely |
| peace sign ✌️, held for half a second | the torch switches on or off |
| tilts sideways, like turning a steering wheel | the jaws turn the same way |
| moves left / right | turns left / right |
| moves up / down | moves up / down |
| moves towards / away from the camera | reaches out / pulls back |
| leaves the picture | holds still |

It can also [draw with a pen](#draw-with-a-pen): you draw or write in a window, and the arm copies it onto paper.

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

2. **Webcam.** Checks that your own hand is seen opening and closing. No arm needed.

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

Click the video window, hold up your hand, and press SPACE. Nothing moves until you do. Where your hand is when you press SPACE counts as the middle of the arm's reach.

| Key | Does |
| --- | --- |
| SPACE | start or pause |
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
| `--camera 1` | another camera; on a Mac, camera 0 is sometimes a nearby iPhone |
| `--serial PORT` | choose the USB port if it isn't found automatically |
| `--ip 192.168.4.1` | use the arm's WiFi instead of USB |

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
- Use `--no-depth` when you don't need to reach in and out. Distance from the camera is the least exact thing a webcam measures.
- Go slower (`--speed 0.4`) for careful work, and use good light with a plain background.
- If the arm feels jumpy, lower `GAIN` in `roarm_hand/config.py`. If it lags, raise it.
- If a fist doesn't shut the gripper, `python check.py camera` shows how your fist reads. `FIST` should be a bit above that.

The torch is whatever is plugged into the arm's 12 V light port.

## Safety

- The arm only goes where it can reach, at limited speed, and the gripper stays about 5 cm above the surface the arm stands on, except when drawing. To pick up flatter things, lower `HEIGHT` in `roarm_hand/config.py`.
- It doesn't know about objects, walls or people. Keep half a metre clear around it, and keep your face and other hand away.
- If something blocks it, it pauses itself, but it can push hard for a moment first.
- To stop it, press SPACE with the video window in front, or turn off its power. Without power the arm drops, so support it.

## If something's wrong

| Problem | Try |
| --- | --- |
| "Couldn't open the camera" | System Settings > Privacy & Security > Camera, allow your terminal or VS Code, then restart it |
| "The arm didn't answer over USB" | turn on the 12 V power, then try the arm's other USB-C port; only one controls it |
| "The arm's motors have no 12 V power" or "are switched off" | check the 12 V plug and switch, then restart the arm as in step 4 above |
| "Couldn't open /dev/..." | close other programs using the arm |
| The arm jitters while drawing, even in the air | `python check.py circles`, see above |
| The USB disconnects partway through | plug the arm straight into the laptop, not through a hub or dock, with a short data cable, and check the 12 V supply is the arm's own |
| The gripper doesn't fully open or close | run `python check.py camera` and use the numbers it suggests |
| The arm moves the opposite way to you | add `--facing-me`, or take it off |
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
| `roarm_hand/display.py` | draws on the video |

The joint angles are worked out here, not on the arm, because the arm's own coordinate commands don't check that a point is reachable. The hand photos in `tests/data` come from MediaPipe's public test images.
