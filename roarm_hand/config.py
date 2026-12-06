"""Settings. Distances are in mm, angles in radians, times in seconds.

Heights are measured from the arm's shoulder joint, which sits about 126 mm above the table,
so a height of -45 is roughly 80 mm above the table. The arm also sags 2 cm or so below where it's sent.
"""

# Where the gripper may go. tests/test_kinematics.py checks that the arm can reach all of it.
BASE = 0.9                  # how far the arm turns left or right of straight ahead
REACH = (265.0, 425.0)      # closest and furthest the gripper goes from the base
HEIGHT = (-45.0, 260.0)     # lowest and highest
TILT = (0.6, 0.0)           # how far the gripper points down at the lowest and highest point

# Gripper. The firmware accepts 1.08 (widest) to 3.14 (closed).
GRIP_CLOSED = 3.14
GRIP_OPEN = 1.30
GRIP_SQUEEZE = 3.20         # where a fist sends it: slightly past closed, so the jaws press together

# Reading your hand. "Openness" is about 0.7-1.05 for a fist and 1.5-1.8 for an open hand.
FIST = 1.30                 # at or below this the gripper closes completely...
LET_GO = FIST + 0.12        # ...and stays closed until your hand opens past this
OPEN = 1.50                 # at or above this it is fully open
ROLL_GAIN = 1.0             # how far the jaws turn for each bit you tilt your hand sideways
ROLL_SLACK = 0.1            # tilting less than this (about 6 degrees) keeps the jaws level
GRIP_HOLD = 1.0             # while your hand opens or closes faster than this (openness a second), where it is
                            # is held: the cameras misread it then

# How your hand's movements become the gripper's. The webcam judges distance by how big your palm looks.
SCALE = None                # the gripper moves this many mm for each mm your hand moves (--scale). None works it
                            # out when you press SPACE, from how far your hand is from the camera, so that your
SWEEP = 900.0               # hand crossing the picture sends the gripper this far sideways (mm): from one side of
                            # where the arm can turn to the other. Raise it to make the arm move further
FINE = 0.5                  # F (fine) makes the gripper move this much as far, for picking things up
PALM = 95.0                 # your palm's length in mm, wrist to the knuckle of your middle finger
CAMERA_FOV = 65.0           # how wide the camera sees, in degrees. Check with the distance shown on the video
# Smoothing takes out the shake: (how much it smooths a still hand, how quickly that lets up as your hand
# moves). Smaller numbers are smoother and laggier.
SMOOTH = (0.6, 0.03)        # left, right, up and down; and in and out, with a side camera
SMOOTH_DEPTH = (0.2, 0.004) # in and out with just the webcam, which measures it less exactly
SMOOTH_ROLL = (1.0, 0.5)    # tilting your hand sideways

# Speed limits. --speed scales all of them except the gripper's.
SPEED = {"base": 3.0, "r": 800.0, "z": 800.0, "tilt": 2.0, "roll": 4.0, "grip": 4.0}
JOINT_SPEED = 3.5           # no joint ever goes faster than this (200°/s), whatever the gripper is doing
GAIN = 10.0                 # how tightly the arm chases your hand; lower is smoother but laggier
RAMP = 0.1                  # seconds to get up to full speed
LEAD = 0.0                  # aim this many seconds ahead of your hand: less delay, but it overshoots when you stop
STRENGTH = 32               # how hard the motors push to get where they're sent, while following (the arm
                            # starts at 16, which lags and sags more)
HOME_SPEED = 0.5            # fastest joint speed when moving to the home pose
TILT_LIMIT = 0.8            # how far the W/S keys can tilt the gripper
ROLL_LIMIT = 1.5            # how far the jaws can turn either way

PEACE_TIME = 0.5            # hold a peace sign this long to switch the torch

# The arm's weight makes it stop short of where it's sent. Once it's still, it's nudged the rest of the way.
SAG_SLACK = 0.01            # close enough: about 4 mm at the gripper
SAG_LIMIT = 0.1             # the most any joint is nudged; 0 turns this off

# Picking things up by itself (G, with --table-camera): a camera above the table finds printed markers
# (python check.py markers) on top of things and on the gripper.
MARKER = 25.0               # the printed size of the markers on things, outside edge to outside edge (mm)...
GRIPPER_MARKER = 30.0       # ...and of the one on the gripper
PICK_FLOOR = -112.0         # the jaws' tips never go lower than this while picking up, about 14 mm above the table
PICK_DEPTH = 15.0           # until python check.py teach shows it, how far below the marker the jaws' tips go
PICK_ABOVE = 70.0           # it lines up this far above where it grips...
PICK_NEAR = 20.0            # ...and again this far above, before going down the rest of the way
PICK_CLOSE = 1.5            # lined up once the table camera sees the gripper this close to where it should be (mm)
PICK_OPEN = 2.2             # how far the jaws open to go round a thing; 1.08 is as wide as they go
PICK_SPEED = 0.8            # fastest joint speed while it moves by itself (rad/s)
PICK_DOWN = 30.0            # mm/s going down to a thing and lifting it
JAW_SPEED = 0.8             # how quickly the jaws close on a thing (rad/s)

# Safety.
TARGET_TIMEOUT = 0.4       # hold still if there has been no hand in view for this long
BLOCKED_ERROR = 0.5         # pause if a joint is this far from where it was sent...
BLOCKED_TIME = 0.5          # ...for this long...
BLOCKED_LAG = 0.3           # ...at any time in this many seconds before (it's normal to lag a little)

# Drawing with a pen (draw.py).
# A5 paper, 21 by 14.8 cm. The far corners are as far as the arm reaches with a 9 cm pen pointing down.
PAPER_X = (120.0, 268.0)    # its nearest and furthest edge from the middle of the arm's base
PAPER_Y = (-105.0, 105.0)   # its right and left edge, as the arm sees it
SMOOTHNESS = 1.5            # takes the shake out of your lines; more is smoother but rounds corners (mm)
PEN_SPEED = 50.0            # mm/s while drawing. Slower is jerkier: the motors stick and slip...
PEN_BEND = 150.0            # ...but it slows for tight curves, to keep this sideways acceleration (mm/s²)
PEN_ACCEL = 200.0           # how quickly it gets up to speed (mm/s²)
AIR_ACCEL = 300.0           # the same for lowering the pen to just above the paper and lifting it off
LAND_SPEED = 15.0           # mm/s for the last few mm down onto the paper
TRAVEL_SPEED = 60.0         # mm/s with the pen lifted between lines. Faster made drawings worse...
TRAVEL_ACCEL = 100.0        # ...and so did getting up to speed more quickly (mm/s²)
PEN_LIFT = 10.0             # how high the pen is lifted between lines
PEN_PRESS = 2.0             # how far below the paper the pen aims; the arm gives, so this presses lightly
MAX_PRESS = 6.0             # the most the - and + keys can set that to
PEN_SLEW = 0.15             # on the paper, the extra push to beat friction changes this slowly (rad/s)...
AIM_SLEW = 40.0             # ...and the aim this slowly (mm/s): faster jolts the pen
PEN_OFF = 1.5               # wait for the pen when it's this far from where it should be (mm)...
PEN_WAIT = 1.0              # ...but not longer than this
PEN_ACC = 0                 # how gently the motors start and stop while drawing: 0 is as hard as they can
BASE_STRENGTH = 32          # the base needs more strength than usual to drag a pen; above 32 it vibrates
PEN_HOLD = 0.2              # how hard the jaws grip the pen: how far past it they try to close
JAW_FLOOR = -110.0          # the jaws never go lower than this, about 16 mm above the table
REPORT_DELAY = 0.08         # seconds between the arm being somewhere and us hearing about it
