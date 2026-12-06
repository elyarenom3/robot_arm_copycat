"""How the cameras stand, as python check.py side measured it. hand_follow.py makes up for it."""

import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "camera_calibration.json"


@dataclass
class Calibration:
    flip: bool = False          # towards the Mac is to the left in the side camera's picture
    roll: float = 0.0           # how far the side camera is turned about its lens: moving towards the Mac goes up
                                # across its picture at this angle (radians)
    cross: float = 0.0          # it isn't quite square on: each mm your hand moves to your right looks like this
                                # many mm towards the Mac to it
    side_scale: float = 1.0     # each mm the side camera measures is this many of the Mac's camera's
    fov: float = 0.0            # how wide the Mac's camera sees (degrees), or 0 if not measured
    camera: str = "0"           # the Mac's camera that was measured
    delay: float = 0.0          # the side camera's pictures arrive this much later than the Mac's (seconds)
    when: str = ""              # when it was measured

    def describe(self):
        words = [f"the iPhone is turned {abs(math.degrees(self.roll)):.0f}° about its lens and "
                 f"{abs(math.degrees(math.atan(self.cross))):.0f}° off square, its distances x{self.side_scale:.2f}"]
        if self.fov:
            words.append(f"the Mac's camera sees {self.fov:.0f}° wide")
        return "; ".join(words)


def load(path=None):
    """The saved calibration, or None if there isn't one (or it can't be read)."""
    try:
        saved = json.loads(Path(path or PATH).read_text())
        return Calibration(**{f.name: saved[f.name] for f in fields(Calibration) if f.name in saved})
    except (OSError, ValueError, TypeError):
        return None


def save(calibration, path=None):
    calibration.when = time.strftime("%d %b %H:%M")
    Path(path or PATH).write_text(json.dumps(asdict(calibration), indent=2))
