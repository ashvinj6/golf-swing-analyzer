"""Which way the camera looks: down the target line, face-on, or in between.

Judged at address from how wide the shoulders and hips look in the picture. From down the
line one shoulder hides the other; from face-on they are at their widest. The pose model's
own idea of which way the body faces has to agree.
"""
from dataclasses import dataclass

import numpy as np

from metrics import HIPS, SHOULDERS, UNAVAILABLE, LOW, Metric
from pose import FramePose

DOWN_THE_LINE, FACE_ON, ANGLED, UNKNOWN = "down_the_line", "face_on", "angled", "unknown"
IN_WORDS = {DOWN_THE_LINE: "down the line", FACE_ON: "face-on", ANGLED: "between down the line and face-on",
            UNKNOWN: "unknown"}

# Forward bend and movement towards the ball run along a face-on camera's view.
NEEDS_DOWN_THE_LINE = ("spine_tilt_address", "spine_change_impact", "hip_toward_ball_impact", "head_toward_ball_impact",
                       "knee_flex_address")
# Stance and sway run along a down-the-line camera's view, and turn is only visible as the
# shoulders and hips getting narrower (turn.py).
NEEDS_FACE_ON = ("stance_width_address", "hip_sway_top", "head_sway_top", "shoulder_turn_top", "hip_turn_top",
                 "x_factor_top")


@dataclass(frozen=True)
class ViewConfig:
    # Width in the picture over torso length. Five down-the-line test clips give at most
    # 0.12 for the shoulders and 0.06 for the hips, two face-on ones 0.74 and 0.42.
    face_on_shoulders: float = 0.55
    face_on_hips: float = 0.28
    side_shoulders: float = 0.3
    side_hips: float = 0.2
    # Direction of the shoulder line according to the model, degrees: 0 lies across the
    # picture (face-on), 90 points at the camera (down the line).
    face_on_max_angle: float = 35
    side_min_angle: float = 50


@dataclass
class View:
    name: str
    shoulders: float | None = None   # width over torso length
    hips: float | None = None
    model_angle: float | None = None


def find_view(poses: list[FramePose], address: dict | None, width: int, height: int,
              cfg: ViewConfig = ViewConfig()) -> View:
    """address is that entry of the events file."""
    if not address or address["frame"] is None:
        return View(UNKNOWN)
    a, b = address["frame_range"]
    seen = [p for p in poses[a : b + 1] if p.detected]
    if not seen:
        return View(UNKNOWN)
    points = np.array([p.image[:, :2] * [width, height] for p in seen])
    torso = np.linalg.norm(points[:, SHOULDERS].mean(axis=1) - points[:, HIPS].mean(axis=1), axis=1)
    shoulders, hips = (float(np.median(np.abs(points[:, j[1], 0] - points[:, j[0], 0]) / torso)) for j in (SHOULDERS, HIPS))
    line = np.array([p.world[SHOULDERS[1]] - p.world[SHOULDERS[0]] for p in seen])
    angle = float(np.median(np.degrees(np.arctan2(np.abs(line[:, 2]), np.abs(line[:, 0])))))
    name = ANGLED
    if shoulders >= cfg.face_on_shoulders and hips >= cfg.face_on_hips and angle <= cfg.face_on_max_angle:
        name = FACE_ON
    elif shoulders <= cfg.side_shoulders and hips <= cfg.side_hips and angle >= cfg.side_min_angle:
        name = DOWN_THE_LINE
    return View(name, round(shoulders, 2), round(hips, 2), round(angle, 1))


def visible_from(metric: str, view_name: str) -> bool:
    """Whether a camera placed like this can see the metric at all."""
    return not (view_name == FACE_ON and metric in NEEDS_DOWN_THE_LINE
                or view_name == DOWN_THE_LINE and metric in NEEDS_FACE_ON)


def withhold(m: Metric, reason: str) -> None:
    """Drop a value that this camera cannot see, so nothing downstream can judge it."""
    m.value = m.value_range = None
    m.reasons.clear()
    m.flag(UNAVAILABLE, reason)


def gate(metrics: list[Metric], view: View) -> None:
    """Hold back the phase 3 metrics that only a down-the-line camera can see. Changes
    nothing on a down-the-line clip."""
    for m in metrics:
        if m.name not in NEEDS_DOWN_THE_LINE or m.value is None:
            continue
        if view.name == FACE_ON:
            withhold(m, "needs a down-the-line camera, and this clip is face-on")
        elif view.name == ANGLED:
            m.flag(LOW, "the camera is not looking down the line, so this is only partly visible")
