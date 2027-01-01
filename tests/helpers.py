"""Made-up measurements, bodies and pictures, so the tests need no video, model or API key."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from events import Event
from pose import LANDMARK_NAMES, FramePose
from view import FACE_ON, visible_from

# A value with nothing wrong, for every metric that has a rule.
FINE = {
    "tempo": 3.0, "spine_tilt_address": 33, "spine_change_impact": 0, "hip_toward_ball_impact": 3,
    "head_toward_ball_impact": 0, "head_rise_impact": 0, "knee_flex_address": 155, "head_lift_swing": 1,
    "head_dip_swing": -8, "finish_drift": 3, "stance_width_address": 120, "hip_sway_top": 0, "head_sway_top": 0,
    "shoulder_turn_top": 75, "hip_turn_top": 45, "x_factor_top": 28,
}


def metric(name: str, value: float | None, status: str = "ok", spread: float = 0) -> dict:
    return {"name": name, "value": value, "unit": "", "status": status, "reasons": [], "normal_range": [-1e9, 1e9],
            "value_range": None if value is None else [value - spread, value + spread], "confidence": 0.9}


def swing(view: str, **changed: dict) -> list[dict]:
    """A clean swing as this camera would measure it, with some metrics replaced."""
    metrics = {n: metric(n, v) if visible_from(n, view) else metric(n, None, "unavailable") for n, v in FINE.items()}
    return list({**metrics, **changed}.values())


SIZE = (540, 960)
ADDRESS, TOP, IMPACT, FRAMES, FPS = 10, 50, 70, 110, 60
JOINTS = {"shoulder": (0.0, 380), "hip": (0.0, 560), "knee": (0.0, 680), "ankle": (0.0, 790), "heel": (0.0, 800),
          "foot_index": (0.0, 805), "wrist": (0.0, 560), "ear": (0.0, 320), "elbow": (0.0, 470)}


def body(view: str, shoulder_turn: float = 0, hip_turn: float = 0) -> np.ndarray:
    """Landmarks in pixels. Turn narrows the shoulders and hips, as seen from the front."""
    xy = np.tile([270.0, 330.0], (len(LANDMARK_NAMES), 1))
    half = {"shoulder": 70 * np.cos(np.radians(shoulder_turn)), "hip": 40 * np.cos(np.radians(hip_turn)),
            "ankle": 75, "heel": 75, "foot_index": 85, "knee": 55}
    for name, (_, y) in JOINTS.items():
        for side, sign in (("left", 1), ("right", -1)):
            x = 270 + sign * half.get(name, 10) * (1 if view == FACE_ON else 0.08)
            if view != FACE_ON:  # bent towards a ball on the right
                x += {"shoulder": 70, "ear": 100, "wrist": 90, "elbow": 80, "foot_index": 45}.get(name, 0)
            xy[LANDMARK_NAMES.index(f"{side}_{name}")] = x, y
    return xy


def poses(view: str, shoulder_turn: float = 0, hip_turn: float = 0) -> list[FramePose]:
    """Turns steadily from address to the top, and holds it there for a few frames."""
    out = []
    for i in range(FRAMES):
        part = float(np.clip((i - ADDRESS - 2) / (TOP - ADDRESS - 8), 0, 1)) if i <= TOP + 4 else 0.3
        xy = body(view, shoulder_turn * part, hip_turn * part)
        image = np.c_[xy / SIZE, np.zeros(len(xy))]
        world = np.c_[(xy - [270, 560]) / 400, np.zeros(len(xy))]
        if view != FACE_ON:  # the left side is farther from or nearer to the camera, not beside the right
            for n, name in enumerate(LANDMARK_NAMES):
                world[n, 2] = 0.2 * (name.startswith("left") - name.startswith("right"))
        out.append(FramePose(i, i * 1000 / FPS, image, world, np.ones(len(xy))))
    return out


def events(confidence: float = 0.9) -> list[Event]:
    return [Event(n, f, f * 1000 / FPS, confidence, (f - 1, f + 1)) for n, f in
            (("address", ADDRESS), ("top", TOP), ("impact", IMPACT))]


def pictures(ball: tuple[int, int] | None, leaves_after: int | None, size: int = 9) -> dict[int, np.ndarray]:
    """Textured ground, with a white ball that is there up to and including one frame."""
    ground = np.random.default_rng(0).integers(60, 110, (SIZE[1] // 6, SIZE[0] // 6, 3)).astype(np.uint8)
    ground = cv2.resize(ground, SIZE, interpolation=cv2.INTER_CUBIC)
    out = {}
    for i in range(FRAMES):
        out[i] = ground.copy()
        if ball and (leaves_after is None or i <= leaves_after):
            cv2.circle(out[i], ball, size, (245, 245, 245), -1)
    return out
