"""Measure swing metrics from cleaned landmarks at the detected event frames.

Angle conventions, all in degrees:

- Turn (shoulders, hips) is the change since address in the direction of the line
  from the left to the right joint, seen from directly above (the horizontal x-z
  plane of MediaPipe's world coordinates). Address is 0. Positive is turned away
  from the target, as in the backswing; negative is open, towards the target. The
  sign is set from the way the shoulders go in the backswing, so it is the same for
  left-handers.
- Separation (X-factor) is shoulder turn minus hip turn. Positive means the hips are
  nearer the target than the shoulders.
- Spine tilt is the angle in the image between vertical and the line from mid-hip to
  mid-shoulder. Positive leans the way the golfer leans at address, towards the ball.
  It is measured in the image because from down the line forward bend is directly
  visible, with no depth guess. It assumes the phone was held level.
- Spine change is impact minus address. Negative means the golfer has stood up.

Turns depend on the model's guess at depth. They are for comparing one golfer's
swings filmed the same way, not absolute degrees.
"""
from dataclasses import dataclass, field

import numpy as np

from pose import LANDMARK_NAMES, FramePose

_ID = LANDMARK_NAMES.index
SHOULDERS = [_ID("left_shoulder"), _ID("right_shoulder")]
HIPS = [_ID("left_hip"), _ID("right_hip")]

OK = "ok"
LOW = "low_confidence"        # rests on an uncertain event or landmark
IMPLAUSIBLE = "implausible"   # probably a measurement error, whatever the confidence
UNAVAILABLE = "unavailable"
_SEVERITY = [OK, LOW, IMPLAUSIBLE, UNAVAILABLE]

TIMING, IMAGE_2D, MODEL_3D = "event timing", "2D image angle", "3D model estimate (relative only)"


@dataclass(frozen=True)
class MetricConfig:
    # Normal range of each metric, and how far outside it a value may be before it is
    # treated as a likely measurement error rather than an unusual swing.
    shoulder_turn_top: tuple[float, float] = (80, 100)
    hip_turn_top: tuple[float, float] = (40, 55)
    x_factor_top: tuple[float, float] = (40, 60)
    turn_margin: float = 10
    # The next three ranges are rough working values, not taken from the phase 3 spec.
    separation_impact: tuple[float, float] = (10, 35)
    spine_tilt_address: tuple[float, float] = (25, 45)
    spine_change_impact: tuple[float, float] = (-10, 5)
    spine_margin: float = 10
    tempo: tuple[float, float] = (2, 4)
    tempo_margin: float = 1

    # An event with less confidence than this makes its metrics low confidence.
    min_event_confidence: float = 0.5
    # Same for the visibility of any shoulder or hip used.
    min_visibility: float = 0.5
    # Shoulders and hips do not change width. If the model's 3D width differs from
    # address by more than this fraction, its depth guess is off.
    max_width_change: float = 0.2
    # Hips are normally open at impact. If they still measure turned away by more
    # than this, degrees, the rotation at impact is suspect.
    max_closed_hips_impact: float = 5
    # Largest believable gap between the image and 3D versions of spine change.
    max_spine_disagreement: float = 5


@dataclass
class Metric:
    name: str
    unit: str
    method: str
    value: float | None = None
    # Lowest and highest value if the events are moved within their plausible frames.
    value_range: tuple[float, float] | None = None
    normal_range: tuple[float, float] | None = None
    status: str = OK
    # Lowest confidence of the events used.
    confidence: float = 0.0
    # Event name -> frame and time.
    measured_at: dict[str, dict] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def flag(self, status: str, reason: str) -> None:
        self.status = max(self.status, status, key=_SEVERITY.index)
        if reason not in self.reasons:
            self.reasons.append(reason)


@dataclass
class Angles:
    """Per-frame angles following the conventions above."""
    t: np.ndarray
    shoulder_turn: np.ndarray
    hip_turn: np.ndarray
    spine_2d: np.ndarray
    spine_3d: np.ndarray        # total lean from vertical, any direction
    shoulder_width: np.ndarray  # 3D, m
    hip_width: np.ndarray
    visibility: np.ndarray      # lowest of the shoulders and hips
    turn_sign: float            # turns the model's angle into the convention above


def measure(poses: list[FramePose], events: list[dict], width: int, height: int,
            cfg: MetricConfig = MetricConfig()) -> tuple[list[Metric], Angles | None]:
    """events are the entries of the phase 2 events file."""
    ev = {e["name"]: e for e in events if e["frame"] is not None}
    a = _angles(poses, ev, width, height) if "address" in ev and "top" in ev else None

    def turn(series):
        return lambda f: series[f["top"]] - series[f["address"]]

    def separation(event):
        return lambda f: ((a.shoulder_turn[f[event]] - a.shoulder_turn[f["address"]])
                          - (a.hip_turn[f[event]] - a.hip_turn[f["address"]]))

    def make(name, unit, method, needs, normal, margin, fn) -> Metric:
        m = Metric(name, unit, method, normal_range=normal)
        missing = [n for n in needs if n not in ev]
        if a is None or missing:
            m.flag(UNAVAILABLE, f"event not found: {', '.join(missing) or 'address or top'}")
            return m
        for n in needs:
            m.measured_at[n] = {"frame": ev[n]["frame"], "timestamp_ms": ev[n]["timestamp_ms"]}
        frames = {n: ev[n]["frame"] for n in needs}
        value = float(fn(frames))
        if not np.isfinite(value):
            m.flag(UNAVAILABLE, "no pose at an event frame")
            return m
        m.value = round(value, 2)
        m.value_range = _range(fn, frames, ev)
        m.confidence = min(ev[n]["confidence"] for n in needs)
        for n in needs:
            if ev[n]["confidence"] < cfg.min_event_confidence:
                m.flag(LOW, f"{n} was detected with low confidence ({ev[n]['confidence']:.2f})")
            if method != TIMING and a.visibility[frames[n]] < cfg.min_visibility:
                m.flag(LOW, f"a shoulder or hip is poorly visible at {n}")
        low, high = normal
        if not low - margin <= value <= high + margin:
            m.flag(IMPLAUSIBLE, f"far outside the normal {low:g} to {high:g}: likely a measurement error")
        elif not low <= value <= high:
            m.reasons.append(f"a little outside the normal {low:g} to {high:g}")
        return m

    at_top, at_impact = ("address", "top"), ("address", "impact")
    # The lambdas are only called once the angles are known to exist.
    shoulder = make("shoulder_turn_top", "deg", MODEL_3D, at_top, cfg.shoulder_turn_top, cfg.turn_margin,
                    lambda f: turn(a.shoulder_turn)(f))
    hip = make("hip_turn_top", "deg", MODEL_3D, at_top, cfg.hip_turn_top, cfg.turn_margin,
               lambda f: turn(a.hip_turn)(f))
    x_factor = make("x_factor_top", "deg", MODEL_3D, at_top, cfg.x_factor_top, cfg.turn_margin, separation("top"))
    impact = make("separation_impact", "deg", MODEL_3D, at_impact, cfg.separation_impact, cfg.turn_margin,
                  separation("impact"))
    spine = make("spine_tilt_address", "deg", IMAGE_2D, ("address",), cfg.spine_tilt_address, cfg.spine_margin,
                 lambda f: a.spine_2d[f["address"]])
    change = make("spine_change_impact", "deg", IMAGE_2D, at_impact, cfg.spine_change_impact, cfg.spine_margin,
                  lambda f: a.spine_2d[f["impact"]] - a.spine_2d[f["address"]])
    tempo = make("tempo", "ratio", TIMING, ("address", "top", "impact"), cfg.tempo, cfg.tempo_margin,
                 lambda f: (a.t[f["top"]] - a.t[f["address"]]) / (a.t[f["impact"]] - a.t[f["top"]]))

    if a is not None:
        _check_width(shoulder, "shoulder", a.shoulder_width, ev, "top", cfg)
        _check_width(hip, "hip", a.hip_width, ev, "top", cfg)
        for part in (shoulder, hip):  # a difference is no better than its parts
            if part.status not in (OK, UNAVAILABLE):
                x_factor.flag(part.status, f"built from {part.name}, which is flagged {part.status}")
        if impact.value is not None:
            _check_width(impact, "shoulder", a.shoulder_width, ev, "impact", cfg)
            _check_width(impact, "hip", a.hip_width, ev, "impact", cfg)
            hips = a.hip_turn[ev["impact"]["frame"]] - a.hip_turn[ev["address"]["frame"]]
            if hips > cfg.max_closed_hips_impact:
                impact.flag(IMPLAUSIBLE, f"the model has the hips still turned {hips:.0f} deg away from the target "
                                         "at impact, when they are normally open")
        if change.value is not None:
            in_3d = a.spine_3d[ev["impact"]["frame"]] - a.spine_3d[ev["address"]["frame"]]
            if abs(in_3d - change.value) > cfg.max_spine_disagreement:
                change.flag(LOW, f"the 3D estimate gives {in_3d:+.1f} deg instead")
    return [shoulder, hip, x_factor, impact, spine, change, tempo], a


def _angles(poses, ev, width, height) -> Angles:
    n = len(poses)
    image, world = np.full((n, 33, 2), np.nan), np.full((n, 33, 3), np.nan)
    vis = np.zeros((n, 33))
    for i, p in enumerate(poses):
        if p.detected:
            image[i], world[i], vis[i] = p.image[:, :2] * [width, height], p.world, p.visibility

    address, top = ev["address"]["frame"], ev["top"]["frame"]
    shoulders, hips = (world[:, j[1]] - world[:, j[0]] for j in (SHOULDERS, HIPS))
    shoulder_turn, hip_turn = (_unwrap(np.degrees(np.arctan2(v[:, 2], v[:, 0]))) for v in (shoulders, hips))
    sign = 1.0 if shoulder_turn[top] >= shoulder_turn[address] else -1.0

    spine = image[:, SHOULDERS].mean(axis=1) - image[:, HIPS].mean(axis=1)
    lean = np.sign(spine[address, 0]) or 1.0
    spine3 = world[:, SHOULDERS].mean(axis=1) - world[:, HIPS].mean(axis=1)
    return Angles(
        t=np.array([p.timestamp_ms for p in poses]) / 1000.0,
        shoulder_turn=sign * shoulder_turn,
        hip_turn=sign * hip_turn,
        spine_2d=np.degrees(np.arctan2(lean * spine[:, 0], -spine[:, 1])),  # image y grows downwards
        spine_3d=np.degrees(np.arctan2(np.hypot(spine3[:, 0], spine3[:, 2]), -spine3[:, 1])),
        shoulder_width=np.linalg.norm(shoulders, axis=1),
        hip_width=np.linalg.norm(hips, axis=1),
        visibility=vis[:, SHOULDERS + HIPS].min(axis=1),
        turn_sign=sign,
    )


def _unwrap(deg: np.ndarray) -> np.ndarray:
    """Remove jumps of 360, skipping frames with no pose."""
    out, seen = deg.copy(), np.isfinite(deg)
    out[seen] = np.unwrap(deg[seen], period=360)
    return out


def _range(fn, frames: dict[str, int], ev: dict) -> tuple[float, float]:
    """Extremes of fn as each event moves within its own plausible frames.

    One event moves at a time and the shifts are added in quadrature: all events
    being wrong by their limit at once, in the worst direction, is unlikely.
    """
    base = fn(frames)
    down = up = 0.0
    for name in frames:
        a, b = ev[name]["frame_range"]
        shifts = [fn({**frames, name: i}) - base for i in range(a, b + 1)]
        shifts = [s for s in shifts if np.isfinite(s)] or [0.0]
        down, up = down + min(shifts + [0.0]) ** 2, up + max(shifts + [0.0]) ** 2
    return round(float(base - down ** 0.5), 2), round(float(base + up ** 0.5), 2)


def _check_width(m: Metric, part: str, widths: np.ndarray, ev: dict, event: str, cfg: MetricConfig) -> None:
    if m.value is None:
        return
    change = widths[ev[event]["frame"]] / widths[ev["address"]["frame"]] - 1
    if abs(change) > cfg.max_width_change:
        m.flag(LOW, f"the model's {part} width changes {change:+.0%} from address to {event}, so its depth is off")
