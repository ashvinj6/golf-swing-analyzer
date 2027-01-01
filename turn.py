"""Shoulder turn, hip turn and X-factor at the top, from a face-on camera only.

Uses foreshortening, not the model's depth. Facing the camera at address, the shoulder and
hip lines show their full width; turned by some angle, they show that width times its
cosine. Only the sideways part of each line is used, because forward bend tips the turned
shoulders up and down in the picture but does not change their sideways width.

These are approximations, for comparing one golfer's own swings filmed the same way:

- They read lower than textbook degrees. A skilled golfer measured about 70 for the
  shoulders, 45 for the hips and 25 between them, where 90, 45 and 45 are usually quoted.
- They assume the golfer stands square to the camera at address. Every degree off moves the
  turn by about one; X-factor moves less, as both lines shift together.
- Small turns are vague, as a line turned by 15 degrees is only 3% narrower. value_range
  shows this.
- Separation at impact is not measured: width cannot tell open from closed, and the
  shoulders are tilted sideways there, which narrows them too.
"""
from dataclasses import dataclass

import numpy as np

from body_faults import top_frames
from metrics import HIPS, IMPLAUSIBLE, LOW, OK, SHOULDERS, Metric
from pose import FramePose
from view import FACE_ON, IN_WORDS, View, withhold

METHOD = "2D foreshortening (approximate)"
NAMES = ("shoulder_turn_top", "hip_turn_top", "x_factor_top")


@dataclass(frozen=True)
class TurnConfig:
    """All rough: based on two face-on swings by one skilled golfer. On this method's own
    scale, in degrees, not textbook values. Tip thresholds are in CoachingConfig."""
    shoulder_turn_top: tuple[float, float] = (50, 105)
    hip_turn_top: tuple[float, float] = (20, 65)
    x_factor_top: tuple[float, float] = (10, 50)
    # Beyond these it is a measurement error, whatever the swing.
    shoulder_limits: tuple[float, float] = (0, 140)
    hip_limits: tuple[float, float] = (0, 100)
    x_factor_limits: tuple[float, float] = (-20, 80)

    # How far off a measured width may be, as a fraction. Widens value_range.
    width_error: float = 0.05
    # How far from square to the camera the golfer may have stood at address without it
    # being noticed, degrees. Every degree moves the turn by about one. Widens value_range.
    square_error: float = 10
    # A line this much wider than at address, as a fraction, means it was not square to the
    # camera then, so its true width is unknown.
    max_wider: float = 0.04
    # Same, by the camera check's angle at address, degrees.
    max_address_angle: float = 15
    # The turn may differ by this much between the frames that could be the top, degrees.
    max_top_range: float = 12
    min_event_confidence: float = 0.5
    min_visibility: float = 0.5
    # Never more than medium, however clear the picture.
    confidence_cap: float = 0.6


def measure_turn(metrics: list[Metric], poses: list[FramePose], events: list[dict], width: int, view: View,
                 cfg: TurnConfig = TurnConfig()) -> None:
    """Replace the depth-based turn metrics in the list, in place."""
    by_name = {m.name: m for m in metrics}
    ev = {e["name"]: e for e in events if e["frame"] is not None}
    withhold(by_name["separation_impact"], "couldn't see: one camera cannot tell open from closed at impact")
    by_name["separation_impact"].normal_range = None
    by_name["separation_impact"].confidence = 0.0
    targets = [by_name[n] for n in NAMES]
    for m in targets:
        m.method, m.normal_range, m.confidence = METHOD, getattr(cfg, m.name), 0.0
    if "address" not in ev or "top" not in ev:
        missing = [n for n in ("address", "top") if n not in ev]
        for m in targets:
            withhold(m, f"event not found: {', '.join(missing)}")
        return
    if view.name != FACE_ON:
        for m in targets:
            withhold(m, f"couldn't see: needs a face-on camera, and this clip is {IN_WORDS[view.name]}")
        return

    address, top = ev["address"]["frame"], ev["top"]["frame"]
    first, last = ev["address"]["frame_range"]
    starts = [i for i in range(first, last + 1) if poses[i].detected]
    tops = top_frames(ev["top"], poses)
    swing = [i for i in range(address, top + 1) if poses[i].detected]

    def across(i: int, line: list[int]) -> float:
        """Sideways width, signed: past 90 degrees the two ends swap sides."""
        return float(poses[i].image[line[1], 0] - poses[i].image[line[0], 0]) * width

    def turn(line: list[int], i: int = top, start: int = address, scale: float = 1.0, off: float = 0.0) -> float:
        """off is how far the line was already turned at address, degrees."""
        ratio = across(i, line) / across(start, line) * scale * np.cos(np.radians(off))
        return float(np.degrees(np.arccos(np.clip(ratio, -1, 1)))) - off

    def gap(**kw) -> float:
        return turn(SHOULDERS, **kw) - turn(HIPS, **kw)

    wider, off = (1 - cfg.width_error, 1 + cfg.width_error), (-cfg.square_error, cfg.square_error)
    for m, line, limits in ((by_name["shoulder_turn_top"], SHOULDERS, cfg.shoulder_limits),
                            (by_name["hip_turn_top"], HIPS, cfg.hip_limits)):
        at_tops = [turn(line, i) for i in tops]
        _set(m, turn(line), [at_tops, [turn(line, start=k) for k in starts], [turn(line, scale=k) for k in wider],
                             [turn(line, off=k) for k in off]], limits)
        m.value_range = (max(0.0, m.value_range[0]), m.value_range[1])  # a backswing does not turn the other way
        _check(m, max(at_tops) - min(at_tops), ev, cfg)
        widest = max(across(i, line) / across(address, line) for i in swing)
        if widest > 1 + cfg.max_wider:
            m.flag(LOW, f"looks {widest - 1:.0%} wider during the backswing than at address, so its true width is unclear")
        if min(poses[i].visibility[line].min() for i in (address, top)) < cfg.min_visibility:
            m.flag(LOW, "a shoulder or hip is poorly visible")

    x, shoulders, hips = by_name["x_factor_top"], by_name["shoulder_turn_top"], by_name["hip_turn_top"]
    gaps = [gap(i=i) for i in tops]
    _set(x, gap(), [gaps, [gap(start=k) for k in starts], [turn(SHOULDERS, scale=k) - turn(HIPS) for k in wider],
                    [turn(SHOULDERS) - turn(HIPS, scale=k) for k in wider], [gap(off=k) for k in off]],
         cfg.x_factor_limits)
    _check(x, max(gaps) - min(gaps), ev, cfg)
    for part in (shoulders, hips):  # a difference is no better than its parts
        if part.status != OK:
            x.flag(part.status, f"built from {part.name}, which is flagged {part.status}")

    for m in targets:
        m.confidence = round(min(cfg.confidence_cap, ev["address"]["confidence"]), 2)
        m.measured_at = {n: {"frame": ev[n]["frame"], "timestamp_ms": ev[n]["timestamp_ms"]} for n in ("address", "top")}
        if view.model_angle is not None and view.model_angle > cfg.max_address_angle:
            m.flag(LOW, "the golfer is not square to the camera at address")


def _set(m: Metric, value: float, doubts: list[list[float]], limits: tuple[float, float]) -> None:
    """Each doubt lists the values it could lead to. They are unrelated, so they are added
    in quadrature."""
    down, up = (np.sqrt(sum(pick(0.0, pick(d) - value) ** 2 for d in doubts if d)) for pick in (min, max))
    m.status = OK
    m.reasons.clear()
    m.value, m.value_range = round(value, 1), (round(float(value - down), 1), round(float(value + up), 1))
    if not limits[0] <= value <= limits[1]:
        m.flag(IMPLAUSIBLE, f"outside {limits[0]:g} to {limits[1]:g}: likely a measurement error")


def _check(m: Metric, over_tops: float, ev: dict, cfg: TurnConfig) -> None:
    if ev["address"]["confidence"] < cfg.min_event_confidence:
        m.flag(LOW, f"address was detected with low confidence ({ev['address']['confidence']:.2f})")
    # The top is often uncertain from face-on. That only matters if the value depends on it.
    if over_tops > cfg.max_top_range:
        m.flag(LOW, f"changes by {over_tops:.0f} degrees between the frames that could be the top")
    elif ev["top"]["confidence"] < cfg.min_event_confidence:
        m.reasons.append("the top is uncertain, but the value is much the same at every frame it could be")
