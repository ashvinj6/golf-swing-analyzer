"""Phase 8 measurements: knee flex, head height, balance at the finish, stance and sway.

Works in torso lengths and seconds. Conventions:

- Knee flex is the angle hip-knee-ankle, mean of the legs that can be seen (from down
  the line the lead knee is often hidden). 180 is a straight leg.
- Head lift and dip are the highest and lowest the head gets between address and impact,
  compared with address, % of torso length. Up is positive. (head_rise_impact in
  metrics.py looks at the moment of impact only.)
- Finish drift is how far the hips or the lead foot wander during a short window after
  the follow-through, % of torso length. Leaning straight towards or away from the
  camera does not show.
- Stance width is ankle to ankle, % of shoulder width. Sway is movement away from the
  target from address to the top, % of torso length. Both run along a down-the-line
  camera's view, so they are only measured from face-on, and knee flex only from down
  the line. In between, all of them are skipped.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ball import read_frames
from camera import Shift, camera_shift
from head import HeadConfig, HeadMatch, follow_head
from metrics import LOW, SHOULDERS, UNAVAILABLE, Angles, Metric, angles
from pose import LANDMARK_NAMES, FramePose
from view import DOWN_THE_LINE, FACE_ON, IN_WORDS, View, withhold

_ID = LANDMARK_NAMES.index
LEGS = [[_ID(f"{side}_{part}") for part in ("hip", "knee", "ankle")] for side in ("left", "right")]
ANKLES = [_ID("left_ankle"), _ID("right_ankle")]
WRISTS = [_ID("left_wrist"), _ID("right_wrist")]
IMAGE_2D, IMAGE_AND_LANDMARKS, LANDMARKS = "2D image angle", "2D image match and landmarks", "2D landmark movement"


@dataclass(frozen=True)
class BodyConfig:
    """Normal ranges and measurement limits. All are rough working values: seven swings by
    five golfers were looked at, one of them skilled. The thresholds for tips are in
    CoachingConfig."""
    knee_flex_address: tuple[float, float] = (140, 170)          # degrees
    head_lift_swing: tuple[float, float] = (0, 8)                # % of torso length
    head_dip_swing: tuple[float, float] = (-20, 0)               # the skilled golfer dips 12 to 14
    finish_drift: tuple[float, float] = (0, 10)
    stance_width_address: tuple[float, float] = (85, 190)        # % of shoulder width
    hip_sway_top: tuple[float, float] = (-10, 10)                # % of torso length
    head_sway_top: tuple[float, float] = (-10, 15)

    # Legs that differ by more than this at address, degrees, make knee flex uncertain.
    max_leg_difference: float = 12
    # Sway may change by this much between the frames that could be the top, % of torso length.
    max_sway_range: float = 5
    # How far from the landmarks the picture match may look for the head, torso lengths.
    # Near impact the landmarks slide by up to 0.07. A wide search can lock onto clothing.
    head_search: float = 0.12
    # The match and the landmarks may differ by this much, % of torso length.
    max_head_disagreement: float = 6
    # Weakest picture match used at all, 0-1.
    min_head_match: float = 0.7
    # Frames looked at between address and impact.
    head_samples: int = 24

    # The finish is judged from this long after impact, for this long, s. By then all test
    # clips have finished turning, and nobody has started to lower the club.
    finish_from_s: float = 0.5
    finish_hold_s: float = 0.5
    # Less of that window on film than this, s, and it is not judged at all.
    min_finish_s: float = 0.3
    # Longest gap between looks in the window, s.
    finish_step_s: float = 0.034

    min_ground_points: int = 20
    min_event_confidence: float = 0.5
    min_visibility: float = 0.5


@dataclass
class Track:
    """Camera and head positions at the frames looked at, in the pixels of size."""
    size: np.ndarray
    a: Angles
    camera: dict[int, Shift]
    head: dict[int, HeadMatch]
    swing: list[int]        # frames from address to impact
    after: list[int]        # frames that may belong to the finish


def follow(video: Path, poses: list[FramePose], events: list[dict], width: int, height: int,
           cfg: BodyConfig = BodyConfig()) -> Track | None:
    """Read the frames these measurements need. None without address, top and impact."""
    ev = {e["name"]: e for e in events if e["frame"] is not None}
    if len(ev) < 3:
        return None
    t = np.array([p.timestamp_ms for p in poses]) / 1000
    seen = np.array([p.detected for p in poses])
    address, top, impact = (ev[n]["frame"] for n in ("address", "top", "impact"))

    swing = {i for i in np.linspace(address, impact, cfg.head_samples).round().astype(int).tolist() if seen[i]}
    ranges = set()
    for e in ev.values():
        lo, hi = e["frame_range"]
        ranges |= {i for i in np.linspace(lo, hi, min(hi - lo + 1, 9)).round().astype(int).tolist() if seen[i]}
        ranges.add(e["frame"])
    ranges |= {i for i in top_frames(ev["top"], poses)}
    first, last = ev["impact"]["frame_range"]
    after, latest = [], -np.inf
    for i in np.flatnonzero(seen & (t >= t[first] + cfg.finish_from_s)
                            & (t <= t[last] + cfg.finish_from_s + cfg.finish_hold_s)).tolist():
        if t[i] - latest >= cfg.finish_step_s - 1e-3:
            after.append(i)
            latest = t[i]

    # Large video is shrunk to keep memory small.
    scale = min(1.0, 1080 / min(width, height))
    size = np.array([round(width * scale), round(height * scale)])
    images = read_frames(video, sorted(swing | ranges | set(after)), scale, size)
    if images is None:
        raise SystemExit("The video is shorter than the landmark file. Is it the same video?")
    a = angles(poses, ev, *size)
    camera = camera_shift(images, poses, address, a.torso_px)
    # Look for the head only close to where the landmarks have it.
    near = {i: Shift(a.head_xy[i] - a.head_xy[address], 0, 0.0) for i in swing | ranges}
    head = follow_head({i: images[i] for i in near}, address, a.head_xy[address], a.torso_px, a.ball_side, near,
                       HeadConfig(search=cfg.head_search))
    return Track(size, a, camera, head, sorted(swing | {address, impact}), after)


def top_frames(top: dict, poses: list[FramePose]) -> list[int]:
    """Every frame that any cue suggests could be the top, thinned to at most 15."""
    lo, hi = (f(*top["frame_range"], *top["cues"].values()) for f in (min, max))
    some = {*np.linspace(lo, hi, min(hi - lo + 1, 14)).round().astype(int).tolist(), top["frame"]}
    return sorted(i for i in some if poses[i].detected)


def finish_frame(poses: list[FramePose], events: list[dict], cfg: BodyConfig = BodyConfig()) -> int | None:
    """The middle of the finish window, for showing it. None if the clip ends too soon."""
    impact = next((e for e in events if e["name"] == "impact" and e["frame"] is not None), None)
    if impact is None:
        return None
    t = np.array([p.timestamp_ms for p in poses]) / 1000
    start = t[impact["frame"]] + cfg.finish_from_s
    stop = min(start + cfg.finish_hold_s, t[-1])
    if stop - start < cfg.min_finish_s:
        return None
    i = int(np.argmin(np.abs(t - (start + stop) / 2)))
    return i if poses[i].detected else None


def measure_body(poses: list[FramePose], events: list[dict], track: Track | None, view: View,
                 cfg: BodyConfig = BodyConfig()) -> list[Metric]:
    ev = {e["name"]: e for e in events if e["frame"] is not None}

    def new(name: str, unit: str, method: str, needs: tuple[str, ...], tested: str = "") -> Metric:
        """tested names an event whose uncertainty is checked separately."""
        m = Metric(name, unit, method, normal_range=getattr(cfg, name))
        missing = [n for n in needs if n not in ev]
        if missing or track is None:
            m.flag(UNAVAILABLE, f"event not found: {', '.join(missing) or 'address, top or impact'}")
            return m
        m.confidence = min(ev[n]["confidence"] for n in needs)
        for n in needs:
            m.measured_at[n] = {"frame": ev[n]["frame"], "timestamp_ms": ev[n]["timestamp_ms"]}
            if ev[n]["confidence"] < cfg.min_event_confidence and n != tested:
                m.flag(LOW, f"{n} was detected with low confidence ({ev[n]['confidence']:.2f})")
        return m

    knee = new("knee_flex_address", "deg", IMAGE_2D, ("address",))
    lift = new("head_lift_swing", "% torso", IMAGE_AND_LANDMARKS, ("address", "impact"))
    dip = new("head_dip_swing", "% torso", IMAGE_AND_LANDMARKS, ("address", "impact"))
    finish = new("finish_drift", "% torso", LANDMARKS, ("impact",))
    stance = new("stance_width_address", "% shoulders", IMAGE_2D, ("address",))
    hip_sway = new("hip_sway_top", "% torso", LANDMARKS, ("address", "top"), tested="top")
    head_sway = new("head_sway_top", "% torso", IMAGE_AND_LANDMARKS, ("address", "top"), tested="top")
    all_ = [knee, lift, dip, finish, stance, hip_sway, head_sway]
    if track is None:
        return all_
    points = np.array([p.image[:, :2] * track.size if p.detected else np.full((33, 2), np.nan) for p in poses])
    _knee(knee, poses, points, ev, view, cfg)
    _head_height(lift, dip, track, ev, cfg)
    _finish(finish, poses, points, track, ev, cfg)
    _sideways(stance, hip_sway, head_sway, poses, points, track, ev, view, cfg)
    for m in all_:
        if m.value is not None:
            m.value = round(float(m.value), 2)
            low, high = m.value_range
            m.value_range = (round(float(min(low, m.value)), 2), round(float(max(high, m.value)), 2))
    return all_


def _span(e: dict, poses: list[FramePose]) -> list[int]:
    return [i for i in range(e["frame_range"][0], e["frame_range"][1] + 1) if poses[i].detected]


def _knee(m: Metric, poses, points: np.ndarray, ev: dict, view: View, cfg: BodyConfig) -> None:
    def legs(i: int) -> np.ndarray:
        out = []
        for hip, knee, ankle in LEGS:
            u, v = points[i, hip] - points[i, knee], points[i, ankle] - points[i, knee]
            out.append(np.degrees(np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v))))
        return np.array(out)

    if view.name != DOWN_THE_LINE:
        # The knees bend towards a face-on camera, so the legs look straight; in between,
        # the angle is distorted.
        withhold(m, f"needs a down-the-line camera, and this clip is {IN_WORDS[view.name]}")
        return
    i = ev["address"]["frame"]
    both = legs(i)
    use = [k for k, leg in enumerate(LEGS) if poses[i].visibility[leg].min() >= cfg.min_visibility]
    if not use:
        m.flag(LOW, "neither leg is clearly visible at address")
        use = [0, 1]
    near = [legs(k)[use].mean() for k in _span(ev["address"], poses)]
    m.value, m.value_range = both[use].mean(), (min(near), max(near))
    if len(use) == 2 and abs(both[0] - both[1]) > cfg.max_leg_difference:
        m.flag(LOW, f"the legs measure {both[0]:.0f} (left) and {both[1]:.0f} (right) degrees")


def _head_tracks(track: Track, frames: list[int], start: int, axis: int, cfg: BodyConfig):
    """Head movement since the start frame by landmarks and by picture match, less camera
    drift, % of torso length. The match is nan where it is too weak."""
    a = track.a
    drift = np.array([track.camera[i].xy[axis] - track.camera[start].xy[axis] for i in frames])
    by_landmark = np.array([a.head_xy[i, axis] - a.head_xy[start, axis] for i in frames]) - drift
    first = track.head.get(start)
    by_match = np.array([track.head[i].xy[axis] - first.xy[axis]
                         if first and i in track.head and track.head[i].score >= cfg.min_head_match else np.nan
                         for i in frames]) - drift
    return by_landmark / a.torso_px * 100, by_match / a.torso_px * 100


def _head_height(lift: Metric, dip: Metric, track: Track, ev: dict, cfg: BodyConfig) -> None:
    marks, match = (-x for x in _head_tracks(track, track.swing, ev["address"]["frame"], 1, cfg))
    # The match is steadier but can be lost while the head is tilted; the landmarks are
    # always there but slide. Their mean is used, and their gap is the uncertainty.
    both = np.where(np.isfinite(match), (marks + match) / 2, marks)
    match = np.where(np.isfinite(match), match, marks)
    for m, pick in ((lift, np.argmax), (dip, np.argmin)):
        k = int(pick(both))
        m.value = both[k]
        m.value_range = tuple(sorted((marks[k], match[k])))
        if abs(marks[k] - match[k]) > cfg.max_head_disagreement:
            m.flag(LOW, f"the two ways of following the head differ by {abs(marks[k] - match[k]):.0f}% of torso length")
        if not track.head:
            m.flag(LOW, "the head could not be matched in the picture, so this uses landmarks alone")
        if track.camera[track.swing[k]].points < cfg.min_ground_points:
            m.flag(LOW, "too few ground points to correct for camera drift")


def _finish(m: Metric, poses, points: np.ndarray, track: Track, ev: dict, cfg: BodyConfig) -> None:
    t, torso = track.a.t, track.a.torso_px
    lead = ANKLES[_lead(track)]

    def drift(impact: int) -> float:
        start = t[impact] + cfg.finish_from_s
        frames = [i for i in track.after if start - 1e-3 <= t[i] <= start + cfg.finish_hold_s + 1e-3]
        if len(frames) < 3 or t[frames[-1]] - t[frames[0]] < cfg.min_finish_s - cfg.finish_step_s:
            return np.nan
        camera = np.array([track.camera[i].xy for i in frames])
        far = 0.0
        for path in (track.a.hip_xy[frames] - camera, points[frames, lead] - camera):
            middle = np.median(path[:3], axis=0)  # where it was as the window opened
            far = max(far, float(np.percentile(np.linalg.norm(path - middle, axis=1), 90)))
        return far / torso * 100

    m.value = drift(ev["impact"]["frame"])
    if not np.isfinite(m.value):
        withhold(m, f"needs about {cfg.finish_from_s + cfg.min_finish_s:.1f} s of video after impact")
        return
    near = [d for i in _span(ev["impact"], poses) if np.isfinite(d := drift(i))]
    m.value_range = (min(near), max(near))
    start = t[ev["impact"]["frame"]] + cfg.finish_from_s
    frames = [i for i in track.after if start <= t[i] <= start + cfg.finish_hold_s]
    if t[-1] < start + cfg.finish_hold_s - 0.05:
        m.flag(LOW, "the clip ends before the finish has been held")
    if min(track.camera[i].points for i in frames) < cfg.min_ground_points:
        m.flag(LOW, "too few ground points to correct for camera drift")
    if np.median([poses[i].visibility[lead] for i in frames]) < cfg.min_visibility:
        m.flag(LOW, "the lead foot is poorly visible at the finish")


def _lead(track: Track) -> int:
    """0 if the left side leads (a right-hander), else 1. The shoulders turn away from the
    target, which runs opposite ways for left- and right-handers."""
    return 0 if track.a.turn_sign < 0 else 1


def _sideways(stance: Metric, hip_sway: Metric, head_sway: Metric, poses, points: np.ndarray, track: Track,
              ev: dict, view: View, cfg: BodyConfig) -> None:
    if view.name != FACE_ON:
        for m in (stance, hip_sway, head_sway):
            withhold(m, f"needs a face-on camera, and this clip is {IN_WORDS[view.name]}")
        return
    address, top = ev["address"]["frame"], ev["top"]["frame"]
    a, torso = track.a, track.a.torso_px

    def width(i: int) -> float:
        feet, shoulders = (np.linalg.norm(points[i, j[1]] - points[i, j[0]]) for j in (ANKLES, SHOULDERS))
        return feet / shoulders * 100

    near = [width(i) for i in _span(ev["address"], poses)]
    stance.value, stance.value_range = width(address), (min(near), max(near))
    if poses[address].visibility[ANKLES].min() < cfg.min_visibility:
        stance.flag(LOW, "an ankle is poorly visible at address")

    # Which way is away from the target: the side of the trail hip, which must be the side
    # the hands swing to.
    trail = 1 - _lead(track)
    away = np.sign(points[address, LEGS[trail][0], 0] - points[address, LEGS[1 - trail][0], 0])
    hands = np.sign(np.nanmean(points[address : top + 1, WRISTS, 0]) - points[address, WRISTS, 0].mean())

    def hips(f: int, g: int) -> float:
        move = a.hip_xy[g] - track.camera[g].xy - a.hip_xy[f] + track.camera[f].xy
        return away * move[0] / torso * 100

    # Only frames that were read have a camera position.
    starts, tops = ([i for i in found if i in track.camera] for found in
                    (_span(ev["address"], poses), top_frames(ev["top"], poses)))
    hip_sway.value = hips(address, top)
    near = [hips(f, top) for f in starts] + [hips(address, g) for g in tops]
    hip_sway.value_range = (min(near), max(near))

    marks, match = (away * x for x in _head_tracks(track, tops, address, 0, cfg))
    k = tops.index(top)
    head_sway.value = np.nanmean([marks[k], match[k]])
    head_sway.value_range = (np.nanmin([marks, match]), np.nanmax([marks, match]))
    if not np.isfinite(match[k]):
        head_sway.flag(LOW, "the head at the top could not be matched to address")
    elif abs(marks[k] - match[k]) > cfg.max_head_disagreement:
        head_sway.flag(LOW, "the two ways of following the head disagree")
    for m in (hip_sway, head_sway):
        # From face-on the top is often uncertain, but that only matters if sway depends on it.
        spread = m.value_range[1] - m.value_range[0]
        if spread > cfg.max_sway_range:
            m.flag(LOW, f"changes by {spread:.0f}% of torso length between the frames that could be the top")
        elif ev["top"]["confidence"] < cfg.min_event_confidence:
            m.reasons.append("the top is uncertain, but the value is much the same at every frame it could be")
        if away != hands:
            m.flag(LOW, "it is not clear which side is away from the target")
        if track.camera[top].points < cfg.min_ground_points:
            m.flag(LOW, "too few ground points to correct for camera drift")
