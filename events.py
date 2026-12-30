"""Find when address, top of backswing and impact happen in cleaned landmarks.

Works in torso lengths and seconds, like clean.py, so nothing here depends on
resolution or frame rate. Vertical image positions grow downwards.

An event that cannot be found is returned with frame None, not a forced guess.
Confidence is a 0-1 heuristic score for comparing detections, not a probability.
"""
from dataclasses import dataclass, field

import numpy as np

from pose import LANDMARK_NAMES, FramePose

_ID = LANDMARK_NAMES.index
WRISTS = [_ID("left_wrist"), _ID("right_wrist")]
SHOULDERS = [_ID("left_shoulder"), _ID("right_shoulder")]
HIPS = [_ID("left_hip"), _ID("right_hip")]


@dataclass(frozen=True)
class EventConfig:
    # Width (standard deviation) of the smoothing applied before measuring, s.
    # Phase 1 already smooths; this only stops high frame rates amplifying jitter.
    smooth_s: float = 0.012

    # --- Finding the swing ---
    # The downswing is the fastest drop of the hands. Slower than this is not a
    # swing, torso lengths / s.
    min_downswing_speed: float = 5.0
    # Longest time from the top to the fastest part of the downswing, s. Keeps the
    # high hands of the follow-through and earlier waggles out of the search.
    max_downswing_s: float = 0.6

    # --- Address ---
    # Shoulders and hips (and any well-tracked hand) at or below this speed count
    # as still, torso lengths / s. 0.2 is about 10 cm/s; tracking noise on a
    # motionless golfer is about 0.1.
    still_speed: float = 0.2
    # They must stay that still for this long, s, so that a brief pause in the
    # backswing is not mistaken for address.
    min_still_s: float = 0.08
    # Looser limit used only to report the latest plausible address frame.
    late_still_speed: float = 0.35
    # A hand only counts towards stillness if its trust is at least this.
    min_hand_trust: float = 0.7
    # Stillness on film before the swing needed for full confidence, s.
    full_still_s: float = 0.5
    # Hand positions over this long before address are averaged into the reference
    # for impact, s.
    reference_s: float = 0.15

    # --- Top ---
    # Frames whose hand height is within this of the peak, torso lengths, are
    # reported as equally plausible tops.
    top_plateau: float = 0.03
    # Hands slower than this around the top are pausing, torso lengths / s (0.6 is
    # about 30 cm/s).
    pause_speed: float = 0.6
    # A pause longer than this moves the top to the end of the pause, where the
    # downswing starts, s. Hands hover for under 0.1 s in a swing without a pause.
    min_pause_s: float = 0.2
    # How uncertain the end of a pause is taken to be, either way, s.
    pause_end_margin_s: float = 0.035

    # --- Impact ---
    # Search this long after the hands are dropping fastest, s. Slow downswings need up to 0.25.
    impact_search_s: float = 0.3
    # Hands further than this from their address position at the closest point,
    # torso lengths, halve the confidence.
    max_return_distance: float = 0.5
    # Ceiling on impact confidence. The wrists are only approximate here even when
    # their trust score is high, so the score alone must not claim certainty.
    impact_confidence_cap: float = 0.7
    # Hand trust is averaged this far either side of impact, s.
    trust_window_s: float = 0.05

    # Disagreement between independent cues that counts as substantial, s.
    agreement_s: float = 0.06


@dataclass
class Event:
    name: str
    frame: int | None = None
    timestamp_ms: float | None = None
    confidence: float = 0.0
    # First and last frame that are about as plausible as the chosen one.
    frame_range: tuple[int, int] | None = None
    # Frame suggested by each separate cue, to show where they disagree.
    cues: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    # Top only: length of the pause that the top was placed at the end of, s.
    pause_s: float | None = None


@dataclass
class Signals:
    t: np.ndarray             # (n,) s
    wrist: np.ndarray         # (n, 2 hands, xy) smoothed, torso lengths
    trust: np.ndarray         # (n, 2 hands) 0-1
    hand_speed: np.ndarray    # (n, 2 hands)
    height: np.ndarray        # (n,) vertical hand position, larger is lower
    drop_speed: np.ndarray    # (n,) downward hand speed
    speed: np.ndarray         # (n,) hand speed
    body_speed: np.ndarray    # (n,) mean speed of shoulders and hips
    shoulder_turn: np.ndarray # (n,) degrees about the vertical (model's depth guess)


def detect_events(poses: list[FramePose], trust: np.ndarray, width: int, height: int,
                  cfg: EventConfig = EventConfig()) -> list[Event]:
    """trust is (frames, 2): hand trust for the left and right hand."""
    address, top, impact = Event("address"), Event("top"), Event("impact")
    events = [address, top, impact]
    if sum(p.detected for p in poses) < 5:
        for e in events:
            e.notes.append("too few frames with a pose")
        return events
    s = _signals(poses, trust, width, height, cfg)

    fastest_drop = int(np.argmax(s.drop_speed))
    if s.drop_speed[fastest_drop] < cfg.min_downswing_speed:
        for e in events:
            e.notes.append("no downswing found")
        return events

    _find_top(top, s, fastest_drop, cfg)
    if top.frame is not None:
        _find_address(address, s, top.frame, cfg)
        _check_top_against_shoulders(top, s, address.frame, fastest_drop, cfg)
        _find_impact(impact, s, top.frame, address.frame, cfg)
    else:
        address.notes.append("needs the top")
        impact.notes.append("needs the top")

    for e in events:
        if e.frame is not None:
            e.timestamp_ms = poses[e.frame].timestamp_ms
            e.confidence = round(float(np.clip(e.confidence, 0, 1)), 2)
    return events


def _signals(poses, trust, width, height, cfg) -> Signals:
    t = np.array([p.timestamp_ms for p in poses]) / 1000.0
    seen = np.array([p.detected for p in poses])
    xy = np.stack([p.image[:, :2] for p in poses if p.detected]) * [width, height]
    world = np.stack([p.world for p in poses if p.detected])
    torso = np.linalg.norm(xy[:, SHOULDERS].mean(axis=1) - xy[:, HIPS].mean(axis=1), axis=1)
    xy = xy / np.median(torso)

    def prepare(a):  # frames with no pose are bridged; their trust is already 0
        flat = a.reshape(len(a), -1)
        full = np.stack([np.interp(t, t[seen], c) for c in flat.T], axis=1)
        return _smooth(t, full, cfg.smooth_s).reshape(len(t), *a.shape[1:])

    wrist, body = prepare(xy[:, WRISTS]), prepare(xy[:, SHOULDERS + HIPS])
    across = world[:, SHOULDERS[1]] - world[:, SHOULDERS[0]]
    turn = prepare(np.degrees(np.unwrap(np.arctan2(across[:, 2], across[:, 0]))))

    # Each hand counts by its trust. The floor only matters if both are at zero.
    weight = np.maximum(trust, 1e-3)
    weight = weight / weight.sum(axis=1, keepdims=True)
    velocity = np.gradient(wrist, t, axis=0)
    hand_speed = np.linalg.norm(velocity, axis=2)
    return Signals(
        t, wrist, trust, hand_speed,
        height=(wrist[..., 1] * weight).sum(axis=1),
        drop_speed=(velocity[..., 1] * weight).sum(axis=1),
        speed=(hand_speed * weight).sum(axis=1),
        body_speed=np.linalg.norm(np.gradient(body, t, axis=0), axis=2).mean(axis=1),
        shoulder_turn=turn,
    )


def _find_top(e: Event, s: Signals, fastest_drop: int, cfg: EventConfig) -> None:
    first = int(np.searchsorted(s.t, s.t[fastest_drop] - cfg.max_downswing_s))
    i = first + int(np.argmin(s.height[first : fastest_drop + 1]))
    if i == 0:
        e.notes.append("hands are already coming down when the clip starts")
        return
    a, b = _span(s.height <= s.height[i] + cfg.top_plateau, i)
    e.frame, e.frame_range = i, (a, b)
    e.cues["hands_highest"] = i

    # With a real pause the highest frame is decided by jitter. Its end is a definite
    # moment, so use that.
    slow = s.speed <= cfg.pause_speed
    if slow[i]:
        start, end = _span(slow, i)
        if s.t[end] - s.t[start] > cfg.min_pause_s:
            e.frame = end
            e.pause_s = round(float(s.t[end] - s.t[start]), 3)
            near = np.flatnonzero(np.abs(s.t - s.t[end]) <= cfg.pause_end_margin_s)
            a, b = int(near[0]), int(near[-1])
            e.frame_range = (a, b)
            e.cues["pause_starts"], e.cues["pause_ends"] = start, end
            e.notes.append(f"hands pause for {e.pause_s:.2f} s at the top; the top is placed at the end of the pause")
    e.confidence = float(s.trust[a : b + 1].min(axis=1).mean())


def _check_top_against_shoulders(e: Event, s: Signals, address: int | None, fastest_drop: int, cfg: EventConfig) -> None:
    start = address if address is not None else 0
    turned = np.abs(s.shoulder_turn[start : fastest_drop + 1] - s.shoulder_turn[start])
    i = start + int(np.argmax(turned))
    e.cues["shoulders_most_turned"] = i
    agreement = _agreement(s.t[i] - s.t[e.frame], cfg)
    e.confidence *= 0.5 + 0.5 * agreement
    if agreement < 0.5:
        e.notes.append("shoulder turn peaks at a clearly different time from hand height")


def _find_address(e: Event, s: Signals, top: int, cfg: EventConfig) -> None:
    # The body is nearly still at the top too, so start from halfway up the backswing.
    before = s.height[: top + 1]
    halfway = (before.max() + before[-1]) / 2
    start = int(np.flatnonzero(before >= halfway)[-1])

    # A poorly tracked hand jumps about at address, so it is left out.
    hands = np.where(s.trust >= cfg.min_hand_trust, s.hand_speed, 0).max(axis=1)
    motion = np.maximum(s.body_speed, hands)

    def last_still(limit: float) -> tuple[int, int] | None:
        still = motion <= limit
        i = start
        while i >= 0:
            if still[i]:
                a, b = _span(still, i)
                if s.t[b] - s.t[a] >= cfg.min_still_s:
                    return a, min(b, start)
                i = a
            i -= 1
        return None

    found = last_still(cfg.still_speed)
    if found is None:
        e.notes.append("no still moment before the swing")
        return
    a, b = found
    # Crossing a speed limit happens after the movement began. Follow the rise back
    # to its foot, which is the last frame that was not yet speeding up.
    onset = b
    while onset > a and motion[onset - 1] < motion[onset]:
        onset -= 1
    late = last_still(cfg.late_still_speed)
    e.frame = onset
    e.frame_range = (max(onset - 1, 0), max(b, late[1] if late else b))
    e.cues = {"speed_starts_rising": onset, "clearly_moving_after": b}
    still_s = s.t[onset] - s.t[a]
    spread_s = s.t[e.frame_range[1]] - s.t[e.frame_range[0]]
    e.confidence = (0.5 + 0.5 * min(1, still_s / cfg.full_still_s)) * (0.5 + 0.5 * _agreement(spread_s / 2, cfg))
    if still_s < cfg.full_still_s:
        e.notes.append(f"only {still_s:.2f} s of stillness on film before the swing")
    e.notes.append("the club is not tracked, so a takeaway that starts with the club alone is seen late")


def _find_impact(e: Event, s: Signals, top: int, address: int | None, cfg: EventConfig) -> None:
    if address is None:
        e.notes.append("needs address for the hand reference position")
        return
    end = int(np.searchsorted(s.t, s.t[top] + cfg.max_downswing_s))
    # The fastest drop, not the fastest movement: hands can be quicker still on the way
    # up after impact, which would start the search too late.
    peak = top + int(np.argmax(s.drop_speed[top:end]))
    stop = int(np.searchsorted(s.t, s.t[peak] + cfg.impact_search_s, side="right"))
    if s.t[-1] < s.t[peak] + cfg.impact_search_s / 2:
        e.notes.append("clip ends too soon after the downswing")
        return
    window = slice(peak, stop)

    # Distance of each hand from its own place at address, counting a hand only as
    # far as it was trusted at both moments.
    ref = slice(int(np.searchsorted(s.t, s.t[address] - cfg.reference_s)), address + 1)
    distance = np.linalg.norm(s.wrist[window] - np.median(s.wrist[ref], axis=0), axis=2)
    weight = np.maximum(s.trust[window] * s.trust[ref].mean(axis=0), 1e-6)
    distance = (distance * weight).sum(axis=1) / weight.sum(axis=1)
    returned = peak + int(np.argmin(distance))

    # Turning away from the target runs one way for right-handers and the other for
    # left-handers, which tells us which arm leads.
    lead = 0 if s.shoulder_turn[top] < s.shoulder_turn[address] else 1
    lowest = peak + int(np.argmax(s.wrist[window, lead, 1]))

    # Body-only cue: the shoulders pass their address angle near impact, usually a
    # little to one side of it. It checks the estimate but does not move it.
    turn = np.abs(s.shoulder_turn[window] - s.shoulder_turn[address])
    square = peak + int(np.argmin(turn))

    w_return, w_low = s.trust[returned].max(), s.trust[lowest, lead]
    if w_return + w_low == 0:
        e.notes.append("both hands are untracked at impact")
        return
    at = (s.t[returned] * w_return + s.t[lowest] * w_low) / (w_return + w_low)
    e.frame = int(np.argmin(np.abs(s.t - at)))
    e.cues = {"hands_back_at_address": returned, f"lead_{('left', 'right')[lead]}_wrist_lowest": lowest,
              "shoulders_back_at_address_angle": square, "hands_drop_fastest": peak}
    # Even with every cue agreeing, impact falls between two frames.
    e.frame_range = (max(min(returned, lowest, e.frame - 1), 0),
                     min(max(returned, lowest, square, e.frame + 1), len(s.t) - 1))

    near = np.abs(s.t - s.t[e.frame]) <= cfg.trust_window_s
    hand_trust = float(s.trust[near].min(axis=1).mean())
    spread = max(abs(s.t[k] - s.t[e.frame]) for k in (returned, lowest, square))
    e.confidence = min(hand_trust, cfg.impact_confidence_cap) * (0.5 + 0.5 * _agreement(spread, cfg))
    e.notes.append(f"trust of the weaker hand around impact is {hand_trust:.2f}")
    if distance.min() > cfg.max_return_distance:
        e.confidence *= 0.5
        e.notes.append("hands never come close to their address position")
    if stop - 1 in (returned, lowest):
        e.confidence *= 0.5
        e.notes.append("a cue sits at the edge of the search window")


def _agreement(dt: float, cfg: EventConfig) -> float:
    """1 when two cues coincide, 0.6 when agreement_s apart, falling to 0."""
    return float(np.exp(-0.5 * (dt / cfg.agreement_s) ** 2))


def _span(mask: np.ndarray, i: int) -> tuple[int, int]:
    """First and last index of the run of True that contains i."""
    a = b = i
    while a > 0 and mask[a - 1]:
        a -= 1
    while b < len(mask) - 1 and mask[b + 1]:
        b += 1
    return a, b


def _smooth(t: np.ndarray, x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian average over time (not frames); symmetric, so it adds no lag."""
    out = np.empty_like(x)
    for i in range(len(t)):
        a, b = np.searchsorted(t, [t[i] - 4 * sigma, t[i] + 4 * sigma])
        w = np.exp(-0.5 * ((t[a:b] - t[i]) / sigma) ** 2)
        out[i] = w @ x[a:b] / w.sum()
    return out
