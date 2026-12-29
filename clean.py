"""Clean raw landmarks: reject impossible motion and hands that are too far apart
to both be on the club, fill short gaps, smooth, score.

Distances are in torso lengths and times in seconds, so the constants below mean
the same thing at any resolution, camera distance or frame rate. One torso length
(mid-shoulder to mid-hip) is roughly 0.5 m on an adult.

The body scale is the clip's median torso length. Shoulder width is not used:
seen from down the line it shrinks to almost nothing whenever the shoulders
point at the camera, which would make ordinary motion look impossibly fast.
"""
from dataclasses import dataclass
from math import ceil

import numpy as np

from pose import LANDMARK_NAMES, NUM_LANDMARKS, FramePose


@dataclass(frozen=True)
class CleanConfig:
    # --- Impossible-motion filter ---
    # Fastest believable joint speed, torso lengths / s (26 is about 13 m/s).
    # Hands are the fastest joint, peaking around 10-12 m/s in a quick swing.
    max_speed: float = 26.0
    # Hardest believable acceleration, torso lengths / s^2 (300 is about 150 m/s^2).
    # Catches a point that jumps and then sits still in the wrong place, which a
    # speed limit alone accepts.
    max_accel: float = 300.0
    # Ordinary tracking jitter to allow on top of max_accel, torso lengths.
    # Matters most at high frame rates, where jitter looks like acceleration.
    jitter: float = 0.05

    # --- Hands-together check ---
    # Farthest apart the wrists can be with both hands on the club, torso lengths
    # (0.32 is about 16 cm). Unlike the motion filter this needs no neighbouring
    # frames, so it works equally well at any frame rate.
    max_wrist_gap: float = 0.32
    # A wrist below this visibility counts as hidden. If only one is hidden, that
    # hand is dropped; otherwise there is no telling which is wrong and both are.
    hidden_visibility: float = 0.5

    # --- Gap filling ---
    # Longest time between two good frames that may be interpolated across, s.
    # 0.1 s allows 5 consecutive bad frames at 60 fps, 2 at 30, 23 at 240.
    max_gap_s: float = 0.1

    # --- One Euro smoothing (positions in torso lengths) ---
    # Cutoff when still, Hz. Lower is smoother.
    min_cutoff: float = 4.0
    # Cutoff increase per torso length / s of speed. Higher means less lag.
    beta: float = 3.0
    # Cutoff for the filter's own speed estimate, Hz.
    d_cutoff: float = 10.0

    # --- Hand trust score ---
    # Multiplier on visibility for points that were interpolated, not seen.
    interpolated_trust: float = 0.5
    # Multiplier for both hands if they are still too far apart after cleaning.
    apart_trust: float = 0.5


# Per-landmark status of each frame in the cleaned data
MEASURED = "measured"          # raw position kept (then smoothed)
INTERPOLATED = "interpolated"  # rejected or missing, filled from good neighbours
UNRESOLVED = "unresolved"      # rejected, gap too long to fill: raw value left as is
MISSING = "missing"            # no pose in the frame, gap too long to fill

LEFT_HAND = [LANDMARK_NAMES.index(f"left_{n}") for n in ("wrist", "pinky", "index", "thumb")]
RIGHT_HAND = [LANDMARK_NAMES.index(f"right_{n}") for n in ("wrist", "pinky", "index", "thumb")]
SHOULDERS = [LANDMARK_NAMES.index(n) for n in ("left_shoulder", "right_shoulder")]
HIPS = [LANDMARK_NAMES.index(n) for n in ("left_hip", "right_hip")]


@dataclass
class CleanResult:
    poses: list[FramePose]
    status: np.ndarray      # (frames, 33) of the status strings above
    rejected: np.ndarray    # (frames, 33) bool: failed either check below
    apart: np.ndarray       # (frames, 33) bool: failed the hands-together check
    left_hand: np.ndarray   # (frames,) trust 0-1
    right_hand: np.ndarray  # (frames,) trust 0-1
    hands: np.ndarray       # (frames,) the lower of the two


def clean(poses: list[FramePose], width: int, height: int, cfg: CleanConfig = CleanConfig()) -> CleanResult:
    n = len(poses)
    t = np.array([p.timestamp_ms for p in poses]) / 1000.0
    if n > 1 and np.diff(t).min() <= 0:
        raise ValueError("Timestamps must be strictly increasing to clean landmarks")
    detected = np.array([p.detected for p in poses], dtype=bool)

    image = np.full((n, NUM_LANDMARKS, 3), np.nan)
    world = np.full((n, NUM_LANDMARKS, 3), np.nan)
    vis = np.zeros((n, NUM_LANDMARKS))
    for i, p in enumerate(poses):
        if p.detected:
            image[i], world[i], vis[i] = p.image, p.world, p.visibility

    status = np.full((n, NUM_LANDMARKS), MISSING, dtype=object)
    keep_all = np.zeros((n, NUM_LANDMARKS), dtype=bool)
    apart = np.zeros((n, NUM_LANDMARKS), dtype=bool)
    still_apart = np.zeros(n, dtype=bool)
    if detected.any():
        # x and y are fractions of different sides; z shares x's scale.
        to_px = np.array([width, height, width], dtype=float)
        image_scale = to_px / _torso_length((image * to_px)[..., :2])
        world_scale = 1.0 / _torso_length(world)
        body = image * image_scale

        for k in range(NUM_LANDMARKS):
            # Judged on x, y only: z is too noisy to say what is impossible.
            keep_all[:, k] = _plausible_path(t, body[:, k, :2], detected, cfg)
        apart = _hands_apart(body[..., :2], vis, keep_all, cfg)
        keep_all &= ~apart

        for k in range(NUM_LANDMARKS):
            keep = keep_all[:, k]
            status[detected, k] = UNRESOLVED
            status[keep, k] = MEASURED
            fillable = _fillable(t, keep, cfg.max_gap_s)
            status[fillable, k] = INTERPOLATED

            usable = keep | fillable
            if fillable.any():
                vis[fillable, k] = np.interp(t[fillable], t[keep], vis[keep, k])
            for data, scale in ((image, image_scale), (world, world_scale)):
                for c in range(3):
                    s = np.broadcast_to(scale, 3)[c]
                    if fillable.any():
                        data[fillable, k, c] = np.interp(t[fillable], t[keep], data[keep, k, c])
                    for run in _runs(usable):
                        data[run, k, c] = _one_euro(t[run], data[run, k, c] * s, cfg) / s
        # If one wrist is unresolved it already has zero trust; do not also mark
        # down the other, which may be in plain view.
        still_apart = _wrist_gap((image * image_scale)[..., :2]) > cfg.max_wrist_gap
        still_apart &= (status[:, [LEFT_HAND[0], RIGHT_HAND[0]]] != UNRESOLVED).all(axis=1)

    # A frame with no raw pose is only usable if every landmark could be filled.
    complete = ~np.isnan(image).any(axis=(1, 2))
    status[~complete] = MISSING
    out = [
        FramePose(p.index, p.timestamp_ms, image[i], world[i], vis[i]) if complete[i]
        else FramePose(p.index, p.timestamp_ms)
        for i, p in enumerate(poses)
    ]

    factor = np.select([status == MEASURED, status == INTERPOLATED], [1.0, cfg.interpolated_trust], 0.0)
    trust = np.clip(vis, 0, 1) * factor
    trust[still_apart] *= cfg.apart_trust
    left, right = trust[:, LEFT_HAND].mean(axis=1), trust[:, RIGHT_HAND].mean(axis=1)
    return CleanResult(out, status, detected[:, None] & ~keep_all, apart, left, right, np.minimum(left, right))


def _torso_length(points: np.ndarray) -> float:
    torso = np.linalg.norm(points[:, SHOULDERS].mean(axis=1) - points[:, HIPS].mean(axis=1), axis=1)
    return float(np.nanmedian(torso))


def _wrist_gap(xy: np.ndarray) -> np.ndarray:
    return np.linalg.norm(xy[:, LEFT_HAND[0]] - xy[:, RIGHT_HAND[0]], axis=1)


def _hands_apart(xy: np.ndarray, vis: np.ndarray, keep: np.ndarray, cfg: CleanConfig) -> np.ndarray:
    """Hand landmarks to drop because the wrists cannot both be on the club.

    Only judges frames where both wrists passed the motion filter: if one already
    failed, the other should not be blamed for the distance between them.
    """
    drop = np.zeros_like(keep)
    left, right = LEFT_HAND[0], RIGHT_HAND[0]
    bad = keep[:, left] & keep[:, right] & (_wrist_gap(xy) > cfg.max_wrist_gap)
    left_hidden = vis[:, left] < cfg.hidden_visibility
    right_hidden = vis[:, right] < cfg.hidden_visibility
    drop[np.ix_(bad & ~(right_hidden & ~left_hidden), LEFT_HAND)] = True
    drop[np.ix_(bad & ~(left_hidden & ~right_hidden), RIGHT_HAND)] = True
    return drop & keep


def _plausible_path(t: np.ndarray, xy: np.ndarray, valid: np.ndarray, cfg: CleanConfig) -> np.ndarray:
    """Mask of the frames on the longest physically possible path.

    Comparing each frame only with the one before cannot tell which side of a
    jump is wrong. This instead finds the largest set of frames in which every
    step obeys max_speed and every three in a row obey max_accel.

    If the path really is broken (the tracker moved elsewhere and stayed), it may
    restart, at a cost of max_gap_s worth of frames, so brief wrong excursions
    are dropped while long stretches on both sides survive.
    """
    idx = np.flatnonzero(valid)
    n = len(idx)
    keep = np.zeros(len(t), dtype=bool)
    if n < 3:
        keep[idx] = True
        return keep
    t, xy = t[idx], xy[idx]
    if _all_plausible(t, xy, cfg):  # the usual case for the body; skips the search
        keep[idx] = True
        return keep
    restart_cost = max(1, ceil(cfg.max_gap_s / np.median(np.diff(t))))
    window = 2 * restart_cost + 1  # beyond this a restart is always cheaper

    # score[i, a]: best path ending at i whose previous kept frame is i - a.
    # a = 0 means the path (re)starts at i. A tiny penalty on bending breaks ties.
    score = np.full((n, window + 1), -np.inf)
    back = np.zeros((n, window + 1), dtype=int)      # a-value of the previous frame
    restart_from = np.full(n, -1)
    best_end = np.full(n, -np.inf)
    for i in range(n):
        score[i, 0] = 1.0
        if i:
            j = int(np.argmax(best_end[:i]))
            if best_end[j] - restart_cost > 0:
                score[i, 0] = 1.0 + best_end[j] - restart_cost
                restart_from[i] = j
        for a in range(1, min(window, i) + 1):
            j = i - a
            dt2 = t[i] - t[j]
            if np.linalg.norm(xy[i] - xy[j]) > cfg.max_speed * dt2:
                continue
            b = np.arange(0, min(window, j) + 1)
            h = j - b
            dt1 = np.where(b == 0, 1.0, t[j] - t[h])
            chord = xy[h] + (xy[i] - xy[h]) * (dt1 / (dt1 + dt2))[:, None]
            off = np.linalg.norm(xy[j] - chord, axis=1)
            # Constant acceleration A bends a path off its chord by A * dt1 * dt2 / 2.
            limit = 0.5 * cfg.max_accel * dt1 * dt2 + cfg.jitter
            total = score[j, b] - 1e-3 * np.minimum(off / limit, 1.0) * (b > 0)
            total[(b > 0) & (off > limit)] = -np.inf
            best = int(np.argmax(total))
            if np.isfinite(total[best]):
                score[i, a] = total[best] + 1.0
                back[i, a] = best
        best_end[i] = score[i].max()

    i = int(np.argmax(best_end))
    a = int(np.argmax(score[i]))
    while True:
        keep[idx[i]] = True
        if a == 0:
            i = restart_from[i]
            if i < 0:
                return keep
            a = int(np.argmax(score[i]))
        else:
            i, a = i - a, back[i, a]


def _all_plausible(t: np.ndarray, xy: np.ndarray, cfg: CleanConfig) -> bool:
    dt = np.diff(t)
    if (np.linalg.norm(np.diff(xy, axis=0), axis=1) > cfg.max_speed * dt).any():
        return False
    dt1, dt2 = dt[:-1], dt[1:]
    chord = xy[:-2] + (xy[2:] - xy[:-2]) * (dt1 / (dt1 + dt2))[:, None]
    off = np.linalg.norm(xy[1:-1] - chord, axis=1)
    return bool((off <= 0.5 * cfg.max_accel * dt1 * dt2 + cfg.jitter).all())


def _fillable(t: np.ndarray, keep: np.ndarray, max_gap_s: float) -> np.ndarray:
    """Dropped frames whose good neighbours on both sides are close enough in time."""
    fill = np.zeros(len(t), dtype=bool)
    good = np.flatnonzero(keep)
    for a, b in zip(good[:-1], good[1:]):
        # The tolerance keeps rounded timestamps from shortening the limit by a frame.
        if b - a > 1 and t[b] - t[a] <= max_gap_s + 1e-3:
            fill[a + 1 : b] = True
    return fill


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    idx = np.flatnonzero(mask)
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []


def _one_euro(t: np.ndarray, x: np.ndarray, cfg: CleanConfig) -> np.ndarray:
    """One Euro filter run in both directions and averaged.

    The usual one-way filter always trails the motion. The whole clip is on disk,
    so the backward pass cancels that lag.
    """
    forward = _one_euro_pass(t, x, cfg)
    backward = _one_euro_pass(-t[::-1], x[::-1], cfg)[::-1]
    return (forward + backward) / 2


def _one_euro_pass(t: np.ndarray, x: np.ndarray, cfg: CleanConfig) -> np.ndarray:
    def alpha(cutoff: float, dt: float) -> float:
        r = 2 * np.pi * cutoff * dt
        return r / (r + 1)

    out = x.copy()
    speed = 0.0
    for i in range(1, len(x)):
        dt = t[i] - t[i - 1]
        speed += alpha(cfg.d_cutoff, dt) * ((x[i] - x[i - 1]) / dt - speed)
        out[i] = out[i - 1] + alpha(cfg.min_cutoff + cfg.beta * abs(speed), dt) * (x[i] - out[i - 1])
    return out
