"""Find the frame in which the golf ball is struck, from the picture alone.

Looks for the one ball-sized thing on the ground in front of the golfer that is there
before impact and gone after it. Other balls in the picture (a basket, a loose ball on
the mat) stay where they are, so they cannot be mistaken for it.

Impact is the last frame with the ball still on its spot: the ball leaves between that
frame and the next. Works in torso lengths and seconds, like events.py.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from camera import camera_shift
from events import Event
from metrics import angles
from pose import LANDMARK_NAMES, FramePose
from video_io import VideoReader

FEET = [LANDMARK_NAMES.index(f"{side}_{part}") for side in ("left", "right") for part in ("heel", "foot_index")]
WRISTS = [LANDMARK_NAMES.index("left_wrist"), LANDMARK_NAMES.index("right_wrist")]


@dataclass(frozen=True)
class BallConfig:
    # --- Which frames are compared, s ---
    # The ball is learned from frames between this long before the top and this long
    # before the estimated impact, when the club is nowhere near it.
    before_top_s: float = 0.2
    before_gap_s: float = 0.12
    # And its absence from frames this long after the estimated impact.
    after_from_s: float = 0.15
    after_to_s: float = 0.5
    samples: int = 11
    # The moment it leaves is looked for this far either side of the estimate.
    search_s: float = 0.12

    # --- Where to look, torso lengths ---
    # From the toes to this far beyond the hands at address, towards the ball.
    reach: float = 2.2
    toe_margin: float = 0.1
    above_feet: float = 0.5
    below_feet: float = 0.6

    # --- What counts as the ball ---
    # Diameter, torso lengths. A golf ball is about 0.08.
    min_size: float = 0.045
    max_size: float = 0.14
    max_stretch: float = 1.6     # longest side over shortest
    min_fill: float = 0.6        # share of its bounding box; a circle is 0.79
    min_contrast: float = 25     # change in color when it leaves, 0-255
    # The next best candidate must be this much weaker, or it is not clear which is the ball.
    max_rival: float = 0.6

    # --- When it leaves ---
    # Share of the ball still visible on its spot: 1 is all of it, 0 is none. In the frame
    # it is struck in, that is roughly the share of the exposure before the strike.
    present: float = 0.33
    # The median share needed over the frames before the club arrives, and the most
    # allowed once it has gone.
    min_before: float = 0.85
    max_after: float = 0.25

    # --- Combining with the estimate from the body ---
    # Both must agree to within this, s, for the ball to be believed.
    max_disagreement_s: float = 0.06
    # Impact confidence when they do. Not 1: the body can still be mistracked there.
    confidence: float = 0.9


@dataclass
class BallResult:
    frame: int | None = None                       # last frame with the ball on its spot
    xy: tuple[float, float] | None = None          # its center at the top, pixels
    diameter: float | None = None                  # pixels
    why_not: str | None = None                     # when no frame is given
    shares: dict[int, float] = field(default_factory=dict)


def find_impact(video: Path, poses: list[FramePose], events: list[Event], width: int, height: int,
                cfg: BallConfig = BallConfig()) -> BallResult:
    ev = {e.name: {"frame": e.frame} for e in events if e.frame is not None}
    if len(ev) < 3:
        return BallResult(why_not="needs address, top and impact from the body first")
    address, top, impact = (ev[n]["frame"] for n in ("address", "top", "impact"))
    t = np.array([p.timestamp_ms for p in poses]) / 1000

    def between(start: float, stop: float, count: int | None = None) -> list[int]:
        found = np.flatnonzero((t >= start) & (t <= stop) & [p.detected for p in poses])
        if count and len(found) > count:
            found = found[np.linspace(0, len(found) - 1, count).round().astype(int)]
        return found.tolist()

    before = between(max(t[top] - cfg.before_top_s, t[address]), t[impact] - cfg.before_gap_s, cfg.samples)
    after = between(t[impact] + cfg.after_from_s, t[impact] + cfg.after_to_s, cfg.samples)
    near = between(t[impact] - cfg.search_s, t[impact] + cfg.search_s)
    if len(before) < 3 or len(after) < 3:
        return BallResult(why_not="not enough video before or after impact")

    # Large video is shrunk: the ball stays big enough and memory stays small.
    scale = min(1.0, 1080 / min(width, height))
    size = np.array([round(width * scale), round(height * scale)])
    images = read_frames(video, sorted({top, *before, *after, *near}), scale, size)
    if images is None:
        return BallResult(why_not="the video is shorter than the landmark file")
    a = angles(poses, ev, *size)
    shifts = camera_shift(images, poses, top, a.torso_px)
    if min(s.points for s in shifts.values()) == 0:
        return BallResult(why_not="camera movement could not be measured")

    box = _search_box(poses, address, top, a, size, cfg)
    if box is None:
        return BallResult(why_not="the ground in front of the golfer is outside the picture")
    crops = {i: _crop(images[i], shifts[i].xy, box) for i in images}
    there, gone = (np.median([crops[i] for i in group], axis=0).astype(np.float32) for group in (before, after))
    spot, why = _find_ball(there, gone, a.torso_px, cfg)
    if spot is None:
        return BallResult(why_not=why)
    mask, center, diameter = spot
    result = BallResult(xy=tuple(np.round((center + box[0]) / scale, 1).tolist()), diameter=round(diameter / scale, 1))

    share = {i: _share(crops[i], there, gone, mask) for i in sorted({*before, *near, *after})}
    result.shares = {i: round(share[i], 2) for i in near}
    if np.median([share[i] for i in before]) < cfg.min_before or np.median([share[i] for i in after]) > cfg.max_after:
        result.why_not = "it was not steadily there before impact and gone after"
        return result
    present = [i for i in near if share[i] >= cfg.present]
    if not present or present[-1] == near[-1] or present[0] != near[0]:
        result.why_not = "it did not leave near the estimated impact"
        return result
    result.frame = present[-1]
    return result


def confirm_impact(impact: Event, ball: BallResult, poses: list[FramePose], cfg: BallConfig = BallConfig()) -> None:
    """Move impact to the ball's frame and trust it, but only if the body agrees.
    Otherwise impact is left exactly as it was, with a note."""
    if impact.frame is None:
        return
    if ball.frame is None:
        impact.notes.append(f"not checked against the ball: {ball.why_not}")
        return
    apart = abs(poses[ball.frame].timestamp_ms - poses[impact.frame].timestamp_ms) / 1000
    if apart > cfg.max_disagreement_s:
        impact.notes.append(f"the ball seems to leave at frame {ball.frame}, {apart:.2f} s away, so it was not used")
        return
    impact.notes.append(f"the ball leaves its spot right after frame {ball.frame}; the body alone gave frame "
                        f"{impact.frame} with confidence {impact.confidence:.2f}")
    impact.cues["ball_last_on_its_spot"] = ball.frame
    impact.frame, impact.timestamp_ms = ball.frame, poses[ball.frame].timestamp_ms
    # The strike is somewhere between this frame and the next.
    impact.frame_range = (ball.frame, min(ball.frame + 1, len(poses) - 1))
    impact.confidence = max(impact.confidence, cfg.confidence)


def read_frames(video: Path, wanted: list[int], scale: float, size: np.ndarray) -> dict[int, np.ndarray] | None:
    images, left = {}, set(wanted)
    reader = VideoReader(video)
    for frame in reader:
        if frame.index in left:
            left.remove(frame.index)
            images[frame.index] = (frame.image if scale == 1 else
                                   cv2.resize(frame.image, tuple(size.tolist()), interpolation=cv2.INTER_AREA))
        if not left:
            break
    reader.close()
    return None if left else images


def _search_box(poses, address: int, top: int, a, size: np.ndarray, cfg: BallConfig):
    """Ground in front of the toes, as (corner, corner) in the top frame's pixels."""
    feet = poses[top].image[FEET, :2] * size
    hands = float((poses[address].image[WRISTS, 0] * size[0]).mean())
    toes = (feet[:, 0] * a.ball_side).max() * a.ball_side + a.ball_side * cfg.toe_margin * a.torso_px
    x = sorted((toes, hands + a.ball_side * cfg.reach * a.torso_px))
    y = (feet[:, 1].min() - cfg.above_feet * a.torso_px, feet[:, 1].max() + cfg.below_feet * a.torso_px)
    low, high = (np.clip(np.array(c), 0, size).round().astype(int) for c in zip(x, y))
    return (low, high) if (high - low).min() > cfg.max_size * a.torso_px * 2 else None


def _crop(image: np.ndarray, shift: np.ndarray, box) -> np.ndarray:
    """The box, taken from where the camera has moved it to. Lightly blurred, which
    evens out texture and leftover misalignment."""
    low, high = box
    move = np.array([[1, 0, -(low[0] + shift[0])], [0, 1, -(low[1] + shift[1])]], np.float64)
    out = cv2.warpAffine(image, move, tuple((high - low).tolist()), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(out, (0, 0), 1.5)


def _find_ball(there: np.ndarray, gone: np.ndarray, torso: float, cfg: BallConfig):
    """((mask, center, diameter), None), or (None, the reason)."""
    change = np.abs(there - gone).max(axis=2)
    candidates = []
    count, labels, stats, centers = cv2.connectedComponentsWithStats((change > cfg.min_contrast).astype(np.uint8))
    for k in range(1, count):
        w, h, area = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT], stats[k, cv2.CC_STAT_AREA]
        diameter = 2 * np.sqrt(area / np.pi)
        if not cfg.min_size <= diameter / torso <= cfg.max_size:
            continue
        if max(w, h) > cfg.max_stretch * min(w, h) or area < cfg.min_fill * w * h:
            continue
        mask = labels == k
        ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3)), iterations=max(3, round(diameter / 2))).astype(bool)
        ring &= change <= cfg.min_contrast
        if not ring.any():
            continue
        # It must stand out from the ground while it is there, and not once it has gone:
        # otherwise something arrived, rather than left.
        stood_out, stands_out = (np.linalg.norm(np.median(im[mask], axis=0) - np.median(im[ring], axis=0))
                                 for im in (there, gone))
        if stood_out > 2 * stands_out:
            candidates.append((float(change[mask].mean() * np.sqrt(area)), mask, centers[k], diameter))
    if not candidates:
        return None, "no ball-sized object left the hitting area"
    candidates.sort(key=lambda c: -c[0])
    if len(candidates) > 1 and candidates[1][0] > cfg.max_rival * candidates[0][0]:
        return None, "more than one ball-sized object left the hitting area"
    return candidates[0][1:], None


def _share(crop: np.ndarray, there: np.ndarray, gone: np.ndarray, mask: np.ndarray) -> float:
    """How much of the ball is on its spot: the typical pixel, from 0 (the bare ground)
    to 1 (the ball). The median ignores a shaft crossing part of it."""
    difference = there[mask] - gone[mask]
    along = ((crop[mask] - gone[mask]) * difference).sum(axis=1) / (difference ** 2).sum(axis=1)
    return float(np.median(np.clip(along, -0.5, 1.5)))
