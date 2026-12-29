"""Measure how far the camera itself drifted, so it is not mistaken for body movement.

Follows texture on the ground around the golfer's feet. The ground there is as far
from the camera as the golfer; if a handheld phone shifts sideways, nearer and
farther things move by different amounts, so trees would give the wrong answer.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from pose import LANDMARK_NAMES, FramePose

FEET = [LANDMARK_NAMES.index(f"{side}_{part}") for side in ("left", "right") for part in ("heel", "foot_index")]


@dataclass(frozen=True)
class CameraConfig:
    # Strip of ground used, torso lengths above the higher foot and below the lower.
    above_feet: float = 0.2
    below_feet: float = 0.6
    # Margin around the golfer's landmarks that is ignored, torso lengths. Has to
    # cover clothes and shoes, which reach outside the landmarks.
    body_margin: float = 0.35
    # A point must return to within this many pixels when followed back again.
    max_return_error: float = 1.0


@dataclass
class Shift:
    xy: np.ndarray   # pixels moved since the reference frame
    points: int      # ground points it rests on
    spread: float    # typical disagreement between those points, pixels


def camera_shift(images: dict[int, np.ndarray], poses: list[FramePose], reference: int, torso_px: float,
                 cfg: CameraConfig = CameraConfig()) -> dict[int, Shift]:
    """Shift of every given frame relative to the reference frame."""
    gray = {i: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for i, im in images.items()}
    h, w = gray[reference].shape
    start = _ground_points(gray[reference], poses, list(images), reference, torso_px, w, h, cfg)
    out = {}
    for i, image in gray.items():
        if start is None:
            out[i] = Shift(np.zeros(2), 0, 0.0)
            continue
        window = dict(winSize=(31, 31), maxLevel=4)
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray[reference], image, start, None, **window)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(image, gray[reference], moved, None, **window)
        error = np.linalg.norm((back - start).reshape(-1, 2), axis=1)
        good = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (error <= cfg.max_return_error)
        if not good.any():
            out[i] = Shift(np.zeros(2), 0, 0.0)
            continue
        d = (moved - start).reshape(-1, 2)[good]
        middle = np.median(d, axis=0)  # the median ignores a rolling ball or the club
        out[i] = Shift(middle, int(good.sum()), float(np.median(np.linalg.norm(d - middle, axis=1))))
    return out


def _ground_points(gray, poses, frames, reference, torso_px, w, h, cfg):
    feet = poses[reference].image[FEET, 1] * h
    top = int(np.clip(feet.min() - cfg.above_feet * torso_px, 0, h))
    bottom = int(np.clip(feet.max() + cfg.below_feet * torso_px, 0, h))
    mask = np.zeros((h, w), np.uint8)
    mask[top:bottom] = 255
    for i in frames:
        if poses[i].detected:
            p = poses[i].image[:, :2] * [w, h]
            a = np.maximum(p.min(axis=0) - cfg.body_margin * torso_px, 0).astype(int)
            b = np.maximum(p.max(axis=0) + cfg.body_margin * torso_px, 0).astype(int)
            mask[a[1] : b[1], a[0] : b[0]] = 0
    return cv2.goodFeaturesToTrack(gray, 500, 0.01, 10, mask=mask)
