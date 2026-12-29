"""Follow the head by matching its picture, not by the pose landmarks.

Around impact the model's face landmarks slide off the face: on both test clips they
showed the head dropping 5 to 7% of torso length more than it really did. The side of
the head looks much the same at address and impact, so matching it directly is
steadier. The landmarks are only used to find the head at address.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from camera import Shift


@dataclass(frozen=True)
class HeadConfig:
    # Patch matched, measured from the midpoint of the ears, torso lengths. Covers the
    # ear and side of the face; leaves out most of the hair, which flops about.
    back: float = 0.25
    front: float = 0.2
    up: float = 0.12
    down: float = 0.2
    # How far the head may have moved, torso lengths.
    search: float = 0.35
    # Head tilts tried, degrees.
    max_tilt: int = 20
    tilt_step: int = 5
    # Blur applied first, pixels, so motion blur and grain matter less.
    blur: float = 2.0


@dataclass
class HeadMatch:
    xy: np.ndarray   # head position, pixels
    score: float     # correlation with the head at address, 1 is identical


def follow_head(images: dict[int, np.ndarray], reference: int, head_xy: np.ndarray, torso_px: float,
                ball_side: float, camera: dict[int, Shift], cfg: HeadConfig = HeadConfig()) -> dict[int, HeadMatch]:
    """Head position in each frame. Frames where the search leaves the picture are omitted."""
    gray = {i: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), cfg.blur) for i, im in images.items()}
    h, w = gray[reference].shape
    x, y = head_xy
    x0, x1 = (int(v) for v in sorted((x - ball_side * cfg.back * torso_px, x + ball_side * cfg.front * torso_px)))
    y0, y1 = int(y - cfg.up * torso_px), int(y + cfg.down * torso_px)
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return {}
    middle = ((x0 + x1) / 2, (y0 + y1) / 2)
    patches = []
    for tilt in range(-cfg.max_tilt, cfg.max_tilt + 1, cfg.tilt_step):
        turned = cv2.warpAffine(gray[reference], cv2.getRotationMatrix2D(middle, tilt, 1), (w, h))
        patches.append(turned[y0:y1, x0:x1])

    reach = int(cfg.search * torso_px)
    out = {}
    for i, image in gray.items():
        dx, dy = np.round(camera[i].xy).astype(int) if i in camera else (0, 0)
        left, top = x0 + dx - reach, y0 + dy - reach
        right, bottom = x1 + dx + reach, y1 + dy + reach
        if left < 0 or top < 0 or right > w or bottom > h:
            continue
        best = (-1.0, (0, 0))
        for patch in patches:
            _, score, _, at = cv2.minMaxLoc(cv2.matchTemplate(image[top:bottom, left:right], patch, cv2.TM_CCOEFF_NORMED))
            best = max(best, (score, at))
        score, at = best
        out[i] = HeadMatch(head_xy + [left + at[0] - x0, top + at[1] - y0], float(score))
    return out
