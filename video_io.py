"""Video reading, skeleton drawing, and overlay writing."""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from mediapipe.tasks.python import vision

CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]

# BGR. Left/right are the golfer's own left/right, so side swaps are easy to spot.
LEFT_COLOR = (255, 160, 0)
RIGHT_COLOR = (0, 90, 255)
CENTER_COLOR = (240, 240, 240)
LOW_VIS_COLOR = (0, 255, 255)
INTERPOLATED_COLOR = (255, 0, 255)
UNRESOLVED_COLOR = (0, 0, 255)
LOW_VISIBILITY = 0.5


@dataclass
class Frame:
    index: int
    timestamp_ms: float
    image: np.ndarray  # BGR, already rotated upright


class VideoReader:
    """Iterates frames in order, with the timestamps stored in the file.

    Phone video is often variable frame rate, so index / fps is not a safe
    substitute for the real timestamp.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Video not found: {self.path}")
        self.fps = self._measure_fps()
        self._cap = self._open()
        # Container estimate; only good enough for progress display.
        self.approx_frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {self.path}")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        return cap

    def _measure_fps(self, sample: int = 60) -> float:
        """Frame rate from the median gap between the first timestamps.

        The rate in the file header is wrong for clips trimmed on the phone.
        """
        cap = self._open()
        times = []
        while len(times) < sample and cap.grab():
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        header_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        gap = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
        fps = 1000.0 / gap if gap > 0 else header_fps
        if not fps > 0:
            raise ValueError(f"Video has no usable frame rate: {self.path}")
        return round(fps, 3)

    def __iter__(self) -> Iterator[Frame]:
        index = 0
        while True:
            ok, image = self._cap.read()
            if not ok:
                return
            # Read after read(): this is the timestamp of the frame just decoded.
            yield Frame(index, self._cap.get(cv2.CAP_PROP_POS_MSEC), image)
            index += 1

    def close(self) -> None:
        self._cap.release()


class VideoWriter:
    """Writes one output frame per input frame, at a constant frame rate."""

    def __init__(self, path: str | Path, fps: float, width: int, height: int):
        self._writer = cv2.VideoWriter(
            str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Could not open video for writing: {path}")

    def write(self, image: np.ndarray) -> None:
        self._writer.write(image)

    def close(self) -> None:
        self._writer.release()


def _side_color(i: int) -> tuple[int, int, int]:
    # MediaPipe: 0 is the nose, then odd = left and even = right from index 7 on;
    # 1-3 are the left eye, 4-6 the right eye, 9 / 10 the mouth corners.
    if i == 0:
        return CENTER_COLOR
    if i <= 6:
        return LEFT_COLOR if i <= 3 else RIGHT_COLOR
    return LEFT_COLOR if i % 2 else RIGHT_COLOR


def draw_overlay(frame: Frame, pose, status=None, hand_trust: float | None = None) -> np.ndarray:
    """Return a copy of the frame with skeleton and frame label drawn on it.

    Landmarks the model itself is unsure about are drawn as hollow yellow
    circles rather than hidden, so weak tracking is visible in review.

    For cleaned data, pass the frame's per-landmark status and hand trust:
    interpolated points get a magenta ring, unresolved ones a red cross.
    """
    out = frame.image.copy()
    h, w = out.shape[:2]
    unit = max(1, round(min(h, w) / 540))

    if pose.detected:
        pts = [(int(round(x * w)), int(round(y * h))) for x, y, _ in pose.image]
        for a, b in CONNECTIONS:
            ca, cb = _side_color(a), _side_color(b)
            color = ca if ca == cb else CENTER_COLOR
            cv2.line(out, pts[a], pts[b], color, 2 * unit, cv2.LINE_AA)
        for i, p in enumerate(pts):
            if pose.visibility[i] < LOW_VISIBILITY:
                cv2.circle(out, p, 5 * unit, LOW_VIS_COLOR, unit, cv2.LINE_AA)
            else:
                cv2.circle(out, p, 3 * unit, _side_color(i), -1, cv2.LINE_AA)
            if status is not None and status[i] == "interpolated":
                cv2.circle(out, p, 7 * unit, INTERPOLATED_COLOR, unit, cv2.LINE_AA)
            elif status is not None and status[i] == "unresolved":
                cv2.drawMarker(out, p, UNRESOLVED_COLOR, cv2.MARKER_TILTED_CROSS, 14 * unit, 2 * unit, cv2.LINE_AA)

    label = f"frame {frame.index}  {frame.timestamp_ms / 1000:.3f}s"
    if not pose.detected:
        label += "  NO POSE"
    if hand_trust is not None:
        label += f"  hands {hand_trust:.2f}"
    org = (10 * unit, 28 * unit)
    for color, thickness in (((0, 0, 0), 5 * unit), ((255, 255, 255), 2 * unit)):
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * unit, color, thickness, cv2.LINE_AA)
    return out
