"""MediaPipe Pose Landmarker (heavy model) wrapper."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

MODEL_PATH = Path(__file__).parent / "models" / "pose_landmarker_heavy.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)
LANDMARK_NAMES = [p.name.lower() for p in vision.PoseLandmark]
NUM_LANDMARKS = len(LANDMARK_NAMES)


@dataclass
class FramePose:
    """Pose for one frame. The arrays are None when nothing was detected.

    image:      (33, 3) x, y as fractions of frame width / height (may fall
                outside 0-1), and z, a rough depth relative to the hips.
    world:      (33, 3) metres, origin at the hip midpoint. A model estimate,
                not a measurement.
    visibility: (33,)   0-1 confidence that the landmark is visible.
    """

    index: int
    timestamp_ms: float
    image: np.ndarray | None = None
    world: np.ndarray | None = None
    visibility: np.ndarray | None = None

    @property
    def detected(self) -> bool:
        return self.image is not None


class PoseTracker:
    """Runs the landmarker on frames given in order.

    mode "video": follows the body from frame to frame and smooths over time.
    mode "image": treats every frame independently. Jittery, but has no
                  smoothing lag, so it is a useful comparison in the downswing.
    """

    def __init__(self, mode: str = "video", min_confidence: float = 0.5):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Pose model missing. Download it with:\n  curl -fL --create-dirs -o '{MODEL_PATH}' {MODEL_URL}"
            )
        self._video = mode == "video"
        self._last_ms = -1
        self._landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO if self._video else vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=min_confidence,
                min_pose_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        )

    def process(self, frame) -> FramePose:
        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._video:
            # MediaPipe needs strictly increasing integer milliseconds. The exact
            # timestamp is still what gets stored.
            self._last_ms = max(self._last_ms + 1, round(frame.timestamp_ms))
            result = self._landmarker.detect_for_video(image, self._last_ms)
        else:
            result = self._landmarker.detect(image)

        pose = FramePose(frame.index, frame.timestamp_ms)
        if result.pose_landmarks:
            lms, world = result.pose_landmarks[0], result.pose_world_landmarks[0]
            pose.image = np.array([(p.x, p.y, p.z) for p in lms])
            pose.world = np.array([(p.x, p.y, p.z) for p in world])
            pose.visibility = np.array([p.visibility for p in lms])
        return pose

    def close(self) -> None:
        self._landmarker.close()
