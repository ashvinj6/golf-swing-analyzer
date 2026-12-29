"""Save and load per-frame landmark data as JSON.

{
  "meta":   {source, width, height, fps, frame_count, pose_mode, ...},
  "landmark_names": [33 names, giving the order of every per-landmark list],
  "frames": [{"index", "timestamp_ms", "detected",
              "image": [[x, y, z] * 33] | null,
              "world": [[x, y, z] * 33] | null,
              "visibility": [v * 33] | null}, ...]
}

There is one entry per video frame, including frames where no pose was found.

The cleaned landmark file has the same format. Its companion quality file holds
{
  "config": {the CleanConfig values used},
  "landmark_names": [...],
  "frames": [{"index", "timestamp_ms",
              "hand_trust": {"left", "right", "overall"},   0-1, overall = lower
              "status": [33 of measured | interpolated | unresolved | missing],
              "rejected": [33 bools, true if the raw point failed a check],
              "hands_apart": true if a hand was dropped for being too far from the other}]
}
"""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from clean import CleanConfig, CleanResult
from pose import LANDMARK_NAMES, FramePose


def _to_list(a: np.ndarray | None) -> list | None:
    return None if a is None else np.round(a, 6).tolist()


def _to_array(v: list | None) -> np.ndarray | None:
    return None if v is None else np.array(v)


def save_landmarks(path: str | Path, meta: dict, poses: list[FramePose]) -> None:
    data = {
        "meta": meta,
        "landmark_names": LANDMARK_NAMES,
        "frames": [
            {
                "index": p.index,
                "timestamp_ms": round(p.timestamp_ms, 3),
                "detected": p.detected,
                "image": _to_list(p.image),
                "world": _to_list(p.world),
                "visibility": _to_list(p.visibility),
            }
            for p in poses
        ],
    }
    Path(path).write_text(json.dumps(data, allow_nan=False))


def save_quality(path: str | Path, result: CleanResult, cfg: CleanConfig) -> None:
    data = {
        "config": asdict(cfg),
        "landmark_names": LANDMARK_NAMES,
        "frames": [
            {
                "index": p.index,
                "timestamp_ms": round(p.timestamp_ms, 3),
                "hand_trust": {
                    "left": round(float(result.left_hand[i]), 3),
                    "right": round(float(result.right_hand[i]), 3),
                    "overall": round(float(result.hands[i]), 3),
                },
                "status": result.status[i].tolist(),
                "rejected": result.rejected[i].tolist(),
                "hands_apart": bool(result.apart[i].any()),
            }
            for i, p in enumerate(result.poses)
        ],
    }
    Path(path).write_text(json.dumps(data, allow_nan=False))


def load_quality(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def load_landmarks(path: str | Path) -> tuple[dict, list[FramePose]]:
    data = json.loads(Path(path).read_text())
    if data["landmark_names"] != LANDMARK_NAMES:
        raise ValueError(f"Unexpected landmark order in {path}")
    poses = [
        FramePose(
            f["index"],
            f["timestamp_ms"],
            _to_array(f["image"]),
            _to_array(f["world"]),
            _to_array(f["visibility"]),
        )
        for f in data["frames"]
    ]
    return data["meta"], poses
