"""Golf swing analyzer, phase 3: measure the swing at its event frames.

    python measure_swing.py --video myswing.mp4

Reads what main.py and detect_events.py saved for that video.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from export import load_landmarks
from metrics import HIPS, SHOULDERS, Angles, MetricConfig, measure
from video_io import VideoReader

NOTES = [
    "Turn, X-factor and separation use the model's guess at depth from one camera. Use them to compare "
    "one golfer's swings filmed the same way, not as absolute degrees.",
    "value_range covers uncertainty in the event frames only, not error in the pose itself.",
    "Spine tilt assumes the camera was level and looking down the target line.",
]
SHOULDER_COLOR, HIP_COLOR, SPINE_COLOR, REFERENCE_COLOR = (0, 200, 255), (255, 120, 255), (80, 255, 80), (190, 190, 190)


def main() -> None:
    p = argparse.ArgumentParser(description="Measure a swing already processed by main.py and detect_events.py.")
    p.add_argument("--video", type=Path, required=True, help="the same video given to main.py")
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "output", help="folder with earlier results")
    p.add_argument("--no-frames", action="store_true", help="skip the annotated key frames")
    args = p.parse_args()

    base = args.output / args.video.stem
    clean_path, events_path = Path(f"{base}_clean_landmarks.json"), Path(f"{base}_events.json")
    for path, script in ((clean_path, "main.py"), (events_path, "detect_events.py")):
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Run {script} on this video first.")
    meta, poses = load_landmarks(clean_path)
    events = json.loads(events_path.read_text())["events"]
    for e in events:
        if e["frame"] is not None and (e["frame"] >= len(poses) or poses[e["frame"]].timestamp_ms != e["timestamp_ms"]):
            raise SystemExit("Events and landmarks are from different runs. Run detect_events.py again.")

    cfg = MetricConfig()
    metrics, angles = measure(poses, events, meta["width"], meta["height"], cfg)
    out_path = Path(f"{base}_metrics.json")
    out_path.write_text(json.dumps({"source": meta["source"], "notes": NOTES, "config": asdict(cfg),
                                    "metrics": [asdict(m) for m in metrics]}, indent=2, allow_nan=False))

    print(f"{meta['source']}\n")
    for m in metrics:
        if m.value is None:
            print(f"{m.name:<20} {'-':>7}  {m.status.upper()}")
        else:
            unit = "deg" if m.unit == "deg" else ": 1"
            low, high = m.value_range
            where = ", ".join(f"{k} {v['frame']}" for k, v in m.measured_at.items())
            print(f"{m.name:<20} {m.value:7.1f} {unit}  ({low:.1f} to {high:.1f})  {m.status.upper():<14} {where}")
        for r in m.reasons:
            print(f"{'':20}   - {r}")
    print()
    for n in NOTES:
        print(f"* {n}")
    print(f"\nmetrics: {out_path}")
    if not args.no_frames and angles is not None:
        frames_path = Path(f"{base}_metrics.jpg")
        write_key_frames(args.video, frames_path, poses, events, angles)
        print(f"frames:  {frames_path}")


def write_key_frames(video: Path, path: Path, poses, events: list[dict], angles: Angles) -> None:
    wanted = {e["frame"]: e["name"] for e in events if e["frame"] is not None and poses[e["frame"]].detected}
    address = next(e["frame"] for e in events if e["name"] == "address")
    images = []
    reader = VideoReader(video)
    for frame in reader:
        if frame.index in wanted:
            images.append(_annotate(frame.image, poses[frame.index], frame.index, wanted[frame.index], address, angles))
        if frame.index >= max(wanted):
            break
    reader.close()
    cv2.imwrite(str(path), np.hstack(images))


def _annotate(image: np.ndarray, pose, i: int, name: str, address: int, a: Angles) -> np.ndarray:
    h, w = image.shape[:2]
    unit = max(1, round(min(h, w) / 540))
    points = pose.image[:, :2] * [w, h]
    shoulders, hips = points[SHOULDERS], points[HIPS]
    neck, pelvis = shoulders.mean(axis=0), hips.mean(axis=0)

    def line(p, q, color, thickness=3):
        cv2.line(image, tuple(np.round(p).astype(int).tolist()), tuple(np.round(q).astype(int).tolist()),
                 color, thickness * unit, cv2.LINE_AA)

    # The vertical that spine tilt is measured from, and the spine at address, both
    # drawn from the current mid-hip.
    length = float(np.linalg.norm(neck - pelvis))
    line(pelvis, pelvis - [0, length * 1.15], REFERENCE_COLOR, 1)
    lean = np.sign(neck[0] - pelvis[0]) * (np.sign(a.spine_2d[i]) or 1)
    if i != address:
        was = np.radians(a.spine_2d[address])
        line(pelvis, pelvis + length * 1.15 * np.array([lean * np.sin(was), -np.cos(was)]), SPINE_COLOR, 1)
    line(pelvis, neck, SPINE_COLOR)
    line(*shoulders, SHOULDER_COLOR)
    line(*hips, HIP_COLOR)

    shoulder, hip = (float(s[i] - s[address]) for s in (a.shoulder_turn, a.hip_turn))
    rows = [(f"{name.upper()}  frame {i}", (255, 255, 255)),
            (f"spine {a.spine_2d[i]:.0f}" + ("" if i == address else f" ({a.spine_2d[i] - a.spine_2d[address]:+.0f})"), SPINE_COLOR)]
    if i != address:
        rows += [(f"shoulders {shoulder:+.0f}", SHOULDER_COLOR), (f"hips {hip:+.0f}", HIP_COLOR),
                 (f"separation {shoulder - hip:+.0f}", (255, 255, 255))]
    cv2.rectangle(image, (0, 0), (330 * unit, (16 + 32 * len(rows)) * unit), (30, 30, 30), -1)
    for k, (text, color) in enumerate(rows):
        cv2.putText(image, text, (10 * unit, (32 + 32 * k) * unit), cv2.FONT_HERSHEY_SIMPLEX, 0.85 * unit, color,
                    2 * unit, cv2.LINE_AA)
    _draw_from_above(image, unit, pose.world)
    return image


def _draw_from_above(image: np.ndarray, unit: int, world: np.ndarray) -> None:
    """Inset with the model's shoulder and hip lines seen from above. Turn towards or
    away from the camera is invisible in the picture, so this is what was measured."""
    h, w = image.shape[:2]
    size = 170 * unit
    x0, y0 = w - size - 10 * unit, h - size - 10 * unit
    center = np.array([x0 + size / 2, y0 + size / 2 + 8 * unit])
    cv2.rectangle(image, (x0, y0), (x0 + size, y0 + size), (30, 30, 30), -1)
    cv2.putText(image, "from above (model)", (x0 + 6 * unit, y0 + 16 * unit), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * unit,
                (255, 255, 255), unit, cv2.LINE_AA)
    # World x is image right and z points away from the camera, so away is up here.
    for joints, color in ((HIPS, HIP_COLOR), (SHOULDERS, SHOULDER_COLOR)):
        ends = world[joints][:, [0, 2]]
        ends = (ends - ends.mean(axis=0)) * [1, -1] * size * 2.2 + center
        p, q = (tuple(np.round(e).astype(int).tolist()) for e in ends)
        cv2.line(image, p, q, color, 3 * unit, cv2.LINE_AA)
        cv2.circle(image, q, 6 * unit, color, -1, cv2.LINE_AA)  # dot marks the right joint


if __name__ == "__main__":
    main()
