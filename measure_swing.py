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

from body_faults import BodyConfig, finish_frame, follow, measure_body
from camera import Shift, camera_shift
from export import load_landmarks
from head import HeadMatch, follow_head
from metrics import HIPS, SHOULDERS, Angles, MetricConfig, angles, measure
from video_io import VideoReader
from view import IN_WORDS, find_view, gate

NOTES = [
    "Turn, X-factor and separation use the model's guess at depth from one camera. Use them to compare "
    "one golfer's swings filmed the same way, not as absolute degrees.",
    "value_range covers uncertainty in the event frames only, not error in the pose itself.",
    "Movement is corrected for camera drift. Hip movement rests on a landmark that a different "
    "tracking mode placed about 4% of torso length away on the first test clip, so treat smaller values as none.",
    "Spine tilt assumes the camera was level and looking down the target line.",
    "Stance width and sway are only measured from face-on, and forward bend, knee flex and movement towards the "
    "ball only from down the line. Their ranges are rough until checked on more swings.",
]
SHOULDER_COLOR, HIP_COLOR, SPINE_COLOR, REFERENCE_COLOR = (0, 200, 255), (255, 120, 255), (80, 255, 80), (190, 190, 190)
HEAD_COLOR = (255, 200, 60)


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
    images, camera, head = load_frames(args.video, poses, events, meta)
    metrics, a = measure(poses, events, meta["width"], meta["height"], cfg, camera, head)
    view = find_view(poses, next((e for e in events if e["name"] == "address"), None), meta["width"], meta["height"])
    gate(metrics, view)
    body_cfg = BodyConfig()
    track = follow(args.video, poses, events, meta["width"], meta["height"], body_cfg)
    metrics += measure_body(poses, events, track, view, body_cfg)
    finish = finish_frame(poses, events, body_cfg)
    out_path = Path(f"{base}_metrics.json")
    out_path.write_text(json.dumps({"source": meta["source"], "notes": NOTES, "config": asdict(cfg),
                                    "body_config": asdict(body_cfg), "view": asdict(view),
                                    "finish": None if finish is None else
                                    {"frame": finish, "timestamp_ms": poses[finish].timestamp_ms},
                                    "camera_drift_px": drift_at(events, camera),
                                    "metrics": [asdict(m) for m in metrics]}, indent=2, allow_nan=False))

    print(f"{meta['source']}\ncamera view: {IN_WORDS[view.name]}\n")
    for m in metrics:
        if m.value is None:
            print(f"{m.name:<24} {'-':>7}  {m.status.upper()}")
        else:
            unit = ": 1" if m.unit == "ratio" else m.unit
            low, high = m.value_range
            where = ", ".join(f"{k} {v['frame']}" for k, v in m.measured_at.items())
            print(f"{m.name:<24} {m.value:7.1f} {unit:<7} ({low:.1f} to {high:.1f})  {m.status.upper():<14} {where}")
        for r in m.reasons:
            print(f"{'':24}   - {r}")
    print()
    for n in NOTES:
        print(f"* {n}")
    print(f"\nmetrics: {out_path}")
    if not args.no_frames and a is not None:
        frames_path = Path(f"{base}_metrics.jpg")
        write_key_frames(frames_path, images, poses, events, a, camera)
        print(f"frames:  {frames_path}")


def load_frames(video: Path, poses, events: list[dict], meta: dict) -> tuple[
        dict[int, np.ndarray], dict[int, Shift], dict[int, HeadMatch]]:
    """The event frames, plus the camera drift and head position at every plausible
    address and impact frame."""
    ev = {e["name"]: e for e in events if e["frame"] is not None}
    a = angles(poses, ev, meta["width"], meta["height"])
    if a is None:
        return {}, {}, {}
    drift_frames = {i for n in ("address", "impact") if n in ev
                    for i in range(ev[n]["frame_range"][0], ev[n]["frame_range"][1] + 1)}
    wanted = drift_frames | {e["frame"] for e in ev.values()}
    images = {}
    reader = VideoReader(video)
    for frame in reader:
        if frame.index in wanted:
            images[frame.index] = frame.image
        if frame.index >= max(wanted):
            break
    reader.close()
    if set(images) != wanted:
        raise SystemExit("The video is shorter than the landmark file. Is it the same video?")
    address = ev["address"]["frame"]
    camera = camera_shift(images, poses, address, a.torso_px)
    return images, camera, follow_head(images, address, a.head_xy[address], a.torso_px, a.ball_side, camera)


def drift_at(events: list[dict], camera: dict[int, Shift]) -> dict:
    return {e["name"]: {"x": round(float(s.xy[0]), 1), "y": round(float(s.xy[1]), 1), "ground_points": s.points}
            for e in events if (s := camera.get(e["frame"]))}


def write_key_frames(path: Path, frames: dict[int, np.ndarray], poses, events: list[dict], a: Angles,
                     camera: dict[int, Shift]) -> None:
    wanted = {e["frame"]: e["name"] for e in events if e["frame"] is not None and poses[e["frame"]].detected}
    address = next(e["frame"] for e in events if e["name"] == "address")
    images = [_annotate(frames[i], poses[i], i, wanted[i], address, a, camera[i]) for i in sorted(wanted)]
    cv2.imwrite(str(path), np.hstack(images))


def _annotate(image: np.ndarray, pose, i: int, name: str, address: int, a: Angles,
              drift: Shift) -> np.ndarray:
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

    # Where the hips and head were at address, moved along with the camera (hollow),
    # against where they are now (filled).
    for xy, color in ((a.hip_xy, HIP_COLOR), (a.head_xy, HEAD_COLOR)):
        then, now = (tuple(np.round(p).astype(int).tolist()) for p in (xy[address] + drift.xy, xy[i]))
        if i != address:
            cv2.line(image, then, now, color, 2 * unit, cv2.LINE_AA)
            cv2.circle(image, then, 7 * unit, color, 2 * unit, cv2.LINE_AA)
        cv2.circle(image, now, 5 * unit, color, -1, cv2.LINE_AA)

    shoulder, hip = (float(s[i] - s[address]) for s in (a.shoulder_turn, a.hip_turn))
    rows = [(f"{name.upper()}  frame {i}", (255, 255, 255)),
            (f"spine {a.spine_2d[i]:.0f}" + ("" if i == address else f" ({a.spine_2d[i] - a.spine_2d[address]:+.0f})"), SPINE_COLOR)]
    if i != address:
        rows += [(f"shoulders {shoulder:+.0f}", SHOULDER_COLOR), (f"hips {hip:+.0f}", HIP_COLOR),
                 (f"separation {shoulder - hip:+.0f}", (255, 255, 255))]
    if name == "impact":
        moved = [(xy[i] - xy[address] - drift.xy) / a.torso_px * 100 for xy in (a.hip_xy, a.head_xy)]
        rows += [(f"hips to ball {a.ball_side * moved[0][0]:+.0f}%", HIP_COLOR),
                 (f"head to ball {a.ball_side * moved[1][0]:+.0f}%", HEAD_COLOR),
                 (f"head up {-moved[1][1]:+.0f}%", HEAD_COLOR)]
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
