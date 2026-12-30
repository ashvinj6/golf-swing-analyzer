"""Golf swing analyzer, phase 2: find address, top and impact.

    python detect_events.py --video myswing.mp4

Reads the cleaned landmarks and quality file that main.py saved for that video.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from ball import BallConfig, BallResult, confirm_impact, find_impact
from events import Event, EventConfig, detect_events
from export import load_landmarks, load_quality
from video_io import VideoReader, VideoWriter, draw_overlay

COLORS = {"address": (80, 220, 80), "top": (0, 200, 255), "impact": (80, 80, 255)}  # BGR


def main() -> None:
    p = argparse.ArgumentParser(description="Detect swing events in a clip already processed by main.py.")
    p.add_argument("--video", type=Path, required=True, help="the same video given to main.py")
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "output", help="folder main.py wrote to")
    p.add_argument("--no-ball", action="store_true", help="find impact from the body alone")
    p.add_argument("--no-overlay", action="store_true", help="only write the events file")
    args = p.parse_args()

    base = args.output / args.video.stem
    clean_path, quality_path = Path(f"{base}_clean_landmarks.json"), Path(f"{base}_quality.json")
    for path in (clean_path, quality_path):
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Run main.py on this video first.")
    meta, poses = load_landmarks(clean_path)
    quality = load_quality(quality_path)["frames"]
    if len(quality) != len(poses):
        raise SystemExit("Landmark and quality files are from different runs. Run main.py again.")
    trust = np.array([[f["hand_trust"]["left"], f["hand_trust"]["right"]] for f in quality])

    cfg = EventConfig()
    events = detect_events(poses, trust, meta["width"], meta["height"], cfg)
    ball_cfg, ball = BallConfig(), BallResult(why_not="switched off")
    if not args.no_ball:
        ball = find_impact(args.video, poses, events, meta["width"], meta["height"], ball_cfg)
        confirm_impact(events[2], ball, poses, ball_cfg)
    events_path = Path(f"{base}_events.json")
    events_path.write_text(json.dumps(
        {"source": meta["source"], "config": asdict(cfg), "events": [asdict(e) for e in events],
         "ball": {"config": asdict(ball_cfg), **asdict(ball)}}, indent=2))

    for e in events:
        if e.frame is None:
            print(f"{e.name:<8} NOT FOUND")
        else:
            print(f"{e.name:<8} frame {e.frame:<4} {e.timestamp_ms / 1000:.3f} s  confidence {e.confidence:.2f}"
                  f"  plausible {e.frame_range[0]}-{e.frame_range[1]}")
            print(f"         cues: {', '.join(f'{k} {v}' for k, v in e.cues.items())}")
        for note in e.notes:
            print(f"         - {note}")
    print(f"events:  {events_path}")
    if not args.no_overlay:
        overlay_path, sheet_path = Path(f"{base}_events_overlay.mp4"), Path(f"{base}_events.jpg")
        write_overlay(args.video, overlay_path, sheet_path, poses, events)
        print(f"overlay: {overlay_path}\nstills:  {sheet_path}")


def write_overlay(video: Path, path: Path, sheet_path: Path, poses, events: list[Event]) -> None:
    """Overlay video with a banner on each event frame and a timeline, plus one
    image of the event frames side by side."""
    found = [e for e in events if e.frame is not None]
    reader = VideoReader(video)
    writer, stills = None, []
    try:
        for frame in reader:
            if frame.index >= len(poses):
                raise SystemExit("The video has more frames than the landmark file. Is it the same video?")
            out = draw_overlay(frame, poses[frame.index])
            if writer is None:
                writer = VideoWriter(path, reader.fps, out.shape[1], out.shape[0])
            _draw_timeline(out, frame.index, len(poses), found)
            for e in found:
                if e.frame == frame.index:
                    _draw_banner(out, e)
                    stills.append(cv2.resize(out, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
            writer.write(out)
    finally:
        reader.close()
        if writer is not None:
            writer.close()
    if stills:
        cv2.imwrite(str(sheet_path), np.hstack(stills))
    else:
        sheet_path.unlink(missing_ok=True)


def _draw_banner(image: np.ndarray, e: Event) -> None:
    h, w = image.shape[:2]
    unit = max(1, round(min(h, w) / 540))
    cv2.rectangle(image, (0, 40 * unit), (w, 90 * unit), COLORS[e.name], -1)
    cv2.putText(image, f"{e.name.upper()}  confidence {e.confidence:.2f}", (10 * unit, 74 * unit),
                cv2.FONT_HERSHEY_SIMPLEX, unit, (0, 0, 0), 2 * unit, cv2.LINE_AA)


def _draw_timeline(image: np.ndarray, index: int, count: int, events: list[Event]) -> None:
    """Bar along the bottom: a band for each event's plausible range, a tall tick at
    its chosen frame, and a white line at the current frame."""
    h, w = image.shape[:2]
    unit = max(1, round(min(h, w) / 540))
    y0, y1 = h - 24 * unit, h - 8 * unit

    def x(frame: float) -> int:
        return int(frame / count * w)

    cv2.rectangle(image, (0, y0), (w, y1), (50, 50, 50), -1)
    for e in events:
        a, b = e.frame_range
        cv2.rectangle(image, (x(a), y0 + 4 * unit), (x(b + 1), y1 - 4 * unit), COLORS[e.name], -1)
        cv2.line(image, (x(e.frame + 0.5), y0 - 6 * unit), (x(e.frame + 0.5), y1), COLORS[e.name], unit)
    cv2.line(image, (x(index + 0.5), y0), (x(index + 0.5), y1), (255, 255, 255), unit)


if __name__ == "__main__":
    main()
