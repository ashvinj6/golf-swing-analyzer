"""Golf swing analyzer, phase 1: track the body, clean the tracks, draw and save them.

    python main.py --video myswing.mp4
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from clean import INTERPOLATED, MISSING, UNRESOLVED, CleanConfig, CleanResult, clean
from export import save_landmarks, save_quality
from pose import LANDMARK_NAMES, PoseTracker
from video_io import VideoReader, VideoWriter, draw_overlay


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track a golf swing and export pose landmarks.")
    p.add_argument("--video", type=Path, required=True, help="input swing video")
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "output", help="output folder")
    p.add_argument("--mode", choices=["video", "image"], default="video",
                   help="video: track and smooth across frames (default); image: each frame on its own")
    p.add_argument("--stills", type=int, default=24, help="evenly spaced overlay stills to save (0 for none)")
    p.add_argument("--no-clean-overlay", action="store_true", help="skip the overlay video of the cleaned landmarks")
    p.add_argument("--view", action="store_true", help="open the frame-stepping viewer when done")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    reader = VideoReader(args.video)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem + ("" if args.mode == "video" else f"_{args.mode}")
    overlay_path = args.output / f"{stem}_overlay.mp4"
    landmarks_path = args.output / f"{stem}_landmarks.json"

    tracker = PoseTracker(args.mode)
    writer = None
    poses = []
    width = height = 0
    try:
        for frame in reader:
            if writer is None:
                height, width = frame.image.shape[:2]
                writer = VideoWriter(overlay_path, reader.fps, width, height)
            pose = tracker.process(frame)
            poses.append(pose)
            writer.write(draw_overlay(frame, pose))
            if frame.index % 25 == 0:
                print(f"\rframe {frame.index} / ~{reader.approx_frame_count}", end="", flush=True)
    finally:
        print()
        tracker.close()
        reader.close()
        if writer is not None:
            writer.close()
    if not poses:
        raise SystemExit(f"No frames could be read from {args.video}")

    times = np.array([p.timestamp_ms for p in poses])
    gaps = np.diff(times)
    meta = {
        "source": args.video.name,
        "width": width,
        "height": height,
        "fps": reader.fps,
        "frame_count": len(poses),
        "pose_mode": args.mode,
        "model": "pose_landmarker_heavy",
    }
    save_landmarks(landmarks_path, meta, poses)

    cfg = CleanConfig()
    result = clean(poses, width, height, cfg)
    clean_path = args.output / f"{stem}_clean_landmarks.json"
    quality_path = args.output / f"{stem}_quality.json"
    save_landmarks(clean_path, {**meta, "cleaned": True}, result.poses)
    save_quality(quality_path, result, cfg)
    clean_overlay_path = None
    if not args.no_clean_overlay:
        clean_overlay_path = args.output / f"{stem}_clean_overlay.mp4"
        write_clean_overlay(args.video, clean_overlay_path, result)

    if args.stills > 0:
        save_stills(overlay_path, args.output / f"{stem}_frames", len(poses), args.stills)

    missed = [p.index for p in poses if not p.detected]
    print(f"{len(poses)} frames, {width}x{height}, {reader.fps:.2f} fps, {times[-1] / 1000:.2f} s")
    if len(gaps):
        print(f"frame gap: median {np.median(gaps):.2f} ms, min {gaps.min():.2f}, max {gaps.max():.2f}")
        if gaps.min() <= 0:
            print("WARNING: timestamps are not strictly increasing; do not trust timing from this file")
    print(f"no pose in {len(missed)} frames" + (f": {missed[:20]}{' ...' if len(missed) > 20 else ''}" if missed else ""))
    report_cleaning(result)
    print(f"raw overlay:       {overlay_path}\nraw landmarks:     {landmarks_path}")
    print(f"cleaned landmarks: {clean_path}\nquality scores:    {quality_path}")
    if clean_overlay_path:
        print(f"cleaned overlay:   {clean_overlay_path}")

    if args.view:
        from viewer import view
        view(clean_overlay_path or overlay_path)


def write_clean_overlay(video: Path, path: Path, result: CleanResult) -> None:
    reader = VideoReader(video)
    writer = None
    try:
        for frame in reader:
            if writer is None:
                height, width = frame.image.shape[:2]
                writer = VideoWriter(path, reader.fps, width, height)
            i = frame.index
            writer.write(draw_overlay(frame, result.poses[i], result.status[i], result.hands[i]))
    finally:
        reader.close()
        if writer is not None:
            writer.close()


def report_cleaning(result: CleanResult) -> None:
    status, rejected = result.status, result.rejected
    print(
        f"cleaning: {rejected.sum()} of {rejected.size} landmark positions rejected, "
        f"{(status == INTERPOLATED).sum()} filled, "
        f"{np.isin(status, [UNRESOLVED, MISSING]).sum()} left unfilled"
    )
    print(
        f"  impossible motion: {(rejected & ~result.apart).sum()}, hands too far apart: {result.apart.sum()} "
        f"(frames {np.flatnonzero(result.apart.any(axis=1)).tolist()})"
    )
    for k in np.flatnonzero(rejected.any(axis=0)):
        print(f"  {LANDMARK_NAMES[k]:<14} rejected in frames {np.flatnonzero(rejected[:, k]).tolist()}")


def save_stills(overlay_path: Path, folder: Path, frame_count: int, count: int) -> None:
    folder.mkdir(exist_ok=True)
    for old in folder.glob("frame_*.jpg"):
        old.unlink()
    wanted = set(np.linspace(0, frame_count - 1, min(count, frame_count)).round().astype(int).tolist())
    reader = VideoReader(overlay_path)
    for frame in reader:
        if frame.index in wanted:
            cv2.imwrite(str(folder / f"frame_{frame.index:05d}.jpg"), frame.image)
    reader.close()


if __name__ == "__main__":
    main()
