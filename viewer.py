"""Frame-stepping viewer for an overlay video.

    python viewer.py output/myswing_overlay.mp4

Right / d: next     Left / a: previous     w / s: forward / back 10
space: play/pause   e: export this frame as PNG     q / Esc: quit
"""
import argparse
from pathlib import Path

import cv2

from video_io import VideoReader

MAX_VIEW_HEIGHT = 1000
# waitKeyEx arrow codes: macOS, GTK, Windows
LEFT_KEYS = {63234, 65361, 2424832, ord("a")}
RIGHT_KEYS = {63235, 65363, 2555904, ord("d")}


def view(path: Path) -> None:
    # Decode once and hold compressed frames, so stepping backwards is exact
    # and immediate instead of relying on video seeking.
    reader = VideoReader(path)
    frames = [cv2.imencode(".jpg", f.image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1] for f in reader]
    reader.close()
    if not frames:
        raise SystemExit(f"No frames in {path}")

    print(__doc__)
    window = path.name
    i, playing = 0, False
    while True:
        full = cv2.imdecode(frames[i], cv2.IMREAD_COLOR)
        scale = min(1.0, MAX_VIEW_HEIGHT / full.shape[0])
        cv2.imshow(window, cv2.resize(full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        key = cv2.waitKeyEx(15 if playing else 50)
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), 27):
            break
        step = 0
        if key in RIGHT_KEYS:
            step, playing = 1, False
        elif key in LEFT_KEYS:
            step, playing = -1, False
        elif key == ord("w"):
            step, playing = 10, False
        elif key == ord("s"):
            step, playing = -10, False
        elif key == ord(" "):
            playing = not playing
        elif key == ord("e"):
            out = path.with_name(f"{path.stem}_frame{i:05d}.png")
            cv2.imwrite(str(out), full)
            print(f"Saved {out}")
        elif playing:
            step = 1
        i = min(max(i + step, 0), len(frames) - 1)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step through an overlay video frame by frame.")
    parser.add_argument("video", type=Path)
    view(parser.parse_args().video)
