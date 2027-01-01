"""Golf swing analyzer, phase 5: an AI explains the measured faults and picks drills.

    python ai_swing.py --video myswing.mp4             # numbers only
    python ai_swing.py --video myswing.mp4 --frames    # also have the AI look at the frames
    python ai_swing.py --video myswing.mp4 --dry-run   # save the frames, send nothing

Reads what the earlier phases saved. Sends the measurements and the phase 4 tips to the
Gemini API (Flash-Lite), and with --frames six cropped pictures of the golfer (to the
stronger Helium). Needs a key for it.
"""
import argparse
import json
import os
import textwrap
from pathlib import Path

import cv2
import numpy as np

try:
    import httpx2
    from google import genai
    from google.genai import errors, types
except ImportError:
    raise SystemExit("The google-genai package is missing. Install requirements.txt again.")

from ai_analysis import LOOK_MODEL, NO_DRILLS_YET, WRITE_MODEL, Combined, UnusableAnswer, as_dict, combine, load_library, look, write
from camera import camera_shift
from export import load_landmarks
from metrics import angles
from video_io import VideoReader

HERE = Path(__file__).parent
# Downswing frames shown, as fractions of the way from top to impact.
DOWNSWING = (0.4, 0.65, 0.85)
# Space kept around the golfer's landmarks, torso lengths, so the club and ball show.
MARGIN_SIDE, MARGIN_UP, MARGIN_DOWN = 1.0, 0.5, 0.4
LONG_EDGE = 1400  # pixels
GRID = 12         # grid squares along the long edge
KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def main() -> None:
    p = argparse.ArgumentParser(description="Have an AI explain the faults of a swing processed by coach_swing.py.")
    p.add_argument("--video", type=Path, required=True, help="the same video given to main.py")
    p.add_argument("--output", type=Path, default=HERE / "output", help="folder with earlier results")
    p.add_argument("--drills", type=Path, default=HERE / "drills.json", help="drill library")
    p.add_argument("--frames", action="store_true",
                   help="also send six frames, and compare what the AI sees with the measurements")
    p.add_argument("--dry-run", action="store_true", help="save the frames that would be sent, and send nothing")
    args = p.parse_args()

    base = args.output / args.video.stem
    paths = {n: Path(f"{base}_{n}.json") for n in ("clean_landmarks", "events", "metrics", "coaching")}
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Run analyze.py on this video first.")
    library = load_library(args.drills)
    meta, poses = load_landmarks(paths["clean_landmarks"])
    events, metrics, coaching = (json.loads(paths[n].read_text()) for n in ("events", "metrics", "coaching"))
    ev = {e["name"]: e for e in events["events"]}
    for e in ev.values():
        if e["frame"] is None:
            raise SystemExit(f"{e['name'].capitalize()} was not found in this video, so there is nothing to compare.")
    for m in metrics["metrics"]:
        for name, at in m["measured_at"].items():
            if at["frame"] != ev[name]["frame"]:
                raise SystemExit("The saved results are from different runs. Run analyze.py again.")

    sheet, frames = Path(f"{base}_ai_frames.jpg"), []
    if args.frames or args.dry_run:
        frames = plain_frames(args.video, poses, ev, meta)
        cv2.imwrite(str(sheet), np.hstack([image for _, image in frames]))
    if args.dry_run:
        print(f"Nothing was sent. These are the frames that would be:\nframes: {sheet}")
        return

    jpegs = [(label, cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
             for label, image in frames]
    combined, looked, summary, replaced, usage = ask(jpegs, coaching, metrics["metrics"], library)
    out_path = Path(f"{base}_ai.json")
    out_path.write_text(json.dumps({"source": meta["source"], "frames_seen": bool(frames), "summary": summary,
                                    **as_dict(combined, library),
                                    "ai_answers": looked, "replaced_by_fixed_wording": replaced, "usage": usage},
                                   indent=2, ensure_ascii=False, allow_nan=False))
    print(report(summary, combined, library, replaced))
    left_out = [t["text"] for t in coaching["tips"] if t["rule"] in NO_DRILLS_YET]
    if left_out:
        print("\nAlso flagged by the measurements, but not given to the AI because there is no drill for it yet:")
        print("\n".join(f"  {text}" for text in left_out))
    if not frames:
        print("\nFrom the measurements only: the AI was not shown any frames.")
    print(f"\nai:      {out_path}" + (f"\nframes:  {sheet}" if frames else ""))


def ask(jpegs, coaching: dict, metrics: list[dict], library: dict):
    """One call to write the report, and one before it to look at the frames if there are
    any. Every failure is turned into one readable line."""
    load_key(HERE / ".env")
    if not any(os.environ.get(n) for n in KEY_NAMES):
        raise SystemExit("No Gemini API key found. See \"AI analysis\" in README.md.")
    # A busy model or a dropped connection is tried again; a used-up quota is not.
    retry = types.HttpRetryOptions(attempts=4, http_status_codes=[500, 502, 503, 504])
    model = LOOK_MODEL if jpegs else WRITE_MODEL  # the one being asked, for messages
    try:
        client = genai.Client(http_options=types.HttpOptions(timeout=180_000, retry_options=retry))
        looked, look_usage = look(client, jpegs) if jpegs else (None, None)
        model = WRITE_MODEL
        combined = combine(coaching, looked, library)
        summary, replaced, write_usage = write(client, combined, metrics, library, bool(jpegs))
    except errors.APIError as e:
        if e.code in (401, 403) or "api key" in (e.message or "").lower():
            raise SystemExit("The Gemini API did not accept your key, or the key may not use this model.")
        if e.code == 429:
            raise SystemExit(f"Your Gemini quota for {model} is used up for now. Try again later."
                             + (" --ai (numbers only) uses a lighter model." if model == LOOK_MODEL else ""))
        if e.code == 503:
            raise SystemExit(f"{model} is too busy right now. Try again in a few minutes.")
        raise SystemExit(f"The Gemini API returned an error ({e.code}): {(e.message or '').splitlines()[0][:200]}")
    except httpx2.TransportError:
        raise SystemExit("Could not reach the Gemini API. Check the internet connection.")
    except UnusableAnswer as e:
        raise SystemExit(f"The AI's answer could not be used: {e}.")
    return combined, looked, summary, replaced, {"look": look_usage, "write": write_usage}


def load_key(path: Path) -> None:
    """Take the Gemini key from a .env file, unless the environment already has one.
    Anything else in the file is left alone."""
    if any(os.environ.get(n) for n in KEY_NAMES) or not path.is_file():
        return
    for line in path.read_text().splitlines():
        name, equals, value = line.strip().removeprefix("export ").partition("=")
        value = value.strip().strip("\"'")
        if equals and name.strip() in KEY_NAMES and value:
            os.environ[name.strip()] = value


def plain_frames(video: Path, poses, ev: dict, meta: dict) -> list[tuple[str, np.ndarray]]:
    """The event frames and some of the downswing, all cropped to the same part of the
    scene, with a grid. Nothing measured is drawn on them: the AI's look is only worth
    comparing with the measurements if it has not seen them."""
    address, top, impact = (ev[n]["frame"] for n in ("address", "top", "impact"))
    labels = {address: "ADDRESS", top: "TOP"}
    for k, part in enumerate(DOWNSWING, 1):
        labels.setdefault(round(top + part * (impact - top)), f"DOWNSWING {k}")
    labels[impact] = "IMPACT"
    images = {}
    reader = VideoReader(video)
    for frame in reader:
        if frame.index in labels:
            images[frame.index] = frame.image
        if frame.index >= impact:
            break
    reader.close()
    if set(images) != set(labels):
        raise SystemExit("The video is shorter than the landmark file. Is it the same video?")

    size = np.array([meta["width"], meta["height"]])
    torso = angles(poses, ev, *size).torso_px
    shifts = {i: s.xy for i, s in camera_shift(images, poses, address, torso).items()}
    points = np.vstack([poses[i].image[:, :2] * size - shifts[i] for i in images if poses[i].detected])
    low = points.min(axis=0) - np.array([MARGIN_SIDE, MARGIN_UP]) * torso
    high = points.max(axis=0) + np.array([MARGIN_SIDE, MARGIN_DOWN]) * torso
    low, high = np.clip(low, 0, size), np.clip(high, 0, size)
    scale = LONG_EDGE / (high - low).max()
    out_size = tuple(np.round((high - low) * scale).astype(int).tolist())
    return [(labels[i], _grid(cv2.warpAffine(
        images[i], np.array([[scale, 0, -(low[0] + shifts[i][0]) * scale], [0, scale, -(low[1] + shifts[i][1]) * scale]]),
        out_size, flags=cv2.INTER_LINEAR), labels[i])) for i in sorted(images)]


def _grid(image: np.ndarray, label: str) -> np.ndarray:
    h, w = image.shape[:2]
    step = LONG_EDGE / GRID
    lines = image.copy()
    for k in range(1, GRID):
        at = round(k * step)
        cv2.line(lines, (at, 0), (at, h), (255, 255, 255), 1)
        cv2.line(lines, (0, at), (w, at), (255, 255, 255), 1)
    out = cv2.addWeighted(lines, 0.45, image, 0.55, 0)
    for k in range(1, GRID):
        at = round(k * step)
        for text, where in ((str(k), (at + 3, h - 8)), (str(k), (4, at - 4))):
            if where[0] < w and where[1] < h:
                _text(out, text, where, 0.6)
    _text(out, label, (10, 36), 1.1)
    return out


def _text(image, text, where, scale):
    for color, thickness in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(image, text, where, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def report(summary: str, combined: Combined, library: dict, replaced: list[str]) -> str:
    lines = []

    def add(text: str, first: str = "", rest: str = "") -> None:
        lines.extend(textwrap.wrap(text, 92, initial_indent=first, subsequent_indent=rest,
                                   break_long_words=False, break_on_hyphens=False))

    add(summary)
    lines.append("")
    for n, f in enumerate(combined.faults, 1):
        drill = library["drills"][f.drill]
        lines.append(f"{n}. {f.name.capitalize()}  [{f.source}, {f.confidence} confidence]")
        add(f.explanation, "   ", "   ")
        if f.observation and f.source == "both":
            add(f.observation, "   ", "   ")
        if f.conflict:
            add(f.conflict, "   ", "   ")
        add(f"Drill: {drill['text']}", "   ", "   ")
        lines += [f"   {drill['video']['url']}" + ("" if drill["checked_by_coach"] else "  (not yet checked by a coach)"),
                  ""]
    if combined.not_confirmed:
        lines.append("Seen by the AI but not confirmed:")
        for text in combined.not_confirmed:
            add(text, "  ", "  ")
    if replaced:
        lines.append("AI text that failed a check and was replaced or ignored:")
        for text in replaced:
            add(text, "  ", "  ")
    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    main()
