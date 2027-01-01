"""Golf swing analyzer: run every phase on one video and print the tips.

    python analyze.py --video myswing.mp4

Each phase can still be run on its own; this only calls them in order.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
STEPS = [
    ("main.py", "Tracking the body (the slow part)"),
    ("detect_events.py", "Finding address, top and impact"),
    ("measure_swing.py", "Measuring the swing"),
    ("color_swing.py", "Coloring the skeleton"),
    ("score_swing.py", "Working out the progress score"),
    ("coach_swing.py", "Choosing tips"),
]
SHOWN = ("coach_swing.py", "score_swing.py")  # the reports printed at the end


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze a down-the-line golf swing video from start to finish.")
    p.add_argument("--video", type=Path, required=True, help="input swing video")
    p.add_argument("--output", type=Path, default=HERE / "output", help="output folder")
    p.add_argument("--reuse-tracking", action="store_true",
                   help="skip the slow first phase and use its saved results for this video")
    p.add_argument("--ai", action="store_true",
                   help="also send the measurements to the Gemini API for explanations and drills")
    p.add_argument("--ai-frames", action="store_true",
                   help="as --ai, and also send six frames so the AI can check the measurements by eye")
    p.add_argument("--view", action="store_true", help="open the event overlay in the viewer when done")
    p.add_argument("--verbose", action="store_true", help="show everything each phase prints")
    args = p.parse_args()
    if not args.video.is_file():
        raise SystemExit(f"Video not found: {args.video}")

    started, reports = time.time(), {}
    steps = STEPS[1:] if args.reuse_tracking else STEPS
    for n, (script, label) in enumerate(steps, 1):
        print(f"[{n}/{len(steps)}] {label} ...", end="\n" if args.verbose else " ", flush=True)
        begun = time.time()
        reports[script] = run(script, args)
        print(f"{time.time() - begun:.0f} s")

    base = args.output / args.video.stem
    print(f"\n{events_summary(Path(f'{base}_events.json'))}\n")
    if not args.verbose:  # otherwise already shown
        print("\n\n".join(reports[s].strip() for s in SHOWN) + "\n")
    # Only files from this run: older ones may remain if a phase had nothing to draw.
    pictures = [Path(f"{base}{end}") for end in ("_events_overlay.mp4", "_metrics.jpg", "_colored.jpg", "_colored_overlay.mp4")]
    for path in pictures:
        if path.is_file() and path.stat().st_mtime >= started - 1:
            print(f"look at:  {path}")
    if args.ai or args.ai_frames:
        print("\nAsking the AI ...", end="\n" if args.verbose else " ", flush=True)
        begun = time.time()
        try:
            report = run("ai_swing.py", args, *(["--frames"] if args.ai_frames else []))
        except SystemExit as e:
            raise SystemExit(f"{e}\nThe tips above do not depend on it.")
        print(f"{time.time() - begun:.0f} s\n\n{report.strip()}")
    if args.view:
        from viewer import view
        view(pictures[0])


def run(script: str, args: argparse.Namespace, *extra: str) -> str:
    """Run one phase and return what it printed. Stops everything if it fails."""
    command = [sys.executable, str(HERE / script), "--video", str(args.video), "--output", str(args.output), *extra]
    if args.verbose:
        code, out, err = subprocess.run(command).returncode, "", ""
    else:
        done = subprocess.run(command, capture_output=True, text=True)
        code, out, err = done.returncode, done.stdout, done.stderr
    if code:
        # The last line is the message; the rest is library logging or a traceback.
        why = err.strip().splitlines()[-1] if err.strip() else "see above" if args.verbose else "no message"
        print("failed")
        raise SystemExit(f"{script} stopped: {why}\nRun again with --verbose for the full output.")
    return out


def events_summary(path: Path) -> str:
    lines = []
    for e in json.loads(path.read_text())["events"]:
        if e["frame"] is None:
            lines.append(f"{e['name']:<8} not found: {'; '.join(e['notes'])}")
        else:
            lines.append(f"{e['name']:<8} frame {e['frame']:<4} {e['timestamp_ms'] / 1000:.2f} s  "
                         f"confidence {e['confidence']:.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
