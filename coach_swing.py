"""Golf swing analyzer, phase 4: tips from the measured swing, by fixed rules.

    python coach_swing.py --video myswing.mp4

Reads the metrics file that measure_swing.py saved for that video.
"""
import argparse
import json
import textwrap
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from coaching import Coaching, CoachingConfig, coach


def main() -> None:
    p = argparse.ArgumentParser(description="Give tips on a swing already processed by measure_swing.py.")
    p.add_argument("--video", type=Path, required=True, help="the same video given to main.py")
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "output", help="folder with earlier results")
    args = p.parse_args()

    base = args.output / args.video.stem
    metrics_path = Path(f"{base}_metrics.json")
    if not metrics_path.is_file():
        raise SystemExit(f"Missing {metrics_path}. Run measure_swing.py on this video first.")
    data = json.loads(metrics_path.read_text())
    cfg = CoachingConfig()
    result = coach(data["metrics"], cfg)
    out_path = Path(f"{base}_coaching.json")
    out_path.write_text(json.dumps({"source": data["source"], "config": asdict(cfg), **asdict(result)},
                                   indent=2, allow_nan=False))
    print(report(data["source"], result))
    print(f"\ncoaching: {out_path}")


def report(source: str, result: Coaching) -> str:
    lines = [source, ""]

    def add(text: str, indent: str) -> None:
        lines.extend(textwrap.wrap(text, 92, initial_indent=indent, subsequent_indent=" " * len(indent)))

    if not result.tips:
        lines.append("No tips: nothing that could be judged is past its threshold.")
    for n, t in enumerate(result.tips, 1):
        add(t.text, f"{n}. ")
        add(f"Try: {t.practice}", "   ")
        lines.append(f"   [{t.metric} {_number(t.value, t.unit)}, tip threshold {_number(t.threshold, t.unit)}"
                     f"{', low certainty' if t.hedged else ''}]")
        lines.append("")
    if Counter(t.theme for t in result.tips)["posture"] > 1:
        add("The posture tips above often come from one fault, so work on one of them, not all at once.", "")
        lines.append("")
    if result.no_tip:
        lines.append("Within range:")
        lines += [f"  {m['metric']} {_number(m['value'], m['unit'])}{' (low certainty)' if m['low_confidence'] else ''}"
                  for m in result.no_tip]
    lines.append("Not judged:")
    for m in result.skipped:
        add(f"{m['metric']}: {m['reason']}", "  ")
    return "\n".join(lines)


def _number(value: float, unit: str) -> str:
    return {"ratio": f"{value:.2f} : 1", "deg": f"{value:.1f} deg"}.get(unit, f"{value:.1f}{unit}")


if __name__ == "__main__":
    main()
