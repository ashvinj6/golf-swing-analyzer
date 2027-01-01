"""Golf swing analyzer, phase 10: one score for the measured swing, by fixed rules.

    python score_swing.py --video myswing.mp4

Reads the metrics file that measure_swing.py saved for that video.
"""
import argparse
import json
import textwrap
from dataclasses import asdict
from pathlib import Path

from coaching import CoachingConfig
from scoring import Score, ScoreConfig, score_swing

TOP = 3  # faults shown in the breakdown; the file has all of them


def main() -> None:
    p = argparse.ArgumentParser(description="Score a swing already processed by measure_swing.py.")
    p.add_argument("--video", type=Path, required=True, help="the same video given to main.py")
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "output", help="folder with earlier results")
    args = p.parse_args()

    base = args.output / args.video.stem
    metrics_path = Path(f"{base}_metrics.json")
    if not metrics_path.is_file():
        raise SystemExit(f"Missing {metrics_path}. Run measure_swing.py on this video first.")
    data = json.loads(metrics_path.read_text())
    if "view" not in data:
        raise SystemExit("The saved measurements are from an older version. Run analyze.py again.")
    cfg, coaching = ScoreConfig(), CoachingConfig()
    result = score_swing(data["metrics"], data["view"]["name"], cfg, coaching)
    out_path = Path(f"{base}_score.json")
    # The settings are saved too: scores made with different ones cannot be compared.
    out_path.write_text(json.dumps({"source": data["source"], **asdict(result), "config": asdict(cfg),
                                    "thresholds": asdict(coaching)}, indent=2, allow_nan=False))
    print(report(result))


def report(s: Score) -> str:
    total = len(s.scored_on) + len(s.not_counted)
    coverage = f"{len(s.scored_on)} of the {total} measurements this camera angle can show"
    if s.score is None:
        lines = textwrap.wrap(f"SWING SCORE: not enough measured to score. {s.why_not[0].upper()}{s.why_not[1:]}.", 92)
    else:
        lines = [f"SWING SCORE: {s.score} out of 100", f"Scored on {coverage}."]
        cost = [d for d in s.deductions if d.points]
        lines += [f"  -{d.points:<4.1f} {d.label}{' (likely, so counted less)' if d.likely else ''}" for d in cost[:TOP]]
        if len(cost) > TOP:
            lines.append(f"  -{sum(d.points for d in cost[TOP:]):<4.1f} {len(cost) - TOP} smaller")
        if not cost:
            lines.append("  Nothing measured reliably is past its threshold.")
    if s.possible:
        lines += textwrap.wrap("Possible, but too uncertain to count: "
                               + ", ".join(p["label"].lower() for p in s.possible) + ".", 92)
    return "\n".join(lines)


if __name__ == "__main__":
    main()
