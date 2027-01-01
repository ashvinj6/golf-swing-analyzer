"""A 0-100 progress score, for comparing one golfer's own swings over time. Fixed rules only.

It must never be used to rank different swings or golfers. It covers only what could be
measured in that clip, so a worse swing can score higher because its faults were not seen.
Two scores are comparable only for the same golfer, the same camera angle and similar
coverage. Anything that shows a score must say so.

Starts at 100. Each fault found by the rules in coaching.py takes points off:

    points = weight of the measurement x severity x certainty

Severity grows with how far the value is past its threshold. Certainty is 1 for a firm fault
(red) and less for a likely one (orange). Only measurements flagged ok count. Anything
unseen, implausible or low confidence takes nothing off, and lowers the coverage instead.
With too little coverage there is no score.
"""
from dataclasses import dataclass, field

from coaching import RULES, CoachingConfig, coach
from metrics import OK
from view import visible_from


@dataclass(frozen=True)
class ScoreConfig:
    """Rough working values, not a published standard."""
    # Most points each measurement can cost: how much the fault matters.
    weights: dict[str, float] = field(default_factory=lambda: {
        # Early extension and tempo matter most.
        "hip_toward_ball_impact": 25,
        "spine_change_impact": 20,
        "tempo": 20,
        # Where the body is at impact and the top.
        "head_toward_ball_impact": 12,
        "head_rise_impact": 12,
        "hip_sway_top": 12,
        "shoulder_turn_top": 12,
        "x_factor_top": 12,
        "spine_tilt_address": 10,
        # Minor, or with limits that are still rough.
        "hip_turn_top": 8,
        "head_sway_top": 8,
        "head_lift_swing": 8,
        "head_dip_swing": 8,
        "finish_drift": 8,
        "knee_flex_address": 6,
        "stance_width_address": 6,
    })
    # How far past its threshold (CoachingConfig) a value must be to cost all of its
    # points, in the unit of the measurement.
    full_severity: dict[str, float] = field(default_factory=lambda: {
        "hip_toward_ball_impact": 12,    # % of torso length
        "spine_change_impact": 10,       # degrees
        "tempo": 1.0,                    # ratio
        "head_toward_ball_impact": 12,   # % of torso length
        "head_rise_impact": 12,          # % of torso length
        "hip_sway_top": 12,              # % of torso length
        "shoulder_turn_top": 30,         # degrees
        "x_factor_top": 20,              # degrees
        "spine_tilt_address": 12,        # degrees
        "hip_turn_top": 25,              # degrees
        "head_sway_top": 15,             # % of torso length
        "head_lift_swing": 12,           # % of torso length
        "head_dip_swing": 15,            # % of torso length
        "finish_drift": 18,              # % of torso length
        "knee_flex_address": 15,         # degrees
        "stance_width_address": 40,      # % of shoulder width
    })
    # Severity right at the threshold. It rises evenly from here to 1.
    least_severity: float = 0.2
    # Share of the points a likely (orange) fault costs.
    likely_share: float = 0.5
    # Measurements of the same movement. Only the costliest fault of each group counts, so
    # one fault is not charged twice.
    same_fault: tuple[tuple[str, ...], ...] = (
        ("hip_toward_ball_impact", "spine_change_impact"),                # early extension
        ("head_rise_impact", "head_lift_swing", "head_dip_swing"),        # head height
        ("shoulder_turn_top", "hip_turn_top", "x_factor_top"),            # turn
    )
    # Below either of these there is no score. The second is the share of the weights this
    # camera angle can show, so that minor measurements alone are not enough.
    min_measurements: int = 6
    min_weight_share: float = 0.6


LABELS = {
    "tempo_quick": "Quick backswing", "tempo_slow": "Slow backswing",
    "setup_upright": "Upright at address", "setup_bent": "Bent well over at address",
    "standing_up": "Standing up through impact", "hips_to_ball": "Hips moving towards the ball",
    "head_back": "Head moving back from the ball", "head_forward": "Head moving towards the ball",
    "head_drops": "Head dropping by impact", "head_lifts": "Head lifting by impact",
    "knees_straight": "Legs very straight at address", "knees_bent": "Knees bent a lot at address",
    "head_lifts_swing": "Head rising during the swing", "head_dips_swing": "Head dipping during the swing",
    "off_balance": "Unsteady finish", "stance_too_narrow": "Narrow stance", "stance_too_wide": "Wide stance",
    "hips_sway": "Hips swaying in the backswing", "head_sways": "Head swaying in the backswing",
    "shoulders_short": "Short shoulder turn", "shoulders_over": "Very long shoulder turn",
    "hips_short": "Hips hardly turning", "hips_over": "Hips turning very far",
    "little_x_factor": "Shoulders and hips turning together", "large_x_factor": "Shoulders turning far past the hips",
}


@dataclass
class Deduction:
    rule: str
    label: str
    metric: str
    value: float
    unit: str
    threshold: float
    likely: bool                  # orange: counted at likely_share
    severity: float               # least_severity to 1
    points: float                 # 0 if same_fault_as is set
    same_fault_as: str | None = None


PURPOSE = "self-comparison over time only, not for ranking swings or golfers"
COMPARABLE_ONLY_IF = ("same golfer", "same camera angle (view)", "similar coverage (scored_on)")


@dataclass
class Score:
    self_comparison_score: int | None
    why_not: str | None           # when there is no score
    view: str
    scored_on: list[str]          # measurements that count
    not_counted: list[str]        # this camera angle can show them, but not reliably here
    not_visible: list[str]        # this camera angle cannot show them
    weight_share: float           # of the weights this camera angle can show
    deductions: list[Deduction]   # costliest first. Listed even when there is no score.
    possible: list[dict]          # low-confidence faults, which cost nothing
    # Saved with every score, so the limits travel with the number. The golfer is not known
    # here: whoever compares scores must make sure it is the same one.
    purpose: str = PURPOSE
    comparable_only_if: tuple[str, ...] = COMPARABLE_ONLY_IF


def score_swing(metrics: list[dict], view: str, cfg: ScoreConfig = ScoreConfig(),
                coaching: CoachingConfig = CoachingConfig()) -> Score:
    """metrics are the entries of the metrics file, view the name of its camera view."""
    names = list(dict.fromkeys(r.metric for r in RULES))
    by_name = {m["name"]: m for m in metrics}
    visible = [n for n in names if visible_from(n, view)]
    counted = [n for n in visible if n in by_name and by_name[n]["status"] == OK and by_name[n]["value"] is not None]
    share = sum(cfg.weights[n] for n in counted) / sum(cfg.weights[n] for n in visible)

    deductions = []
    for tip in coach([by_name[n] for n in counted], coaching).tips:
        past = abs(tip.value - tip.threshold) / cfg.full_severity[tip.metric]
        severity = cfg.least_severity + (1 - cfg.least_severity) * min(past, 1)
        points = cfg.weights[tip.metric] * severity * (cfg.likely_share if tip.hedged else 1)
        deductions.append(Deduction(tip.rule, LABELS[tip.rule], tip.metric, tip.value, tip.unit, tip.threshold,
                                    tip.hedged, round(severity, 2), round(points, 1)))
    deductions.sort(key=lambda d: -d.points)
    for group in cfg.same_fault:
        first, *others = [d for d in deductions if d.metric in group] or [None]
        for d in others:
            d.points, d.same_fault_as = 0.0, first.rule
    deductions.sort(key=lambda d: -d.points)

    unsure = [by_name[n] for n in visible if n in by_name and n not in counted]
    possible = [{"rule": t.rule, "label": LABELS[t.rule], "metric": t.metric, "value": t.value, "unit": t.unit}
                for t in coach(unsure, coaching).tips]

    why_not = None
    if len(counted) < cfg.min_measurements:
        why_not = f"reliable measurements: {len(counted)} of {len(visible)}, and a score needs {cfg.min_measurements}"
    elif share < cfg.min_weight_share:
        missing = sorted((n for n in visible if n not in counted), key=lambda n: -cfg.weights[n])
        why_not = f"some that matter most are not reliable here: {', '.join(n.replace('_', ' ') for n in missing[:3])}"
    score = None if why_not else max(0, round(100 - sum(d.points for d in deductions)))
    return Score(score, why_not, view, counted, [n for n in visible if n not in counted],
                 [n for n in names if n not in visible], round(share, 2), deductions, possible)
