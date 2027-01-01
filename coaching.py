"""Turn measured metrics into tips, using fixed rules only.

Each rule belongs to one metric and fires when the value is past one threshold, so
every tip traces back to a single number. What happens next depends on the metric:

    ok                          firm wording, unless value_range reaches back across the
                                threshold, in which case the wording is hedged
    low_confidence              hedged wording
    implausible, unavailable    skipped, with the reason listed

Any AI layer added later may reword these tips. It must not add, drop or decide them.
"""
from dataclasses import dataclass, field

from metrics import IMPLAUSIBLE, LOW, OK, UNAVAILABLE


@dataclass(frozen=True)
class CoachingConfig:
    """Thresholds for giving a tip. They are rough working values, not published
    standards, and separate from MetricConfig, which only judges measurement quality."""
    # Backswing time over downswing time. About 3 is the usual reference.
    tempo_low: float = 2.5
    tempo_high: float = 3.5
    # Forward bend at address, degrees.
    spine_tilt_low: float = 25
    spine_tilt_high: float = 45
    # Change in forward bend from address to impact, degrees. Negative is standing up.
    # A frame either side of impact is worth 2 to 3 degrees, so less is not worth a tip.
    spine_change_low: float = -5
    # Hips towards the ball, % of torso length. Set well above zero because this reads
    # an estimated 3 to 4 too high and tracking modes differ by about 4.
    hip_toward_ball_high: float = 8
    # Head movement from address to impact, % of torso length.
    head_toward_ball_low: float = -10
    head_toward_ball_high: float = 5
    head_rise_low: float = -10
    head_rise_high: float = 5

    # --- Phase 8. Rough until calibrated on more swings, so a value just past one of these
    # is only ever "likely": it must be past by the matching _clear amount to be firm. ---
    # Angle at the knee at address, degrees. 180 is straight. Test swings read 148 to 162.
    knee_bent: float = 140
    knee_straight: float = 170
    knee_clear: float = 5
    # Highest and lowest the head gets before impact, % of torso length. A skilled golfer
    # measured under 1 up and 12 to 14 down: some dip in the downswing is normal.
    head_lift_swing_high: float = 8
    head_lift_clear: float = 5
    head_dip_swing_low: float = -20
    head_dip_clear: float = 8
    # Wander of the hips or lead foot while the finish should be held, % of torso length.
    # Steady finishes on the test clips read 2 to 4.
    finish_drift_high: float = 12
    finish_drift_clear: float = 8
    # Ankle to ankle at address, % of shoulder width. A skilled golfer measured 116 with
    # an iron and 130 with a driver.
    stance_narrow: float = 85
    stance_wide: float = 190
    stance_clear: float = 15
    # Movement away from the target in the backswing, % of torso length.
    hip_sway_high: float = 10
    hip_sway_clear: float = 5
    head_sway_high: float = 15
    head_sway_clear: float = 8

    # --- Phase 9. Degrees on the scale of turn.py, which reads lower than textbook values: a
    # skilled golfer measured about 70 (shoulders), 45 (hips) and 25 (X-factor). One golfer
    # is very little to go on, so these only catch swings far from that. ---
    shoulder_turn_low: float = 50
    shoulder_turn_high: float = 105
    shoulder_turn_clear: float = 10
    hip_turn_low: float = 20
    hip_turn_high: float = 65
    hip_turn_clear: float = 8
    x_factor_low: float = 10
    x_factor_high: float = 50
    x_factor_clear: float = 8


@dataclass(frozen=True)
class Rule:
    id: str
    metric: str
    side: str        # "below" or "above" the threshold
    threshold: str   # name of the CoachingConfig field
    theme: str       # tips sharing a theme are often one underlying fault
    firm: str        # {value} and {size} (value without its sign) are filled in
    hedged: str
    practice: str
    clear: str | None = None   # CoachingConfig field: how far past the threshold is certain


STAY_DOWN = "Make slow swings with your backside touching a wall or chair, and keep it touching through impact."
STILL_HEAD = "Make half swings while keeping your head level with one spot on the background, and check it on video."

RULES = [
    Rule("tempo_quick", "tempo", "below", "tempo_low", "tempo",
         "Your backswing is quick for your downswing: {value:.1f} to 1, where about 3 to 1 is typical.",
         "Your backswing may be a little quick for your downswing: it measured roughly {value:.1f} to 1, where "
         "about 3 to 1 is typical.",
         "Count \"one, two, three\" to the top and \"one\" to the ball."),
    Rule("tempo_slow", "tempo", "above", "tempo_high", "tempo",
         "Your backswing is slow for your downswing: {value:.1f} to 1, where about 3 to 1 is typical.",
         "Your backswing may be a little slow for your downswing: it measured roughly {value:.1f} to 1, where "
         "about 3 to 1 is typical.",
         "Count \"one, two, three\" to the top and \"one\" to the ball, without pausing at the top."),
    Rule("setup_upright", "spine_tilt_address", "below", "spine_tilt_low", "setup",
         "You stand quite upright at address: {value:.0f} degrees of forward bend.",
         "You may be standing a little upright at address: about {value:.0f} degrees of forward bend.",
         "Bend forward from the hips, not the waist, until your arms hang freely below your shoulders."),
    Rule("setup_bent", "spine_tilt_address", "above", "spine_tilt_high", "setup",
         "You are bent well over at address: {value:.0f} degrees of forward bend.",
         "You may be bent over a little far at address: about {value:.0f} degrees of forward bend.",
         "Stand slightly taller until your weight feels balanced over the middle of your feet."),
    Rule("standing_up", "spine_change_impact", "below", "spine_change_low", "posture",
         "You stand up through impact, losing {size:.0f} degrees of forward bend from address.",
         "You seem to stand up a little by impact. The exact amount is uncertain.",
         STAY_DOWN),
    Rule("hips_to_ball", "hip_toward_ball_impact", "above", "hip_toward_ball_high", "posture",
         "Your hips move towards the ball by impact, by {size:.0f}% of your torso length.",
         "Your hips seem to move towards the ball by impact. The exact amount is uncertain.",
         STAY_DOWN),
    Rule("head_back", "head_toward_ball_impact", "below", "head_toward_ball_low", "posture",
         "Your head moves back, away from the ball, by impact, by {size:.0f}% of your torso length.",
         "Your head may be moving back, away from the ball, by impact: roughly {size:.0f}% of your torso length.",
         STILL_HEAD),
    Rule("head_forward", "head_toward_ball_impact", "above", "head_toward_ball_high", "posture",
         "Your head moves towards the ball by impact, by {size:.0f}% of your torso length.",
         "Your head may be moving towards the ball by impact: roughly {size:.0f}% of your torso length.",
         STILL_HEAD),
    Rule("head_drops", "head_rise_impact", "below", "head_rise_low", "posture",
         "Your head drops by impact, by {size:.0f}% of your torso length.",
         "Your head may be dropping by impact: roughly {size:.0f}% of your torso length.",
         STILL_HEAD),
    Rule("head_lifts", "head_rise_impact", "above", "head_rise_high", "posture",
         "Your head lifts by impact, by {size:.0f}% of your torso length.",
         "Your head may be lifting by impact: roughly {size:.0f}% of your torso length.",
         STILL_HEAD),
    # Phase 8
    Rule("knees_straight", "knee_flex_address", "above", "knee_straight", "setup",
         "Your legs are very straight at address: {value:.0f} degrees at the knee, where 180 is fully straight.",
         "Your legs may be a little straight at address: about {value:.0f} degrees at the knee, where 180 is fully "
         "straight.",
         "Unlock your knees until you feel your weight over the middle of your feet.", "knee_clear"),
    Rule("knees_bent", "knee_flex_address", "below", "knee_bent", "setup",
         "Your knees are bent a lot at address: {value:.0f} degrees, where 180 is fully straight.",
         "Your knees may be bent a little far at address: about {value:.0f} degrees, where 180 is fully straight.",
         "Straighten your legs, then only soften the knees. Get the rest of your bend from your hips.", "knee_clear"),
    Rule("head_lifts_swing", "head_lift_swing", "above", "head_lift_swing_high", "posture",
         "Your head rises during the swing, by up to {size:.0f}% of your torso length.",
         "Your head seems to rise during the swing: by roughly {size:.0f}% of your torso length at most.",
         STILL_HEAD, "head_lift_clear"),
    Rule("head_dips_swing", "head_dip_swing", "below", "head_dip_swing_low", "posture",
         "Your head dips a lot during the swing, by up to {size:.0f}% of your torso length.",
         "Your head may be dipping more than usual during the swing: by roughly {size:.0f}% of your torso length "
         "at most.",
         STILL_HEAD, "head_dip_clear"),
    Rule("off_balance", "finish_drift", "above", "finish_drift_high", "balance",
         "You do not hold your finish: your hips or lead foot move by {size:.0f}% of your torso length.",
         "Your finish may not be steady: your hips or lead foot seem to move by roughly {size:.0f}% of your torso "
         "length.",
         "Hold your finish on your lead foot for three seconds. If you cannot, swing slower until you can.",
         "finish_drift_clear"),
    Rule("stance_too_narrow", "stance_width_address", "below", "stance_narrow", "setup",
         "Your stance is narrow: your ankles are {value:.0f}% of shoulder width apart.",
         "Your stance may be a little narrow: your ankles are about {value:.0f}% of shoulder width apart.",
         "Set your feet about as wide as your shoulders, a little wider for longer clubs.", "stance_clear"),
    Rule("stance_too_wide", "stance_width_address", "above", "stance_wide", "setup",
         "Your stance is wide: your ankles are {value:.0f}% of shoulder width apart.",
         "Your stance may be a little wide: your ankles are about {value:.0f}% of shoulder width apart.",
         "Bring your feet in until you can turn your hips freely to the top.", "stance_clear"),
    Rule("hips_sway", "hip_sway_top", "above", "hip_sway_high", "sway",
         "Your hips slide away from the target in the backswing, by {size:.0f}% of your torso length.",
         "Your hips may be sliding away from the target in the backswing: roughly {size:.0f}% of your torso length.",
         "Make slow backswings with your trail hip just inside a wall or chair, and turn without bumping it.",
         "hip_sway_clear"),
    Rule("head_sways", "head_sway_top", "above", "head_sway_high", "sway",
         "Your head slides away from the target in the backswing, by {size:.0f}% of your torso length.",
         "Your head may be sliding away from the target in the backswing: roughly {size:.0f}% of your torso length.",
         "Make slow backswings while keeping your head in front of one spot on the background.", "head_sway_clear"),
    # Phase 9. Always "roughly", even when firm: the method is approximate.
    Rule("shoulders_short", "shoulder_turn_top", "below", "shoulder_turn_low", "turn",
         "Your shoulders make a short turn in the backswing: roughly {value:.0f} degrees.",
         "Your shoulders may be making a short turn in the backswing: roughly {value:.0f} degrees.",
         "Make slow backswings until your back faces the target, as far as is comfortable.", "shoulder_turn_clear"),
    Rule("shoulders_over", "shoulder_turn_top", "above", "shoulder_turn_high", "turn",
         "Your shoulders turn very far in the backswing: roughly {value:.0f} degrees.",
         "Your shoulders may be turning very far in the backswing: roughly {value:.0f} degrees.",
         "Make three-quarter backswings, and stop when your back faces the target.", "shoulder_turn_clear"),
    Rule("hips_short", "hip_turn_top", "below", "hip_turn_low", "turn",
         "Your hips hardly turn in the backswing: roughly {value:.0f} degrees.",
         "Your hips may not be turning much in the backswing: roughly {value:.0f} degrees.",
         "Make slow backswings and let your trail hip turn behind you.", "hip_turn_clear"),
    Rule("hips_over", "hip_turn_top", "above", "hip_turn_high", "turn",
         "Your hips turn very far in the backswing: roughly {value:.0f} degrees.",
         "Your hips may be turning very far in the backswing: roughly {value:.0f} degrees.",
         "Make slow backswings while keeping some bend in your trail knee.", "hip_turn_clear"),
    Rule("little_x_factor", "x_factor_top", "below", "x_factor_low", "turn",
         "Your shoulders and hips turn by nearly the same amount: the gap is roughly {value:.0f} degrees.",
         "Your shoulders and hips may be turning by nearly the same amount: the gap is roughly {value:.0f} degrees.",
         "Make slow backswings, letting your shoulders keep turning after your hips have stopped.", "x_factor_clear"),
    Rule("large_x_factor", "x_factor_top", "above", "x_factor_high", "turn",
         "Your shoulders turn much farther than your hips: the gap is roughly {value:.0f} degrees.",
         "Your shoulders may be turning much farther than your hips: the gap is roughly {value:.0f} degrees.",
         "Let your hips turn a little more with your shoulders in slow backswings.", "x_factor_clear"),
]

# Never coached on, even if a clip happens to give a normal-looking value.
NOT_COACHED = {
    "separation_impact": "unreliable from one camera",
}


@dataclass
class Tip:
    rule: str
    metric: str
    theme: str
    hedged: bool
    text: str
    practice: str
    value: float
    unit: str
    threshold: float
    # Why the wording is hedged. Empty for a firm tip.
    hedged_because: list[str] = field(default_factory=list)


@dataclass
class Coaching:
    tips: list[Tip]                 # firm ones first
    no_tip: list[dict]              # measured, and within the thresholds
    skipped: list[dict]             # not judged, with the reason


def coach(metrics: list[dict], cfg: CoachingConfig = CoachingConfig()) -> Coaching:
    """metrics are the entries of the phase 3 metrics file."""
    by_name = {m["name"]: m for m in metrics}
    tips, no_tip, skipped = [], [], []
    for name in dict.fromkeys(r.metric for r in RULES):
        m = by_name.get(name)
        status = m["status"] if m else UNAVAILABLE
        if status not in (OK, LOW) or m["value"] is None:
            why = "; ".join(m["reasons"]) if m else "not in the metrics file"
            skipped.append({"metric": name, "status": status, "reason": why})
            continue
        fired = [t for r in RULES if r.metric == name and (t := _apply(r, m, cfg))]
        tips += fired
        if not fired:
            no_tip.append({"metric": name, "value": m["value"], "unit": m["unit"], "low_confidence": status == LOW})
    skipped += [{"metric": n, "status": "not_coached", "reason": why} for n, why in NOT_COACHED.items()]
    tips.sort(key=lambda t: t.hedged)  # stable, so rule order is kept within each group
    return Coaching(tips, no_tip, skipped)


def _apply(rule: Rule, m: dict, cfg: CoachingConfig) -> Tip | None:
    value, threshold = m["value"], getattr(cfg, rule.threshold)
    low, high = m["value_range"]
    if rule.side == "below":
        fires, certain = value < threshold, high < threshold
    else:
        fires, certain = value > threshold, low > threshold
    if not fires:
        return None
    because = (list(m["reasons"]) or ["measured with low confidence"]) if m["status"] == LOW else []
    if not certain:
        because.append(f"the plausible range, {low:g} to {high:g}, reaches the threshold of {threshold:g}")
    elif rule.clear:
        margin = getattr(cfg, rule.clear)
        if (threshold - high if rule.side == "below" else low - threshold) < margin:
            because.append(f"less than {margin:g} past a threshold that is still a rough guess")
    hedged = bool(because)
    text = (rule.hedged if hedged else rule.firm).format(value=value, size=abs(value))
    return Tip(rule.id, rule.metric, rule.theme, hedged, text, rule.practice, value, m["unit"], threshold, because)
