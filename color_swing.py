"""Golf swing analyzer, phase 6: color the skeleton by what the measurements say.

    python color_swing.py --video myswing.mp4

    green   nothing flagged: the resting color of the whole skeleton. It also covers parts
            that were not measured, not certain, or not judged at this moment
    red     a fault, and measured with confidence
    orange  past a fault threshold, but not measured with enough confidence for red

Reads what the earlier phases saved. Uses no AI. The thresholds are those of phase 3
(MetricConfig) and phase 4 (CoachingConfig); there are none of its own.
"""
import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from coaching import coach
from export import load_landmarks
from measure_swing import load_frames
from metrics import HIPS, OK, SHOULDERS, Angles, MetricConfig, measure
from pose import LANDMARK_NAMES
from video_io import CONNECTIONS, VideoReader, VideoWriter
from view import visible_from

GOOD, FAULT, LIKELY, NEUTRAL = "good", "fault", "likely", "neutral"
GREEN = (120, 214, 82)  # BGR
# NEUTRAL (no verdict) is kept apart from GOOD in the logic and the printed report, but
# both are shown as the resting green.
COLORS = {GOOD: GREEN, FAULT: (72, 66, 240), LIKELY: (40, 160, 255), NEUTRAL: GREEN}
LEGEND = [(GOOD, "Looks fine"), (LIKELY, "Likely issue"), (FAULT, "Clear issue")]
TEXT = (240, 236, 228)


@dataclass(frozen=True)
class Style:
    """Looks only. Nothing here affects which color a part gets."""
    # Video speed. Frames are never repeated or invented, so a 30 fps clip is only slowed
    # as far as min_fps allows before it would look choppy.
    speed: float = 0.5
    min_fps: float = 20
    # Seconds of real time a verdict stays lit before and after its event, then fades.
    lead_s: dict = field(default_factory=lambda: {"address": 0.4, "top": 0.0, "impact": 0.0, "finish": 0.0})
    hold_s: dict = field(default_factory=lambda: {"address": 0.3, "top": 0.15, "impact": 0.6, "finish": 0.8})
    fade_s: float = 0.15
    brightness: float = 0.64     # of the background
    saturation: float = 0.55
    line: float = 0.022          # widths and sizes, fractions of torso length
    lit_line: float = 0.040
    joint: float = 0.026
    head_radius: float = 0.27
    hip_radius: float = 0.062
    glow: float = 0.35           # strength under the base skeleton
    lit_glow: float = 0.55       # and under a lit part

# Which metrics color which part of the body, and when. Anything missing here is not
# judged at that moment and stays plain green. Separation at impact must never be added: one
# camera cannot see it. Turn is only there from face-on (see turn.py).
PARTS = {
    "address": {"spine": ["spine_tilt_address"], "legs": ["knee_flex_address", "stance_width_address"]},
    "top": {"shoulders": ["shoulder_turn_top", "x_factor_top"], "head": ["head_sway_top"],
            "hips": ["hip_sway_top", "hip_turn_top"]},
    "impact": {"spine": ["spine_change_impact"],
               "head": ["head_toward_ball_impact", "head_rise_impact"],
               "hips": ["hip_toward_ball_impact"]},
    # Head height is judged over the whole swing, so it is shown once the swing is over.
    "finish": {"head": ["head_lift_swing", "head_dip_swing"], "hips": ["finish_drift"]},
}
BODY = ("spine", "head", "hips", "legs", "shoulders")
WORDS = {"setup_upright": "too upright", "setup_bent": "bent far over", "standing_up": "standing up",
         "hips_to_ball": "moving to the ball", "head_back": "moving back", "head_forward": "moving to the ball",
         "head_drops": "dropping", "head_lifts": "lifting", "tempo_quick": "quick backswing",
         "tempo_slow": "slow backswing",
         "knees_straight": "knees too straight", "knees_bent": "knees bent far", "head_lifts_swing": "rose in the swing",
         "head_dips_swing": "dipped in the swing", "off_balance": "off balance", "stance_too_narrow": "narrow stance",
         "stance_too_wide": "wide stance", "hips_sway": "swaying", "head_sways": "swaying",
         "shoulders_short": "short turn", "shoulders_over": "turning very far", "hips_short": "hardly turning",
         "hips_over": "turning very far", "little_x_factor": "turning with the hips",
         "large_x_factor": "turning far past the hips"}
# What "good" means where the part's name does not make it clear.
GOOD_WORDS = {"head_lift_swing": "steady in the swing", "head_dip_swing": "steady in the swing", "finish_drift": "balanced",
              "shoulder_turn_top": "good turn", "x_factor_top": "good turn", "hip_turn_top": "good"}
EARS = [LANDMARK_NAMES.index("left_ear"), LANDMARK_NAMES.index("right_ear")]
# Left out for a cleaner figure: the face (a ring instead), the fingers, the heels, and the
# sides of the torso (the spine instead).
HIDDEN = {*range(11), *range(17, 23), *(LANDMARK_NAMES.index(f"{s}_heel") for s in ("left", "right"))}
LEG_BONES = [(LANDMARK_NAMES.index(f"{s}_{p}"), LANDMARK_NAMES.index(f"{s}_{q}"))
             for s in ("left", "right") for p, q in (("hip", "knee"), ("knee", "ankle"))]
BONES = [(i, j) for i, j in CONNECTIONS if not HIDDEN & {i, j} and not (i in SHOULDERS and j in HIPS)]
JOINTS = sorted({i for bone in BONES for i in bone})


@dataclass
class Verdict:
    state: str   # GOOD, FAULT, LIKELY or NEUTRAL
    text: str


def judge(m: dict | None) -> Verdict:
    """One entry of the phase 3 metrics file, judged by the phase 4 rules."""
    if m is None or m["value"] is None:
        return Verdict(NEUTRAL, "not measured")
    if m["status"] not in ("ok", "low_confidence"):
        return Verdict(NEUTRAL, "measurement not usable")
    tips = coach([m]).tips
    if tips:
        words = WORDS[tips[0].rule]
        # The value itself is past the threshold either way. Low confidence alone never
        # gets here, so orange always means the measurement leans towards a fault.
        return Verdict(LIKELY, f"likely {words}") if tips[0].hedged else Verdict(FAULT, words)
    # Good only if it stays good over the whole plausible range and phase 3 calls it normal.
    low, high = m["normal_range"]
    steady = not any(coach([{**m, "value": v}]).tips for v in m["value_range"])
    normal = low <= m["value"] <= high
    if m["status"] == OK and steady and normal:
        return Verdict(GOOD, GOOD_WORDS.get(m["name"], "good"))
    return Verdict(NEUTRAL, "looks ok, unsure" if normal else "unsure")


def judge_part(names: list[str], metrics: dict[str, dict]) -> Verdict:
    """A part with several metrics shows its worst one, and is good only if all are."""
    all_ = [judge(metrics.get(n)) for n in names]
    if not all_:
        return Verdict(NEUTRAL, "not judged here")
    return min(all_, key=lambda v: (FAULT, LIKELY, NEUTRAL, GOOD).index(v.state))


def tempo_text(m: dict | None) -> str:
    if m is None or m["value"] is None:
        return "Tempo: not measured"
    return f"Tempo {m['value']:.1f} to 1: {judge(m).text}"


def main() -> None:
    p = argparse.ArgumentParser(description="Color the skeleton of a swing processed by measure_swing.py.")
    p.add_argument("--video", type=Path, required=True, help="the same video given to main.py")
    p.add_argument("--output", type=Path, default=Path(__file__).parent / "output", help="folder with earlier results")
    p.add_argument("--no-overlay", action="store_true", help="only write the key frames")
    args = p.parse_args()

    base = args.output / args.video.stem
    paths = {n: Path(f"{base}_{n}.json") for n in ("clean_landmarks", "events", "metrics")}
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Run analyze.py on this video first.")
    meta, poses = load_landmarks(paths["clean_landmarks"])
    events = json.loads(paths["events"].read_text())["events"]
    measured = json.loads(paths["metrics"].read_text())
    metrics = {m["name"]: m for m in measured["metrics"]}
    if "view" not in measured:
        raise SystemExit("The saved measurements are from an older version. Run analyze.py again.")
    view = measured["view"]["name"]
    found = {e["name"]: e["frame"] for e in events if e["frame"] is not None}
    if any(i >= len(poses) for i in found.values()) or any(
            at["frame"] != found.get(n) for m in metrics.values() for n, at in m["measured_at"].items()):
        raise SystemExit("The saved results are from different runs. Run analyze.py again.")

    if measured["finish"]:
        found["finish"] = measured["finish"]["frame"]

    # Measured again only for the head position matched from the picture: the face
    # landmarks slide off the head near impact.
    _, camera, head = load_frames(args.video, poses, events, meta)
    _, a = measure(poses, events, meta["width"], meta["height"], MetricConfig(), camera, head)

    verdicts = {name: {part: judge_part([n for n in PARTS[name].get(part, []) if visible_from(n, view)], metrics)
                       for part in BODY} for name in found}
    tempo = tempo_text(metrics.get("tempo"))
    for name, parts in verdicts.items():
        print(f"{name:<8} frame {found[name]:<4} " +
              "  ".join(f"{part}: {v.state} ({v.text})" for part, v in parts.items()))
    print(tempo)

    sheet_path, video_path = Path(f"{base}_colored.jpg"), Path(f"{base}_colored_overlay.mp4")
    stills = draw(args.video, None if args.no_overlay else video_path, poses, found, verdicts, tempo, a)
    if stills:
        cv2.imwrite(str(sheet_path), side_by_side(stills, tempo.removesuffix(", unsure").removesuffix(": unsure")))
        print(f"colored: {sheet_path}")
    else:
        sheet_path.unlink(missing_ok=True)
        print("No event was found, so there is nothing to color.")
    if not args.no_overlay:
        print(f"overlay: {video_path}")


def draw(video: Path, path: Path | None, poses, found: dict[str, int], verdicts, tempo: str,
         a: Angles | None, style: Style = Style()) -> list[np.ndarray]:
    """Write the video if there is a path for it, and return the event frames."""
    names = {i: n for n, i in found.items()}
    t = np.array([p.timestamp_ms for p in poses]) / 1000
    stills, writer, heads = [], None, None
    reader = VideoReader(video)
    speed = min(1, max(style.speed, style.min_fps / reader.fps))
    try:
        for frame in reader:
            i = frame.index
            if i >= len(poses):
                raise SystemExit("The video has more frames than the landmark file. Is it the same video?")
            if path is None and i > max(found.values(), default=-1):
                break
            if path is None and i not in names:
                continue
            if heads is None:
                h, w = frame.image.shape[:2]
                heads, torso = _heads(poses, a, w, h, t), _torso(poses, a, w, h)
            lit = lit_at(t[i], {n: t[k] for n, k in found.items()}, style)
            image = _background(frame.image, style)
            if poses[i].detected:
                draw_body(image, poses[i], heads[i], torso, verdicts.get(lit[0], {}), lit[1], style)
            if i in names:
                still = image.copy()
                _label(still, names[i], verdicts[names[i]])
                stills.append(still)
            if path is not None:
                # While a verdict is lit, name the moment it was judged at, not the current one.
                showing = lit[1] > 0.5 and callout(verdicts[lit[0]])
                _label(image, lit[0] if showing else phase_at(i, found), verdicts[lit[0]] if showing else None)
                _legend(image, w - round(0.03 * w), h - round(0.03 * w), 0.021 * w, right=True)
                if writer is None:
                    writer = VideoWriter(path, reader.fps * speed, w, h)
                writer.write(image)
    finally:
        reader.close()
        if writer is not None:
            writer.close()
    return stills


def lit_at(now: float, events: dict[str, float], style: Style) -> tuple[str | None, float]:
    """Which event's verdicts are showing at this time, and how strongly, 0 to 1."""
    best = (None, 0.0)
    for name, at in events.items():
        early, late = at - style.lead_s[name] - now, now - at - style.hold_s[name]
        strength = float(np.clip(1 - max(early, late, 0) / style.fade_s, 0, 1))
        if strength > best[1]:
            best = (name, strength)
    return best


def phase_at(i: int, found: dict[str, int], near: int = 2) -> str:
    """The name shown for a frame. Events keep their name for a few frames either side."""
    for name, at in found.items():
        if abs(i - at) <= near:
            return name
    if "address" in found and i < found["address"]:
        return "address"
    if "finish" in found and i > found["finish"]:
        return "finish"
    if "impact" in found and i > found["impact"]:
        return "follow-through"
    if "top" in found:
        return "backswing" if i < found["top"] else "downswing"
    return "swing"


def callout(parts: dict[str, Verdict] | None) -> tuple[str, str] | None:
    """The one thing worth saying: the worst verdict, the spine first. (state, text)"""
    order = (FAULT, LIKELY, GOOD)
    shown = [(order.index(v.state), part, v) for part, v in (parts or {}).items() if v.state in order]
    if not shown:
        return None
    _, part, v = min(shown, key=lambda x: x[0])
    return v.state, f"{part.capitalize()}: {v.text}"


def _heads(poses, a: Angles | None, w: int, h: int, t: np.ndarray, fade_s: float = 0.3) -> np.ndarray:
    """Head center in every frame, pixels. Near the events it is matched from the picture;
    that correction is eased in and out so the ring does not jump."""
    ears = np.array([p.image[EARS, :2].mean(axis=0) * [w, h] for p in poses])
    if a is None:
        return ears
    offset = a.head_xy - ears
    known = np.flatnonzero(np.nan_to_num(np.abs(offset)).max(axis=1) > 0)
    if not len(known):
        return ears
    at = np.concatenate([[t[known[0]] - fade_s], t[known], [t[known[-1]] + fade_s]])
    return ears + np.column_stack([np.interp(t, at, np.concatenate([[0], offset[known, k], [0]])) for k in (0, 1)])


def _torso(poses, a: Angles | None, w: int, h: int) -> float:
    """One size for the whole video, so markers do not pulse as the golfer moves."""
    if a is not None:
        return a.torso_px
    lengths = [np.linalg.norm((p.image[SHOULDERS, :2].mean(axis=0) - p.image[HIPS, :2].mean(axis=0)) * [w, h])
               for p in poses if p.detected]
    return float(np.median(lengths)) if lengths else h / 7


def _background(image: np.ndarray, style: Style) -> np.ndarray:
    gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    keep = style.brightness * style.saturation
    return cv2.addWeighted(image, keep, gray, style.brightness - keep, 0)


def draw_body(image: np.ndarray, pose, head: np.ndarray, torso: float, parts: dict[str, Verdict],
              strength: float, style: Style) -> None:
    """A green skeleton, with the spine, head, hips, legs and shoulders lit in their verdict's color.
    The left and right colors of the phase 1 overlay are not used: red means a fault here."""
    h, w = image.shape[:2]
    points = pose.image[:, :2] * [w, h]
    neck, pelvis = points[SHOULDERS].mean(axis=0), points[HIPS].mean(axis=0)
    base = COLORS[NEUTRAL]

    def look(part):
        """Color and how lit the part is. A neutral verdict looks like the base."""
        state = parts[part].state if part in parts else NEUTRAL
        k = strength if state != NEUTRAL else 0.0
        return tuple(b + (c - b) * k for b, c in zip(base, COLORS[state])), k

    # (kind, points, size, color, how lit), sizes in pixels, base first so lit parts are on top.
    line, joint = style.line * torso, style.joint * torso
    shapes = [("line", (points[i], points[j]), line, base, 0.0) for i, j in BONES]
    shapes += [("dot", (points[i],), joint, base, 0.0) for i in JOINTS]
    radius = style.head_radius * torso
    toward = (head - neck) / max(1.0, float(np.linalg.norm(head - neck)))
    if np.linalg.norm(head - neck) > radius:
        shapes.append(("line", (neck, head - toward * radius), line, base, 0.0))
    parts_drawn = []
    color, k = look("legs")
    if k:
        width = line + (style.lit_line * torso - line) * k
        parts_drawn += [("line", (points[i], points[j]), width, color, k) for i, j in LEG_BONES]
    color, k = look("shoulders")
    if k:
        parts_drawn.append(("line", tuple(points[SHOULDERS]), line + (style.lit_line * torso - line) * k, color, k))
    color, k = look("spine")
    width = line + (style.lit_line * torso - line) * k
    parts_drawn += [("line", (pelvis, neck), width, color, k), ("dot", (neck,), max(joint, width * 0.75), color, k)]
    color, k = look("head")
    parts_drawn.append(("ring", (head, radius), line + (style.lit_line * torso * 0.8 - line) * k, color, k))
    color, k = look("hips")
    parts_drawn.append(("dot", (pelvis,), joint + (style.hip_radius * torso - joint) * k, color, k))
    shapes += sorted(parts_drawn, key=lambda s: s[4])

    # The glow is a wider copy of the figure, blurred at quarter size and added as light.
    small = 4
    glow = np.zeros((h // small + 1, w // small + 1, 3), np.uint8)
    for kind, where, size, color, k in shapes:
        power = style.glow + (style.lit_glow - style.glow) * k
        _shape(glow, kind, where, size * (1.25 if kind == "dot" else 1.8), tuple(c * power for c in color), 1 / small)
    glow = cv2.GaussianBlur(glow, (0, 0), 0.045 * torso / small)
    cv2.add(image, cv2.resize(glow, (glow.shape[1] * small, glow.shape[0] * small))[:h, :w], dst=image)
    for kind, where, size, color, _ in shapes:
        _shape(image, kind, where, size, color)


def _shape(image: np.ndarray, kind: str, where: tuple, size: float, color, scale: float = 1.0) -> None:
    """Drawn at 1/16 pixel precision, so slow movement does not shimmer."""
    def at(p):
        return tuple(int(round(float(v) * scale * 16)) for v in p)
    width = max(1, round(size * scale))
    if kind == "line":
        cv2.line(image, at(where[0]), at(where[1]), color, width, cv2.LINE_AA, 4)
    elif kind == "dot":
        cv2.circle(image, at(where[0]), max(8, round(size * scale * 16)), color, -1, cv2.LINE_AA, 4)
    else:
        cv2.circle(image, at(where[0]), round(where[1] * scale * 16), color, width, cv2.LINE_AA, 4)


FONT = cv2.FontFace("sans")


def _text(image: np.ndarray, text: str, x: float, y: float, size: float, color, weight: int = 400) -> float:
    """Draw text with its baseline at y and return where it ends."""
    end, _ = cv2.putText(image, text, (round(x), round(y)), color, FONT, round(size), weight)
    return end[0]


def _text_width(text: str, size: float, weight: int = 400) -> float:
    return cv2.getTextSize((4000, 400), text, (0, 0), FONT, round(size), weight)[2]


def _label(image: np.ndarray, phase: str, parts: dict[str, Verdict] | None) -> None:
    """Thin strip along the top: the phase, and the one thing to notice."""
    w = image.shape[1]
    tall, pad = round(0.085 * w), 0.04 * w
    # Fades out downwards instead of ending in a hard edge.
    shade = np.linspace(0.25, 1, tall + tall // 2) ** 0.8
    top = image[: len(shade)]
    top[:] = (top * shade[:, None, None]).astype(np.uint8)
    y, size = 0.058 * w, 0.036 * w
    x = _text(image, phase.capitalize(), pad, y, size, TEXT, 700)
    if says := callout(parts):
        r = 0.009 * w
        _shape(image, "dot", ((x + 0.035 * w, y - 0.012 * w),), r, COLORS[says[0]])
        _text(image, says[1], x + 0.056 * w, y, size, TEXT)


def _legend(image: np.ndarray, x: float, y: float, size: float, right: bool = False) -> None:
    """One small row of dots and names, starting at x, or ending there."""
    dot, gap = size * 0.32, size * 1.1
    if right:
        x -= sum(dot * 2 + size * 0.45 + _text_width(t, size) for _, t in LEGEND) + gap * (len(LEGEND) - 1)
    for state, text in LEGEND:
        _shape(image, "dot", ((x + dot, y - size * 0.34),), dot, COLORS[state])
        x = _text(image, text, x + dot * 2 + size * 0.45, y, size, (215, 212, 206)) + gap


def side_by_side(stills: list[np.ndarray], tempo: str) -> np.ndarray:
    """The event frames side by side, with the tempo and legend in a strip underneath."""
    h, w = stills[0].shape[:2]
    gap, strip, back = round(0.012 * w), round(0.10 * w), (24, 22, 20)
    out = np.full((h + strip, w * len(stills) + gap * (len(stills) - 1), 3), back, np.uint8)
    for k, still in enumerate(stills):
        out[:h, k * (w + gap) : k * (w + gap) + w] = still
    y, size = h + 0.062 * w, 0.034 * w
    if len(stills) > 1:
        _text(out, tempo, 0.04 * w, y, size, TEXT)
    _legend(out, out.shape[1] - 0.04 * w, y, size, right=True)
    return out


if __name__ == "__main__":
    main()
