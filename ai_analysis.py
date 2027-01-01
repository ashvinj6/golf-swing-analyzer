"""Combine the fixed-rule tips with an AI's look at the frames.

    1. look()     optional. The AI answers fixed questions about plain frames. It is not shown any
                  measurement, so its agreeing with one means something.
    2. combine()  code, not the AI, compares those answers with the phase 4 tips and
                  sets the source and confidence of every fault. Without a look, every
                  fault is simply "measured".
    3. write()    the AI words the explanations and picks a drill from the library.
                  Code checks every line and falls back to fixed wording if one fails.

The AI therefore cannot add to, drop or change what was measured.
"""
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError, create_model

from coaching import NOT_COACHED, RULES

WRITE_MODEL = "gemini-3.5-flash-lite"  # light, and enough for wording
# Only used when frames are sent. Flash-Lite answered "about the same" to every question on
# both test clips, including a fault that Helium had seen in three looks out of three.
LOOK_MODEL = "gemini-helium"
CANNOT_TELL = "cannot_tell"
LABEL = "AI observation, not measured: "
METRIC_OF = {r.id: r.metric for r in RULES}
# Phase 8 faults have no drills in the library yet, so the AI layer leaves them out.
NO_DRILLS_YET = {r.id for r in RULES if r.clear}
METRICS_WITHOUT_DRILLS = {r.metric for r in RULES if r.clear}
# Phase 4 rules that describe the same fault. Every other rule is its own fault.
FAULT_OF = {"standing_up": "early_extension", "hips_to_ball": "early_extension"}
LEVELS = ["high", "medium", "low"]


@dataclass(frozen=True)
class Check:
    """One neutral question. answers maps each answer to the phase 4 rule (or the
    observed-only fault) it points to, or None if it points to nothing."""
    id: str
    question: str
    answers: dict[str, str | None]


CHECKS = [
    Check("hips", "Compare the back edge of the golfer's hips at IMPACT with ADDRESS. Where is it now?",
          {"closer_to_ball": "hips_to_ball", "about_the_same": None, "farther_from_ball": None}),
    Check("torso", "Compare the forward bend of the upper body at IMPACT with ADDRESS.",
          {"more_upright": "standing_up", "about_the_same": None, "more_bent": None}),
    Check("head_sideways", "Compare the head's horizontal position at IMPACT with ADDRESS.",
          {"closer_to_ball": "head_forward", "about_the_same": None, "farther_from_ball": "head_back"}),
    Check("head_height", "Compare the head's height at IMPACT with ADDRESS.",
          {"higher": "head_lifts", "about_the_same": None, "lower": "head_drops"}),
    Check("setup_bend", "How far is the golfer bent forward from the hips at ADDRESS?",
          {"very_upright": "setup_upright", "ordinary": None, "bent_far_over": "setup_bent"}),
    Check("setup_back", "What shape is the back at ADDRESS?",
          {"clearly_rounded": "rounded_back", "fairly_straight": None}),
    Check("lead_arm", "Is the lead arm (the one nearer the target) bent at the elbow at TOP?",
          {"clearly_bent": "lead_arm_bent", "fairly_straight": None}),
    # Not asked: whether the club comes down "over the top". On the first two real clips the
    # answer changed when the same frames were sent again.
]

# What an answer means in words, used when the AI's own note fails a check.
PLAIN = {
    "hips_to_ball": "the hips may be closer to the ball at impact than at address.",
    "standing_up": "the upper body may be more upright at impact than at address.",
    "head_forward": "the head may be closer to the ball at impact than at address.",
    "head_back": "the head may be farther from the ball at impact than at address.",
    "head_lifts": "the head may be higher at impact than at address.",
    "head_drops": "the head may be lower at impact than at address.",
    "setup_upright": "the setup may be a little upright.",
    "setup_bent": "the setup may be bent over a little far.",
    "rounded_back": "the back may be rounded at address.",
    "lead_arm_bent": "the lead arm may be bent at the top.",
}


@dataclass
class Fault:
    id: str
    name: str
    source: str               # measured, observed or both
    confidence: str           # high, medium or low
    explanation: str          # fixed wording until write() replaces it
    measured: list[str] = field(default_factory=list)      # the phase 4 tips, word for word
    observation: str | None = None                         # labelled and hedged
    conflict: str | None = None
    drill: str = ""
    rules: list[str] = field(default_factory=list)
    hedged: bool = True
    # The rules whose own measurement is uncertain. Agreement with the AI does not change this.
    hedged_rules: list[str] = field(default_factory=list)


@dataclass
class Combined:
    faults: list[Fault]       # most certain first
    not_confirmed: list[str]  # the AI saw it, the measurement says otherwise


class UnusableAnswer(Exception):
    """The API replied, but not with something that can be used."""


# ---- drill library ----

def load_library(path: Path) -> dict:
    """Read the drill library, stopping on any mistake a hand edit could leave."""
    try:
        lib = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"Cannot read the drill library {path}: {e}")
    needed = {FAULT_OF.get(r.id, r.id) for r in RULES if r.id not in NO_DRILLS_YET} | {
        FAULT_OF.get(t, t) for c in CHECKS for t in c.answers.values() if t}
    needed_words = set(lib["faults"]) - set(_SUBJECT)
    problems = [f"no entry for fault '{f}'" for f in sorted(needed - set(lib["faults"]))]
    problems += [f"fault '{f}' has no entry in _SUBJECT in ai_analysis.py" for f in sorted(needed_words)]
    for name, f in lib["faults"].items():
        if not f["drills"]:
            problems.append(f"fault '{name}' has no drill")
        problems += [f"fault '{name}' uses unknown drill '{d}'" for d in f["drills"] if d not in lib["drills"]]
    for name, d in lib["drills"].items():
        if not d.get("text") or not str((d.get("video") or {}).get("url", "")).startswith("https://"):
            problems.append(f"drill '{name}' needs text and an https video url")
    if problems:
        raise SystemExit(f"Problems in {path}:\n  " + "\n  ".join(problems))
    return lib


# ---- step 1: look ----

LOOK_SYSTEM = """You compare still frames from one golf swing, filmed from behind the golfer looking down the \
target line. The ball is to one side of the golfer. Every frame shows the same area of the scene, already \
corrected for camera movement, with the same numbered grid drawn on it, so a body part that is at a different \
place on the grid has really moved.

Answer each question only from what is visible. Use the grid to compare positions before you answer. Ordinary \
swings and unusual ones are equally likely, and "about the same" is a normal answer. Use cannot_tell when the \
view is blocked or blurred, or the difference is too small to be sure of.

For each question also write a note: one short sentence to the golfer on what the frames show, worded as an \
impression ("your hips look...", "seems", "may"). No numbers, no mention of the grid, no advice. Do not comment \
on how far the shoulders or hips turn: that cannot be judged from this angle."""


def look(client, frames: list[tuple[str, bytes]]) -> tuple[dict[str, dict], dict]:
    """frames are (label, JPEG bytes) in swing order. Returns each check's answer and
    note, and the token usage."""
    answer_types = {
        c.id: (create_model(f"{c.id}_answer", answer=(Literal[(*c.answers, CANNOT_TELL)], ...), note=(str, ...)), ...)
        for c in CHECKS}
    content = []
    for label, jpeg in frames:
        content += [label, types.Part.from_bytes(data=jpeg, mime_type="image/jpeg")]
    content.append("\n".join(f"{c.id}: {c.question}" for c in CHECKS))
    reply, usage = _ask(client, LOOK_MODEL, LOOK_SYSTEM, content, create_model("Look", **answer_types))
    return reply.model_dump(), usage


# ---- step 2: combine ----

def combine(coaching: dict, looked: dict[str, dict] | None, library: dict) -> Combined:
    """coaching is the phase 4 file. Its tips decide what counts as measured. looked is
    None if the AI was not shown the frames."""
    tips = {t["rule"]: t for t in coaching["tips"] if t["rule"] not in NO_DRILLS_YET}
    in_range = {m["metric"] for m in coaching["no_tip"]}
    judged = in_range | {t["metric"] for t in tips.values()}
    seen, denied = {}, set()
    for c in CHECKS if looked else ():
        a = looked[c.id]
        if a["answer"] == CANNOT_TELL:
            continue
        target = c.answers[a["answer"]]
        if target:
            seen[target] = a["note"]
        denied |= {t for t in c.answers.values() if t and t != target}

    faults, not_confirmed = {}, []
    for rule, tip in tips.items():
        fid = FAULT_OF.get(rule, rule)
        f = faults.setdefault(fid, Fault(fid, library["faults"][fid]["name"], "measured", "low", "", hedged=False))
        f.rules.append(rule)
        f.measured.append(tip["text"])
        f.hedged |= tip["hedged"]
        if tip["hedged"]:
            f.hedged_rules.append(rule)
    for f in faults.values():
        agree, against = [r for r in f.rules if r in seen], [r for r in f.rules if r in denied]
        f.explanation = " ".join(f.measured)
        if agree:
            f.source = "both"
            f.confidence = "medium" if against else "high"
            f.observation = LABEL + " ".join(_observation(r, seen[r]) for r in agree)
        else:
            f.confidence = "low" if f.hedged or against else "medium"
        if against:
            f.conflict = ("The measurements and the AI's look at the frames only partly agree on this."
                          if agree else
                          "The AI did not see this in the frames, so the measurement and the frames disagree. "
                          "Check it on the video before working on it.")
    for target, note in seen.items():
        fid = FAULT_OF.get(target, target)
        if fid in faults:
            continue
        name = library["faults"][fid]["name"]
        if METRIC_OF.get(target) in judged:
            where = "within range" if METRIC_OF[target] in in_range else "the other way"
            not_confirmed.append(f"{name}: the AI thought it saw this, but {METRIC_OF[target]} measured {where}, "
                                 "so it is not counted as a fault.")
            continue
        text = LABEL + _observation(target, note)
        faults[fid] = Fault(fid, name, "observed", "low", text, observation=text, rules=[target])

    order = list(library["faults"])
    ranked = sorted(faults.values(), key=lambda f: (LEVELS.index(f.confidence), f.source == "observed",
                                                    order.index(f.id)))
    for f in ranked:
        f.drill = library["faults"][f.id]["drills"][0]
    return Combined(ranked, not_confirmed)


def _observation(target: str, note: str) -> str:
    """The AI's note, or fixed wording if the note cannot be shown."""
    bad = problem_with(note, "", hedge=True) or unsupported(note, [FAULT_OF.get(target, target)])
    text = PLAIN[target] if bad else note.strip()
    return text[0].upper() + text[1:]


# ---- step 3: write ----

WRITE_SYSTEM = """You write short, plain feedback for an amateur golfer. The faults, their order, their source and \
their confidence are already decided. Do not add, drop, reorder or re-judge them.

For each fault:
- explanation: one or two short sentences that only describe what was measured or seen for that fault. Everyday words, and every sentence names the body part or the movement.
- drill_id: the best fit from that fault's allowed_drills.

Rules:
- "measured" lines are the source of truth. You may repeat a number that appears in that fault's measured lines, \
rounded no further. Use no other numbers, and do not work any out.
- Where hedge is true, word it as uncertain ("seems", "may", "looks like"). Never state it as fact. Each measured \
line has its own hedge: where it is true, hedge that part even if the confidence is high or the frames agree.
- A fault whose source is "observed" was not measured. Say it is only an impression from the frames.
- Do not mention how far the shoulders or hips turn, X-factor, or the gap between shoulders and hips.
- Never say what a fault causes, affects or leads to, and never say why it matters. Nothing was measured about the club, the clubface, the club path, contact, ball flight, distance, power, control, consistency, timing, weight or balance, so do not mention any of them.
- No links, no video names, and no drills in the explanation.

summary: two or three sentences. The first sentence must contain the first fault's name exactly as given. If there \
are no faults, say that nothing measured was past its threshold, without calling the swing perfect."""


class _Item(BaseModel):
    fault_id: str
    explanation: str
    drill_id: str


class _Report(BaseModel):
    summary: str
    faults: list[_Item]


def write(client, combined: Combined, metrics: list[dict], library: dict, frames_seen: bool) -> tuple[str, list[str], dict]:
    """Fill in the explanation and drill of each fault. Returns the summary, what had
    to be replaced with fixed wording, and the token usage."""
    allowed = {f.id: library["faults"][f.id]["drills"] for f in combined.faults}
    request = {
        "faults": [{"fault_id": f.id, "name": f.name, "source": f.source, "confidence": f.confidence,
                    "hedge": must_hedge(f),
                    "measured": [{"text": text, "hedge": rule in uncertain_rules(f)}
                                 for rule, text in zip(f.rules, f.measured)], "observation": f.observation,
                    "conflict": f.conflict,
                    "allowed_drills": {d: library["drills"][d]["text"] for d in allowed[f.id]}}
                   for f in combined.faults],
        "metrics_for_context": [{k: m[k] for k in ("name", "value", "unit", "status")}
                                for m in metrics if m["name"] not in NOT_COACHED and m["name"] not in METRICS_WITHOUT_DRILLS],
    }
    reply, usage = _ask(client, WRITE_MODEL, WRITE_SYSTEM, json.dumps(request, indent=1, ensure_ascii=False), _Report)
    items = {i.fault_id: i for i in reply.faults}
    replaced = [f"{i}: not one of the faults, ignored" for i in items if i not in allowed]
    for f in combined.faults:
        item = items.get(f.id)
        if item is None:
            replaced.append(f"{f.id}: explanation missing")
            continue
        if item.drill_id in allowed[f.id]:
            f.drill = item.drill_id
        else:
            replaced.append(f"{f.id}: drill '{item.drill_id}' is not allowed for it")
        text, cut = keep_supported(item.explanation, [f.id], " ".join([f.name, *f.measured]))
        replaced += [f"{f.id}: cut \"{s}\" ({why})" for s, why in cut]
        why = problem_with(text, " ".join(f.measured), must_hedge(f)) or overstated(text, [f])
        if why:
            replaced.append(f"{f.id}: explanation {why}")
        else:
            f.explanation = (LABEL if f.source == "observed" else "") + text
    summary, cut = keep_supported(
        reply.summary, list(allowed), " ".join(t for f in combined.faults for t in (f.name, *f.measured))) \
        if allowed else (reply.summary.strip(), [])
    replaced += [f"summary: cut \"{s}\" ({why})" for s, why in cut]
    why = problem_with(summary, " ".join(m for f in combined.faults for m in f.measured),
                       any(must_hedge(f) for f in combined.faults)) or overstated(summary, combined.faults)
    first = re.split(r"(?<=[.!?])\s", summary)[0].lower()
    if not why and combined.faults and combined.faults[0].name.lower() not in first:
        why = "does not lead with the first fault"
    if why:
        replaced.append(f"summary: {why}")
        summary = plain_summary(combined, frames_seen)
    return summary, replaced, usage


def plain_summary(combined: Combined, frames_seen: bool) -> str:
    if not combined.faults:
        return "Nothing that could be measured was past its threshold."
    top = combined.faults[0]
    how = {"both": "It was measured and also seen in the frames.",
           "measured": "It was measured, but not backed up by the frames." if frames_seen else "It was measured.",
           "observed": "It was only seen in the frames, not measured."}[top.source]
    return f"The first thing to look at is {top.name}. {how}"


def must_hedge(f: Fault) -> bool:
    """Whether the text as a whole needs a hedge. overstated() checks each part."""
    return f.source == "observed" or f.conflict is not None or f.hedged


def uncertain_rules(f: Fault) -> list[str]:
    """The parts of a fault that may never be stated as fact."""
    return f.rules if f.source == "observed" or f.conflict is not None else f.hedged_rules


# ---- checks on the AI's text ----

_LINK = re.compile(r"https?:|www\.|youtu|\.com\b", re.I)
_NEVER_COACHED = re.compile(
    r"x[- ]?factor|separation|\bcoil|\brotat|(shoulder|hip|body|torso|chest)s?[- ]turn"
    r"|\bturn\w*\s+(?:\w+\s+){0,2}(shoulder|hip|body|torso|chest)|(shoulder|hip|torso|chest)s?\s+(?:\w+\s+)?turn", re.I)
_HEDGE = re.compile(r"\b(may|might|could|seems?|seemed|appears?|looks?|possibly|perhaps|probably|likely|roughly|"
                    r"impression)\b", re.I)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def problem_with(text: str, source: str, hedge: bool) -> str | None:
    """Why this text cannot be shown, or None. source holds the only numbers allowed."""
    if not text.strip():
        return "has nothing usable left"
    if _LINK.search(text):
        return "contains a link"
    if _NEVER_COACHED.search(text):
        return "mentions something that is never coached"
    if extra := set(_NUMBER.findall(text)) - set(_NUMBER.findall(source)):
        return f"has numbers that were not measured: {', '.join(sorted(extra))}"
    if hedge and not _HEDGE.search(text):
        return "states something uncertain as fact"
    return None


# What each fault is about. A sentence must mention it, and no other part of the body.
_SUBJECT = {
    "early_extension": r"hips?|pelvis|backside|stand(s|ing)?( \w+)? up|upright|forward bend|upper body|early extension",
    "head_forward": r"head", "head_back": r"head", "head_drops": r"head", "head_lifts": r"head",
    "setup_upright": r"upright|forward bend|bend|setup|stand", "setup_bent": r"bent|forward bend|bend|setup",
    "tempo_quick": r"backswing|tempo", "tempo_slow": r"backswing|tempo",
    "rounded_back": r"back|rounded", "lead_arm_bent": r"arm|elbow",
}
_BODY = re.compile(r"\b(hips?|pelvis|backside|head|neck|eyes?|shoulders?|chest|arms?|elbows?|wrists?|hands?|grip|knees?|"
                   r"legs?|foot|feet|heels?|toes?|spine|upper body|lower body)\b", re.I)
# Things nothing here measures.
_UNMEASURED = re.compile(
    r"\b(club\w*|face|path|plane|shaft|lag|strik\w*|struck|contact|impact position|compress\w*|ball[- ]?flight|flight|"
    r"trajector\w*|launch|spin|shots?|slic\w*|hook\w*|fade\w*|draws?|push\w*|pull\w*|shank\w*|thin|fat|top(ped|ping)|"
    r"distance|yards?|yardage|power\w*|speed|accura\w*|aim\w*|direction|target|consisten\w*|control\w*|timing|rhythm|"
    r"weight|balance\w*|pressure|stab\w*|solid\w*|efficien\w*|pain|injur\w*|strain\w*|muscles?)\b", re.I)
# Cause and effect, which nothing here measures either.
_CONSEQUENCE = re.compile(
    r"\b(affect\w*|effects?|caus\w*|leads? to|leading to|results?|resulting|makes?|making|made|prevent\w*|hurts?|harm\w*|"
    r"helps?|hard(er)?|difficult\w*|easier|trouble|problems?|costs?|robs?|los(e|es|ing) (your|you|some|a)|throws?|reduc\w*|"
    r"increas\w*|improv\w*|better|worse|because|therefore|thus|so that|which (can|may|might|could|will)|"
    r"this (can|may|might|could|will)|impacts|influenc\w*|forc\w*|allow\w*|requir\w*|compensat\w*)\b", re.I)
# Neutral words the AI may use besides those already in the fault's own fixed wording.
# Blocking bad phrases is not enough, as there is always another way to say "you will miss".
# A word missing here only means a sentence is replaced by fixed wording.
_PLAIN_WORDS = set("""a an the and or but though although while as at by in into of on to from through during than then that
this these it its is are was were be been being has have had do does did not no for like well you your yours there here with within
about around roughly approximately nearly almost some somewhat slightly little bit small lot more less most much very
quite fairly rather too also both each first second main other another same one two
may might could can seem seems seemed appear appears appeared look looks looked looking likely possibly perhaps probably
measure measures measured measurement measurements measuring show shows shown showed showing see seen saw frames frame
video swing swings golfer impression amount exact exactly uncertain certain unsure sure sign signs fault faults
position height place level compared compare comparing comes come coming gets get getting goes go going
move moves moved moving movement drift drifts drifting shift shifts shifting slide slides sliding
closer nearer farther further toward towards away forward forwards back backward backwards up down upward downward
higher lower up rise rises rising lift lifts lifting drop drops dropping dip dips dipping
stand stands standing stood upright taller straighten straightens straightening bend bends bent bending lose loses losing lost
start starts starting setup address top impact backswing downswing tempo ratio time times quick quickly quicker fast faster
slow slowly slower compared typical usual usually normal ordinary degrees degree percent torso length body upper""".split())


# The words that show a clause is about one measurement, for rules that share a fault.
_ABOUT = {"standing_up": r"stand\w*|stood|upright|taller|straighten\w*|forward bend|bend|upper body",
          "hips_to_ball": r"hips?|pelvis|backside"}


def overstated(text: str, faults: list[Fault]) -> str | None:
    """Why the text states an uncertain measurement as fact, or None. Every clause about it
    needs its own hedge: one "seems" does not cover the rest of the text."""
    clauses = re.split(r"[.!?;]\s+|,?\s+(?:and|but|while)\s+|,\s+(?=you\b|your\b)", text.strip(), flags=re.I)
    for f in faults:
        for rule in uncertain_rules(f):
            about = re.compile(rf"\b({_ABOUT.get(rule) or _SUBJECT[f.id]})\b", re.I)
            for c in clauses:
                # Naming the fault, as the summary must, is not a claim about the amount.
                if about.search(re.sub(re.escape(f.name), "", c, flags=re.I)) and not _HEDGE.search(c):
                    return f"states an uncertain measurement as fact: \"{c.strip()}\""
    return None


def unsupported(sentence: str, faults: list[str], wording: str = "") -> str | None:
    """Why a sentence says more than was measured or seen for these faults, or None.
    wording is the fixed text of those faults, whose words are always allowed."""
    if m := _UNMEASURED.search(sentence):
        return f"'{m.group()}' was not measured"
    if m := _CONSEQUENCE.search(sentence):
        return f"'{m.group()}' claims a consequence"
    subject = re.compile(rf"\b({'|'.join(_SUBJECT[f] for f in faults)})\b", re.I)
    if not subject.search(sentence) and not re.search(r"\bexact amount\b", sentence, re.I):
        return "not about the fault"
    for m in _BODY.finditer(sentence):
        if not subject.fullmatch(m.group()):
            return f"'{m.group()}' is not part of the fault"
    # Word by word, for anything the lists above did not think of.
    fixed = " ".join([wording, *(t for k, t in PLAIN.items() if FAULT_OF.get(k, k) in faults)])
    known = _PLAIN_WORDS | set(_words(fixed))
    if new := [w for w in _words(sentence) if w not in known and not subject.fullmatch(w)]:
        return f"'{new[0]}' goes beyond what was measured"
    return None


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower().replace("'s", "").replace("\u2019s", ""))


def keep_supported(text: str, faults: list[str], wording: str) -> tuple[str, list[tuple[str, str]]]:
    """The sentences that stick to these faults, and the ones cut with the reason."""
    kept, cut = [], []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        why = unsupported(s, faults, wording) if s else None
        if why:
            cut.append((s, why))
        elif s:
            kept.append(s)
    return " ".join(kept), cut


# ---- API ----

def _ask(client: genai.Client, model: str, system: str, content, schema: type[BaseModel]):
    config = types.GenerateContentConfig(
        system_instruction=system, response_mime_type="application/json",
        response_json_schema=schema.model_json_schema(), max_output_tokens=16000,
        thinking_config=types.ThinkingConfig(thinking_level="medium"))
    for attempt in (1, 2):  # a reply that misses the schema can succeed when sent again
        r = client.models.generate_content(model=model, contents=content, config=config)
        reason = r.candidates[0].finish_reason if r.candidates else None
        if reason != types.FinishReason.STOP:
            raise UnusableAnswer(f"the reply stopped early ({reason.name if reason else 'request blocked'})")
        try:
            reply = schema.model_validate_json(r.text or "")
        except ValidationError:
            continue
        u = r.usage_metadata
        return reply, {"model": r.model_version, "input_tokens": u.prompt_token_count,
                       "output_tokens": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)}
    raise UnusableAnswer("the reply did not match the expected format")


def as_dict(combined: Combined, library: dict) -> dict:
    """What is saved: the drill's text and link always come from the library."""
    return {"faults": [{k: v for k, v in asdict(f).items() if k != "drill"}
                       | {"drill_id": f.drill, "drill": library["drills"][f.drill]} for f in combined.faults],
            "not_confirmed": combined.not_confirmed}
