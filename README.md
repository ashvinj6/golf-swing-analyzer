# Golf Swing Analyzer

**One phone video in, measured swing faults and drills out. When it can't see something, it says so.**

![A golf swing with a tracked skeleton. It is green until impact, when the spine turns orange and the hips turn red.](demo/swing.gif)

*My own swing at half speed, paused at impact. Green means nothing was flagged, orange is a likely issue and red is a
clear one. [Watch the full video](demo/swing.mp4).*

## What it says about this swing

This is the tool's real output for the video above, from `analyze.py --ai-frames`. Only the layout is changed.

### 1. Early extension (confidence: high)

| | |
|---|---|
| **Measured** | "Your hips move towards the ball by impact, by 10% of your torso length." |
| **Measured, uncertain** | "You seem to stand up a little by impact. The exact amount is uncertain." |
| **Observed, not measured** | AI: "Your hips seem to shift slightly closer to the ball by impact. Your upper body looks a bit more upright at impact than it was at setup." |
| **Fix** | "Make slow swings with your backside touching a wall or chair, and keep it touching through impact." |
| **Drill** | [Chair Drill for Early Extension](https://www.youtube.com/watch?v=RCJB3YRX4Rg) (not yet checked by a coach) |

Confidence is high because two independent views agree: the measurement, and an AI that looked at the frames without
being told the measurement.

### 2. Quick backswing (confidence: low)

| | |
|---|---|
| **Measured, uncertain** | "Your backswing may be a little quick for your downswing: it measured roughly 2.1 to 1, where about 3 to 1 is typical." |
| **Fix and drill** | "Count "one, two, three" to the top and "one" to the ball." [Count 1, 2, 3 for Tempo](https://www.youtube.com/watch?v=lPQdWjK9ArE) (not yet checked by a coach) |

### What it refused to call a fault

The AI also thought it saw the head dropping and moving away from the ball. Both had been measured and were within
range, so the tool reported them as not confirmed and gave no drill.

### Progress score

```
PROGRESS SCORE: only for comparing your own swings over time
  87 from 9 of 10 measurements, filmed down the line
    -8.1  Hips moving towards the ball
    -4.8  Quick backswing (likely, so counted less)
  Not included, as unreliable in this clip: spine change impact.
  Possible, but too uncertain to count: standing up through impact.
  Compare it only with the same golfer's swings, from the same camera angle, with about the
  same measurements. It does not rate the whole swing, and cannot rank it against another
  swing or golfer.
```

## What it is

An honest golf swing analyzer. It turns a single phone video into biomechanical faults and coaching, and every fault
traces back to one number, one threshold and a stated confidence. It runs offline on a laptop with no special
hardware. The AI step is optional.

Pose models will draw a confident skeleton on almost anything. The hard part is knowing which of the numbers that come
out of it deserve to be believed, and most of this project is about that.

## How it works

```
video → pose tracking → cleaning → swing events → metrics → rules → tips, colors, score
                                        ↑            ↑         ↓
                                   ball check   camera angle   AI cross-check (optional)
```

1. **Pose tracking.** MediaPipe's heavy pose model finds 33 body landmarks in every frame.
2. **Landmark cleaning.** Rejects physically impossible motion, and hands too far apart to both be on the club. Short
   gaps are interpolated, then smoothed with a One Euro filter run forwards and backwards so it adds no lag.
3. **Swing events.** Finds address, top and impact from body movement, each with a confidence and a range of plausible
   frames. Impact is then checked against the picture: it is the last frame with the ball still on its spot.
4. **Metrics.** Up to 11 coached measurements per clip, out of 16, depending on the camera angle. They include tempo, spine angle, hip and head movement, knee flex, balance,
   stance, sway and body turn. Handheld camera drift is measured from the ground around the feet and removed.
5. **Rule-based coaching.** Fixed rules turn measurements into tips. Each rule has one metric and one threshold.
6. **AI cross-check (optional).** Gemini answers fixed questions about six frames without seeing any measurement. Code
   then compares its answers with the rules. A second, lighter model words the explanation and picks a drill from a
   fixed library.
7. **Colored skeleton and score.** Each fault lights up on the body part it belongs to, at the moment it was judged. A
   progress score sums up what was measured reliably.

Each stage saves plain JSON, so any result can be traced back. The details are in the
[technical notes](docs/TECHNICAL.md).

## Design principles

**Confidence decides what gets said.** Every measurement is `ok`, `low_confidence`, `implausible` or `unavailable`, with
reasons. Only an `ok` value that stays past its threshold across its whole plausible range can turn red. Uncertain ones
are worded as uncertain, and unusable ones are skipped with the reason shown.

**"Couldn't see" is a valid answer.** The camera angle is detected first. From behind, the tool won't report stance
width or sway. From the front, it won't report spine angle or movement towards the ball.

**Never coach what can't be measured.** The model's depth estimate once gave a shoulder turn of 128 degrees, so depth
was dropped for that job. Turn now comes from how much narrower the shoulders and hips look than at address, from the
front only, and is labeled approximate. The separation between shoulders and hips at impact can't be seen with one
camera, so it is never reported.

**The AI can't outrank the measurements.** It can't add to, remove or change a measured fault. Anything only the AI saw
is labeled "AI observation, not measured" and stays at low confidence. Its text is checked by code, which cuts
unmeasured numbers, talk of club path or ball flight, claims about consequences, and uncertain findings stated as fact.

**The score knows its limits.** It started as a general swing score, and it put different swings in the wrong order,
because a fault that can't be measured can't cost points. It is now only for comparing one golfer's swings over time,
always shows its coverage, and isn't given at all when too little was measured.

**Failure is tested, not just success.** The tests push every rule past its threshold to prove it fires, then lower the
confidence to prove it backs off. They remove the ball, or stop it leaving, to prove impact falls back to the body
estimate unchanged. They also feed the AI checks the kind of overclaiming they exist to stop.

## Run it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ashvinj6/golf-swing-analyzer.git
cd golf-swing-analyzer
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
curl -fL --create-dirs -o models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task

.venv/bin/python analyze.py --video myswing.mp4
.venv/bin/python -m unittest discover -s tests
```

Film one full-speed swing from directly behind the hands or straight on, with the whole body and the ball in view. Hold
still for half a second before starting, and keep filming for a second after impact.

`--ai` adds AI explanations using the measurements only, and `--ai-frames` also sends six frames. Both need a Gemini
API key, and nothing is sent without one of those flags. See
[AI analysis](docs/TECHNICAL.md#ai-analysis) for setup and privacy.

## Tech stack

- **Python 3.12**
- **MediaPipe** (Pose Landmarker, heavy model) for body tracking
- **OpenCV** for video, optical flow, ball detection and drawing
- **NumPy** for the geometry and signal processing
- **Google Gemini** through `google-genai`, with **Pydantic** schemas for its replies (optional)
- **unittest** for the tests, which need no video, model or API key

## Limitations

- **One camera.** Body turn is an approximation that reads lower than textbook figures, and some things can't be seen
  from a given angle at all.
- **No club tracking.** It knows nothing about club path, club face or ball flight.
- **Rough thresholds.** They were set from a handful of swings, not a study, and haven't been checked against motion
  capture or by a coach.
- **Confidence is a heuristic**, not a probability.
- **Less tested from the front.** Head tracking and the start of the swing are weaker there, so more gets marked as
  uncertain.
- **One real-time swing per clip.** Slow-motion exports don't work.

## Roadmap

- Use the club leaving the ball to pin down address, now the least certain event
- Track progress over time per golfer, refusing to compare swings that don't match
- Add coach-checked drills, and cover the newer faults that have none yet
- Test on more golfers and more front-on clips, then recalibrate the thresholds
- Build a simple web page to upload a swing and explore each fault
