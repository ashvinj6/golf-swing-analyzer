# Technical notes

How each stage works, what it writes and where it falls short. The
[README](../README.md) has the overview. Run every command from the repository root.

Phase 1 tracks the golfer in a down-the-line swing video, draws the skeleton on
it, and saves the raw and cleaned landmarks. Phase 2 finds the frames of address,
top of backswing and impact. Phase 3 measures the swing at those frames. Phase 4
gives tips from those measurements, by fixed rules. Phase 5 is optional: an AI
explains the measured faults and picks drills, and can also check the frames by eye.
Phase 6 colors the skeleton by what was measured. Phase 7 confirms impact from the ball.
Phase 8 adds knee flex, head height, balance, stance width and sway.
Phase 9 measures shoulder turn, hip turn and X-factor, from face-on only.
Phase 10 gives a progress score, for comparing your own swings over time.

## Setup

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
    curl -fL --create-dirs -o models/pose_landmarker_heavy.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task

## Run

    .venv/bin/python analyze.py --video myswing.mp4

Runs phases 1 to 4 and 6 to 10, and prints the event frames, tips and progress score, all offline. `--ai` adds phase 5.
`--view` opens the event
overlay afterwards, `--verbose` shows what each phase prints, and `--reuse-tracking`
skips the slow tracking phase if this video has already been through it. The phases
can also be run one at a time, as below.

## Tracking

    source .venv/bin/activate
    python main.py --video myswing.mp4          # add --view to open the viewer after
    python viewer.py output/myswing_overlay.mp4 # step through frame by frame
    python main.py --video myswing.mp4 --mode image

Writes to `output/`: `<name>_overlay.mp4`, `<name>_landmarks.json` (one entry per
frame, format described in `export.py`) and `<name>_frames/` (evenly spaced stills).

`--mode image` runs each frame on its own, with no smoothing over time. It is
jittery, but shows whether the default mode is lagging in the downswing. Its
files are saved separately, with `_image` in the name.

In the overlay, blue is the golfer's left and red their right. Hollow yellow
circles are landmarks the model has low confidence in.

## Cleaning

`clean.py` runs after detection. The raw landmark file is never altered. It adds:

- `<name>_clean_landmarks.json`: same format as the raw file
- `<name>_quality.json`: hand trust (0-1) per frame, and the status of every landmark
- `<name>_clean_overlay.mp4`: magenta rings are interpolated points, red crosses
  are rejected points in gaps too long to fill (skip with `--no-clean-overlay`)

It rejects physically impossible motion and hands too far apart to both be on the
club. If one of those hands is hidden it drops that one, otherwise both. It then interpolates gaps up to 0.1 s, then
smooths with a One Euro filter run forwards and backwards so it adds no lag. All
thresholds are in `CleanConfig`, in torso lengths and seconds.

In unfilled gaps, rejected points keep their raw value, so check `status`.
`visibility` in the cleaned file is the model's own value; use `hand_trust` instead.

What it cannot fix:

- **Errors that move plausibly with the hands still close together.** If both
  wrists drift off as a pair, or one is only slightly off, nothing flags it.
- **A hand really off the club.** A one-handed finish is treated as a tracking
  error and gets low trust. The check assumes a normal two-handed grip.
- **Errors that last.** A joint other than the hands that is wrong for longer than
  about 0.1 s can be kept, with the frames around it blended into it. For hands,
  the grip check marks these unresolved instead.
- **Hidden hands.** Positions stay guesses, just smoother ones. Trust drops only
  as far as the model's own visibility does.
- **Lag in the raw tracking.** Hands still trail the blur in the downswing.

## Swing events

    python detect_events.py --video myswing.mp4   # after main.py on the same video

Reads the cleaned landmarks and quality file and writes `<name>_events.json`,
`<name>_events_overlay.mp4` (a banner on each event frame, a timeline along the
bottom) and `<name>_events.jpg` (the event frames side by side). Thresholds are in
`EventConfig` in `events.py`.

- **Address**: the last frame before the shoulders, hips and well-tracked hands
  start speeding up.
- **Top**: the highest hand position before the fastest part of the downswing,
  checked against the largest shoulder turn. If the hands pause there for more than
  0.2 s, it is the end of the pause, and `pause_s` gives its length.
- **Impact**: after the hands are dropping fastest, when they are back nearest their
  address position and the lead wrist is lowest, checked against the shoulders
  returning to their address angle.

`confidence` is a heuristic score, not a probability. `frame_range` gives the
frames that are about as plausible. An event that cannot be found has frame null.

Limits:

- **Address is the least certain.** The club is not tracked, so its first movement
  is only seen once the body follows. Leave at least half a second of stillness
  at the start of the clip.
- **Impact falls between frames.** At 60 fps the ball can leave up to 17 ms after
  the reported frame.
- **One swing per clip.** With a full-speed practice swing in the clip, the one
  with the fastest hands is used.
- **Slowed-down exports will fail**, because the time limits assume real time.

## Metrics

    python measure_swing.py --video myswing.mp4   # after detect_events.py

Writes `<name>_metrics.json` and `<name>_metrics.jpg` (event frames with the angles
drawn on). Angle
conventions are at the top of `metrics.py`; normal ranges are in `MetricConfig`.

Each metric has a `status`: `ok`, `low_confidence` (rests on an uncertain event or
landmark), `implausible` (probably a measurement error) or `unavailable`, with
`reasons`. `value_range` shows how far the value moves if the event frames are off;
it does not include error in the pose itself.

- **Tempo and spine tilt** need no depth guess and are the most dependable. Tempo is
  `unavailable` when there is a pause at the top, as the ratio then depends on
  whether the pause counts as backswing.
- **Movement** (hips towards the ball, head towards the ball, head rise) is a
  percentage of torso length, corrected for camera drift using the ground by the
  feet (`camera.py`). The head is matched by its picture (`head.py`) because the face
  landmarks slide off the face near impact. The hips have no such check: compared
  with the outline of the body they may read 3 to 4% too far towards the ball.
  Movement towards the target cannot be seen from this angle.
- **Shoulder turn, hip turn and X-factor** are only measured from face-on; see below.
- **Separation at impact is not measured.** One camera cannot tell open from closed there.
- **Spine change at impact** moves several degrees within a few frames, so it is
  sensitive to the exact impact frame.

## Coaching

    python coach_swing.py --video myswing.mp4   # after measure_swing.py

Prints the tips and writes `<name>_coaching.json`. Rules are in `coaching.py`: each
belongs to one metric and fires past one threshold in `CoachingConfig`.

- `ok` metrics give a firm tip, or a hedged one if the plausible range reaches back
  across the threshold.
- `low_confidence` metrics give a hedged tip.
- `implausible` and `unavailable` metrics are skipped and listed with the reason.
- Separation at impact is never coached on. Turn and X-factor only give tips from face-on.

The thresholds are rough working values, not published standards.

## Colored skeleton

    python color_swing.py --video myswing.mp4   # after measure_swing.py

Writes `<name>_colored.jpg` (address, top, impact and finish) and `<name>_colored_overlay.mp4`,
the whole swing at half speed. No AI is used.

- **Green:** nothing flagged. This is the resting color of the whole skeleton, so it also
  covers parts that were not measured, not certain, or not judged at that moment. The
  printed report still tells those apart. **Red:** a phase 4 rule fires firmly.
- **Orange:** the value is past a fault threshold, but not certain enough for red (phase 4
  would hedge the tip). Low confidence alone is never orange.
- In the video each verdict lights up at the moment it was judged, holds briefly, then fades
  back to green. The label shows only the most important one. `Style` in
  `color_swing.py` holds the looks: speed, hold times, brightness, line widths and glow.
- Clips under 40 fps are slowed less than half, so they do not look choppy.
- Spine: forward bend at address, and its change at impact. Head and hips: movement by
  impact. Legs: knee flex or stance width at address. At the finish, the head shows its
  height over the whole swing and the hips show balance. Sway shows at the top, from
  face-on only. Tempo is text only, under the stills.
- Shoulder turn and X-factor color the shoulder line at the top, and hip turn the hips, from
  face-on only. Separation at impact never colors anything.
- Thresholds are those in `MetricConfig` and `CoachingConfig`.

Red at impact needs impact itself to be certain, which in practice means the ball was found
(see below). Without it, expect orange and green.

## Impact from the ball

`detect_events.py` looks for the ball, unless given `--no-ball`. The ball is the one
ball-sized thing on the ground in front of the golfer that is there before impact and gone
after it. Balls in a basket or lying on the mat stay put, so they are never candidates.

- Where it looks depends on the camera angle: beside the feet from down the line, in front of
  them (lower in the picture) from face-on, and both in between. From face-on the ball may
  also look bigger, as it is nearer the camera.
- If several things change there (a shadow, a shoe), the one that leaves at impact is used.
- Impact is the last frame with the ball still on its spot; it leaves before the next one.
- If that is within 0.06 s of the estimate from the body, impact moves to it and its
  confidence becomes 0.9. That number is a chosen setting, not a measured success rate.
- If they disagree, or no single ball is found, impact is left exactly as the body gave it.
  The reason is in the notes in `<name>_events.json`.
- It needs at least about 0.2 s of video after impact and a ball that contrasts with the ground.
- A certain impact does not make everything certain: a metric can still be hedged for another
  reason, such as an uncertain address or the 3D estimate disagreeing.

Settings are in `BallConfig` in `ball.py`.

## Body faults and camera view

`measure_swing.py` also measures these, in `body_faults.py`:

| Metric | What it is | Camera |
|---|---|---|
| `knee_flex_address` | hip-knee-ankle angle, 180 is straight | down the line |
| `head_lift_swing`, `head_dip_swing` | highest and lowest the head gets before impact | any |
| `finish_drift` | how far the hips or lead foot wander from 0.5 to 1.0 s after impact | any |
| `stance_width_address` | ankle to ankle, % of shoulder width | face-on |
| `hip_sway_top`, `head_sway_top` | movement away from the target by the top | face-on |

- `view.py` decides the camera view at address from how wide the shoulders and hips look.
  A metric the camera cannot see is `unavailable`, with the reason, and never colored.
- From face-on, forward bend and movement towards the ball are held back for the same reason.
- Some head dip in the downswing is normal: a skilled golfer measured 12 to 14%.
- Leaning straight towards or away from the camera at the finish does not show.
- Film at least a second after impact, or the finish is hedged or skipped.
- **The thresholds are rough.** They were set from seven swings by five golfers. A value just
  past one is only ever "likely"; it must be past by a further margin (`..._clear` in
  `CoachingConfig`) to be red.

## Turn and X-factor

`turn.py` measures how far the shoulders and hips turn by the top, from a face-on camera.
From any other angle they are `unavailable` ("couldn't see").

It uses no depth. Seen from the front, a line of shoulders or hips turned by some angle
looks as wide as its width at address times the cosine of that angle. X-factor is shoulder
turn minus hip turn.

**These are approximate.** Use them to compare your own swings filmed the same way.

- They read lower than textbook degrees: a skilled golfer measured about 70, 45 and 25. The
  limits in `CoachingConfig` are on this scale, and rest on two swings by that one golfer.
- Stand square to the camera at address. Each degree off moves the turn by about one, and
  `value_range` allows for 10. X-factor moves less, as both lines shift together.
- Small turns are vague, so hips that hardly turn can only ever be "likely".
- Confidence is never above 0.6.
- The AI layer is not given these, and may not mention them.

## Progress score

**Only for comparing one golfer's own swings over time. It cannot rank different swings or
golfers.** Two scores are comparable only for the same golfer, the same camera angle and
similar coverage. It covers only what could be measured in that clip, so a worse swing can
score higher because its faults were not seen, and it does not rate the whole swing.

    python score_swing.py --video myswing.mp4   # after measure_swing.py

Prints a score from 0 to 100 and writes `<name>_score.json`, with these limits, the camera
angle and the measurements used (`scored_on`) beside the number. It starts at 100, and each
fault found by the coaching rules takes points off:

    points = weight of the measurement x severity x certainty

- **Weight** is how much the fault matters: early extension and tempo most.
- **Severity** starts at 0.2 at the threshold and rises evenly to 1 far past it.
- **Certainty** is 1 for a firm fault and 0.5 for a likely one.
- Only `ok` measurements count. Low-confidence faults are listed as possible and cost
  nothing, and neither does anything the camera could not see.
- Measurements of the same movement, such as standing up and hips moving to the ball, are
  charged once, at the costliest.
- There is no score with fewer than 6 reliable measurements, or if they make up less than
  60% of the weight this camera angle can show.

Weights and limits are rough, and are in `ScoreConfig` in `scoring.py`.

## AI analysis

    python analyze.py --video myswing.mp4 --ai          # numbers only: 1 request
    python analyze.py --video myswing.mp4 --ai-frames   # the AI also looks: 2 requests
    python ai_swing.py --video myswing.mp4 --dry-run    # save the frames, send nothing

Add `--reuse-tracking` if the video has been through phase 1 already.

**What is sent.** `--ai` sends the measurements and the phase 4 tips to Google's Gemini
API, and no pictures. `--ai-frames` also sends six cropped frames of the golfer (and
whatever is behind them); `<name>_ai_frames.jpg` is exactly those pictures. Without either
flag nothing is sent.

**Free keys are not private.** With a free Gemini key, Google may use what you send to
improve its products, and human reviewers may see it. With billing turned on it does not.
Terms: https://ai.google.dev/gemini-api/terms

**Key.** Put `GEMINI_API_KEY=...` in a file called `.env` in this folder (git ignores it), or
set it in the environment, which wins. To keep it in the macOS Keychain instead of a file:

    security add-generic-password -U -a "$USER" -s golf-swing-analyzer -w   # asks for the key
    GEMINI_API_KEY="$(security find-generic-password -s golf-swing-analyzer -w)" \
        python analyze.py --video myswing.mp4 --ai

Two models are used, set at the top of `ai_analysis.py`. Flash-Lite writes the text, and is
the only one `--ai` uses. With `--ai-frames`, the stronger Gemini Helium looks at the
pictures, because Flash-Lite answered "about the same" to everything on the test clips.
Your own limits are at https://aistudio.google.com/rate-limit.

How it works (`ai_analysis.py`):

1. With `--ai-frames` only, the AI looks once and answers seven fixed questions about plain
   frames. It is not shown any
   measurement, because agreeing with a number it has already read would mean nothing.
2. Code compares the answers with the phase 4 tips and sets each fault's source and
   confidence. `both` is high, or medium if they only partly agree. Measured only is
   medium for a firm tip and low for a hedged one. Observed only is always low.
3. The AI words the explanations and picks a drill from `drills.json`. Text with a link,
   a number that was not measured, a never-coached topic, or an uncertain fault stated
   as fact is replaced by fixed wording, and the report says so.
   Sentences that claim a consequence, name something never measured (club path, contact,
   ball flight, balance and so on) or drift to another part of the body are cut.
   So is any sentence with a word that is neither in the measured text nor in a short list
   of neutral words, since no list of forbidden phrases can be complete.
   A hedged measurement stays hedged in every clause about it, even when the AI agrees and
   the fault as a whole is high confidence.

Without frames every fault is `measured`, so none can reach high confidence.

If the AI sees a fault that was measured and found within range, it goes under "not
confirmed" and gets no drill. Standing up and hips moving to the ball are reported
together as early extension. Results are saved in `<name>_ai.json`.

`drills.json` holds the faults, most important first, and the drills allowed for each.
Edit it freely; mistakes are reported when it is loaded. The videos were picked from
their titles and descriptions and **have not been checked by a coach**.

`high` confidence means two views agree that a fault is there. It does not make the
measured amount any more exact.

## Limits of single-camera tracking

- **Depth is guessed.** `z` and the world coordinates are model estimates, not
  measurements. From down the line, weight shift toward the target and arm distance
  from the body along the camera axis rest on that guess. Turn is not taken from it.
- **The lead side is hidden** by the trail side for much of the swing. Those
  landmarks still get coordinates, so check `visibility` before using them.
- **High `visibility` does not mean correct.** On the first test clip the trail
  wrist jumped to the wrong place for two downswing frames while still scoring
  about 0.8-0.9. The cleaning stage exists for this.
- **Hands blur in the downswing.** Wrist and finger points are least reliable
  there. Shoot at 120-240 fps in bright light.
- **The club and the spine are not tracked.** There are no club, grip or
  mid-back landmarks.
- **Camera placement matters.** Tilt, height or an off-line camera changes every
  2D angle, so clips are only comparable when filmed the same way.
- **Slow-motion exports can lose real time.** If a 240 fps clip was exported as
  slowed-down 30 fps, its timestamps are playback time, not swing time. Use the
  original file.
