# Golf Swing Analyzer: phase 1

Tracks the golfer in a down-the-line swing video, draws the skeleton on it, and
saves the raw and cleaned landmarks. It does no measurement or feedback.

## Setup

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
    curl -fL --create-dirs -o models/pose_landmarker_heavy.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task

## Run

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

## Limits of single-camera tracking

- **Depth is guessed.** `z` and the world coordinates are model estimates, not
  measurements. From down the line, hip and shoulder turn, weight shift toward
  the target and arm distance from the body along the camera axis rest on that guess.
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
