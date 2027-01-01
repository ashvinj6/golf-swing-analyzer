"""What each camera angle may report, turn on bodies with a known turn, and the ball check."""
import copy
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

from helpers import IMPACT, SIZE, events, pictures, poses

import ball
from metrics import Metric
from turn import NAMES, measure_turn
from view import ANGLED, DOWN_THE_LINE, FACE_ON, NEEDS_DOWN_THE_LINE, View, find_view, gate

VIDEO = Path("not_a_real_video.mov")  # never opened: the pictures are supplied


def turn(view: str, shoulders: float, hips: float) -> dict[str, Metric]:
    metrics = [Metric(n, "deg", "", value=128.0, value_range=(120, 130)) for n in (*NAMES, "separation_impact")]
    measure_turn(metrics, poses(FACE_ON, shoulders, hips), [asdict(e) for e in events()], SIZE[0], View(view, model_angle=0))
    return {m.name: m for m in metrics}


class CameraAngle(unittest.TestCase):
    def test_view_is_recognised(self):
        for view in (FACE_ON, DOWN_THE_LINE):
            self.assertEqual(find_view(poses(view), asdict(events()[0]), *SIZE).name, view)

    def test_metrics_the_camera_cannot_see_lose_their_value(self):
        for name in NEEDS_DOWN_THE_LINE:
            with self.subTest(name):
                m = Metric(name, "", "", value=100.0, value_range=(99, 101))
                gate([m], View(FACE_ON))
                self.assertIsNone(m.value)
                self.assertEqual(m.status, "unavailable")
                self.assertTrue(m.reasons)


class Turn(unittest.TestCase):
    def test_known_turns_are_recovered_face_on(self):
        for shoulders, hips in ((90, 45), (75, 40), (60, 30)):
            with self.subTest(shoulders=shoulders, hips=hips):
                m = turn(FACE_ON, shoulders, hips)
                for name, true in zip(NAMES, (shoulders, hips, shoulders - hips)):
                    self.assertAlmostEqual(m[name].value, true, delta=0.5)
                    self.assertLessEqual(m[name].confidence, 0.6)

    def test_other_angles_report_nothing(self):
        for view in (DOWN_THE_LINE, ANGLED):
            for m in turn(view, 90, 45).values():
                self.assertIsNone(m.value)
                self.assertEqual(m.status, "unavailable")

    def test_separation_at_impact_is_never_reported(self):
        self.assertIsNone(turn(FACE_ON, 90, 45)["separation_impact"].value)


class Ball(unittest.TestCase):
    # Beside the feet from down the line, in front of them from face-on.
    SPOT = {DOWN_THE_LINE: (430, 810), FACE_ON: (290, 870)}

    def check(self, view: str, images: dict):
        """Impact as the body gave it, and after the ball check."""
        before = events(0.3)
        after = copy.deepcopy(before)
        people = poses(view)
        with mock.patch.object(ball, "read_frames", lambda video, wanted, *_: {i: images[i].copy() for i in wanted}):
            found = ball.find_impact(VIDEO, people, after, *SIZE)
        ball.confirm_impact(after[2], found, people)
        return before[2], after[2]

    def test_ball_moves_impact_and_raises_confidence(self):
        for view, spot in self.SPOT.items():
            with self.subTest(view):
                _, impact = self.check(view, pictures(spot, IMPACT + 1))
                self.assertEqual(impact.frame, IMPACT + 1)
                self.assertEqual(impact.confidence, ball.BallConfig().confidence)

    def test_falls_back_to_the_body_when_the_ball_is_no_help(self):
        for view, spot in self.SPOT.items():
            for name, images in {"no ball": pictures(None, None), "never leaves": pictures(spot, None),
                                 "leaves far from impact": pictures(spot, IMPACT + 6)}.items():
                with self.subTest(name, view=view):
                    before, after = self.check(view, images)
                    self.assertEqual((after.frame, after.confidence), (before.frame, before.confidence))
                    self.assertTrue(after.notes)


if __name__ == "__main__":
    unittest.main()
