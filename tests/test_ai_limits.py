"""The AI may explain what was measured, and nothing else. No request is sent."""
import unittest
from dataclasses import asdict
from pathlib import Path

from helpers import metric

from ai_analysis import combine, keep_supported, load_library, overstated, problem_with, unsupported
from coaching import coach

LIBRARY = load_library(Path(__file__).parent.parent / "drills.json")
HIPS = "Your hips move towards the ball by impact, by 10% of your torso length."


def faults(looked=None, *metrics):
    return combine(asdict(coach(list(metrics))), looked, LIBRARY)


class Text(unittest.TestCase):
    def test_measured_wording_passes(self):
        self.assertIsNone(problem_with(HIPS, HIPS, False))
        self.assertIsNone(unsupported(HIPS, ["early_extension"], HIPS))

    def test_invented_numbers_links_and_uncoached_topics_are_rejected(self):
        for text in ("Your hips move 25% of your torso length.", "See www.example.com for your hips.",
                     "Your shoulder turn is short.", "Your X-factor is low."):
            with self.subTest(text):
                self.assertIsNotNone(problem_with(text, HIPS, False))

    def test_claims_beyond_the_measurement_are_cut(self):
        for text in ("Your hips move closer, so your club path is off.", "Your hips moving closer causes a slice.",
                     "Your hips move closer and you may miss to the right.", "Your hips move closer, which costs you distance.",
                     "Your knees also move towards the ball."):
            with self.subTest(text):
                self.assertIsNotNone(unsupported(text, ["early_extension"], HIPS))
                self.assertEqual(keep_supported(f"{HIPS} {text}", ["early_extension"], HIPS)[0], HIPS)


class Evidence(unittest.TestCase):
    def test_an_uncertain_part_stays_hedged_inside_a_certain_fault(self):
        found = faults(None, metric("hip_toward_ball_impact", 10), metric("spine_change_impact", -9, "low_confidence")).faults
        self.assertIsNotNone(overstated("Your hips move towards the ball and you stand up.", found))
        self.assertIsNone(overstated("Your hips move towards the ball and you seem to stand up.", found))

    def test_numbers_alone_never_reach_high_confidence(self):
        found = faults(None, metric("hip_toward_ball_impact", 20), metric("tempo", 1.5)).faults
        self.assertTrue(found)
        for f in found:
            self.assertEqual(f.source, "measured")
            self.assertNotEqual(f.confidence, "high")


if __name__ == "__main__":
    unittest.main()
