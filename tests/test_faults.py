"""Every fault must fire when it should, and never on something that was not measured well."""
import unittest

from helpers import FINE, metric, swing

from coaching import RULES, CoachingConfig, coach
from color_swing import FAULT, LIKELY, judge
from scoring import LABELS, ScoreConfig, score_swing
from view import DOWN_THE_LINE, FACE_ON, visible_from

LIMITS, SCORING = CoachingConfig(), ScoreConfig()


def past(rule, share: float) -> float:
    """A value past this rule's threshold by a share of the amount that is scored as severe."""
    step = share * SCORING.full_severity[rule.metric]
    return getattr(LIMITS, rule.threshold) + (step if rule.side == "above" else -step)


class FaultsFire(unittest.TestCase):
    def test_clean_swing_has_no_tips(self):
        self.assertEqual(coach([metric(n, v) for n, v in FINE.items()]).tips, [])

    def test_every_rule_fires_only_past_its_threshold(self):
        for rule in RULES:
            with self.subTest(rule.id):
                self.assertEqual(coach([metric(rule.metric, past(rule, -0.01))]).tips, [])
                self.assertEqual([t.rule for t in coach([metric(rule.metric, past(rule, 0.01))]).tips], [rule.id])

    def test_far_past_is_red(self):
        for rule in RULES:
            with self.subTest(rule.id):
                self.assertEqual(judge(metric(rule.metric, past(rule, 2))).state, FAULT)

    def test_low_confidence_is_never_red_and_its_tip_is_hedged(self):
        for rule in RULES:
            with self.subTest(rule.id):
                m = metric(rule.metric, past(rule, 2), "low_confidence")
                self.assertEqual(judge(m).state, LIKELY)
                self.assertTrue(coach([m]).tips[0].hedged)

    def test_range_reaching_back_over_the_threshold_is_only_likely(self):
        for rule in RULES:
            with self.subTest(rule.id):
                wide = 2 * SCORING.full_severity[rule.metric]
                self.assertEqual(judge(metric(rule.metric, past(rule, 1), spread=wide)).state, LIKELY)

    def test_unusable_measurements_are_skipped_with_a_reason(self):
        for rule in RULES:
            for status, value in (("implausible", past(rule, 2)), ("unavailable", None)):
                with self.subTest(rule.id, status=status):
                    result = coach([metric(rule.metric, value, status)])
                    self.assertEqual(result.tips, [])
                    self.assertIn(rule.metric, [s["metric"] for s in result.skipped])


class Score(unittest.TestCase):
    def test_every_rule_can_be_scored(self):
        metrics = {r.metric for r in RULES}
        self.assertEqual(metrics, set(SCORING.weights))
        self.assertEqual(metrics, set(SCORING.full_severity))
        self.assertEqual({r.id for r in RULES}, set(LABELS))

    def test_clean_swing_loses_nothing(self):
        for view in (DOWN_THE_LINE, FACE_ON):
            self.assertEqual(score_swing(swing(view), view).self_comparison_score, 100)

    def test_a_worse_fault_never_scores_higher(self):
        for view in (DOWN_THE_LINE, FACE_ON):
            for rule in (r for r in RULES if visible_from(r.metric, view)):
                with self.subTest(rule.id, view=view):
                    points = [sum(d.points for d in score_swing(
                        swing(view, **{rule.metric: metric(rule.metric, past(rule, k))}), view).deductions)
                        for k in (-0.01, 0.01, 0.25, 0.5, 1, 3)]
                    self.assertEqual(points, sorted(points))
                    self.assertEqual(points[0], 0)
                    self.assertGreater(points[1], 0)
                    self.assertEqual(points[-1], SCORING.weights[rule.metric])

    def test_uncertain_or_unseen_faults_cost_nothing(self):
        for rule in (r for r in RULES if visible_from(r.metric, DOWN_THE_LINE)):
            for status in ("low_confidence", "implausible", "unavailable"):
                with self.subTest(rule.id, status=status):
                    s = score_swing(swing(DOWN_THE_LINE, **{rule.metric: metric(rule.metric, past(rule, 3), status)}),
                                    DOWN_THE_LINE)
                    self.assertEqual(s.deductions, [])
                    self.assertIn(rule.metric, s.not_counted)

    def test_one_movement_is_charged_once(self):
        hips = metric("hip_toward_ball_impact", 20)
        one = score_swing(swing(DOWN_THE_LINE, hip_toward_ball_impact=hips), DOWN_THE_LINE)
        both = score_swing(swing(DOWN_THE_LINE, hip_toward_ball_impact=hips,
                                 spine_change_impact=metric("spine_change_impact", -12)), DOWN_THE_LINE)
        self.assertEqual(one.self_comparison_score, both.self_comparison_score)

    def test_too_little_measured_gives_no_score_and_says_why(self):
        unsure = {n: metric(n, FINE[n], "low_confidence") for n in list(FINE)[:6]}
        s = score_swing(swing(DOWN_THE_LINE, **unsure), DOWN_THE_LINE)
        self.assertIsNone(s.self_comparison_score)
        self.assertTrue(s.why_not)

    def test_score_carries_its_limits(self):
        s = score_swing(swing(DOWN_THE_LINE), DOWN_THE_LINE)
        self.assertIn("not for ranking", s.purpose)
        self.assertIn("same golfer", s.comparable_only_if)


if __name__ == "__main__":
    unittest.main()
