"""Offline tests: python research/eval/test_vega_route_calibration.py.

No model, no network, no fixture file: every record is built here, so a test
cannot pass because a fixture failed to load. Each assertion pins a real value.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.eval import vega_route_calibration as v


def rec(choice="billing", gold="billing", route="auto", answer_confidence=0.9,
        confidence=0.4, prediction_set=("billing",), abstain=False, unbound=False,
        item=0, qid="department", cell="7000|0.00"):
    return v.AnswerRecord(
        question_id=qid, item=item, gold=gold, choice=choice,
        correct=choice is not None and choice == gold,
        answer_confidence=answer_confidence, confidence=confidence,
        probabilities={gold: answer_confidence} if answer_confidence is not None else {},
        prediction_set=None if prediction_set is None else list(prediction_set),
        abstain=abstain, unbound=unbound, route=route, route_reason="test",
        readout="engine", calibrated=False, input_tokens=100, truncated=False,
        latency_s=0.0, cell=cell)


class AnswerRecordTests(unittest.TestCase):
    def test_keeps_answer_confidence_and_confidence_apart(self):
        r = v.answer_record({"choice": "sales", "answer_confidence": 0.75,
                             "confidence": 0.2, "route": "review"}, question_id="q", gold="sales")
        self.assertEqual(r.answer_confidence, 0.75)
        self.assertEqual(r.confidence, 0.2)
        self.assertTrue(r.correct)
        self.assertEqual(r.route, "review")

    def test_rejects_an_unknown_route(self):
        with self.assertRaises(ValueError):
            v.answer_record({"route": "autoo"}, question_id="q", gold="billing")

    def test_refuses_nan_answer_confidence(self):
        with self.assertRaises(ValueError):
            v.answer_record({"answer_confidence": float("nan")}, question_id="q", gold="billing")

    def test_missing_choice_is_not_a_review(self):
        r = v.answer_record({"choice": None, "route": "auto"}, question_id="q", gold="billing")
        self.assertFalse(r.correct)
        self.assertEqual(r.route, "auto")

    def test_records_from_result_carries_usage_onto_every_record(self):
        result = {"answers": {"department": {"choice": "billing", "route": "auto"}},
                  "usage": {"input_tokens": 46954, "truncated": False}}
        records = v.records_from_result(result, {"department": {}}, {"department": "billing"})
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].input_tokens, 46954)
        self.assertFalse(records[0].truncated)

    def test_records_from_result_refuses_a_missing_answer(self):
        with self.assertRaises(KeyError):
            v.records_from_result({"answers": {}}, {"department": {}}, {})


class RouteMetricTests(unittest.TestCase):
    def test_forced_choice_is_not_auto_accuracy(self):
        records = [rec(route="auto", choice="billing"), rec(route="auto", choice="sales"),
                   rec(route="review", choice="billing"), rec(route="review", choice="sales")]
        m = v.route_metrics(records)
        self.assertEqual(m.n, 4)
        self.assertEqual(m.forced_choice_accuracy, 0.5)
        self.assertEqual(m.n_auto, 2)
        self.assertEqual(m.n_review, 2)
        self.assertEqual(m.route_coverage, 0.5)
        self.assertEqual(m.auto_accuracy, 0.5)
        self.assertEqual(m.automated_accuracy, 0.25)
        self.assertEqual(m.review_rate, 0.5)

    def test_empty_cell_leaves_undefined_rates_as_none(self):
        m = v.route_metrics([])
        self.assertEqual(m.n, 0)
        self.assertIsNone(m.forced_choice_accuracy)
        self.assertIsNone(m.route_coverage)
        self.assertIsNone(m.auto_accuracy)
        self.assertIsNone(m.ece)
        self.assertIsNone(m.brier)

    def test_abstain_and_unbound_are_their_own_rates(self):
        records = [rec(route="auto", abstain=True, unbound=True),
                   rec(route="review", abstain=False, unbound=False)]
        m = v.route_metrics(records)
        self.assertEqual(m.abstain_rate, 0.5)
        self.assertEqual(m.unbound_rate, 0.5)
        self.assertEqual(m.route_coverage, 0.5)

    def test_conformal_coverage_skips_missing_sets(self):
        records = [rec(prediction_set=("billing", "sales")), rec(prediction_set=("sales",)),
                   rec(prediction_set=None)]
        c = v.conformal_metrics(records)
        self.assertEqual(c["n_set"], 2)
        self.assertEqual(c["n_missing"], 1)
        self.assertEqual(c["coverage"], 0.5)
        self.assertEqual(c["mean_set_size"], 1.5)
        self.assertEqual(c["n_singleton"], 1)

    def test_ece_and_brier_are_the_repository_implementations(self):
        confs, corrs = [0.9, 0.5, 0.2], [True, False, False]
        from laya.evals import ece, brier
        self.assertEqual(v.ece(confs, corrs), ece(confs, corrs))
        self.assertEqual(v.brier(confs, corrs), brier(confs, corrs))

    def test_reliability_bins_sum_to_n_and_empty_bins_are_none(self):
        bins = v.reliability([0.9, 0.5, 0.2], [True, False, False], bins=15)
        self.assertEqual(sum(b.n for b in bins), 3)
        empty = [b for b in bins if b.n == 0]
        self.assertTrue(empty)
        self.assertTrue(all(b.mean_confidence is None and b.accuracy is None for b in empty))

    def test_reliability_refuses_a_confidence_outside_unit_interval(self):
        with self.assertRaises(ValueError):
            v.reliability([1.2], [True])


class StatisticTests(unittest.TestCase):
    def test_wilson(self):
        self.assertEqual(v.wilson(10, 10)[1], 1.0)
        self.assertEqual(v.wilson(0, 0), [0.0, 1.0])
        self.assertLess(v.wilson(0, 20)[1], 0.2)

    def test_exact_mcnemar(self):
        self.assertEqual(v.exact_mcnemar(8, 0), 0.007812)
        self.assertEqual(v.exact_mcnemar(6, 0), 0.03125)
        self.assertEqual(v.exact_mcnemar(0, 0), 1.0)
        self.assertEqual(v.exact_mcnemar(5, 2), v.exact_mcnemar(2, 5))

    def test_paired_mcnemar_counts_direction(self):
        m = v.paired_mcnemar([True, True, False, False], [False, True, True, False])
        self.assertEqual(m["n_paired"], 4)
        self.assertEqual(m["a_only"], 1)
        self.assertEqual(m["b_only"], 1)
        self.assertEqual(m["p_exact_mcnemar"], 1.0)

    def test_disjoint_split_is_disjoint_and_complete(self):
        items = list(range(20))
        s = v.disjoint_split(items, test_n=5, cal_n=5)
        self.assertEqual((len(s["train"]), len(s["calibration"]), len(s["test"])), (10, 5, 5))
        self.assertEqual(set(s["train"]) | set(s["calibration"]) | set(s["test"]), set(items))
        self.assertFalse(set(s["train"]) & set(s["test"]))
        self.assertFalse(set(s["calibration"]) & set(s["test"]))
        self.assertEqual(s, v.disjoint_split(items, test_n=5, cal_n=5))
        seeded = v.disjoint_split(items, test_n=5, cal_n=5, seed=7)
        self.assertEqual([len(seeded[k]) for k in ("train", "calibration", "test")], [10, 5, 5])
        self.assertNotEqual(seeded["test"], s["test"])

    def test_disjoint_split_refuses_to_overlap(self):
        with self.assertRaises(ValueError):
            v.disjoint_split([1, 2, 3], test_n=2, cal_n=2)

    def test_zero_shot_vs_fitted_requires_the_same_items(self):
        with self.assertRaises(ValueError):
            v.zero_shot_vs_fitted([rec(item=0)], [rec(item=1)])

    def test_one_item_in_two_cells_is_not_a_duplicate(self):
        zero = [rec(item=0, cell="7000|0.00", choice="sales"),
                rec(item=0, cell="32000|0.00", choice="sales")]
        fitted = [rec(item=0, cell="7000|0.00", choice="billing"),
                  rec(item=0, cell="32000|0.00", choice="billing")]
        out = v.zero_shot_vs_fitted(zero, fitted)
        self.assertEqual(out["n_paired"], 2)
        self.assertEqual(out["mcnemar"]["b_only"], 2)

    def test_zero_shot_vs_fitted_reports_delta_and_paired_test(self):
        zero = [rec(item=i, choice="sales") for i in range(10)]
        fitted = [rec(item=i, choice="billing" if i < 8 else "sales") for i in range(10)]
        out = v.zero_shot_vs_fitted(zero, fitted)
        self.assertEqual(out["n_paired"], 10)
        self.assertEqual(out["delta_forced_choice_accuracy"], 0.8)
        self.assertEqual(out["mcnemar"]["b_only"], 8)
        self.assertEqual(out["mcnemar"]["p_exact_mcnemar"], 0.007812)
        self.assertEqual(out["wilson_forced_choice"]["zero_shot"], v.wilson(0, 10))


class HeadSummaryTests(unittest.TestCase):
    def test_fitted_and_serving_are_kept_apart(self):
        report = {"n_rows": 90, "n_fit": 60, "n_calibrate": 30,
                  "heads": {"department": {"fitted": True, "used_by_auto": False,
                                           "cv_accuracy": 0.61, "engine_accuracy": 0.70,
                                           "chance": 0.25, "reason": "below engine"}},
                  "calibration": {"questions": {"department": {"temperature": 1.1, "qhat": 0.4,
                                                               "ece_before": 0.2, "ece_after": 0.1}},
                                  "band": {"department": 0.5}, "band_unreachable": []}}
        s = v.head_summary(report)
        self.assertEqual(s["kept"], ["department"])
        self.assertEqual(s["serving"], [])
        self.assertEqual(s["fitted_not_serving"], ["department"])
        self.assertEqual(s["band"], {"department": 0.5})
        self.assertIn("not on held-out", s["ece_note"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
