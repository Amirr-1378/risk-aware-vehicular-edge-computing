"""Queue eligibility is local, symmetric across routes and subordinate to timely service."""

import csv
import hashlib
import json
from pathlib import Path
import unittest

from experiments.analysis import evaluate_queue_screen as study
from risk_aware_v2x.agents.congestion import Prediction
from risk_aware_v2x.agents.local_queue import WaitForecast


class EligibilityTests(unittest.TestCase):
    def setUp(self):
        self.views = (Prediction(None, (.1, .32, .2, float("inf"))), None)
        self.valid = (0, 1, 2)
        self.estimates = {
            0: WaitForecast(.08, .01, 0.),
            1: WaitForecast(.03, 0., 0.),
            2: WaitForecast(.13, 0., .02),
        }

    def run_screen(self, **kw):
        args = dict(choice=0, views=self.views, valid=self.valid, pending=2, slack_s=.15,
                    forecast=self.estimates.__getitem__)
        return study.screen(**{**args, **kw})

    def test_learned_order_among_valid_candidates_and_deadline_equality(self):
        a, views = self.run_screen()
        self.assertEqual(a, 2)
        self.assertEqual(views[0].scores, (float("inf"), .32, .2, float("inf")))
        self.assertEqual(self.views[0].scores[0], .1)
        self.assertEqual(self.run_screen(slack_s=.14999)[0], 1)

    def test_original_choice_when_no_timely_alternative_or_no_stall(self):
        self.assertEqual(self.run_screen(slack_s=.02), (0, self.views))
        self.estimates[0] = WaitForecast(.08, 0., .02)
        self.assertEqual(self.run_screen(), (0, self.views))

    def test_single_option_nonpositive_slack_and_low_overlap_skip_forecast(self):
        for options in (dict(pending=1), dict(pending=0), dict(valid=(0,)), dict(slack_s=0.)):
            self.assertEqual(self.run_screen(forecast=None, **options), (0, self.views))

    def test_mec_stays_eligible_and_both_views_use_the_same_mask(self):
        self.estimates[0] = WaitForecast(.14, 0., 0.)
        self.estimates[1] = WaitForecast(.03, .04, 0.)
        actual = Prediction(None, (.25, .1, .3))
        idle = Prediction(None, (.4, .05, .2))
        a, views = self.run_screen(choice=1, views=(actual, idle))
        self.assertEqual(a, 2)
        for view in views:
            self.assertEqual(view.scores[1], float("inf"))
        self.assertEqual(self.run_screen(choice=1, views=(actual, None))[0], 0)


class QueuePilotEvidence(unittest.TestCase):
    def test_fixed_model_pilot_keeps_all_paired_controls_and_counts(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        summary = json.loads((docs / "queue_screen_summary_20261220.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["protocol"]["new_rollouts"], 1200)
        self.assertFalse(summary["policy_promoted"] or summary["protocol"]["test_split_accessed"]
                         or summary["protocol"]["training_executed"])
        tables = {}
        for name in ("members", "means", "references", "changes", "dispersion", "paired_intervals"):
            text = (docs / f"queue_screen_{name}_20261220.csv").read_text(encoding="utf-8")
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), summary[name + "_sha256"])
            tables[name] = list(csv.DictReader(text.splitlines()))
        with (docs / "seed_replication_members_20261219.csv").open(encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["method"] == study.ONLINE
                   and r["profile"] in ("nominal", "high_load")]
        self.assertEqual(old, [r for r in tables["members"] if r["method"] == study.ONLINE])
        records = {(r["cohort"], r["profile"], r["method"], r["seed"]): r for r in tables["members"]}
        self.assertEqual(len(records), 60)
        self.assertEqual({r["cases"] for r in records.values()}, {"40"})
        self.assertEqual(len(tables["changes"]), 30)
        for r in tables["changes"]:
            old, new = [records[r["cohort"], r["profile"], a, r["seed"]] for a in (study.ONLINE, study.SCREEN)]
            self.assertLessEqual(int(r["changed"]), int(r["redirects"]))
            self.assertEqual(int(old["deadline_misses"])-int(new["deadline_misses"]),
                             int(r["rescued"])-int(r["newly_late"]))
            self.assertEqual(int(old["short_misses"])-int(new["short_misses"]),
                             int(r["short_rescued"])-int(r["short_newly_late"]))

    def test_complement_preserves_all_original_cases_and_deadline_pairs(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        summary = json.loads((docs / "queue_screen_other_summary_20261220.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["coverage"], summary["cases"]), ("all", 976))
        self.assertEqual(summary["other_protocol"]["worker"], summary["protocol"]["script"])
        self.assertEqual(summary["other_protocol"]["new_rollouts"], 3680)
        self.assertFalse(summary["policy_promoted"] or summary["other_protocol"]["test_split_accessed"])
        tables = {}
        for name in ("members", "means", "references", "changes", "dispersion"):
            part = (docs / f"queue_screen_other_{name}_20261220.csv").read_text(encoding="utf-8")
            self.assertEqual(hashlib.sha256(part.encode()).hexdigest(), summary[name + "_sha256"])
            pilot = (docs / f"queue_screen_{name}_20261220.csv").read_text(encoding="utf-8")
            tables[name] = list(csv.DictReader(pilot.splitlines())) + list(csv.DictReader(part.splitlines()))
        records = {(r["cohort"], r["profile"], r["method"], r["seed"]): r for r in tables["members"]}
        self.assertEqual(len(records), 300)
        self.assertEqual(len(tables["references"]), 30*5*7)
        self.assertEqual(len(tables["changes"]), 150)
        with (docs / "seed_replication_members_20261219.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["method"] == study.ONLINE:
                    self.assertEqual(records[r["cohort"], r["profile"], study.ONLINE, r["seed"]], r)
        for k, rescued, late in (("deadline_misses", "rescued", "newly_late"),
                                 ("short_misses", "short_rescued", "short_newly_late")):
            before, after = [sum(int(r[k]) for r in records.values() if r["method"] == method)
                             for method in (study.ONLINE, study.SCREEN)]
            self.assertEqual(before-after, sum(int(r[rescued])-int(r[late]) for r in tables["changes"]))
            self.assertEqual(summary["retention"][k],
                             {"online": before, "paired": after, "passed": after <= before})
        for r in tables["references"]:
            for name in ("online", "screen"):
                sign = 1 if r["metric"] == "deadline_compliance_fraction" else -1
                self.assertEqual(r[name+"_better"] == "True", (float(r[name])-float(r["fixed"]))*sign > 0)
