"""Queue redirect forecast and frozen-trajectory invariants."""

import csv
import hashlib
import json
import math
from pathlib import Path
import unittest

from experiments.analysis import receipt_guard as study
from risk_aware_v2x.agents.congestion import Prediction
from risk_aware_v2x.agents.local_queue import WaitForecast


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.views = (Prediction(None, (.1, .2, .3)), None)
        self.wait = [WaitForecast(.08, .01, .01), WaitForecast(.09, 0., .02), WaitForecast(.10, 0., 0.)]
        self.params = dict(choice=0, views=self.views, valid=(0, 1, 2), pending=2, slack_s=.15,
                           forecast=self.wait.__getitem__, energy=[.005, .004, .005].__getitem__)

    def check(self, **kw):
        return study.restrict(**{**self.params, **kw})

    def test_slower_link_or_refresh_excluded_even_if_timely(self):
        self.assertEqual(study.solo.restrict(**self.params)[0], 1)
        route, views, _ = self.check()
        self.assertEqual(route, 2)
        self.assertEqual(views[0].scores, (math.inf, math.inf, .3))
        self.assertEqual(self.views[0].scores, (.1, .2, .3))
        self.assertEqual(self.check(slack_s=.099)[0], 0)
        self.wait[2] = WaitForecast(.10 + 2e-12, 0., 0.)
        self.assertEqual(self.check()[:2], (0, self.views))

    def test_equality_query_allowance_and_energy_ceiling(self):
        self.wait[1] = WaitForecast(.09, 0., .01)
        self.assertEqual(self.check(slack_s=.1)[0], 1)
        self.assertEqual(self.check(energy=[.005, .0051, .005].__getitem__)[0], 2)
        self.wait[2] = WaitForecast(.03, .01, 0.)
        self.assertEqual(self.check(energy=[.005, .0051, .005].__getitem__)[0], 0)

    def test_symmetric_sv_to_mec_and_lazy_trigger(self):
        self.wait[0], self.wait[1] = self.wait[1], self.wait[0]
        self.assertEqual(self.check(choice=1, energy=lambda a: .002)[0], 2)
        self.wait[0] = WaitForecast(.08, 0., 0.)
        self.assertEqual(self.check(choice=1, energy=lambda a: .002)[0], 0)
        for kw in (dict(pending=1), dict(slack_s=0.), dict(valid=(0,))):
            self.assertEqual(self.check(energy=None, forecast=None, **kw), (0, self.views, False))

    def test_reuse_requires_zero_old_redirects_exact_control_and_non_high_profile(self):
        self.assertTrue(study.reusable(True, 0, {"x": 1}, {"x": 1}))
        self.assertFalse(study.reusable(False, 0, {}, {}))
        self.assertFalse(study.reusable(True, 1, {}, {}))
        for count in (False, -1, 0):
            with self.assertRaises(ValueError):
                study.reusable(True, count, {"x": 2}, {"x": 1})

    def test_only_energy_and_time_eligible_options_enter_both_network_views(self):
        anchor = Prediction(None, (.1, .2, .4))
        a, views, _ = self.check(views=(self.views[0], anchor))
        self.assertEqual(a, 2)
        self.assertEqual(views[1].scores, (math.inf, math.inf, .4))
        self.wait[0] = WaitForecast(.08, 0., 0.)
        self.assertEqual(self.check(energy=None), (0, self.views, False))

    def test_unavailable_slower_candidates_never_create_a_redirect(self):
        for elapsed in (.04, .09, .11, .16):
            for delay in (0., .01):
                for higher in (False, True):
                    self.wait[1] = WaitForecast(elapsed, delay, 0.)
                    params = {**self.params, "valid": (0, 1),
                              "energy": [.005, .006 if higher else .005].__getitem__}
                    a = study.restrict(**params)[0]
                    self.assertEqual(a == 1, elapsed <= .1 and delay == 0 and not higher)
                    if study.solo.restrict(**params)[0] == 0:
                        self.assertEqual(a, 0)


class ArchiveTests(unittest.TestCase):
    def test_previous_reference_advantage_includes_ties_and_surviving_cost_wins(self):
        from experiments.analysis import summarize_receipt_guard as report
        row = dict(reference=report.keys.GREEDY, metric=report.keys.TIMELY, cohort="A",
                   profile="high_load", online_better=True, common_better=False)
        cases = [row, {**row, "online_better": False}, {**row, "common_better": True},
                 {**row, "reference": "always_v2v"}, {**row, "metric": "fallback_task_fraction"},
                 {**row, "metric": report.keys.SYSTEM, "reference": "always_v2v"}]
        losses = report.lost_advantages(cases)
        self.assertEqual([r["metric"] for r in losses], [report.keys.TIMELY, report.keys.SYSTEM])

    def test_relative_pairing_matches_episode_id_even_when_reordered(self):
        from experiments.analysis import summarize_receipt_guard as report
        def row(i, value):
            return dict(episode_id=i, service_hz=1e9,
                        rows={s: {report.stats.COMMON: value} for s in study.MEMBERS})

        key = ("A", "high_load")
        new = {key: [row(3, 5), row(4, 6)]}
        old = {key: [row(4, 8), row(3, 7)]}
        pairs = report.relative_to_sharing(new, old)[key]
        self.assertEqual(pairs[0]["rows"][study.MEMBERS[0]],
                         {report.stats.ONLINE: 7, report.stats.COMMON: 5})
        with self.assertRaises(ValueError):
            report.relative_to_sharing({key: [row(3, 5)]}, old)


class PublishedReceiptTests(unittest.TestCase):
    def test_complete_comparison_and_trajectory_accounts(self):
        from experiments.analysis import summarize_receipt_guard as report
        docs = Path(__file__).resolve().parents[1] / "docs"
        summary = json.loads((docs/"receipt_guard_summary_20261220.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["cases"], 976)
        self.assertFalse(summary["policy_promoted"] or summary["main_training_started"]
                         or summary["test_split_accessed"])
        for stage, count in (("high_load", 120), ("remaining", 856)):
            item = summary[stage]
            plan = item["contract"]
            self.assertEqual(item["executed"]+item["reused"], count*5)
            self.assertEqual(plan["validation_rollouts"], count*5)
            self.assertEqual(set(plan["seeds"]), set(study.base.SEEDS))
            self.assertEqual(plan["previous_manifest"], study.ARCHIVES[stage == "remaining"][1])
            self.assertEqual(plan["script"], summary["high_load"]["contract"]["script"])
            self.assertFalse(plan["training_executed"])
        self.assertEqual(summary["high_load"]["reused"], 0)

        def rows(table, prior=False):
            name = "overlap_guard_full" if prior else "receipt_guard"
            text = (docs/f"{name}_{table}_20261220.csv").read_text(encoding="utf-8")
            if not prior:
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), summary[table+"_sha256"])
            return list(csv.DictReader(text.splitlines()))

        def index(r):
            return r["cohort"], r["profile"], r["seed"]

        self.assertEqual(len(rows("means")), 30*7)
        self.assertEqual(len(rows("references")), 30*5*7)
        self.assertTrue(rows("dispersion"))
        self.assertEqual({r["control"] for r in rows("paired_intervals")}, {"local_wait", "overlap_guard"})
        members = rows("members")
        self.assertEqual(len(members), 300)
        old = rows("members", prior=True)
        self.assertEqual([r for r in old if r["method"] == study.ONLINE],
                         [r for r in members if r["method"] == study.ONLINE])
        prior = {index(r): r for r in old if r["method"] == "overlap_guard"}
        current = {index(r): r for r in members if r["method"] == study.NAME}
        changes = rows("changes")
        self.assertEqual(len(changes), 150)
        self.assertEqual(set(prior), set(current))
        self.assertEqual(len(current), 150)
        self.assertEqual(sum(int(r["reused"]) for r in changes), summary["remaining"]["reused"])
        for r in changes:
            before, after = prior[index(r)], current[index(r)]
            self.assertLessEqual(int(r["vs_sharing_changed"])+int(r["reused"]), int(r["cases"]))
            self.assertEqual(before["arrived_tasks"], after["arrived_tasks"])
            for metric, pre in (("deadline_misses", ""), ("short_misses", "short_")):
                key = "vs_sharing_"+pre
                self.assertEqual(int(before[metric])-int(after[metric]),
                                 int(r[key+"rescued"])-int(r[key+"newly_late"]))
        for metric in ("deadline_misses", "short_misses"):
            for name, grid in (("receipt", current), ("sharing", prior)):
                self.assertEqual(sum(int(r[metric]) for r in grid.values()), summary["vs_sharing"][metric][name])
        kept = not summary["lost_sharing_wins"] and all(
            summary["vs_sharing"][k]["receipt"] <= summary["vs_sharing"][k]["sharing"]
            for k in ("deadline_misses", "short_misses"))
        self.assertEqual(summary["sharing_preserved"], kept)
        checks = report.sampler.passed(summary["full_checks"], summary["retention"])
        self.assertEqual(summary["passed"], checks and kept and all(all(x.values()) for x in summary["checks"].values()))
