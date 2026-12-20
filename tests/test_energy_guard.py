"""Unit tests for local energy estimates, eligibility and QR-CVaR masking."""

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.analysis import evaluate_energy_guard as study
from experiments.analysis import guard_energy_intervals as intervals
from experiments.analysis.overlap_guard import joint_j
from risk_aware_v2x.agents.congestion import Prediction
from risk_aware_v2x.agents.local_queue import WaitForecast


class EnergyEstimateTests(unittest.TestCase):
    def test_joules_cover_two_radios_and_cpu_at_one_clock(self):
        for mec, tx in [(True, 10.), (False, 1.)]:
            j = study.direct_j(mec=mec, tx_fraction=.8, up_s=.002, down_s=.0001,
                               cycles=3e7, cpu_hz=1e9)
            self.assertAlmostEqual(j, .002*1.3 + .0001*(tx+.5) + .003)
            slow = study.direct_j(mec=mec, tx_fraction=.8, up_s=.002, down_s=.0001,
                                  cycles=3e7, cpu_hz=5e8)
            self.assertAlmostEqual(j-slow, .003*.75)

    def test_invalid_power_or_duration(self):
        defaults = dict(mec=False, tx_fraction=1., up_s=.01, down_s=.01, cycles=1., cpu_hz=1.)
        for bad in (dict(mec=1), dict(up_s=-1.), dict(tx_fraction=1.1), dict(cpu_hz=0.)):
            with self.assertRaises(ValueError):
                study.direct_j(**{**defaults, **bad})

    def test_cached_rates_only_and_no_unavailable_destination(self):
        raw = SimpleNamespace(servers=[SimpleNamespace(record=SimpleNamespace(available_cpu_hz=5e8))],
                              required_cpu_cycles=1e7, tx_power_fraction=1.)
        svc = SimpleNamespace(raw=raw, valid=(0, 1),
                              idle_view=lambda: SimpleNamespace(mec=SimpleNamespace(available_cpu_hz=1e9)),
                              continuous=[(None, .001, float("inf"), .0001, .2, .03),
                                          (7, .001, .02, .0001, 0., .03)])
        self.assertAlmostEqual(study.projected_j(svc, 0), .0015 + .00105 + .001)
        self.assertAlmostEqual(study.projected_j(svc, 1), .0015 + .00015 + .00025)
        raw.servers[0].record.available_cpu_hz = 0.
        self.assertEqual(study.projected_j(svc, 1), float("inf"))
        for bad in (True, -1, 2):
            with self.assertRaises(ValueError):
                study.projected_j(svc, bad)


class EnergyEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.actual = Prediction(None, (.1, .3, .2, float("inf")))
        self.wait = [WaitForecast(.08, .01, 0.), WaitForecast(.03, 0., 0.), WaitForecast(.13, 0., .02)]
        self.args = dict(choice=0, views=(self.actual, None), valid=(0, 1, 2), pending=2, slack_s=.15,
                         forecast=self.wait.__getitem__, energy=[.005, .004, .005].__getitem__)

    def check(self, **kw):
        return study.restrict(**{**self.args, **kw})

    def test_energy_equality_is_eligible_and_network_ranks_instead_of_energy(self):
        a, views, blocked = self.check()
        self.assertFalse(blocked)
        self.assertEqual(a, 2)
        self.assertEqual(views[0].scores, (float("inf"), .3, .2, float("inf")))
        self.assertEqual(self.actual.scores[0], .1)

    def test_excess_energy_masks_both_views_and_preserves_choice_if_all_blocked(self):
        anchor = replace(self.actual, scores=(.11, .26, .21, float("inf")))
        a, views, blocked = self.check(energy=[.005, .004, .005001].__getitem__, views=(self.actual, anchor))
        self.assertTrue(blocked)
        self.assertEqual(a, 1)
        self.assertTrue(all(v.scores[2] == float("inf") for v in views))
        self.assertEqual(self.check(energy=[.001, .002, float("inf")].__getitem__),
                         (0, (self.actual, None), True))

    def test_no_energy_work_before_queue_trigger_and_no_relaxing_deadline(self):
        for kw in (dict(pending=1), dict(slack_s=0.), dict(valid=(0,))):
            self.assertEqual(self.check(energy=None, forecast=None, **kw), (0, (self.actual, None), False))
        self.assertEqual(self.check(slack_s=.1499)[0], 1)
        self.assertEqual(self.check(slack_s=.02)[0], 0)
        self.wait[0] = WaitForecast(.09, 0., 0.)
        self.assertEqual(self.check(energy=None)[0], 0)

    def test_sv_can_move_to_mec_under_the_same_ceiling(self):
        self.wait[0], self.wait[1] = self.wait[1], self.wait[0]
        self.assertEqual(self.check(choice=1, energy=[.005, .005, .006].__getitem__)[0], 0)
        self.assertEqual(self.check(choice=1, energy=[.006, .005, .006].__getitem__)[0], 1)


class OverlapTests(unittest.TestCase):
    def test_equal_jobs_share_one_clock_and_unrelated_vehicles_pay_no_credit(self):
        params = dict(hz=1e9, cycles=2e7, backlog_s=.02)
        # One incumbent and one new job, each 2 mJ at a full GHz.
        self.assertAlmostEqual(joint_j(.002, mec=True, **params), .001)
        self.assertAlmostEqual(joint_j(.002, mec=False, **params), .004)
        self.assertAlmostEqual(joint_j(.002, mec=True, hz=1e9, cycles=2e7, backlog_s=0.), .002)

    def test_partial_overlap_cap_and_remaining_cycles(self):
        # 10 million cycles per job at 500 MHz, then 10 million at 1 GHz.
        self.assertAlmostEqual(joint_j(.002, mec=True, hz=1e9, cycles=2e7, backlog_s=.01), .0015)
        self.assertAlmostEqual(joint_j(.001, mec=True, hz=1e9, cycles=1e7, backlog_s=.02), .0015)
        self.assertAlmostEqual(joint_j(.003, mec=True, hz=1e9, cycles=1e7, backlog_s=.02), .0035)
        for t in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                joint_j(.002, mec=True, hz=1e9, cycles=2e7, backlog_s=t)


class PublishedGuardTests(unittest.TestCase):
    def test_paired_resampling_uses_each_methods_own_denominator_then_equal_seeds(self):
        data = np.array([[[[.006, 2], [.005, 1]], [[.006, 1], [.008, 1]]],
                         [[[.006, 1], [.004, 2]], [[.004, 1], [.004, 3]]]])
        weights = np.array([[1, 1], [2, 0]])
        np.testing.assert_allclose(intervals.ratios(data, weights), [[3.5, 4], [4, 7]])
        data[0, 0, 0, 1] = 0
        with self.assertRaises(ValueError):
            intervals.ratios(data, weights)
        with self.assertRaises(ValueError):
            intervals.ratios(data, weights[:, :1])

    def test_full_study_keeps_pilot_and_all_independent_online_models(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        def table(name):
            return list(csv.DictReader((docs / name).read_text(encoding="utf-8").splitlines()))

        prefix = "overlap_guard_full_"
        full = json.loads((docs / (prefix+"summary_20261220.json")).read_text(encoding="utf-8"))
        self.assertEqual(full["cases"], 976)
        self.assertFalse(full["main_training_started"] or full["test_split_accessed"] or full["policy_promoted"])
        for stage, count in (("high_load", 120), ("remaining", 856)):
            plan = full[stage]["contract"]
            self.assertEqual((plan["new_rollouts"], plan["validation_cases"]), (count*5, count))
            self.assertEqual(plan["script"], full["high_load"]["contract"]["script"])
            self.assertFalse(plan["training_executed"])
        for name in ("means", "members", "changes", "references", "dispersion", "paired_intervals"):
            path = prefix+name+"_20261220.csv"
            data = (docs / path).read_text(encoding="utf-8")
            self.assertEqual(hashlib.sha256(data.encode()).hexdigest(), full[name+"_sha256"])
            self.assertEqual([r for r in table(path) if r["profile"] == "high_load"],
                             table("overlap_guard_"+name+"_20261220.csv"))
        members = table(prefix+"members_20261220.csv")
        controls = table("seed_replication_members_20261219.csv")
        def index(rows, method):
            return {(r["cohort"], r["profile"], r["seed"]): r for r in rows if r["method"] == method}

        before, after = index(members, study.ONLINE), index(members, "overlap_guard")
        self.assertEqual(before, index(controls, study.ONLINE))
        self.assertEqual(len(members), 300)
        self.assertEqual(len(after), 150)
        self.assertEqual(before.keys(), after.keys())
        self.assertEqual(len(table(prefix+"references_20261220.csv")), 30*5*7)
        for field in ("short_misses", "deadline_misses"):
            for label, rows in (("online", before), ("paired", after)):
                self.assertEqual(full["retention"][field][label], sum(int(r[field]) for r in rows.values()))
        checks = intervals.overlap.sampler.passed(full["full_checks"], full["retention"])
        self.assertEqual(full["passed"], checks and all(all(v.values()) for v in full["checks"].values()))

    def test_intervals_reproduce_reported_point_estimates(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        report = json.loads((docs / "guard_energy_intervals_20261220.json").read_text(encoding="utf-8"))
        self.assertEqual(report["draws"], 4000)
        for name, prefix in zip(intervals.NAMES, ("queue_screen", "queue_screen", "energy_guard", "overlap_guard"),
                                strict=True):
            with (docs / f"{prefix}_means_20261220.csv").open(encoding="utf-8") as f:
                means = {r["cohort"]: 1000*float(r["system_j_per_on_time"]) for r in csv.DictReader(f)
                         if r["profile"] == "high_load" and r["method"] == name}
            self.assertEqual(len(means), 3)
            for cohort, value in means.items():
                self.assertAlmostEqual(report["cohorts"][cohort]["means_mj"][name], value)
            self.assertAlmostEqual(report["equal_cohorts"]["means_mj"][name], mean(means.values()))

    def test_both_pilots_have_complete_grids_and_original_control_rows(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        with (docs / "seed_replication_members_20261219.csv").open(encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["method"] == study.ONLINE and r["profile"] == "high_load"]
        self.assertEqual(len(old), 15)
        for name in (study.GUARDED, "overlap_guard"):
            summary = json.loads((docs / f"{name}_summary_20261220.json").read_text(encoding="utf-8"))
            plan = summary["high_load"]["contract"]
            self.assertEqual((plan["new_rollouts"], plan["validation_cases"]), (600, 120))
            self.assertEqual(set(plan["seeds"]), set(study.base.SEEDS))
            self.assertFalse(plan["training_executed"] or summary["main_training_started"]
                             or summary["test_split_accessed"] or summary["policy_promoted"])
            tables = {}
            for k in ("members", "means", "references", "changes", "dispersion", "paired_intervals"):
                text = (docs / f"{name}_{k}_20261220.csv").read_text(encoding="utf-8")
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), summary[k+"_sha256"])
                tables[k] = list(csv.DictReader(text.splitlines()))
            self.assertEqual(old, [r for r in tables["members"] if r["method"] == study.ONLINE])
            members = {(r["cohort"], r["seed"], r["method"]): r for r in tables["members"]}
            self.assertEqual(len(members), 30)
            self.assertEqual(len(tables["changes"]), 15)
            self.assertEqual(len(tables["references"]), 3*5*7)
            for r in tables["changes"]:
                original, trial = [members[r["cohort"], r["seed"], a] for a in (study.ONLINE, name)]
                self.assertLessEqual(int(r["vetoes"]), int(r["filtered"]))
                self.assertLessEqual(int(r["changed"]), int(r["redirects"]))
                self.assertEqual(int(original["arrived_tasks"]), int(trial["arrived_tasks"]))
                for k, prefix in (("deadline_misses", ""), ("short_misses", "short_")):
                    self.assertEqual(int(original[k])-int(trial[k]),
                                     int(r[prefix+"rescued"])-int(r[prefix+"newly_late"]))
            for k, check in summary["retention"].items():
                for a, key in [(study.ONLINE, "online"), (name, "paired")]:
                    sample = [float(r[k]) for r in members.values() if r["method"] == a]
                    value = sum(sample) if k.endswith("misses") else mean(sample)
                    self.assertAlmostEqual(check[key], value)
                self.assertEqual(check["passed"], check["paired"] <= check["online"])
            self.assertEqual(summary["passed"],
                             all(all(c.values()) for c in summary["checks"].values())
                             and all(c["passed"] for c in summary["retention"].values()))
