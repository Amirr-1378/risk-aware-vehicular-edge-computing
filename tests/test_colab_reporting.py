"""Comparison columns, study identity and preservation of development evidence."""

import csv
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.colab_main import protocol as p, reporting as r


COLUMNS = ("mean_episode_total_cost", "episode_cost_cvar_90", "system_j_per_on_time",
           "deadline_compliance_pct", "mec_workload_share_pct", "fallback_to_mec_pct")


class ReportingTests(unittest.TestCase):
    def test_only_reporting_changes(self):
        base, plan = p.verified_plan(), r.verified_study_plan()
        self.assertEqual(p.digest(base), plan["parent_protocol_sha256"])
        self.assertEqual(plan["seed_namespace"], base["revision"])
        for key in base.keys() - {"revision", "supplemental"}:
            self.assertEqual(plan[key], base[key], key)
        self.assertEqual([m["key"] for m in plan["metrics"]],
                         [base["primary_metric"], "cvar_episode_total_cost", *plan["supplemental"]])
        self.assertEqual(plan["supplemental"], [
            "system_j_per_on_time", "deadline_compliance_fraction",
            "episode_mean_mec_workload_fraction_nonempty", "fallback_task_fraction",
        ])
        with patch.object(p, "verified_plan", return_value={**base, "training_started": True}):
            with self.assertRaisesRegex(ValueError, "parent protocol"):
                r.verified_study_plan()

    def test_unapproved_column_cannot_enter_the_report(self):
        extra = r.LOCK.read_bytes().replace(b'"system_j_per_on_time"', b'"mobile_energy_per_on_time_task_j"')
        with patch.object(Path, "read_bytes", return_value=extra):
            with self.assertRaisesRegex(ValueError, "reporting contract"):
                r.reporting_contract()

    def test_projection_preserves_undefined_ratios_and_rejects_bad_inputs(self):
        row = dict.fromkeys((key for key, _ in r.METRICS), None)
        row.update(mean_episode_total_cost=2, cvar_episode_total_cost=4, deadline_compliance_fraction=0,
                   fallback_task_fraction=1, mobile_energy_per_on_time_task_j=123)
        self.assertEqual(r.comparison(row), dict(zip(COLUMNS, (2, 4, None, 0, None, 100), strict=True)))
        for key, value in (("deadline_compliance_fraction", 90), ("mean_episode_total_cost", None),
                           ("system_j_per_on_time", float("nan")), ("fallback_task_fraction", -0.1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                r.comparison({**row, key: value})
        del row["system_j_per_on_time"]
        with self.assertRaises(KeyError):
            r.comparison(row)

    def test_all_archived_rows_and_only_six_outcomes(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "six"
            r.export_development(out)
            with self.assertRaises(FileExistsError):
                r.export_development(out)
            for name, count in (("means", 210), ("members", 300)):
                original = r.ARCHIVE / f"overlap_guard_full_{name}_20261220.csv"
                path = out / f"{name}.csv"
                self.assertEqual(p.text_hash(path), p.text_hash(r.ARCHIVE / "overlap_guard_six_metrics" / path.name))
                ids = ("cohort", "profile", "method") + (("seed",) if name == "members" else ())
                with path.open(encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), count)
                self.assertEqual(tuple(rows[0]), ids + COLUMNS)
                with original.open(encoding="utf-8") as stream:
                    for before, after in zip(csv.DictReader(stream), rows, strict=True):
                        for key in ids:
                            self.assertEqual(after[key], before[key])
                        expected = (float(before["mean_episode_total_cost"]), float(before["cvar_episode_total_cost"]),
                                    float(before["system_j_per_on_time"]), 100 * float(before["deadline_compliance_fraction"]),
                                    100 * float(before["episode_mean_mec_workload_fraction_nonempty"]),
                                    100 * float(before["fallback_task_fraction"]))
                        self.assertEqual(tuple(float(after[k]) for k in COLUMNS), expected)
