"""Training-only arrival mixtures, optimizer accounting and paired controls."""

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from experiments.analysis import evaluate_shared_arrival_mix as evaluation
from experiments.learning_runtime import UpdateBudget, run_episode
from experiments.run_own_log_snr_pilot import train_fixed_chain
from experiments.run_shared_arrival_mix import (
    CANDIDATE, CONTROL, check_records, encoder_for, profiles_for, train, training_trace,
)
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent


class ArrivalMixTests(unittest.TestCase):
    def test_schedule_is_seeded_and_balanced_with_only_arrival_rate_changed(self):
        order = profiles_for(500)
        self.assertEqual(order, profiles_for(500))
        self.assertEqual(order[:10], profiles_for(10))
        self.assertEqual(order.count("nominal"), 400)
        for start in range(0, 500, 5):
            self.assertEqual(order[start:start + 5].count("high_load"), 1)
        for bad in (0, 4, True, 5.0):
            with self.assertRaises(ValueError):
                profiles_for(bad)
        plan = SVLoadEvaluation()
        a, b = [asdict(plan.base.profile(name)) for name in ("nominal", "high_load")]
        self.assertEqual((a.pop("arrival_rate_per_user_hz"), b.pop("arrival_rate_per_user_hz")), (3., 12.))
        self.assertEqual({**a, "label": "high_load"}, b)
        self.assertEqual(encoder_for(plan, CANDIDATE).schema_version, encoder_for(plan, CONTROL).schema_version)
        with self.assertRaises(ValueError):
            training_trace(plan, ["fast_servers"])

    def test_budget_is_exact_across_slot_boundaries_and_partial_batches(self):
        budget = UpdateBudget(11, 4)
        counts = [0, 0, 2, 3, 10, 11]
        steps = [budget.cumulative(y) - budget.cumulative(x) for x, y in zip(counts, counts[1:])]
        self.assertEqual(steps, [0, 0, 1, 2, 1])
        self.assertEqual(sum(steps), 4)
        full = UpdateBudget(14396, 8899)
        self.assertEqual(full.cumulative(14396), 8899)
        self.assertEqual(full.cumulative(14395), 8898)
        for args in ((1, 0), (0, 1), (10, 11), (True, 1), (10, 5.)):
            with self.assertRaises(ValueError):
                UpdateBudget(*args)
        for invalid in (-1, 12, 1.5, True):
            with self.assertRaises(ValueError):
                budget.cumulative(invalid)
        with self.assertRaises(ValueError):
            run_episode(None, None, environment_seed=1, training=False, schedule=None,
                        training_slots=0, update_budget=budget)

    def test_full_rate_matches_original_actor_and_thinning_keeps_every_task(self):
        plan = SVLoadEvaluation()
        profiles = ("nominal",) * 3
        counts, _ = training_trace(plan, profiles)
        eligible = sum(counts.values()) - 31
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = train_fixed_chain(plan, encoder_for(plan, CONTROL), SharedDeadlineAgent,
                                         CONTROL, 11, root, "fixture", len(profiles))
            full = train(11, root, "fixture", profiles, UpdateBudget(eligible, eligible))
            for key in ("initial_model_sha256", "final_model_sha256", "scenes_sha256", "transitions",
                        "updates", "training_slots"):
                self.assertEqual(full[key], original[key])
            mixed = profiles_for(5)
            totals, trace = training_trace(plan, mixed)
            record = train(11, root / "mixed", "fixture", mixed, UpdateBudget(sum(totals.values()) - 31, 44))
            self.assertEqual(record["initial_model_sha256"], original["initial_model_sha256"])
            self.assertEqual(record["scenes_sha256"], trace)
            self.assertEqual(record["updates"], 44)
            self.assertEqual(record["transitions"], sum(totals.values()))
            path = root / "mixed" / f"{CANDIDATE}-11.pt"
            agent, metadata = SharedDeadlineAgent.load_checkpoint(path, encoder_for(plan, CANDIDATE))
            self.assertEqual(len(agent.replay), record["transitions"])
            self.assertEqual(agent.gradient_updates, metadata["updates"])

    def test_pairing_guards_reject_changes_to_training_schedule_or_seed_grid(self):
        contract = dict(seeds=[11, 29, 47], training=list(range(5)), tasks_by_profile={"nominal": 60,
                        "high_load": 78}, initial_models={"11": "a", "29": "b", "47": "c"},
                        scenes_sha256="trace", update_budget={"eligible": 107, "steps": 60})
        rows = [dict(seed=s, arm=CANDIDATE, episodes=5, scenes_sha256="trace", transitions=138, updates=60,
                     initial_model_sha256=contract["initial_models"][str(s)], contract_sha256=digest(contract))
                for s in contract["seeds"]]
        check_records(contract, rows[::-1])
        for bad in (rows[1:], [rows[0], rows[0], rows[2]]):
            with self.assertRaises(ValueError):
                check_records(contract, bad)
        for key in ("arm", "episodes", "scenes_sha256", "transitions", "updates", "initial_model_sha256",
                    "contract_sha256"):
            with self.assertRaises(ValueError):
                check_records(contract, [{**rows[0], key: "changed"}, *rows[1:]])

    def test_stress_check_is_strict_and_separate_from_nominal(self):
        for value in (8., 10., 12.):
            stress = {a: {"cvar_episode_total_cost": v} for a, v in ((CONTROL, 10.), (CANDIDATE, value))}
            result = {"means": {"high_load": stress}, "nominal_tail_guard": False}
            with patch.object(evaluation.parent, "summarize", return_value=result):
                summary = evaluation.summarize([], (11, 29, 47))
                self.assertEqual(summary["high_load_cvar_lower"], value < 10.)
                self.assertFalse(summary["nominal_tail_guard"])
