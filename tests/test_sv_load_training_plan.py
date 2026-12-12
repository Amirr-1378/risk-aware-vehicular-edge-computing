"""Verify the frozen paired inputs without running training or evaluation."""

import unittest
from collections import Counter
from dataclasses import replace
from unittest.mock import patch

from experiments.sv_load_training_plan import (
    AGENT_SEEDS, ARMS, EPISODES, MIXTURE_BLOCK, STRESS_PROFILES, SVLoadTrainingPlan, digest,
)


class SVLoadTrainingPlanTests(unittest.TestCase):
    def test_seeded_blocks_have_balanced_profiles_and_reproduce_in_order(self):
        plan = SVLoadTrainingPlan()
        profiles = plan.mixture_profiles
        self.assertEqual(len(profiles), EPISODES)
        self.assertEqual(Counter(profiles), {"nominal": 300, **dict.fromkeys(STRESS_PROFILES, 50)})
        self.assertEqual(profiles, SVLoadTrainingPlan().mixture_profiles)
        self.assertGreater(len({profiles[i:i + 10] for i in range(0, EPISODES, 10)}), 1)
        for start in range(0, EPISODES, 10):
            self.assertEqual(Counter(profiles[start:start + 10]), Counter(MIXTURE_BLOCK))

    def test_manifest_has_a_complete_grid_disjoint_seeds_and_executes_no_cases(self):
        with patch("experiments.sv_load_training_plan.generate_scenario", side_effect=AssertionError):
            plan = SVLoadTrainingPlan()
            manifest = plan.manifest()
            self.assertEqual(digest(manifest), "d3ded079da578674a6b31bb49996454232e92c0ec8acfc5688e6533392c8653f")
        training = manifest["training_sequence"]
        keys = ("scenario_seed", "channel_seed", "policy_seed", "server_load_seed")
        train_seeds = {row[key] for row in training for key in keys}
        validation = manifest["validation_seeds"]
        self.assertEqual(len(train_seeds), 4 * EPISODES)
        self.assertTrue(train_seeds.isdisjoint(row[key] for row in validation for key in keys))
        self.assertEqual([row["index"] for row in training], list(range(EPISODES)))
        self.assertTrue(all(row["split"] == "train" and row[ARMS[0]] == "nominal" for row in training))
        self.assertEqual(manifest["agent_seeds"], AGENT_SEEDS)
        self.assertEqual(manifest["model_chains"], 6)
        self.assertEqual(manifest["planned_training_rollouts"], 3000)
        self.assertEqual(manifest["planned_learned_validation_rollouts"], 2400)
        self.assertEqual(manifest["planned_fixed_validation_rollouts"], 0)
        self.assertEqual(manifest["planned_total_rollouts"], 5400)
        self.assertEqual(len(manifest["fixed_references_from_archive"]), 5)
        self.assertEqual(manifest["planning_rollouts_executed"], 0)
        for flag in ("training_started", "main_training_started", "test_split_accessed"):
            self.assertFalse(manifest[flag])

    def test_paired_scenarios_vary_only_the_sv_load_overlay(self):
        plan = SVLoadTrainingPlan()
        for profile in ("nominal", *STRESS_PROFILES):
            with self.subTest(profile=profile):
                index = plan.mixture_profiles.index(profile)
                control, control_seeds, control_load_seed = plan.training_case(ARMS[0], index)
                mixed, mixed_seeds, mixed_load_seed = plan.training_case(ARMS[1], index)
                self.assertEqual((control_seeds, control_load_seed), (mixed_seeds, mixed_load_seed))
                self.assertEqual(mixed.specification.label, profile)
                self.assertEqual(len(mixed.server_load_trace), 0 if profile == "nominal" else 4)
                self.assertEqual(control, replace(mixed, specification=control.specification, server_load_trace=()))
        with self.assertRaises(ValueError):
            plan.training_case("unknown", 0)
        with self.assertRaises(ValueError):
            plan.training_case(ARMS[1], EPISODES)
