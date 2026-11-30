"""Supplementary ratio, failed-attempt/query accounting and delivery semantics."""

import copy
import json
import math
import unittest

from experiments.deadline_energy_metrics import METRIC, episode_deadline_energy, summarize_deadline_energy
from risk_aware_v2x.environment.evaluation import terminal_metrics
from risk_aware_v2x.entities import TaskStatus
from test_slotted_environment import drain, make_env, make_task, to_decision


def metrics(*, tasks=4, misses=1, energy=12., mec=.25):
    return {"cost_model_version": 2, "arrived_tasks": float(tasks), "completed_tasks": float(tasks),
        "deadline_misses": float(misses), "mobile_energy_j": energy,
        "on_time_task_fraction": (tasks - misses) / tasks if tasks else None,
        "deadline_miss_fraction": misses / tasks if tasks else None,
        "mec_completed_workload_fraction": mec if tasks else None,
        "v2v_completed_workload_fraction": 1. - mec if tasks else 0.,
        "direct_mec_task_fraction": 0. if tasks else None,
        "fallback_task_fraction": 0. if tasks else None}


def episode(identifier, **kwargs):
    return {"episode_id": identifier, "metrics": metrics(**kwargs)}


class DeadlineEnergyFormulaTests(unittest.TestCase):
    def test_full_energy_divided_by_on_time_count_without_normalization(self):
        data = metrics()
        original = copy.deepcopy(data)
        row = episode_deadline_energy(data)
        self.assertEqual(row[METRIC], 4.)
        self.assertEqual(row["on_time_tasks"], 3)
        self.assertEqual(row["deadline_compliance_fraction"], .75)
        self.assertEqual(row["total_mobile_energy_j"], 12.)
        self.assertEqual(data, original)

    def test_ratio_of_totals_includes_energy_of_zero_on_time_episodes(self):
        rows = [episode("a", tasks=2, misses=2, energy=9.),
                episode("b", tasks=10, misses=0, energy=1.),
                episode("empty", tasks=0, misses=0, energy=0.)]
        result = summarize_deadline_energy(rows)
        self.assertEqual(result[METRIC], 1.)
        self.assertEqual(result["deadline_compliance_fraction"], 10 / 12)
        self.assertEqual(result["zero_on_time_episodes"], 2)
        self.assertEqual(result["empty_episodes"], 1)
        self.assertEqual(len(result["episode_metrics"]), 3)
        self.assertIsNone(result["episode_metrics"][0][METRIC])

    def test_ratio_of_totals_is_not_mean_episode_ratios(self):
        result = summarize_deadline_energy([episode("a", tasks=1, misses=0, energy=10.),
                                            episode("b", tasks=9, misses=0, energy=9.)])
        self.assertEqual(result[METRIC], 1.9)
        self.assertNotEqual(result[METRIC], (10. + 1.) / 2.)

    def test_zero_denominator_including_zero_energy_is_null_with_all_counts(self):
        for tasks, energy in ((4, 12.), (4, 0.), (0, 0.)):
            with self.subTest(tasks=tasks, energy=energy):
                result = summarize_deadline_energy([episode("a", tasks=tasks, misses=tasks, energy=energy)])
                self.assertIsNone(result[METRIC])
                self.assertEqual(result["ratio_status"], "undefined-no-on-time-task")
                self.assertEqual(result["total_mobile_energy_j"], energy)
                self.assertEqual(result["arrived_tasks"], tasks)
                json.dumps(result, allow_nan=False)

    def test_workload_is_nonempty_episode_mean_and_destinations_task_weighted(self):
        rows = [episode("a", tasks=1, misses=0, energy=1., mec=1.),
                episode("b", tasks=9, misses=0, energy=1., mec=0.),
                episode("empty", tasks=0, misses=0, energy=0.)]
        rows[0]["metrics"]["direct_mec_task_fraction"] = 1.
        result = summarize_deadline_energy(rows)
        self.assertEqual(result["episode_mean_mec_workload_fraction_nonempty"], .5)
        self.assertEqual(result["direct_mec_task_fraction"], .1)

    def test_invalid_or_missing_data_fail_without_imputing(self):
        changes = (
            {"completed_tasks": 3.}, {"deadline_misses": 5.}, {"arrived_tasks": True},
            {"completed_tasks": 3.5}, {"deadline_misses": -1.}, {"mobile_energy_j": -1.},
            {"mobile_energy_j": math.inf}, {"mobile_energy_j": math.nan}, {"mobile_energy_j": True},
            {"on_time_task_fraction": .9}, {"deadline_miss_fraction": 0.},
            {"mec_completed_workload_fraction": .8}, {"direct_mec_task_fraction": .1},
            {"cost_model_version": True}, {"cost_model_version": 1},
            {"direct_mec_task_fraction": .75, "fallback_task_fraction": .5},
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises((ValueError, TypeError)):
                episode_deadline_energy({**metrics(), **change})
        data = metrics()
        del data["mobile_energy_j"]
        with self.assertRaises(KeyError):
            episode_deadline_energy(data)
        with self.assertRaises(ValueError):
            episode_deadline_energy(metrics(tasks=0, misses=0, energy=1.))
        with self.assertRaises(ValueError):
            summarize_deadline_energy([])
        with self.assertRaises(ValueError):
            summarize_deadline_energy([episode("a"), episode("a")])


class DeadlineEnergyPhysicalTests(unittest.TestCase):
    def test_query_is_counted_once_across_shared_tasks_and_both_vehicle_roles(self):
        env = make_env(tasks=[make_task(1), make_task(2)])
        env.reset(seed=3)
        drain(env, action=1)
        before = terminal_metrics(env)
        result = episode_deadline_energy(before)
        expected = math.fsum(ledger.energy.total_j for ledger in env.ledgers.values())
        self.assertGreater(env.ledgers[1].energy.query_j, 0.)
        self.assertEqual(env.ledgers[2].energy.query_j, 0.)
        self.assertGreater(env.ledgers[1].energy.server_cpu_j, 0.)
        battery_used = (200. - sum(u.battery_energy_j for u in env.users.values())
                        - sum(s.battery_energy_j for s in env.server_vehicles.values()))
        self.assertAlmostEqual(result["total_mobile_energy_j"], expected)
        self.assertAlmostEqual(result["total_mobile_energy_j"], battery_used)
        self.assertEqual(result[METRIC], expected / result["on_time_tasks"])
        self.assertEqual(before, terminal_metrics(env))

    def test_partial_v2v_energy_retained_once_then_mec_fallback_energy_included(self):
        env = make_env()
        env.reset(seed=3)
        to_decision(env)
        env.step({1: 1})
        env.step({})
        energy_before_interrupt = env.ledgers[1].energy.total_j
        env.server_vehicles[9].position_m = (400., 0.)
        drain(env)
        energy = env.ledgers[1].energy
        self.assertTrue(env.tasks[1].fallback_used)
        self.assertGreater(energy.interrupted_attempt_j, 0.)
        self.assertGreater(energy.total_j, energy_before_interrupt)
        self.assertAlmostEqual(energy.total_j, math.fsum(getattr(energy, name) for name in energy.__dataclass_fields__))
        result = episode_deadline_energy(terminal_metrics(env))
        self.assertEqual(result[METRIC], energy.total_j)
        self.assertEqual(result["mec_completed_workload_fraction"], 1.)
        self.assertEqual(result["fallback_task_fraction"], 1.)
        battery_used = 200. - env.users[1].battery_energy_j - env.server_vehicles[9].battery_energy_j
        self.assertAlmostEqual(result["total_mobile_energy_j"], battery_used)

    def test_cpu_finished_before_deadline_but_result_arrives_late_is_not_success(self):
        reference = make_env()
        reference.reset()
        while reference.tasks[1].status is not TaskStatus.DOWNLOADING_FROM_MEC:
            reference.step({uid: 0 for uid in reference.observations})
        compute_finished_by = reference.current_time_s
        drain(reference)
        received_at = reference.tasks[1].completion_time_s
        self.assertLess(compute_finished_by, received_at)
        env = make_env(tasks=[make_task(deadline_s=(compute_finished_by + received_at) / 2.)])
        env.reset()
        drain(env)
        result = episode_deadline_energy(terminal_metrics(env))
        self.assertEqual(result["on_time_tasks"], 0)
        self.assertIsNone(result[METRIC])
        self.assertGreater(result["total_mobile_energy_j"], 0.)

    def test_positive_result_delivered_at_exact_deadline_counts_as_on_time(self):
        reference = make_env()
        reference.reset()
        drain(reference)
        received_at = reference.tasks[1].completion_time_s
        env = make_env(tasks=[make_task(deadline_s=received_at)])
        env.reset()
        drain(env)
        result = episode_deadline_energy(terminal_metrics(env))
        self.assertEqual(result["on_time_tasks"], 1)
        self.assertEqual(result[METRIC], result["total_mobile_energy_j"])

    def test_unfinished_episode_cannot_supply_terminal_inputs(self):
        env = make_env()
        env.reset()
        with self.assertRaises(ValueError):
            terminal_metrics(env)
