"""Verify exact workload pairing and the offered burst probability."""

import unittest
from collections import Counter

from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.scenarios.bursty_arrivals import (
    BUSY_RATE_HZ, BUSY_SLOTS, CYCLE_SLOTS, QUIET_RATE_HZ, paired_arrival_scenarios,
)
from risk_aware_v2x.scenarios.generator import generate_scenario


class BurstyArrivalTests(unittest.TestCase):
    def setUp(self):
        self.spec = SVLoadEvaluation().base.profile("nominal")

    def test_constant_rate_path_preserves_existing_scenarios(self):
        expected = generate_scenario(self.spec, seed=10)
        actual = generate_scenario(self.spec, seed=10,
                                   arrival_rates_hz=(3.,) * self.spec.arrival_horizon_slots)
        self.assertEqual(expected, actual)
        with self.assertRaises(ValueError):
            generate_scenario(self.spec, seed=10, arrival_rates_hz=(3.,))

    def test_pairs_keep_fleet_counts_and_task_attributes(self):
        burst, control, phase = paired_arrival_scenarios(self.spec, scene_seed=11, timing_seed=7)
        self.assertEqual((burst, control, phase), paired_arrival_scenarios(self.spec, scene_seed=11, timing_seed=7))
        self.assertEqual((burst.users, burst.servers, burst.mec, burst.configuration),
                         (control.users, control.servers, control.mec, control.configuration))
        def workload(scene):
            return {t.task_id: (t.owner_vehicle_id, t.input_size_bits, t.output_size_bits,
                                t.required_cpu_cycles, t.deadline_s, t.energy_budget_j) for t in scene.tasks}
        self.assertEqual(workload(burst), workload(control))
        self.assertEqual(burst.candidate_counts, control.candidate_counts)
        self.assertNotEqual(burst.fingerprint, control.fingerprint)
        for scene in (burst, control):
            counts = Counter((t.owner_vehicle_id, t.arrival_slot) for t in scene.tasks)
            self.assertTrue(all(n == 1 for n in counts.values()))
            self.assertTrue(all(0 <= slot < self.spec.arrival_horizon_slots for _, slot in counts))

    def test_common_schedule_has_nominal_mean_and_the_declared_phase(self):
        burst, _, phase = paired_arrival_scenarios(self.spec, scene_seed=11, timing_seed=7)
        rates = tuple(BUSY_RATE_HZ if (slot-phase) % CYCLE_SLOTS < BUSY_SLOTS else QUIET_RATE_HZ
                      for slot in range(self.spec.arrival_horizon_slots))
        self.assertEqual(sum(rates) / len(rates), 3.)
        expected = generate_scenario(self.spec, seed=11, arrival_rates_hz=rates)
        self.assertEqual(burst.tasks, expected.tasks)
