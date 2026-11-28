"""Causal observation witnesses, not a learning or performance experiment.

Small deterministic environment fixtures expose information boundaries. Equal
inputs with different stochastic continuations alone do not disprove Markovity
or identify an optimal action; the tests deliberately make no such claim.
"""
import unittest
from dataclasses import replace

from risk_aware_v2x.agents import (
    DecisionAdapter, FeatureScales, LogSNRObservationEncoder, ObservationEncoder,
)
from risk_aware_v2x.entities import QueryStatus
from risk_aware_v2x.environment.observations import build_observation
from test_slotted_environment import make_config, make_env, make_task, to_decision


class CausalObservationContractTests(unittest.TestCase):
    def encoders(self):
        return tuple(cls(max_server_vehicles=3, scales=FeatureScales())
                     for cls in (ObservationEncoder, LogSNRObservationEncoder))

    def rebuild(self, env, *, time_s=None):
        task = env.tasks[env.observations[1].task_id]
        return build_observation(env.users[1], task, env.tasks, env.mec, env.config,
                                 env.current_time_s if time_s is None else time_s)

    def test_time_shift_hides_remaining_arrival_horizon_in_both_encoders(self):
        # Binary-exact times isolate omission of the clock from float rounding.
        config = make_config(slot_duration_s=.125, information_lifetime_s=1.,
                             arrival_horizon_slots=8)
        environments = [make_env(config=config, tasks=[make_task(arrival_slot=slot)])
                        for slot in (0, 4)]
        for env in environments:
            env.reset(seed=4)
            to_decision(env)
        early, late = environments
        self.assertEqual((early.slot, late.slot), (3, 7))
        self.assertEqual((8 - early.slot, 8 - late.slot), (5, 1))
        # Raw records retain absolute generation timestamps for provenance.
        self.assertNotEqual(early.observations[1].servers[0].record.record_time_s,
                            late.observations[1].servers[0].record.record_time_s)
        for encoder in self.encoders():
            self.assertEqual(encoder.encode(early.observations[1]),
                             encoder.encode(late.observations[1]))

    def test_future_arrival_realization_cannot_leak_into_first_decision(self):
        observations, transitions = [], []
        for extra_future_task in (False, True):
            tasks = [make_task()] + ([make_task(2, arrival_slot=20)] if extra_future_task else [])
            env = make_env(config=make_config(arrival_horizon_slots=21), tasks=tasks)
            adapter = DecisionAdapter(env, self.encoders()[0])
            adapter.reset(seed=4)
            first, records = None, []
            for _ in range(200):
                if env.terminated:
                    break
                if first is None and adapter.observations:
                    first = adapter.raw_observations[1]
                    self.assertNotIn(2, env.tasks)
                result = adapter.step({uid: 0 for uid in adapter.observations})
                records.extend(result.transitions)
            self.assertTrue(env.terminated)
            observations.append(first)
            transitions.append(records)
        for encoder in self.encoders():
            self.assertEqual(encoder.encode(observations[0]), encoder.encode(observations[1]))
        # Same first action has different historical closure, not known to actor.
        self.assertTrue(transitions[0][0].terminated)
        self.assertFalse(transitions[1][0].terminated)
        self.assertIsNotNone(transitions[1][0].next_observation)
        self.assertEqual(transitions[0][0].bootstrap_discount, 0.)
        self.assertEqual(transitions[1][0].bootstrap_discount, 1.)

    def test_own_unassigned_summary_excludes_previously_offloaded_unfinished_task(self):
        env = make_env(tasks=[make_task(1), make_task(2)])
        env.reset(seed=4)
        to_decision(env)
        env.step({1: 0})
        raw = env.observations[1]
        self.assertEqual(raw.task_id, 2)
        self.assertEqual(env.users[1].task_queue, [2])
        self.assertFalse(env.tasks[1].is_terminal)
        self.assertEqual(sum(not task.is_terminal for task in env.tasks.values()), 2)
        self.assertEqual(raw.unassigned_task_count, 1)
        self.assertEqual(raw.unassigned_workload_cycles, env.tasks[2].required_cpu_cycles)
        for encoder in self.encoders():
            values = dict(zip(encoder.feature_names, encoder.encode(raw).values, strict=True))
            self.assertEqual(values["user.unassigned_count"], .1)
            self.assertEqual(values["user.unassigned_cycles"], 100_000. / 1e9)
            self.assertEqual(values["task.remaining_cycles"], env.tasks[2].remaining_cpu_cycles / 1e9)

    def test_hidden_remote_progress_does_not_enter_current_task_features(self):
        env = make_env(tasks=[make_task(1), make_task(2)])
        env.reset(seed=4)
        to_decision(env)
        env.step({1: 0})
        before = self.rebuild(env)
        # Projection witness only: do not step a state with manually changed work.
        env.tasks[1].remaining_cpu_cycles *= .5
        after = self.rebuild(env)
        self.assertEqual(before, after)
        for encoder in self.encoders():
            self.assertEqual(encoder.encode(before), encoder.encode(after))

    def test_live_mec_load_does_not_refresh_cached_cpu_or_utilization(self):
        env = make_env()
        env.reset(seed=4)
        to_decision(env)
        before = self.rebuild(env)
        env.mec.background_cpu_load_hz = .4 * env.mec.cpu_capacity_hz
        after = self.rebuild(env)
        self.assertEqual(before, after)
        self.assertEqual(after.mec_utilization, 1. - before.mec.available_cpu_hz / before.mec.cpu_capacity_hz)
        for encoder in self.encoders():
            self.assertEqual(encoder.encode(before), encoder.encode(after))

    def test_stale_snapshot_age_increases_without_fresh_resource_information(self):
        env = make_env()
        env.reset(seed=4)
        to_decision(env)
        before = self.rebuild(env)
        after = self.rebuild(env, time_s=env.current_time_s + .01)
        self.assertEqual(before.mec, after.mec)
        self.assertEqual(before.servers[0].record, after.servers[0].record)
        self.assertAlmostEqual(after.snapshot_age_s - before.snapshot_age_s, .01)
        self.assertAlmostEqual(after.response_age_s - before.response_age_s, .01)
        self.assertAlmostEqual(after.servers[0].record_age_s - before.servers[0].record_age_s, .01)
        self.assertAlmostEqual(after.remaining_lifetime_s - before.remaining_lifetime_s, -.01)
        self.assertAlmostEqual(after.normalized_information_age, after.snapshot_age_s / env.config.information_lifetime_s)
        self.assertAlmostEqual(after.deadline_slack_s - before.deadline_slack_s, -.01)
        self.assertEqual(after.action_mask, before.action_mask)
        for encoder in self.encoders():
            values = dict(zip(encoder.feature_names, encoder.encode(after).values, strict=True))
            self.assertEqual(values["cache.normalized_age"], after.normalized_information_age)

    def test_decisions_require_received_cache_and_query_features_are_constant_here(self):
        env = make_env(tasks=[make_task(1), make_task(2)])
        env.reset(seed=4)
        self.assertEqual(env.observations, {})
        to_decision(env)
        for _ in range(2):
            raw = env.observations[1]
            self.assertEqual(raw.query_status, QueryStatus.CACHE_VALID)
            self.assertEqual(raw.query_remaining_time_s, 0.)
            for encoder in self.encoders():
                values = dict(zip(encoder.feature_names, encoder.encode(raw).values, strict=True))
                self.assertEqual(values["query.cache_valid"], 1.)
                self.assertEqual(values["query.remaining_time"], 0.)
                self.assertEqual(sum(v for k, v in values.items() if k.startswith("query.") and k != "query.remaining_time"), 1.)
            env.step({1: 0})

    def test_identifiers_remain_diagnostic_when_local_input_values_are_identical(self):
        env = make_env()
        env.reset(seed=4)
        to_decision(env)
        raw = env.observations[1]
        server = raw.servers[0]
        altered_server = replace(server, record=replace(server.record, server_vehicle_id=999))
        altered = replace(raw, task_id=999, user_vehicle_id=999,
                          servers=(altered_server, *raw.servers[1:]))
        for encoder in self.encoders():
            old, new = encoder.encode(raw), encoder.encode(altered)
            self.assertEqual(old.values, new.values)
            self.assertEqual(old.action_mask, new.action_mask)
            self.assertNotEqual(old.task_id, new.task_id)
            self.assertNotEqual(old.user_vehicle_id, new.user_vehicle_id)


if __name__ == "__main__":
    unittest.main()
