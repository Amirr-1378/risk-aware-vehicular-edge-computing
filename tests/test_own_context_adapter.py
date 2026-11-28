"""Result delivery, own-history timing, fixed-action physical equivalence."""
import copy
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch
from types import SimpleNamespace

from risk_aware_v2x.agents import (
    DecisionAdapter, FeatureScales, ObservationEncoder, OwnIssuedDecisionAdapter, OwnIssuedObservationEncoder,
)
from risk_aware_v2x.entities import TaskStatus
from risk_aware_v2x.environment import OwnResultReceipt
from test_slotted_environment import make_config, make_env, make_task, make_user, to_decision


def candidate(env, mode="own_issued_context", gamma=1.):
    return OwnIssuedDecisionAdapter(env, OwnIssuedObservationEncoder(
        max_server_vehicles=env.config.max_server_vehicles, scales=FeatureScales(), mode=mode), gamma_per_slot=gamma)


def drain_adapter(adapter, action=0):
    rows = []
    for _ in range(1000):
        if adapter.environment.terminated:
            return rows
        rows.append(adapter.step({uid: action if o.action_mask[action] else 0 for uid, o in adapter.observations.items()}))
    raise AssertionError("unit fixture did not drain")


class OwnContextAdapterTests(unittest.TestCase):
    def test_count_updates_after_dispatch_before_next_observation_and_zero_control_tracks_too(self):
        for mode in ("zero_context", "own_issued_context"):
            adapter = candidate(make_env(tasks=[make_task(1), make_task(2)]), mode)
            adapter.reset(seed=4)
            while not adapter.observations:
                adapter.step({})
            first = adapter.observations[1]
            self.assertEqual(first.values[-2:], (0., 0.))
            result = adapter.step({1: 0})
            self.assertEqual(adapter.own_summary(1).issued_unfinished_count, 1)
            self.assertEqual(result.transitions[0].observation, first)
            self.assertEqual(result.observations[1].values[-2:], (0., 0.) if mode == "zero_context" else (.1, .0001))
            self.assertEqual(result.transitions[0].next_observation, result.observations[1])
            drain_adapter(adapter)
            self.assertEqual(adapter.own_summary(1).issued_unfinished_count, 0)
            self.assertTrue(adapter.episode_boundary_metadata()["client_outstanding_empty"])

    def test_cpu_completion_does_not_remove_request_before_positive_result_download(self):
        adapter = candidate(make_env())
        adapter.reset(seed=4)
        observed_compute_done = False
        for _ in range(100):
            if adapter.environment.terminated:
                break
            result = adapter.step({uid: 0 for uid in adapter.observations})
            task = adapter.environment.tasks[1]
            if task.status is TaskStatus.DOWNLOADING_FROM_MEC:
                observed_compute_done = True
                self.assertEqual(task.remaining_cpu_cycles, 0.)
                self.assertEqual(adapter.own_summary(1).issued_unfinished_count, 1)
                self.assertEqual(adapter.environment.own_result_receipts(1), ())
        self.assertTrue(observed_compute_done)
        self.assertTrue(adapter.environment.terminated)
        receipt, = adapter.environment.own_result_receipts(1)
        self.assertEqual(receipt, OwnResultReceipt(1, 1, task.completion_time_s, task.output_size_bits))
        self.assertEqual(adapter.own_summary(1).issued_unfinished_count, 0)

    def test_deadline_and_fallback_keep_one_outstanding_request_until_late_result(self):
        adapter = candidate(make_env(tasks=[make_task(deadline_s=.01)]))
        adapter.reset(seed=4)
        while not adapter.observations:
            adapter.step({})
        self.assertTrue(adapter.environment.tasks[1].deadline_missed)
        adapter.environment.server_vehicles[9].position_m = (400., 0.)
        adapter.step({1: 1})
        self.assertTrue(adapter.environment.tasks[1].fallback_used)
        self.assertEqual(adapter.own_summary(1).issued_unfinished_count, 1)
        self.assertEqual(adapter.own_summary(1).issued_unfinished_original_cycles, 100_000.)
        drain_adapter(adapter)
        self.assertEqual(adapter.own_summary(1).issued_unfinished_count, 0)
        self.assertTrue(adapter.environment.tasks[1].deadline_missed)

    def test_fixed_actions_preserve_all_physics_costs_accounting_and_rng_in_both_modes(self):
        config = make_config(arrival_horizon_slots=18)
        def env():
            return make_env(config=config, users=[make_user(1), make_user(2), make_user(3)],
                tasks=[make_task(1), make_task(2), make_task(3, owner_vehicle_id=2),
                       make_task(4, arrival_slot=17)])
        for action in (0, 1):
            base_env = env()
            base = DecisionAdapter(base_env, ObservationEncoder(max_server_vehicles=3, scales=FeatureScales()), gamma_per_slot=.9)
            base.reset(seed=7)
            base_steps = drain_adapter(base, action)
            for mode in ("zero_context", "own_issued_context"):
                own = candidate(env(), mode, .9)
                own.reset(seed=7)
                steps = drain_adapter(own, action)
                self.assertEqual(len(steps), len(base_steps))
                for actual, expected in zip(steps, base_steps, strict=True):
                    self.assertEqual((actual.slot, actual.costs, actual.rewards, actual.terminated),
                                     (expected.slot, expected.costs, expected.rewards, expected.terminated))
                    for uid in actual.observations:
                        self.assertEqual(actual.observations[uid].values[:-2], expected.observations[uid].values)
                        self.assertEqual(actual.observations[uid].action_mask, expected.observations[uid].action_mask)
                    for got, want in zip(actual.transitions, expected.transitions, strict=True):
                        self.assertEqual((got.action, got.start_slot, got.duration_slots, got.cost, got.discounted_cost, got.bootstrap_discount, got.terminated),
                                         (want.action, want.start_slot, want.duration_slots, want.cost, want.discounted_cost, want.bootstrap_discount, want.terminated))
                self.assertEqual(own.accounting, base.accounting)
                self.assertEqual(own.environment.metrics(), base_env.metrics())
                self.assertEqual(own.environment.events, base_env.events)
                self.assertEqual({k: asdict(v) for k, v in own.environment.ledgers.items()}, {k: asdict(v) for k, v in base_env.ledgers.items()})
                self.assertEqual({k: rng.getstate() for k, rng in own.environment.streams._streams.items()},
                                 {k: rng.getstate() for k, rng in base_env.streams._streams.items()})
                self.assertEqual(own.own_summary(3).issued_unfinished_count, 0)

    def test_invalid_action_and_guard_failure_preserve_client_history_and_pending_costs(self):
        adapter = candidate(make_env(config=make_config(max_episode_slots=5)))
        adapter.reset(seed=4)
        while not adapter.observations:
            adapter.step({})
        before = copy.deepcopy(adapter._clients[1].state_dict())
        with self.assertRaises(ValueError):
            adapter.step({1: 3})
        self.assertEqual(before, adapter._clients[1].state_dict())
        while adapter.environment.slot < 5:
            adapter.step({uid: 0 for uid in adapter.observations})
        before, accounting = adapter._clients[1].state_dict(), adapter.accounting
        with self.assertRaises(RuntimeError):
            adapter.step({})
        self.assertEqual(before, adapter._clients[1].state_dict())
        self.assertEqual(accounting, adapter.accounting)
        self.assertEqual(adapter.own_summary(1).issued_unfinished_count, 1)
        with self.assertRaises(RuntimeError):
            adapter.episode_boundary_metadata()

    def test_interleaved_users_and_hidden_progress_do_not_change_another_clients_summary(self):
        env = make_env(users=[make_user(1), make_user(2)],
                       tasks=[make_task(1), make_task(2), make_task(3, owner_vehicle_id=2)])
        adapter = candidate(env)
        adapter.reset(seed=4)
        while not adapter.observations:
            adapter.step({})
        adapter.step({uid: 0 for uid in adapter.observations})
        first, second = adapter.own_summary(1), adapter.own_summary(2)
        env.tasks[3].remaining_cpu_cycles *= .5
        self.assertEqual(adapter.own_summary(1), first)
        self.assertEqual(adapter.own_summary(2), second)
        encoded = adapter._encode_observation(adapter.raw_observations[1])
        self.assertEqual(encoded.values[-2:], (.1, .0001))

    def test_malformed_foreign_or_future_receipts_cannot_partially_commit_any_client(self):
        for bad in (OwnResultReceipt(2, 1, .035, 100), OwnResultReceipt(1, 1, 999., 100), object()):
            adapter = candidate(make_env(tasks=[make_task(1), make_task(2)]))
            adapter.reset(seed=4)
            while not adapter.observations:
                adapter.step({})
            before = adapter._clients[1].state_dict()
            with patch.object(adapter.environment, "own_result_receipts", return_value=(bad,)):
                with self.assertRaises((ValueError, TypeError)):
                    adapter.step({1: 0})
            self.assertEqual(before, adapter._clients[1].state_dict())

    def test_reset_clears_history_and_default_adapter_cannot_implicitly_bind_context(self):
        own = candidate(make_env())
        with self.assertRaises(RuntimeError):
            own.own_summary(1)
        own.reset(seed=4)
        with self.assertRaises(RuntimeError):
            own.episode_boundary_metadata()
        drain_adapter(own)
        own.reset(seed=4)
        self.assertEqual(own._clients[1].state_dict()["seen_task_ids"], [])
        with self.assertRaises(ValueError):
            own.own_summary(99)
        with self.assertRaises(TypeError):
            own.own_summary(True)
        with self.assertRaises(TypeError):
            OwnIssuedDecisionAdapter(make_env(), ObservationEncoder(max_server_vehicles=3, scales=FeatureScales()))

    def test_zero_output_candidate_rejected_without_free_completion_acknowledgement(self):
        adapter = candidate(make_env(tasks=[make_task(output_size_bits=0)]))
        adapter.reset(seed=4)
        with self.assertRaisesRegex(ValueError, "zero-output"):
            for _ in range(10):
                adapter.step({})
        self.assertEqual(adapter.own_summary(1).issued_unfinished_count, 0)

    def test_receipt_export_is_owner_filtered_step_local_and_cleared_by_reset(self):
        env = make_env(users=[make_user(1), make_user(2)], tasks=[make_task(1)])
        with self.assertRaises(RuntimeError):
            env.own_result_receipts(1)
        env.reset(seed=4)
        self.assertEqual(env.own_result_receipts(1), ())
        to_decision(env)
        while not env.terminated:
            env.step({uid: 0 for uid in env.observations})
        self.assertEqual(len(env.own_result_receipts(1)), 1)
        self.assertEqual(env.own_result_receipts(2), ())
        with self.assertRaises(ValueError):
            env.own_result_receipts(3)
        with self.assertRaises(TypeError):
            env.own_result_receipts(True)
        env.reset(seed=4)
        self.assertEqual(env.own_result_receipts(1), ())

    def test_adapter_needs_no_hidden_task_table_resource_state_horizon_or_global_events(self):
        source = make_env()
        source.reset(seed=4)
        to_decision(source)
        raw = source.observations[1]

        class ReceivedOnlyEnvironment:
            config = SimpleNamespace(max_server_vehicles=3, slot_duration_s=.01)
            users = {1: object()}  # Identity registry only, no private state.

            def reset(self, *, seed):
                self.slot, self.terminated = 0, False
                return {1: raw}

            def step(self, actions):
                if actions != {1: 0}:
                    raise ValueError("fixture only accepts the received user's action")
                previous = self.slot
                self.slot += 1
                self.terminated = self.slot == 2
                result = SimpleNamespace(slot=previous, observations={} if self.terminated else {1: replace(raw, task_id=2)},
                    costs={1: .1}, rewards={1: -.1}, terminated=self.terminated)
                return result  # No global event stream exists.

            def own_result_receipts(self, uid):
                if uid != 1:
                    raise ValueError("foreign client")
                return (OwnResultReceipt(1, 1, .015, 100), OwnResultReceipt(1, 2, .016, 100)) if self.terminated else ()

        adapter = candidate(ReceivedOnlyEnvironment())
        adapter.reset(seed=4)
        self.assertEqual(adapter.observations[1].values[-2:], (0., 0.))
        adapter.step({1: 0})
        self.assertEqual(adapter.observations[1].values[-2:], (.1, .0001))
        adapter.step({1: 0})
        self.assertEqual(adapter.own_summary(1).issued_unfinished_count, 0)
        self.assertTrue(adapter.episode_boundary_metadata()["episode_fully_drained"])

    def test_result_delivery_view_clears_on_next_successful_step_without_replaying_old_results(self):
        env = make_env(config=make_config(arrival_horizon_slots=40), tasks=[make_task()])
        env.reset(seed=4)
        for _ in range(100):
            env.step({uid: 0 for uid in env.observations})
            if env.own_result_receipts(1):
                break
        self.assertEqual(len(env.own_result_receipts(1)), 1)
        self.assertFalse(env.terminated)
        env.step({})
        self.assertEqual(env.own_result_receipts(1), ())


if __name__ == "__main__":
    unittest.main()
