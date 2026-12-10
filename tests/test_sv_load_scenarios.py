"""Numerical, pairing and simulator boundary checks for external SV demand."""

from dataclasses import replace

import unittest
from math import isclose

from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.environment import SlottedEnvironment
from risk_aware_v2x.scenarios.server_load import (
    MEAN_CONTROLS, STRESS_PROFILES, ServerLoadDesign, burst_states, busy_start_levels,
)
from test_slotted_environment import make_config, make_env, make_mec, make_server, make_task, make_user, to_decision


def traced_env(levels):
    return SlottedEnvironment(config=make_config(max_episode_slots=len(levels)),
                              users=[make_user()], server_vehicles=[make_server()],
                              mec=make_mec(), task_trace=[make_task()],
                              server_load_trace={9: tuple(levels)})


class SVLoadScenarioTests(unittest.TestCase):
    def test_frozen_plan_uses_all_cases_and_original_high_load_definition(self):
        plan = SVLoadEvaluation()
        manifest = plan.manifest()
        assert len(manifest["profiles"]) == 10
        assert len(manifest["validation_seeds"]) == 40
        assert manifest["learned_episode_executions"] == 4800
        assert manifest["fixed_episode_executions"] == 2000
        for label, rate in [("nominal", 3.), ("high_load", 12.)]:
            scenario, _, _ = plan.case(label, 0)
            assert scenario.specification.arrival_rate_per_user_hz == rate
            assert scenario.mec.background_cpu_load_hz / scenario.mec.cpu_capacity_hz == .1
            assert "server_load_trace" not in scenario.manifest()
        with self.assertRaises(ValueError):
            plan.case("test", 0)
        with self.assertRaises(ValueError):
            plan.case("nominal", 40)


    def test_markov_durations_stationarity_and_transition_boundaries(self):
        design = ServerLoadDesign()
        assert design.burst_probability == .25
        assert 1 / design.high_to_low == 20
        assert 1 / design.low_to_high == 60
        draws = iter([.24, .051, .049, .017, .016])

        class Draws:
            def random(self):
                return next(draws)

        assert burst_states(5, Draws(), design) == (True, True, False, False, True)


    def test_busy_start_recovery_uses_the_declared_slots(self):
        levels = busy_start_levels(.2, .8, 30, 20, 70)
        assert levels[:30] == (.8,) * 30
        for actual, expected in zip((levels[i] for i in (30, 40, 50, 69)), (.8, .5, .2, .2), strict=True):
            self.assertAlmostEqual(actual, expected)


    def test_variant_fingerprints_and_exogenous_inputs_are_paired(self):
        plan = SVLoadEvaluation()
        nominal, seeds, load_seed = plan.case("nominal", 4)
        variants = []
        for label in (*STRESS_PROFILES, *MEAN_CONTROLS):
            scene, paired_seeds, paired_load_seed = plan.case(label, 4)
            assert (paired_seeds, paired_load_seed) == (seeds, load_seed)
            assert replace(scene, specification=nominal.specification,
                           server_load_trace=()).manifest() == nominal.manifest()
            assert scene.fingerprint == plan.case(label, 4)[0].fingerprint
            variants.append(scene)
        assert len({scene.fingerprint for scene in [nominal, *variants]}) == 7
        burst_m, burst_s, busy_m, busy_s, static_m, static_s = [
            dict(scene.server_load_trace) for scene in variants]
        busy = []
        for server in nominal.servers:
            sid = server.vehicle_id
            base = server.self_workload_cpu_hz / server.cpu_capacity_hz
            assert min(burst_m[sid]) == min(burst_s[sid]) == base
            assert isclose(max(burst_m[sid]), base + .30)
            assert isclose(max(burst_s[sid]), base + .55)
            assert [x > base for x in burst_m[sid]] == [x > base for x in burst_s[sid]]
            assert set(static_m[sid]) == {base + .075}
            assert set(static_s[sid]) == {base + .1375}
            if busy_m[sid][0] > base:
                busy.append(sid)
                assert .60 <= busy_m[sid][0] <= .70 and .75 <= busy_s[sid][0] <= .85
                hold = next(i for i, load in enumerate(busy_m[sid]) if load < busy_m[sid][0]) - 1
                assert 30 <= hold <= 60
                assert busy_m[sid][hold + 20:] == busy_s[sid][hold + 20:] == (base,) * (10000 - hold - 20)
            else:
                assert set(busy_m[sid]) == set(busy_s[sid]) == {base}
        assert len(busy) == 2
        assert all(max(levels) <= .85 for v in variants for _, levels in v.server_load_trace)


    def test_load_before_snapshot_and_future_path_is_hidden(self):
        fast = traced_env([.6] * 100)
        future_jump = traced_env([.6] * 8 + [.85] * 92)
        for env in (fast, future_jump):
            env.reset(seed=19)
            assert env.server_vehicles[9].self_workload_cpu_hz == 120_000
            assert not env.server_vehicles[9].service_queue
            to_decision(env)
        assert fast.slot == future_jump.slot < 8
        assert fast.observations == future_jump.observations
        assert fast.observations[1].servers[0].record.available_cpu_hz == 70_000
        for env, action in ((fast, 0), (future_jump, 1)):
            env.step({1: action})
        assert fast.tasks[1].initial_target_kind != future_jump.tasks[1].initial_target_kind
        assert fast.wireless.links == future_jump.wireless.links


    def test_jump_changes_active_service_without_erasing_cycles_and_resets(self):
        env = traced_env([.1] * 8 + [.85] * 992)
        env.reset(seed=19)
        to_decision(env)
        env.step({1: 1})
        while env.slot < 7:
            env.step({})
        task = env.tasks[1]
        before = task.remaining_cpu_cycles
        assert task.task_id in env.server_vehicles[9].active_task_ids
        env.step({})
        assert isclose(before - task.remaining_cpu_cycles, 1700)
        before = task.remaining_cpu_cycles
        assert isclose(env.server_vehicles[9].cpu_allocations_hz[1], 20_000)
        env.step({})
        assert isclose(before - task.remaining_cpu_cycles, 200)
        assert not task.fallback_used
        env.reset(seed=19)
        assert env.server_vehicles[9].self_workload_cpu_hz == 20_000
        assert not env.server_vehicles[9].cpu_allocations_hz

    def test_existing_cache_stays_frozen_after_workload_changes(self):
        config = make_config(max_episode_slots=1000, arrival_horizon_slots=20)
        env = SlottedEnvironment(config=config, users=[make_user()], server_vehicles=[make_server()],
                                 mec=make_mec(), task_trace=[make_task(), make_task(2, arrival_slot=8)],
                                 server_load_trace={9: (.10,) * 8 + (.85,) * 992})
        env.reset(seed=19)
        to_decision(env)
        cached = env.observations[1].servers[0].record
        env.step({1: 0})
        while env.slot < 8:
            env.step({})
        renewed = env.observations[1].servers[0].record
        assert cached == renewed
        assert renewed.available_cpu_hz == 170_000
        assert isclose(env.server_vehicles[9].available_service_cpu_hz, 20_000)


    def test_constant_trace_regression_and_invalid_capacity(self):
        envs = (make_env(config=make_config(max_episode_slots=1000)), traced_env([0.] * 1000))
        for env in envs:
            env.reset(seed=42)
        while not envs[0].terminated:
            steps = [env.step({uid: 1 for uid in env.observations}) for env in envs]
            assert steps[0] == steps[1]
        assert envs[0].metrics() == envs[1].metrics()
        assert envs[0].ledgers == envs[1].ledgers
        with self.assertRaises(ValueError):
            traced_env([.95] * 100)
