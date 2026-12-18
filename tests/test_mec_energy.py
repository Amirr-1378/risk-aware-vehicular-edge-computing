"""Physics, measurement boundaries and frozen control replay for MEC accounting."""

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from experiments.analysis import replay_mec_energy as replay, summarize_mec_energy as report
from experiments.run_sv_load_evaluation import _publish
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.environment.evaluation import terminal_metrics
from risk_aware_v2x.environment.mec_meter import MeteredEnvironment
from risk_aware_v2x.models.latency import query_response_size_bits
from risk_aware_v2x.models.mec_energy import MECActivity, MECEnergyModel, infrastructure_j
from test_slotted_environment import make_config, make_env, make_mec, make_server, make_task, make_user, drain, to_decision


def meter(*, tasks=None, users=None, mec=None, servers=None):
    return MeteredEnvironment(config=make_config(), users=users or [make_user()], mec=mec or make_mec(),
                              server_vehicles=[make_server()] if servers is None else servers,
                              task_trace=[make_task()] if tasks is None else tasks)


class InfrastructureTests(unittest.TestCase):
    def test_cpu_uses_executed_cycles_at_allocated_rate_and_independent_query_seconds(self):
        # 2 cycles at 3 Hz and 5 at 4 Hz, plus half a second on a 6 Hz control lane.
        a = MECActivity(cycles=7., cycles_hz2=98., query_processing_s=.5)
        model = MECEnergyModel(.01, 0., 1., 0., 0.)
        j = infrastructure_j(a, model, 6.)
        self.assertAlmostEqual(j["mec_cpu_j"], .98)
        self.assertAlmostEqual(j["query_cpu_j"], 1.08)
        self.assertAlmostEqual(infrastructure_j(a, replace(model, shared_clock=True), 6.)["mec_cpu_j"], 2.52)
        self.assertEqual(infrastructure_j(a, replace(model, charge_query_cpu=False), 6.)["query_cpu_j"], 0.)

    def test_airtime_amplifier_and_bits_are_charged_at_the_correct_endpoint(self):
        a = MECActivity(ul_bits=1e6, dl_bits=2e6, ul_active_s=.002, dl_rf_j=.001,
                        query_ul_bits=100, query_ul_active_s=.001, query_dl_bits=200, query_dl_rf_j=.003)
        j = infrastructure_j(a, MECEnergyModel(0., .5, .5, .8e-9, .1e-9), 1e9)
        self.assertAlmostEqual(j["mec_rx_j"], .0018)
        self.assertAlmostEqual(j["mec_tx_j"], .0022)
        self.assertAlmostEqual(j["query_rx_j"], .00050008)
        self.assertAlmostEqual(j["query_tx_j"], .00600002)
        self.assertEqual(math.fsum(infrastructure_j(MECActivity(), replay.MATCHED, 1e9).values()), 0.)

    def test_invalid_units_and_efficiencies(self):
        for kwargs in ({"pa_efficiency": 0.}, {"pa_efficiency": 1.1}, {"kappa": -1},
                       {"decode_j_per_bit": float("inf")}, {"shared_clock": "False"}):
            with self.assertRaises((ValueError, TypeError)):
                replace(replay.MATCHED, **kwargs)
        for kwargs in ({"cycles": 1.}, {"dl_rf_j": -1.}, {"query_processing_s": float("nan")}):
            with self.assertRaises(ValueError):
                MECActivity(**kwargs)
        with self.assertRaises(ValueError):
            infrastructure_j(MECActivity(), replay.MATCHED, 0.)

    def test_direct_service_including_partial_last_slot_preserves_full_ledger_and_rewards(self):
        baseline, observed = make_env(), meter()
        for env in (baseline, observed):
            env.reset(seed=7)
        with self.assertRaises(RuntimeError):
            observed.infrastructure_activity()
        self.assertEqual(drain(baseline), drain(observed))
        self.assertEqual(terminal_metrics(baseline), terminal_metrics(observed))
        self.assertEqual(baseline.ledgers, observed.ledgers)
        a = observed.infrastructure_activity()
        self.assertEqual((a.cycles, a.ul_bits, a.dl_bits), (100000., 1000., 100.))
        self.assertAlmostEqual(a.cycles_hz2 / a.cycles, 1e12)
        self.assertAlmostEqual(a.dl_rf_j, observed.ledgers[1].latency.download_s * 10.)
        self.assertAlmostEqual(a.ul_active_s, observed.ledgers[1].latency.upload_s)
        self.assertEqual(a.query_ul_bits, 64.)
        self.assertAlmostEqual(a.query_processing_s, .002)
        self.assertEqual(a.query_dl_bits, query_response_size_bits(64, 64, 1))
        observed.reset(seed=7)
        drain(observed)
        self.assertEqual(a, observed.infrastructure_activity())

    def test_two_simultaneous_downloads_share_power_and_cpu(self):
        env = meter(users=[make_user(1), make_user(2)],
                    tasks=[make_task(1), make_task(2, owner_vehicle_id=2)],
                    mec=make_mec(max_concurrent_tasks=2))
        env.reset(seed=8)
        drain(env)
        a = env.infrastructure_activity()
        self.assertAlmostEqual(a.cycles_hz2 / a.cycles, (5e5)**2)
        self.assertAlmostEqual(a.dl_rf_j, 5.*sum(l.latency.download_s for l in env.ledgers.values()))
        self.assertEqual(a.query_ul_bits, 128.)
        self.assertEqual(a.query_dl_bits, 2 * query_response_size_bits(64, 64, 1))
        self.assertAlmostEqual(a.query_processing_s, .004)

    def test_server_success_charges_only_the_shared_query_at_infrastructure(self):
        env = meter()
        env.reset(seed=5)
        drain(env, action=1)
        a = env.infrastructure_activity()
        self.assertEqual((a.cycles, a.ul_bits, a.dl_bits), (0., 0., 0.))
        self.assertGreater(a.query_dl_rf_j, 0.)
        self.assertGreater(a.query_ul_active_s, 0.)

    def test_interrupted_compute_and_late_full_mec_restart(self):
        env = meter(tasks=[make_task(deadline_s=.05)])
        env.reset()
        to_decision(env)
        env.step({1: 1})
        env.step({})
        self.assertLess(env.tasks[1].remaining_cpu_cycles, 100000.)
        env.server_vehicles[9].position_m = (600., 0.)
        drain(env)
        self.assertTrue(env.tasks[1].fallback_used and env.tasks[1].deadline_missed)
        self.assertGreater(env.ledgers[1].energy.interrupted_attempt_j, 0.)
        a = env.infrastructure_activity()
        self.assertEqual((a.cycles, a.ul_bits, a.dl_bits), (100000., 1000., 100.))
        self.assertEqual(a.query_ul_bits, 64.)

    def test_paired_fading_uses_the_same_named_streams_on_different_policy_paths(self):
        plan = SVLoadEvaluation()
        for profile in ("nominal", "sv_bursty_moderate", "high_load"):
            scene, seeds, _ = plan.case(profile, 0)
            case = replay.PairedCase(scene, seeds.channel_seed)
            for i, action in enumerate((1, 0)):
                original, measured = scene.environment(), case.environment()
                for env in (original, measured):
                    env.reset(seed=seeds.channel_seed)
                self.assertEqual(drain(measured, action), drain(original, action))
                self.assertEqual(terminal_metrics(measured), terminal_metrics(original))
                if i == 0:
                    self.assertGreater(len(case.samples), 0)

    def test_all_late_episodes_stay_in_the_numerator_and_zero_service_is_undefined(self):
        records, observations = [], {}
        for name, deadline in (("late", .01), ("on_time", 1.)):
            env = meter(tasks=[make_task(deadline_s=deadline)])
            env.reset(seed=7)
            drain(env)
            records.append({"episode_id": name, "metrics": terminal_metrics(env)})
            observations[name] = (env.infrastructure_activity(), 1e6)
        zero = report.cohort(records[:1], {"late": observations["late"]}, replay.MODELS)
        self.assertIsNone(zero[report.SYSTEM])
        self.assertIsNone(zero[report.INFRA])
        self.assertTrue(all(zero[k] is None for k in report.SENSITIVITY.values()))
        self.assertGreater(zero["total_system_j"], 0.)
        result = report.cohort(records, observations, replay.MODELS)
        self.assertEqual(result["on_time_tasks"], 1)
        self.assertAlmostEqual(result[report.SYSTEM], 2*zero["total_system_j"])
        self.assertAlmostEqual(result[report.SYSTEM], result[report.INFRA]+result[report.MOBILE])
        with self.assertRaises(ValueError):
            report.cohort(records, {"late": observations["late"]}, replay.MODELS)

    def test_guard_against_modified_partial_or_duplicate_meter_data(self):
        case = {"episode_id": "nominal:validation:0", "index": 0, "profile": "nominal", "policies": {"a": {}}}
        row = {"episode_id": case["episode_id"], "profile": case["profile"],
               "original_policies_sha256": digest(case["policies"]), "activity": {"a": {}}}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "cases").mkdir()
            path = out / "cases" / replay.filename(case)
            _publish(path, {"result": row, "sha256": digest(row), "contract_sha256": "id"})
            self.assertEqual(replay.read_case(out, case, "id"), row)
            with self.assertRaises(ValueError):
                replay.read_case(out, case, "other")
            with self.assertRaises(ValueError):
                replay.read_case(out, {**case, "policies": {"b": {}}}, "id")
            with self.assertRaises(FileExistsError):
                _publish(path, {})
