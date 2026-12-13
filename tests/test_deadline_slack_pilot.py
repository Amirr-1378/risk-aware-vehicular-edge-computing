"""Verify cached deadline slack and compatibility of the paired experiment."""

import importlib.util
import tempfile
import unittest
from dataclasses import replace

from risk_aware_v2x.agents import FeatureScales, OwnIssuedObservationEncoder, OwnIssuedSummary
from risk_aware_v2x.agents.own_context import DeadlineSlackObservationEncoder
from risk_aware_v2x.agents.replay import validate_observation
from test_slotted_environment import make_env, to_decision

HAS_LEARNING = all(importlib.util.find_spec(name) for name in ("torch", "numpy"))
if HAS_LEARNING:
    from experiments.run_deadline_slack_pilot import ARMS, run_chain


class DeadlineSlackEncodingTests(unittest.TestCase):
    def setUp(self):
        env = make_env()
        env.reset(seed=4)
        to_decision(env)
        self.obs = env.observations[1]
        self.summary = OwnIssuedSummary(1, 0, 0.)
        self.control, self.candidate = (
            DeadlineSlackObservationEncoder(max_server_vehicles=len(self.obs.servers),
                                            scales=FeatureScales(), enabled=enable)
            for enable in (False, True)
        )

    def test_projected_mec_slack_and_unchanged_existing_coordinates(self):
        mec = replace(self.obs.mec, estimated_queue_delay_s=.1, available_cpu_hz=1000.,
                      estimated_uplink_rate_bps=1000., estimated_downlink_rate_bps=1000.)
        raw = replace(self.obs, mec=mec, input_size_bits=100, output_size_bits=50,
                      required_cpu_cycles=200., deadline_s=1., deadline_slack_s=.75)
        legacy = OwnIssuedObservationEncoder(max_server_vehicles=len(raw.servers),
                    scales=FeatureScales(), mode="own_issued_context").encode_with_context(raw, self.summary)
        zeros = self.control.encode_with_context(raw, self.summary)
        actual = self.candidate.encode_with_context(raw, self.summary)
        n = len(raw.action_mask)
        self.assertAlmostEqual(actual.values[-n-2], .30)
        self.assertEqual(zeros.values[-n-2:-2], (0.,)*n)
        self.assertEqual(actual.values[:-n-2]+actual.values[-2:], legacy.values)
        self.assertEqual(actual.action_mask, zeros.action_mask)
        self.assertNotEqual(actual.schema_version, zeros.schema_version)
        validate_observation(zeros)
        validate_observation(actual)

    def test_overdue_unavailable_and_masked_features(self):
        mec = replace(self.obs.mec, estimated_downlink_rate_bps=0.)
        mask = (True,) + (False,) * len(self.obs.servers)
        raw = replace(self.obs, mec=mec, action_mask=mask)
        values = self.candidate.encode_with_context(raw, self.summary)
        self.assertEqual(values.values[-len(mask)-2:-2], (-1., *([0.] * len(self.obs.servers))))
        validate_observation(values)
        corrupt = replace(values, values=values.values[:-3] + (.25,) + values.values[-2:])
        with self.assertRaises(ValueError):
            validate_observation(corrupt)


@unittest.skipUnless(HAS_LEARNING, "requires optional learning dependencies")
class DeadlineSlackSessionTests(unittest.TestCase):
    def test_matched_initialization_and_resume_with_frozen_validation(self):
        with tempfile.TemporaryDirectory() as output:
            control = run_chain(output_root=output, arm=ARMS[0], mode="smoke", max_additional_episodes=1)
            first = run_chain(output_root=output, arm=ARMS[1], mode="smoke", max_additional_episodes=2)
            final = run_chain(output_root=output, arm=ARMS[1], mode="smoke",
                              resume=True, max_additional_episodes=2)
            self.assertEqual(first["initial_model_sha256"], control["initial_model_sha256"])
            self.assertEqual(final["initial_model_sha256"], first["initial_model_sha256"])
            self.assertEqual((final["completed_training_episodes"], final["completed_validation_episodes"]), (4, 2))
            self.assertEqual(final["inference_risk_weight"], .25)
            self.assertFalse(final["test_split_accessed"])
