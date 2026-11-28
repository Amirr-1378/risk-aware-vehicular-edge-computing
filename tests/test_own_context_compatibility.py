"""Candidate-mode replay, individual scope and checkpoint continuation guards."""
import copy
import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from risk_aware_v2x.agents import (
    DecisionTransition, EncodedObservation, FeatureScales, ObservationEncoder,
    OwnIssuedObservationEncoder, ReplayBuffer,
)
from risk_aware_v2x.agents.replay import validate_observation, transition_from_record, transition_record
from risk_aware_v2x.agents.team_returns import TeamDecisionTransition
from test_own_context_adapter import candidate, drain_adapter
from test_slotted_environment import make_env, make_task

HAS_LEARNING = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))
if HAS_LEARNING:
    import torch
    from risk_aware_v2x.agents.neural import AgentConfig, NeuralCostAgent, encoder_signature
    from risk_aware_v2x.agents.team_neural import TeamNeuralCostAgent
    from experiments.run_return_scope_audit import _same_state, _training_state


def encoders():
    return tuple(OwnIssuedObservationEncoder(max_server_vehicles=3, scales=FeatureScales(), mode=mode)
                 for mode in ("zero_context", "own_issued_context"))


def sample(encoder):
    observation = EncodedObservation(encoder.schema_version, (0.,) * encoder.dimension,
                                     (True, True, False, False), 1, 1)
    return DecisionTransition(observation, 0, 0, 1, 1., 1., 0., None, True)


class OwnContextReplayTests(unittest.TestCase):
    def test_candidate_shape_zero_semantics_and_scope_rejected_before_storage(self):
        zero, own = encoders()
        for encoder in (zero, own):
            observation = sample(encoder).observation
            validate_observation(observation)
            invalid = [replace(observation, values=observation.values[:-1]),
                       replace(observation, values=observation.values[:-2] + (-1., 1.)),
                       replace(observation, values=observation.values[:-2] + (0., 1.))]
            if encoder is zero:
                invalid.append(replace(observation, values=observation.values[:-2] + (1., 1.)))
            for wrong in invalid:
                with self.subTest(schema=encoder.schema_version), self.assertRaises(ValueError):
                    validate_observation(wrong)
            with self.assertRaisesRegex(ValueError, "individual"):
                TeamDecisionTransition(sample(encoder), 1., 1., 1.)

    def test_both_modes_round_trip_without_new_legacy_container_keys_and_reject_mix(self):
        zero, own = encoders()
        for encoder, other in ((zero, own), (own, zero)):
            replay = ReplayBuffer(capacity=4, seed=17)
            replay.append(sample(encoder))
            before = replay.state_dict()
            self.assertEqual(set(before), {"schema_version", "cost_model_version", "capacity", "next_index", "items", "rng_state"})
            self.assertEqual(transition_from_record(transition_record(sample(encoder))), sample(encoder))
            self.assertEqual(ReplayBuffer.from_state_dict(before).state_dict(), before)
            with self.assertRaises(ValueError):
                replay.append(sample(other))
            self.assertEqual(before, replay.state_dict())
            mixed = copy.deepcopy(before)
            mixed["items"].append(transition_record(sample(other)))
            mixed["next_index"] = 2
            with self.assertRaises(ValueError):
                ReplayBuffer.from_state_dict(mixed)
            legacy = replace(sample(encoder), observation=replace(sample(encoder).observation,
                schema_version=3, values=sample(encoder).observation.values[:-2]))
            with self.assertRaises(ValueError):
                replay.append(legacy)


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies for candidate checkpoints")
class OwnContextNeuralTests(unittest.TestCase):
    def config(self, algorithm="qr_dqn_cvar"):
        return AgentConfig(algorithm=algorithm, hidden_sizes=(8,), num_quantiles=5,
            batch_size=2, learning_starts=2, replay_capacity=16, target_update_interval=2)

    def test_equal_width_modes_have_identical_initial_model_optimizer_replay_and_rng_states(self):
        zero, own = encoders()
        for algorithm in ("qr_dqn", "qr_dqn_cvar"):
            before = torch.get_rng_state().clone()
            first = NeuralCostAgent(self.config(algorithm), zero, seed=17)
            second = NeuralCostAgent(self.config(algorithm), own, seed=17)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertEqual(first.input_dimension, second.input_dimension)
            self.assertTrue(_same_state(_training_state(first), _training_state(second)))
            self.assertEqual(first._exploration_seed, second._exploration_seed)
            self.assertNotEqual(encoder_signature(zero), encoder_signature(own))
            self.assertEqual(encoder_signature(own)["representation_contract"]["mode"], "own_issued_context")

    def test_wrong_mode_and_legacy_inputs_rejected_before_exploration_or_learning(self):
        zero, own = encoders()
        for encoder, other in ((zero, own), (own, zero)):
            agent = NeuralCostAgent(self.config(), encoder, seed=17)
            with self.assertRaisesRegex(ValueError, "schema"):
                agent.act(sample(other).observation, epsilon=1.)
            with self.assertRaisesRegex(ValueError, "schema"):
                agent.observe(sample(other))
            with self.assertRaisesRegex(ValueError, "schema"):
                agent.targets((sample(encoder), sample(other)))
            self.assertEqual(agent._exploration, {})
            self.assertEqual(agent.seen_transitions, 0)
            self.assertEqual(len(agent.replay), 0)
            with self.assertRaisesRegex(ValueError, "individual"):
                TeamNeuralCostAgent(self.config(), encoder, seed=17)

    def test_empty_and_populated_checkpoints_reject_other_mode_and_legacy_both_directions(self):
        zero, own = encoders()
        legacy = ObservationEncoder(max_server_vehicles=3, scales=FeatureScales())
        with tempfile.TemporaryDirectory() as directory:
            for encoder in (zero, own, legacy):
                agent = NeuralCostAgent(self.config(), encoder, seed=17)
                for populated in (False, True):
                    if populated:
                        agent.observe(sample(encoder))
                    path = Path(directory) / f"{encoder.schema_version}-{populated}.pt"
                    agent.save_checkpoint(path)
                    before = path.read_bytes()
                    for other in (zero, own, legacy):
                        if other is not encoder:
                            with self.assertRaisesRegex(ValueError, "encoder"):
                                NeuralCostAgent.load_checkpoint(path, other)
                    self.assertEqual(path.read_bytes(), before)
                    state = torch.load(path, weights_only=True)
                    self.assertEqual(state["checkpoint_schema_version"], 2)

    def test_episode_boundary_checkpoint_preserves_next_update_and_requires_drained_clients(self):
        with tempfile.TemporaryDirectory() as directory:
            for encoder in encoders():
                adapter = candidate(make_env(tasks=[make_task(1), make_task(2)]), encoder.mode)
                adapter.reset(seed=4)
                with self.assertRaises(RuntimeError):
                    adapter.episode_boundary_metadata()
                steps = drain_adapter(adapter)
                transitions = [t for step in steps for t in step.transitions]
                for algorithm in ("qr_dqn", "qr_dqn_cvar"):
                    agent = NeuralCostAgent(self.config(algorithm), encoder, seed=17)
                    for transition in transitions:
                        agent.observe(transition)
                    agent.learn()  # Tiny optimizer fixture, not research training.
                    path = Path(directory) / f"{encoder.mode}-{algorithm}.pt"
                    metadata = adapter.episode_boundary_metadata()
                    agent.save_checkpoint(path, run_metadata=metadata)
                    restored, saved = NeuralCostAgent.load_checkpoint(path, encoder)
                    self.assertEqual(saved["own_context_contract"]["mode"], encoder.mode)
                    self.assertTrue(saved["client_outstanding_empty"])
                    self.assertTrue(_same_state(_training_state(agent), _training_state(restored)))
                    self.assertEqual(agent.act(transitions[0].observation, epsilon=.7), restored.act(transitions[0].observation, epsilon=.7))
                    self.assertEqual(agent.learn(), restored.learn())
                    self.assertTrue(_same_state(_training_state(agent), _training_state(restored)))


if __name__ == "__main__":
    unittest.main()
