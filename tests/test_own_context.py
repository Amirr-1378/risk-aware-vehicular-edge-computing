"""Hand-counted own dispatch/result histories and matched input formulas."""
import math
import unittest
from dataclasses import FrozenInstanceError, replace

from risk_aware_v2x.agents import (
    FeatureScales, LocalDispatch, OwnIssuedLedger, OwnIssuedSummary,
    OwnIssuedObservationEncoder, ObservationEncoder,
)
from risk_aware_v2x.environment import OwnResultReceipt
from test_slotted_environment import make_env, to_decision


class OwnIssuedLedgerTests(unittest.TestCase):
    def dispatch(self, task=1, *, uid=1, cycles=100., time=0., output=20):
        return LocalDispatch(uid, task, cycles, output, time)

    def receipt(self, task=1, *, uid=1, time=1., output=20):
        return OwnResultReceipt(uid, task, time, output)

    def test_original_work_retained_until_final_result_and_advance_is_functional(self):
        empty = OwnIssuedLedger(1)
        first = empty.advance(dispatches=[self.dispatch(), self.dispatch(2, cycles=250.)])
        self.assertEqual(empty.summary, OwnIssuedSummary(1, 0, 0.))
        self.assertEqual(first.summary, OwnIssuedSummary(1, 2, 350.))
        # No observation channel accepts partial CPU work, deadline or fallback.
        self.assertEqual(first.advance().summary, first.summary)
        second = first.advance(receipts=[self.receipt(2, time=2.)])
        self.assertEqual(second.summary, OwnIssuedSummary(1, 1, 100.))
        self.assertEqual(first.summary.issued_unfinished_original_cycles, 350.)
        final = second.advance(receipts=[self.receipt(time=3.)])
        self.assertEqual(final.summary, OwnIssuedSummary(1, 0, 0.))
        self.assertEqual(final.state_dict()["seen_task_ids"], [1, 2])

    def test_same_step_dispatch_then_result_and_unsorted_result_order(self):
        ledger = OwnIssuedLedger(1).advance(dispatches=[self.dispatch(), self.dispatch(2)],
            receipts=[self.receipt(2, time=.8), self.receipt(time=.5)])
        self.assertEqual(ledger.summary.issued_unfinished_count, 0)
        self.assertEqual(ledger.state_dict()["last_event_time_s"], .8)

    def test_owners_are_isolated_even_when_task_identifiers_match(self):
        first = OwnIssuedLedger(1).advance(dispatches=[self.dispatch()])
        second = OwnIssuedLedger(2).advance(dispatches=[self.dispatch(uid=2, cycles=700.)])
        with self.assertRaisesRegex(ValueError, "foreign"):
            first.advance(receipts=[self.receipt(uid=2)])
        self.assertEqual(first.summary.issued_unfinished_original_cycles, 100.)
        self.assertEqual(second.summary.issued_unfinished_original_cycles, 700.)

    def test_duplicate_unknown_foreign_and_untyped_events_are_atomic_failures(self):
        ledger = OwnIssuedLedger(1).advance(dispatches=[self.dispatch()])
        before = ledger.state_dict()
        invalid = [
            {"dispatches": [self.dispatch()]},
            {"dispatches": [self.dispatch(2), self.dispatch(2)]},
            {"dispatches": [self.dispatch(2, uid=2)]},
            {"dispatches": [object()]}, {"receipts": [object()]},
            {"receipts": [self.receipt(2)]},
            {"receipts": [self.receipt(), self.receipt()]},
            {"receipts": [self.receipt(uid=2)]},
            {"receipts": [self.receipt(output=21)]},
            {"receipts": [self.receipt(time=0.)], "dispatches": [self.dispatch(2, time=1.)]},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                ledger.advance(**kwargs)
            self.assertEqual(before, ledger.state_dict())
        completed = ledger.advance(receipts=[self.receipt()])
        with self.assertRaises(ValueError):
            completed.advance(dispatches=[self.dispatch(time=2.)])

    def test_out_of_order_history_and_overflowing_aggregate_rejected(self):
        ledger = OwnIssuedLedger(1).advance(dispatches=[self.dispatch(time=2.)])
        with self.assertRaises(ValueError):
            ledger.advance(receipts=[self.receipt(time=1.)])
        with self.assertRaises(ValueError):
            ledger.advance(dispatches=[self.dispatch(2, time=1.)])
        with self.assertRaises(ValueError):
            OwnIssuedLedger(1).advance(dispatches=[self.dispatch(cycles=1e308), self.dispatch(2, cycles=1e308)])

    def test_fractional_slot_rounding_does_not_prevent_next_boundary_dispatch(self):
        ledger = OwnIssuedLedger(1).advance(dispatches=[self.dispatch(time=.2)])
        ledger = ledger.advance(receipts=[self.receipt(time=.28 + .01)])
        self.assertGreater(.28 + .01, .29)
        self.assertEqual(ledger.advance(dispatches=[self.dispatch(2, time=.29)]).summary.issued_unfinished_count, 1)

    def test_message_and_summary_units_types_and_consistency(self):
        for args in ((True, 1, 1., 10, 0.), (1, -1, 1., 10, 0.), (1, 1, 0., 10, 0.),
                     (1, 1, math.nan, 10, 0.), (1, 1, 1., 0, 0.), (1, 1, 1., 10, -1.)):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                LocalDispatch(*args)
        for args in ((1, 1, -1., 10), (1, 1, 0., 0), (1, 1, math.inf, 10), (True, 1, 0., 10)):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                OwnResultReceipt(*args)
        for args in ((1, 0, 1.), (1, 1, 0.), (1, -1, 1.), (1, True, 1.), (1, 1, math.nan)):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                OwnIssuedSummary(*args)
        summary = OwnIssuedSummary(1, 1, 2.)
        with self.assertRaises(FrozenInstanceError):
            summary.issued_unfinished_count = 99

    def test_diagnostic_state_is_a_copy_and_new_episode_forgets_completed_ids(self):
        ledger = OwnIssuedLedger(1).advance(dispatches=[self.dispatch()])
        state = ledger.state_dict()
        state["pending"][0]["original_cpu_cycles"] = 999.
        state["seen_task_ids"].clear()
        self.assertEqual(ledger.summary.issued_unfinished_original_cycles, 100.)
        completed = ledger.advance(receipts=[self.receipt()])
        self.assertEqual(OwnIssuedLedger(1).advance(dispatches=[self.dispatch()]).summary.issued_unfinished_count, 1)
        self.assertEqual(completed.summary.issued_unfinished_count, 0)


class OwnIssuedEncodingTests(unittest.TestCase):
    def setUp(self):
        env = make_env()
        env.reset(seed=4)
        to_decision(env)
        self.raw = env.observations[1]
        self.encoders = tuple(OwnIssuedObservationEncoder(max_server_vehicles=3,
            scales=FeatureScales(), mode=mode) for mode in ("zero_context", "own_issued_context"))

    def test_only_appended_values_differ_and_hand_scaled_original_work(self):
        summary = OwnIssuedSummary(1, 3, 2.5e9)
        zero, context = (e.encode_with_context(self.raw, summary) for e in self.encoders)
        base = ObservationEncoder(max_server_vehicles=3, scales=FeatureScales()).encode(self.raw)
        self.assertEqual((zero.schema_version, context.schema_version), (5, 6))
        self.assertEqual(len(zero.values), 38 + 15 * 3)
        self.assertEqual(zero.values[:-2], base.values)
        self.assertEqual(context.values[:-2], base.values)
        self.assertEqual(zero.values[-2:], (0., 0.))
        self.assertEqual(context.values[-2:], (.3, 2.5))
        self.assertEqual(zero.action_mask, context.action_mask)
        self.assertEqual(context.action_mask, base.action_mask)
        self.assertEqual(zero.values[-32:-2], (0.,) * 30)
        self.assertEqual(self.encoders[0].feature_names, self.encoders[1].feature_names)

    def test_empty_context_keeps_distinct_meaning_even_with_equal_numeric_values(self):
        encoded = [e.encode_with_context(self.raw, OwnIssuedSummary(1, 0, 0.)) for e in self.encoders]
        self.assertEqual(encoded[0].values, encoded[1].values)
        self.assertNotEqual(encoded[0].schema_version, encoded[1].schema_version)
        self.assertNotEqual(self.encoders[0].representation_contract(), self.encoders[1].representation_contract())

    def test_custom_fixed_scales_no_fitting_no_clipping(self):
        encoder = OwnIssuedObservationEncoder(max_server_vehicles=3,
            scales=FeatureScales(task_count=2., cpu_cycles=100.), mode="own_issued_context")
        encoded = encoder.encode_with_context(self.raw, OwnIssuedSummary(1, 6, 500.))
        self.assertEqual(encoded.values[-2:], (3., 5.))
        self.assertFalse(encoder.representation_contract()["fitted"])
        self.assertFalse(encoder.representation_contract()["clipped"])

    def test_explicit_context_owner_output_and_mode_guards(self):
        for encoder in self.encoders:
            with self.assertRaises(TypeError):
                encoder.encode(self.raw)
            with self.assertRaises(TypeError):
                encoder.encode_with_context(self.raw, None)
            with self.assertRaises(ValueError):
                encoder.encode_with_context(self.raw, OwnIssuedSummary(2, 0, 0.))
            with self.assertRaisesRegex(ValueError, "zero-output"):
                encoder.encode_with_context(replace(self.raw, output_size_bits=0), OwnIssuedSummary(1, 0, 0.))
            with self.assertRaises(AttributeError):
                encoder.mode = "other"
        with self.assertRaises(ValueError):
            OwnIssuedObservationEncoder(max_server_vehicles=3, scales=FeatureScales(), mode="other")


if __name__ == "__main__":
    unittest.main()
