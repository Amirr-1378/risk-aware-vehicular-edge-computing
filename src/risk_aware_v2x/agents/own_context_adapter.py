"""Opt-in individual-return adapter with filtered, owner-local client history."""
import math
from decimal import Decimal

from ..environment.receipts import OwnResultReceipt
from .own_context import LocalDispatch, OwnIssuedLedger, OwnIssuedObservationEncoder
from .transitions import DecisionAdapter


class OwnIssuedDecisionAdapter(DecisionAdapter):
    """Only received decision inputs, accepted own actions and typed receipts.

    No task table, CPU progress, resource queue, future trace or global event
    stream is read to construct context. Physical costs/transitions stay in the
    existing DecisionAdapter; only its observation hooks are specialized.
    """
    def __init__(self, environment, encoder, *, gamma_per_slot=1.):
        if not isinstance(encoder, OwnIssuedObservationEncoder):
            raise TypeError("own-issued adapter requires an explicit matched context encoder")
        super().__init__(environment, encoder, gamma_per_slot=gamma_per_slot)

    def _reset_observation_context(self):
        self._clients = {uid: OwnIssuedLedger(uid) for uid in self.environment.users}

    def _encode_observation(self, observation):
        return self.encoder.encode_with_context(observation, self._clients[observation.user_vehicle_id].summary)

    def _after_environment_step(self, actions, result):
        dispatches = {uid: [] for uid in self._clients}
        start_s = float(Decimal(result.slot) * Decimal(str(self.environment.config.slot_duration_s)))
        end_s = float(Decimal(result.slot + 1) * Decimal(str(self.environment.config.slot_duration_s)))
        for uid in actions:
            raw = self._raw[uid]  # Pre-action received input, not simulator truth.
            dispatches[uid].append(LocalDispatch(uid, raw.task_id, raw.required_cpu_cycles,
                raw.output_size_bits, start_s))
        # Build all next ledgers before replacing any; no partial client commit
        # if a malformed notification violates an owner's contract.
        updated = {}
        for uid, ledger in self._clients.items():
            receipts = self.environment.own_result_receipts(uid)
            for receipt in receipts:
                if not isinstance(receipt, OwnResultReceipt):
                    raise TypeError("typed own-result receipt required")
                # A fractional last-slot service may round at its boundary.
                if ((receipt.received_time_s < start_s and not math.isclose(receipt.received_time_s, start_s, abs_tol=1e-12, rel_tol=0.))
                        or (receipt.received_time_s > end_s and not math.isclose(receipt.received_time_s, end_s, abs_tol=1e-12, rel_tol=0.))):
                    raise ValueError("result receipt lies outside the completed physical slot")
            updated[uid] = ledger.advance(dispatches=dispatches[uid], receipts=receipts)
        if result.terminated and any(ledger.summary.issued_unfinished_count for ledger in updated.values()):
            raise RuntimeError("full drain requires every own dispatched result to be received")
        self._clients = updated

    def own_summary(self, user_vehicle_id):
        """Expose only that user's immutable causal summary to a policy/harness."""
        from ..entities._validation import require_non_negative_int
        self._require_reset()
        uid = require_non_negative_int("user_vehicle_id", user_vehicle_id)
        if uid not in self._clients:
            raise ValueError("unknown client")
        return self._clients[uid].summary

    def episode_boundary_metadata(self):
        """Candidate harness must bind this proof to episode-boundary checkpoints.

        Generic agent checkpoints alone do not certify environment completion;
        no mid-episode client/environment resume is implemented.
        """
        self._require_reset()
        if (not self.environment.terminated or self._pending
                or any(ledger.summary.issued_unfinished_count for ledger in self._clients.values())):
            raise RuntimeError("candidate checkpoint requires full drain and empty client history")
        return {"own_context_contract": self.encoder.representation_contract(),
                "episode_fully_drained": True, "client_outstanding_empty": True}
