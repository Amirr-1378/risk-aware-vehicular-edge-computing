"""Opt-in two-view QR-CVaR inference for cached MEC congestion.

The network and the environment reward are frozen. Only the relative MEC
score is bounded, using a second prediction of the same network. This
checks one reference point, without assuming global monotonicity.
"""

from dataclasses import dataclass, replace
import math

import torch

from .neural import encoder_signature
from .own_context import OwnIssuedSummary
from .updates import cost_scores


def idle_mec_view(raw):
    """Clear MEC computation using only cached cycles and seconds.

    The snapshot reports wait = outstanding cycles / service Hz. Its free
    CPU field can be zero while a task is executing. Restore the implied
    service capacity after clearing the queue, preserving background work.
    """
    mec = raw.mec
    work, wait = mec.queue_workload_cycles, mec.estimated_queue_delay_s
    if work == wait == 0:
        return raw
    if work <= 0 or wait <= 0:
        raise ValueError("inconsistent cached MEC workload and wait")
    hz = work / wait
    if (hz > mec.cpu_capacity_hz * (1 + 1e-12)
            or hz < mec.available_cpu_hz * (1 - 1e-12) or hz <= 0):
        raise ValueError("implied service rate outside cached CPU bounds")
    hz = min(mec.cpu_capacity_hz, max(mec.available_cpu_hz, hz))
    idle = replace(mec, queue_workload_cycles=0., estimated_queue_delay_s=0., available_cpu_hz=hz)
    return replace(raw, mec=idle, mec_utilization=1. - hz / mec.cpu_capacity_hz)


@dataclass(frozen=True)
class Prediction:
    atoms: torch.Tensor
    scores: tuple[float, ...]

    @property
    def margin(self):
        """MEC minus best valid SV cost. Positive values favor V2V."""
        return self.scores[0] - min(self.scores[1:], default=math.inf)

    @property
    def action(self):
        return min(range(len(self.scores)), key=self.scores.__getitem__)


def bounded_action(actual, anchor):
    """Use max(actual margin, anchor margin), retaining the actual SV ranking.

    At zero margin MEC wins the usual first-index tie. Invalid actions
    have infinite scores. With no valid SV, the margin is negative infinity.
    """
    if anchor is None or actual.margin >= anchor.margin:
        return actual.action
    if anchor.margin <= 0:
        return 0
    return min(range(1, len(actual.scores)), key=actual.scores.__getitem__)


class CongestionPolicy:
    """Independent, evaluation-only selector for a frozen schema 11 network."""

    def __init__(self, agent, encoder, *, clear_history):
        if (type(clear_history) is not bool or encoder.schema_version != 11
                or agent.signature != encoder_signature(encoder)
                or agent.config.algorithm != "qr_dqn_cvar" or agent.online.training):
            raise ValueError("expected an evaluation-mode QR-CVaR slack agent and explicit view")
        self.agent, self.encoder, self.clear_history = agent, encoder, clear_history

    @torch.inference_mode()
    def predict(self, raw, history):
        obs = self.encoder.encode_with_context(raw, history)
        mask = torch.tensor([obs.action_mask], dtype=torch.bool)
        atoms = self.agent.online(torch.tensor([obs.values], dtype=torch.float32), mask)
        cfg = self.agent.config
        scores = cost_scores(atoms.masked_fill(~mask.unsqueeze(-1), 0.),
                             alpha=cfg.alpha, risk_weight=cfg.effective_risk_weight)
        if not torch.isfinite(scores[mask]).all():
            raise ValueError("nonfinite valid risk score")
        return Prediction(atoms[0], tuple(scores.masked_fill(~mask, torch.inf)[0].tolist()))

    def views(self, raw, history):
        actual = self.predict(raw, history)
        if not any(raw.action_mask[1:]):
            return actual, None
        idle = idle_mec_view(raw)
        if idle is raw:
            return actual, None
        # The local ledger itself is never changed. Only the comparison
        # input can omit the two aggregate outstanding-request features.
        other = OwnIssuedSummary(raw.user_vehicle_id, 0, 0.) if self.clear_history else history
        return actual, self.predict(idle, other)

    def act(self, raw, history):
        return bounded_action(*self.views(raw, history))
