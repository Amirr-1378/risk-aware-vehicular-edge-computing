"""Condition the joint cached-MEC view on the frozen model's retained experience."""

from dataclasses import dataclass
import math

from .congestion import CongestionPolicy


@dataclass(frozen=True)
class ReplayLimits:
    """Upper endpoints in seconds and tasks among training decisions with an eligible SV."""
    wait_s: float
    pending: int

    def __post_init__(self):
        if not math.isfinite(self.wait_s) or self.wait_s < 0 or type(self.pending) is not int or self.pending < 0:
            raise ValueError("invalid replay limits")

    @classmethod
    def from_buffer(cls, replay, encoder):
        w = encoder.feature_names.index("mec.queue_delay")
        n = encoder.feature_names.index("user.issued_unfinished_count")
        eligible = [t.observation for t in replay if any(t.observation.action_mask[1:])]
        if not eligible or any(o.schema_version != encoder.schema_version for o in eligible):
            raise ValueError("matching eligible training observations required")
        return cls(max(o.values[w] for o in eligible) * encoder.scales.time_s,
                   round(max(o.values[n] for o in eligible) * encoder.scales.task_count))

    def exceeded(self, wait_s, pending):
        return wait_s > self.wait_s or pending > self.pending


class ReplayCongestionPolicy(CongestionPolicy):
    """Use only the original view within both training bounds, without updating either bound."""

    def __init__(self, agent, encoder):
        super().__init__(agent, encoder, clear_history=True)
        self.limits = ReplayLimits.from_buffer(agent.replay, encoder)

    def views(self, raw, history):
        if self.limits.exceeded(raw.mec.estimated_queue_delay_s, history.issued_unfinished_count):
            return super().views(raw, history)
        return self.predict(raw, history), None
