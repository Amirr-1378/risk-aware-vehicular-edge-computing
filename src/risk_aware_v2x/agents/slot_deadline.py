"""Optional local deadline screen for a frozen QR-DQN + CVaR policy."""

import math
from dataclasses import replace

from ..entities._validation import require_positive_float
from ..environment.observations import observed_valid_actions
from ..models.latency import computation_time_s, transmission_time_s
from .congestion import bounded_action, idle_mec_view


def _next_boundary(seconds, slot_s):
    """Duration up to the next phase boundary. Exact multiples stay unchanged."""
    if math.isinf(seconds):
        return seconds
    count = seconds / slot_s
    nearest = round(count)
    if nearest > 0 and math.isclose(count, nearest, rel_tol=0., abs_tol=1e-12):
        return nearest * slot_s
    return math.ceil(count) * slot_s


def solo_receipt_s(raw, action, slot_s):
    """Cached service seconds without contention, queue or further retries.

    Upload and CPU each occupy an integer number of slots. Receipt is
    continuous in the last download slot. A busy MEC's service rate
    follows from its cached workload and wait. This is a prediction,
    since both rates and service capacity may subsequently change.
    """
    dt = require_positive_float("slot_s", slot_s)
    if type(action) is not int or action not in observed_valid_actions(raw):
        raise ValueError("expected an eligible action")
    if action == 0:
        record = idle_mec_view(raw).mec
        uplink = record.estimated_uplink_rate_bps
    else:
        record = raw.servers[action - 1].record
        uplink = record.estimated_rate_bps
    upload = transmission_time_s(raw.input_size_bits, uplink)
    cpu = computation_time_s(raw.required_cpu_cycles, record.available_cpu_hz)
    download = transmission_time_s(raw.output_size_bits, record.estimated_downlink_rate_bps)
    return _next_boundary(upload, dt) + _next_boundary(cpu, dt) + download


def dispatch_action(raw, slot_s, actual, anchor):
    """Keep the original QR choice if timely or if every option looks late.

    Apply restrictions only to the final score vectors. The network still
    sees the original observations, eligible action set and context.
    """
    return _screen(raw, actual, anchor, observed_valid_actions(raw),
                   lambda action: solo_receipt_s(raw, action, slot_s))


def _screen(raw, actual, anchor, valid, solo):
    """Apply the same deadline rule to validated actions and solo receipt estimates in seconds."""
    chosen = bounded_action(actual, anchor)
    if chosen not in valid:
        raise ValueError("original policy selected a masked destination")
    if len(valid) == 1 or raw.deadline_slack_s <= 0.:
        return chosen

    def timely(action):
        return solo(action) <= raw.deadline_slack_s + 1e-12

    if timely(chosen):
        return chosen
    allowed = {a for a in valid if a != chosen and timely(a)}
    if not allowed:
        return chosen

    def restrict(view):
        if view is None:
            return None
        return replace(view, scores=tuple(v if i in allowed else math.inf for i, v in enumerate(view.scores)))

    return bounded_action(restrict(actual), restrict(anchor))


class SlotDeadlinePolicy:
    """Wrap the evaluation-only replay-limited policy. No task labels or future state."""

    def __init__(self, base, slot_duration_s):
        self.base = base
        self.encoder = base.encoder
        self.slot_s = require_positive_float("slot_duration_s", slot_duration_s)

    def act(self, raw, history):
        return dispatch_action(raw, self.slot_s, *self.base.views(raw, history))
