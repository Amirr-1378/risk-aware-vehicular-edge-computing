"""Local EDF workload forecast and optional equal-weight frozen QR-CVaR inference."""

from dataclasses import dataclass, replace
import math

from ..entities._validation import require_non_negative_float, require_positive_float
from ..environment.observations import observed_valid_actions
from ..environment.receipts import OwnResultReceipt
from ..models.latency import computation_time_s, transmission_time_s
from .congestion import Prediction, bounded_action, idle_mec_view
from .slot_deadline import _next_boundary, dispatch_action

_EPS = 1e-12


@dataclass(frozen=True)
class LocalJob:
    """Information retained by the sender at dispatch, all times in seconds."""
    destination: int | None  # None means MEC. An SV is identified by its stable vehicle ID.
    released_s: float
    deadline_s: float
    service_s: float
    output_bits: int


@dataclass(frozen=True)
class WaitForecast:
    """Separate the CPU backlog estimate from a conditional radio allowance."""
    solo_s: float
    cpu_delay_s: float
    query_allowance_s: float

    @property
    def projected_s(self):
        return self.solo_s + self.cpu_delay_s + self.query_allowance_s


def _service(raw, action, dt):
    if type(action) is not int or action not in observed_valid_actions(raw):
        raise ValueError("unavailable destination")
    if action == 0:
        r = idle_mec_view(raw).mec
        destination, uplink = None, r.estimated_uplink_rate_bps
        wait, age = raw.mec.estimated_queue_delay_s, raw.snapshot_age_s
    else:
        snapshot = raw.servers[action-1]
        r = snapshot.record
        destination, uplink = r.server_vehicle_id, r.estimated_rate_bps
        wait, age = computation_time_s(r.queue_workload_cycles, r.available_cpu_hz), snapshot.record_age_s
    up = _next_boundary(transmission_time_s(raw.input_size_bits, uplink), dt)
    cpu = _next_boundary(computation_time_s(raw.required_cpu_cycles, r.available_cpu_hz), dt)
    down = transmission_time_s(raw.output_size_bits, r.estimated_downlink_rate_bps)
    return destination, up, cpu, down, max(0., wait - age - up)


class LocalQueue:
    """One user, one episode. No live server state, channel samples or global events."""

    def __init__(self, user_id, slot_s):
        self.user_id = user_id
        self.slot_s = require_positive_float("slot_s", slot_s)
        self.pending = {}
        self._seen = set()
        self._last_s = 0.

    def _time(self, raw, now_s):
        now = require_non_negative_float("now_s", now_s)
        if raw.user_vehicle_id != self.user_id or now + _EPS < self._last_s:
            raise ValueError("foreign observation or time reversal")
        return now

    def sent(self, raw, action, now_s):
        now = self._time(raw, now_s)
        if raw.task_id in self._seen or raw.output_size_bits <= 0:
            raise ValueError("need a unique dispatch with a result receipt")
        dest, up, cpu, _, _ = _service(raw, action, self.slot_s)
        self.pending[raw.task_id] = LocalJob(dest, now + up, now + raw.deadline_slack_s,
                                             cpu, raw.output_size_bits)
        self._seen.add(raw.task_id)
        self._last_s = now

    def received(self, receipts):
        """Apply one batch atomically. An initial V2V target stays local until final receipt."""
        pending = self.pending.copy()
        latest = self._last_s
        for receipt in receipts:
            if (not isinstance(receipt, OwnResultReceipt) or receipt.user_vehicle_id != self.user_id
                    or receipt.task_id not in pending or receipt.received_time_s + _EPS < self._last_s
                    or receipt.result_size_bits != pending[receipt.task_id].output_bits):
                raise ValueError("inconsistent receipt")
            latest = max(latest, receipt.received_time_s)
            del pending[receipt.task_id]
        self.pending, self._last_s = pending, latest

    def forecast(self, raw, action, now_s):
        """Estimate work still ahead at upload completion, using the same clock as the sender."""
        now = self._time(raw, now_s)
        return self._forecast_service(raw, now, _service(raw, action, self.slot_s))

    def _forecast_service(self, raw, now, service):
        """Use a validated decision time and slotted service tuple in seconds."""
        dt = self.slot_s
        dest, up, cpu, down, cached = service
        ready = now + up
        # The busy-period end depends on releases and aggregate work. A later EDF
        # deadline cannot block this job on a preemptible, single-lane SV.
        finish = 0.
        for job in sorted(self.pending.values(), key=lambda x: x.released_s):
            if job.destination == dest and job.deadline_s <= now + raw.deadline_slack_s + _EPS:
                finish = max(finish, job.released_s) + job.service_s
        # Cached and local workloads can overlap. Do not charge both in full.
        backlog = max(cached, finish - ready, 0.)
        delay = _next_boundary(backlog, dt) if backlog > _EPS else 0.
        # The cache is valid at equality. A refresh could block the download
        # after expiry. Residual of a three-slot query given uniform phase
        # at a collision is (1 + 2 + 3)/3 slots. No future arrival is read.
        exposed = up + cpu + delay > raw.remaining_lifetime_s + _EPS
        return WaitForecast(up + cpu + down, delay, 2 * dt if exposed else 0.)


def mean_views(views):
    """Average risk-adjusted scores per action. Absent reference uses that member's actual scores."""
    if not views:
        raise ValueError("at least one frozen member is required")
    if len(views) == 1:
        return views[0]

    def combine(predictions):
        columns = zip(*(x.scores for x in predictions), strict=True)
        scores = []
        for values in columns:
            if all(x == math.inf for x in values):
                scores.append(math.inf)
            elif all(math.isfinite(x) for x in values):
                scores.append(math.fsum(values) / len(values))
            else:
                raise ValueError("inconsistent member masks or nonfinite score")
        return Prediction(None, tuple(scores))

    actual = combine([a for a, _ in views])
    anchor = None
    if any(b is not None for _, b in views):
        anchor = combine([a if b is None else b for a, b in views])
    return actual, anchor


def select_destination(raw, views, queue, now_s, *, forecast=True):
    """Keep the original slot screen as the fallback. Only QR scores rank candidates."""
    actual, anchor = mean_views(views)
    choice = dispatch_action(raw, queue.slot_s, actual, anchor)
    if not forecast or raw.deadline_slack_s <= 0:
        return choice
    return _forecast_choice(raw, actual, anchor, choice, lambda a: queue.forecast(raw, a, now_s),
                            lambda: observed_valid_actions(raw))


def _forecast_choice(raw, actual, anchor, choice, estimate, eligible):
    """Use the same queue and query screen for both independent inference paths."""

    def fits(a):
        return estimate(a).projected_s <= raw.deadline_slack_s + _EPS

    if fits(choice):
        return choice
    allowed = {a for a in eligible() if a != choice and fits(a)}
    if not allowed:
        return choice

    def restrict(view):
        if view is None:
            return None
        return replace(view, scores=tuple(v if i in allowed else math.inf for i, v in enumerate(view.scores)))

    return bounded_action(restrict(actual), restrict(anchor))
