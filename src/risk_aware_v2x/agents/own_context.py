"""Opt-in own dispatched-request history and matched linear-base encoders.

No environment, live queue, future arrival, remote progress, or global event
stream is consumed. A ledger advances from typed own dispatch/result messages.
"""
import math
from dataclasses import dataclass

from ..entities._validation import (
    require_non_negative_float, require_non_negative_int, require_positive_float, require_positive_int,
)
from ..environment.observations import OffloadingObservation, estimated_service_time_s
from ..environment.receipts import OwnResultReceipt
from .encoding import EncodedObservation, FeatureScales, LogSNRObservationEncoder, ObservationEncoder

ZERO_CONTEXT_SCHEMA_VERSION = 5
OWN_ISSUED_CONTEXT_SCHEMA_VERSION = 6
DEADLINE_CONTROL_SCHEMA_VERSION = 7
DEADLINE_SLACK_SCHEMA_VERSION = 8
OWN_LOG_SNR_SCHEMA_VERSION = 9
LOG_DEADLINE_CONTROL_SCHEMA_VERSION = 10
LOG_DEADLINE_SLACK_SCHEMA_VERSION = 11
DEADLINE_CONTROL_SCHEMAS = (DEADLINE_CONTROL_SCHEMA_VERSION, LOG_DEADLINE_CONTROL_SCHEMA_VERSION)
DEADLINE_FEATURE_SCHEMAS = (*DEADLINE_CONTROL_SCHEMAS, DEADLINE_SLACK_SCHEMA_VERSION,
                            LOG_DEADLINE_SLACK_SCHEMA_VERSION)
OWN_CONTEXT_SCHEMAS = (ZERO_CONTEXT_SCHEMA_VERSION, OWN_ISSUED_CONTEXT_SCHEMA_VERSION,
                       *DEADLINE_FEATURE_SCHEMAS, OWN_LOG_SNR_SCHEMA_VERSION)
CONTEXT_MODES = ("zero_context", "own_issued_context")


def _time_before(first, second):
    """Ignore only sub-picosecond rounding of physical slot boundary sums."""
    return first < second and not math.isclose(first, second, rel_tol=0., abs_tol=1e-12)


@dataclass(frozen=True, slots=True)
class LocalDispatch:
    """Locally accepted dispatch, before upload; work in CPU cycles, time in s."""
    user_vehicle_id: int
    task_id: int
    original_cpu_cycles: float
    output_size_bits: int
    dispatched_time_s: float

    def __post_init__(self):
        require_non_negative_int("user_vehicle_id", self.user_vehicle_id)
        require_non_negative_int("task_id", self.task_id)
        object.__setattr__(self, "original_cpu_cycles", require_positive_float("original_cpu_cycles", self.original_cpu_cycles))
        require_positive_int("output_size_bits", self.output_size_bits)
        object.__setattr__(self, "dispatched_time_s", require_non_negative_float("dispatched_time_s", self.dispatched_time_s))


@dataclass(frozen=True, slots=True)
class OwnIssuedSummary:
    """Immutable causal summary: tasks and original CPU cycles, NOT remaining work."""
    user_vehicle_id: int
    issued_unfinished_count: int
    issued_unfinished_original_cycles: float

    def __post_init__(self):
        require_non_negative_int("user_vehicle_id", self.user_vehicle_id)
        count = require_non_negative_int("issued_unfinished_count", self.issued_unfinished_count)
        cycles = require_non_negative_float("issued_unfinished_original_cycles", self.issued_unfinished_original_cycles)
        if (count == 0) != (cycles == 0.):
            raise ValueError("empty issued-request count and work must agree")
        object.__setattr__(self, "issued_unfinished_original_cycles", cycles)


class OwnIssuedLedger:
    """Owner-bound functional ledger; failed advance never changes its source.

    Completed identifiers remain known until a new episode ledger is created,
    so duplicate admissions/results cannot silently re-count requests.
    """
    def __init__(self, user_vehicle_id: int):
        self._user_vehicle_id = require_non_negative_int("user_vehicle_id", user_vehicle_id)
        self._pending: dict[int, LocalDispatch] = {}
        self._seen: set[int] = set()
        self._last_event_time_s = 0.

    @property
    def user_vehicle_id(self):
        return self._user_vehicle_id

    @property
    def summary(self) -> OwnIssuedSummary:
        try:
            cycles = math.fsum(self._pending[key].original_cpu_cycles for key in sorted(self._pending))
        except OverflowError as error:
            raise ValueError("issued original work sum must remain finite") from error
        return OwnIssuedSummary(self.user_vehicle_id, len(self._pending), cycles)

    def advance(self, *, dispatches=(), receipts=()) -> "OwnIssuedLedger":
        """Apply one boundary atomically: local dispatches, then final results.

        Deadlines, fallback, CPU progress and other users' events have no input
        channel here. Receipt order within a step need not be sorted.
        """
        dispatches, receipts = tuple(dispatches), tuple(receipts)
        pending, seen, times = dict(self._pending), set(self._seen), []
        for event in dispatches:
            if not isinstance(event, LocalDispatch):
                raise TypeError("ledger requires typed local dispatches")
            if event.user_vehicle_id != self.user_vehicle_id:
                raise ValueError("foreign local dispatch")
            if event.task_id in seen or _time_before(event.dispatched_time_s, self._last_event_time_s):
                raise ValueError("duplicate or out-of-order local dispatch")
            pending[event.task_id], seen = event, seen | {event.task_id}
            times.append(event.dispatched_time_s)
        for event in receipts:
            if not isinstance(event, OwnResultReceipt):
                raise TypeError("ledger requires typed own-result receipts")
            if event.user_vehicle_id != self.user_vehicle_id:
                raise ValueError("foreign result receipt")
            request = pending.get(event.task_id)
            if request is None:
                raise ValueError("unknown or duplicate result receipt")
            if (_time_before(event.received_time_s, max(self._last_event_time_s, request.dispatched_time_s,
                                                       *(d.dispatched_time_s for d in dispatches)))
                    or event.result_size_bits != request.output_size_bits):
                raise ValueError("receipt time or result size contradicts own dispatch")
            del pending[event.task_id]
            times.append(event.received_time_s)
        result = OwnIssuedLedger(self.user_vehicle_id)
        result._pending, result._seen = pending, seen
        result._last_event_time_s = max([self._last_event_time_s, *times])
        result.summary  # Reject overflowing aggregate work before committing.
        return result

    def state_dict(self):
        """Diagnostic copy; episode-boundary resume needs a fresh empty ledger."""
        from dataclasses import asdict
        return {"schema_version": 1, "user_vehicle_id": self.user_vehicle_id,
                "pending": [asdict(self._pending[key]) for key in sorted(self._pending)],
                "seen_task_ids": sorted(self._seen), "last_event_time_s": self._last_event_time_s}


class OwnIssuedObservationEncoder(ObservationEncoder):
    """Matched opt-in family: v5 zeros / v6 own history, always linear-v3 base.

    Equal width is 38+15*M; mode-specific integer schemas prevent mixed replay
    even when appended values happen to be zero. Legacy encoders are unchanged.
    Use encode_with_context explicitly, never a hidden environment lookup.
    """
    _context_names = ("user.issued_unfinished_count", "user.issued_unfinished_original_cycles")

    def __init__(self, *, max_server_vehicles: int, scales: FeatureScales, mode: str):
        super().__init__(max_server_vehicles=max_server_vehicles, scales=scales)
        if mode not in CONTEXT_MODES:
            raise ValueError("unknown own-issued context mode")
        self._mode = mode
        self._base = ObservationEncoder(max_server_vehicles=max_server_vehicles, scales=scales)

    @property
    def mode(self):
        return self._mode

    @property
    def schema_version(self):
        return ZERO_CONTEXT_SCHEMA_VERSION if self.mode == "zero_context" else OWN_ISSUED_CONTEXT_SCHEMA_VERSION

    @property
    def feature_names(self):
        return self._base.feature_names + self._context_names

    def encode(self, observation):
        raise TypeError("own-issued encoder requires encode_with_context(raw, own_summary)")

    def encode_with_context(self, observation: OffloadingObservation, summary: OwnIssuedSummary) -> EncodedObservation:
        if not isinstance(observation, OffloadingObservation):
            raise TypeError("received raw observation required")
        if not isinstance(summary, OwnIssuedSummary):
            raise TypeError("typed own-issued summary required, including in zero mode")
        if summary.user_vehicle_id != observation.user_vehicle_id:
            raise ValueError("observation and client summary owners differ")
        if observation.output_size_bits == 0:
            raise ValueError("own-issued candidate requires positive result size; zero-output acknowledgement is not modeled")
        require_positive_int("output_size_bits", observation.output_size_bits)
        base = self._base.encode(observation)
        context = (0., 0.) if self.mode == "zero_context" else (
            summary.issued_unfinished_count / self.scales.task_count,
            summary.issued_unfinished_original_cycles / self.scales.cpu_cycles)
        if (not all(math.isfinite(value) for value in context)
                or (context[0] == 0.) != (context[1] == 0.)):
            raise ValueError("normalized own-issued context must remain finite")
        return EncodedObservation(self.schema_version, base.values + context, base.action_mask,
                                  base.user_vehicle_id, base.task_id)

    def representation_contract(self):
        return {"schema_version": 1, "kind": "own-issued-linear-context-v1", "mode": self.mode,
                "base_encoder_schema_version": 3, "return_scope": "individual",
                "client_history_schema_version": 1, "result_receipt": "own-final-positive-size-result-download",
                "work": "original-requested-cycles-until-result-receipt",
                "coordinates": self._context_names, "fitted": False, "clipped": False}


class OwnLogSNRObservationEncoder(OwnIssuedObservationEncoder):
    """Schema 9. Use the v4 SNR scale with the v6 owner history and mask."""

    schema_version = OWN_LOG_SNR_SCHEMA_VERSION

    def __init__(self, *, max_server_vehicles: int, scales: FeatureScales):
        super().__init__(max_server_vehicles=max_server_vehicles, scales=scales, mode="own_issued_context")
        self._base = LogSNRObservationEncoder(max_server_vehicles=max_server_vehicles, scales=scales)

    def representation_contract(self):
        return {**super().representation_contract(), "kind": "own-issued-log-snr-v1",
                "base_encoder_schema_version": self._base.schema_version,
                "snr_transform": self._base.representation_contract()}


class DeadlineSlackObservationEncoder(OwnIssuedObservationEncoder):
    """Append per-action projected slack using cached service estimates only."""

    def __init__(self, *, max_server_vehicles: int, scales: FeatureScales, enabled: bool):
        super().__init__(max_server_vehicles=max_server_vehicles, scales=scales, mode="own_issued_context")
        if not isinstance(enabled, bool):
            raise TypeError("deadline slack feature flag must be boolean")
        self._enabled = enabled

    @property
    def schema_version(self):
        return DEADLINE_SLACK_SCHEMA_VERSION if self._enabled else DEADLINE_CONTROL_SCHEMA_VERSION

    @property
    def _deadline_names(self):
        return tuple(f"action[{i}].projected_deadline_slack" for i in range(self.max_server_vehicles + 1))

    @property
    def feature_names(self):
        return self._base.feature_names + self._deadline_names + self._context_names

    def encode_with_context(self, observation, summary):
        base = super().encode_with_context(observation, summary)
        values = []
        for action, valid in enumerate(base.action_mask):
            slack = 0.
            if self._enabled and valid:
                service = estimated_service_time_s(observation, action)
                normalized = (observation.deadline_slack_s - service) / observation.deadline_s
                slack = max(-1., min(1., normalized))
            values.append(slack)
        return EncodedObservation(self.schema_version, base.values[:-2] + tuple(values) + base.values[-2:],
                                  base.action_mask, base.user_vehicle_id, base.task_id)

    def representation_contract(self):
        return {**super().representation_contract(), "schema_version": 2, "kind": "own-issued-deadline-slack-v1",
                "deadline_features_enabled": self._enabled, "deadline_coordinates": self._deadline_names,
                "deadline_formula": "clip((slack_s - cached_service_s) / deadline_s, -1, 1)",
                "masked_coordinate": 0.0, "deadline_clip_range": (-1., 1.), "clipped": self._enabled}


class LogDeadlineSlackEncoder(DeadlineSlackObservationEncoder):
    """Schema 10 (matched zeros) or 11 (cached slack), both with log-SNR."""

    def __init__(self, *, max_server_vehicles: int, scales: FeatureScales, enabled: bool):
        super().__init__(max_server_vehicles=max_server_vehicles, scales=scales, enabled=enabled)
        self._base = LogSNRObservationEncoder(max_server_vehicles=max_server_vehicles, scales=scales)

    @property
    def schema_version(self):
        return LOG_DEADLINE_SLACK_SCHEMA_VERSION if self._enabled else LOG_DEADLINE_CONTROL_SCHEMA_VERSION

    def representation_contract(self):
        return {**super().representation_contract(), "kind": "own-issued-log-snr-deadline-v1",
                "base_encoder_schema_version": self._base.schema_version,
                "snr_transform": self._base.representation_contract()}
