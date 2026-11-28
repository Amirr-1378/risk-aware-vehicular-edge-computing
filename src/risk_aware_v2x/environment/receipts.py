"""Client-visible delivery notifications, without resource state or event history."""
from dataclasses import dataclass

from ..entities._validation import require_non_negative_float, require_non_negative_int, require_positive_int


@dataclass(frozen=True, slots=True)
class OwnResultReceipt:
    """One final positive-size result received by its owner, at SI time seconds.

    This is an observation of an already modeled result download, not an extra
    packet, remote CPU-completion acknowledgement or uncharged control channel.
    Zero-output tasks have no such receipt in the current physical model.
    """
    user_vehicle_id: int
    task_id: int
    received_time_s: float
    result_size_bits: int

    def __post_init__(self):
        require_non_negative_int("user_vehicle_id", self.user_vehicle_id)
        require_non_negative_int("task_id", self.task_id)
        object.__setattr__(self, "received_time_s", require_non_negative_float("received_time_s", self.received_time_s))
        require_positive_int("result_size_bits", self.result_size_bits)
