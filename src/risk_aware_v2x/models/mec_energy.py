"""Incremental infrastructure energy from served work. No policy or reward inputs.

Mao et al. (10.1109/TWC.2017.2717986), Eq. 6, and Björnson et al.
(10.1109/TWC.2015.2400437), Table II. The experiment defines the
mapping from equipment assumptions to the simulator's service rates.
"""

import math
from dataclasses import dataclass, fields

from ..entities._validation import require_non_negative_float, require_positive_float


@dataclass(frozen=True)
class MECEnergyModel:
    """SI units. kappa is J/(cycle Hz²), efficiency is RF output / PA input."""
    kappa: float
    rx_power_w: float
    pa_efficiency: float
    decode_j_per_bit: float
    encode_j_per_bit: float
    shared_clock: bool = False
    charge_query_cpu: bool = True

    def __post_init__(self):
        for name in ("kappa", "rx_power_w", "decode_j_per_bit", "encode_j_per_bit"):
            require_non_negative_float(name, getattr(self, name))
        if require_positive_float("pa_efficiency", self.pa_efficiency) > 1:
            raise ValueError("amplifier efficiency exceeds one")
        if type(self.shared_clock) is not bool or type(self.charge_query_cpu) is not bool:
            raise TypeError("explicit clock and query assumptions required")


@dataclass(frozen=True)
class MECActivity:
    """Full-drain counters. DL RF joules already include the bandwidth/power share."""
    cycles: float = 0.
    cycles_hz2: float = 0.
    ul_bits: float = 0.
    ul_active_s: float = 0.
    dl_bits: float = 0.
    dl_rf_j: float = 0.
    query_ul_bits: float = 0.
    query_ul_active_s: float = 0.
    query_dl_bits: float = 0.
    query_dl_rf_j: float = 0.
    query_processing_s: float = 0.

    def __post_init__(self):
        for f in fields(self):
            require_non_negative_float(f.name, getattr(self, f.name))
        if (self.cycles == 0) != (self.cycles_hz2 == 0):
            raise ValueError("inconsistent compute counters")


def infrastructure_j(activity: MECActivity, model: MECEnergyModel, service_hz: float):
    """Task and control traffic are disjoint, including their CPU components.

    Query service is timed separately by the simulator. The control-CPU proxy
    assumes a service-rate equivalent processor for each active request.
    """
    hz = require_positive_float("service_hz", service_hz)
    work = activity.cycles * hz**2 if model.shared_clock else activity.cycles_hz2
    parts = {
        "mec_cpu_j": model.kappa * work,
        "query_cpu_j": model.kappa * hz**3 * activity.query_processing_s if model.charge_query_cpu else 0.,
    }
    for prefix, label in (("", "mec"), ("query_", "query")):
        parts[label + "_rx_j"] = (model.rx_power_w * getattr(activity, prefix + "ul_active_s")
                                  + model.decode_j_per_bit * getattr(activity, prefix + "ul_bits"))
        parts[label + "_tx_j"] = (getattr(activity, prefix + "dl_rf_j") / model.pa_efficiency
                                  + model.encode_j_per_bit * getattr(activity, prefix + "dl_bits"))
    require_non_negative_float("infrastructure_j", math.fsum(parts.values()))
    return parts
