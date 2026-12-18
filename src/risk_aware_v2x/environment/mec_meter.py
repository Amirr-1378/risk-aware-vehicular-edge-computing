"""Passive MEC accounting for matched evaluation, separate from mobile ledgers."""

import math
from collections import Counter

from ..entities import ExecutorKind, QueryStatus
from ..models.energy import radio_energy_j
from ..models.latency import progress_work
from ..models.mec_energy import MECActivity
from .simulator import SlottedEnvironment


class MeteredEnvironment(SlottedEnvironment):
    """Observe actual slot service without changing payments, actions or batteries."""

    def reset(self, *, seed=0):
        self._usage = Counter()
        return super().reset(seed=seed)

    def _radio_usage(self, prefix, uplink, progress):
        if uplink:
            self._usage[prefix + "ul_bits"] += progress.served_work
            self._usage[prefix + "ul_active_s"] += progress.active_time_s
        else:
            # Both task results and snapshot responses share this slot's DL.
            power_w = self.mec.max_downlink_power_w / len(self.mec.downlink_allocations_hz)
            self._usage[prefix + "dl_bits"] += progress.served_work
            self._usage[prefix + "dl_rf_j"] += radio_energy_j(power_w, progress.active_time_s)

    def _progress_queries(self, query_radio):
        dt = self.config.slot_duration_s
        for uid, query in self._queries.items():
            if self.users[uid].query_status is QueryStatus.QUERY_MEC_PROCESSING:
                self._usage["query_processing_s"] += min(query.processing_s, dt)
            else:
                direction, rate = query_radio[uid]
                up = direction == "up"
                bits = query.request_bits if up else query.response_bits
                self._radio_usage("query_", up, progress_work(bits, rate, dt))
        super()._progress_queries(query_radio)

    def _execute_operation(self, operation, busy, uploads, computations):
        task = self.tasks[operation.task_id]
        is_mec = self._resource(task) is self.mec
        super()._execute_operation(operation, busy, uploads, computations)
        if is_mec:
            if operation.phase == "compute":
                cycles = operation.progress.served_work
                hz = self.mec.cpu_allocations_hz[task.task_id]
                self._usage["cycles"] += cycles
                self._usage["cycles_hz2"] += cycles * hz**2
            else:
                self._radio_usage("", operation.phase == "upload", operation.progress)

    def infrastructure_activity(self):
        """Reconcile against full restarted work, including late completions."""
        if not self.terminated:
            raise RuntimeError("full drain required for infrastructure energy")
        activity = MECActivity(**self._usage)
        tasks = [t for t in self.tasks.values() if t.final_executor_kind is ExecutorKind.MEC]
        queries = sum(e.kind == "query_started" for e in self.events)
        expected = {
            "cycles": math.fsum(t.required_cpu_cycles for t in tasks),
            "ul_bits": sum(t.input_size_bits for t in tasks),
            "dl_bits": sum(t.output_size_bits for t in tasks),
            "query_ul_bits": queries * self.config.query_request_bits,
            "query_processing_s": queries * self.mec.query_processing_time_s,
        }
        for name, value in expected.items():
            if not math.isclose(getattr(activity, name), value, abs_tol=1e-10, rel_tol=1e-12):
                raise RuntimeError(f"MEC accounting discrepancy for {name}")
        return activity
