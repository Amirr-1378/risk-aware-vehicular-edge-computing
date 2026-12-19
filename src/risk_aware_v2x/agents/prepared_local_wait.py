"""One decision's service estimates and CPU tensors for frozen single-model QR-CVaR."""

import math

import numpy as np
import torch

from ..models.latency import computation_time_s, transmission_time_s
from .congestion import Prediction, idle_mec_view
from .fast_local_wait import FastLocalWaitPolicy, _FloatEncoder
from .local_queue import _forecast_choice
from .own_context import OwnIssuedObservationEncoder
from .shared_sv import SharedSVNetwork
from .slot_deadline import _next_boundary, _screen


class _BaseEncoder(_FloatEncoder):
    def __init__(self, **options):
        super().__init__(**options)
        self.log_reference = math.log1p(self.scales.snr_linear)

    def _snr_feature(self, snr_linear):
        if type(snr_linear) is float and 0. <= snr_linear < math.inf:
            return math.log1p(snr_linear) / self.log_reference if snr_linear else 0.
        return super()._snr_feature(snr_linear)


def _seconds(work, rate, checked):
    """Native positive work and service rate. Preserve zero and validation semantics."""
    if (type(work) in (float, int) and type(rate) is float
            and 0 < work < math.inf and 0. < rate < math.inf):
        return float(work) / rate
    return checked(work, rate)


class _Services:
    """Bound to a single validated observation. No state persists across dispatches."""

    def __init__(self, raw, valid):
        self.raw, self.valid = raw, valid
        self.idle = None
        self.continuous = [None] * len(raw.action_mask)
        self.slotted = [None] * len(raw.action_mask)
        for a in valid:
            if a:
                sv = raw.servers[a-1]
                r = sv.record
                dest, age, rate = r.server_vehicle_id, sv.record_age_s, r.estimated_rate_bps
                wait = _seconds(r.queue_workload_cycles, r.available_cpu_hz, computation_time_s)
            else:
                r = raw.mec
                dest, age, rate = None, raw.snapshot_age_s, r.estimated_uplink_rate_bps
                wait = r.estimated_queue_delay_s
            self.continuous[a] = (dest, _seconds(raw.input_size_bits, rate, transmission_time_s),
                                  _seconds(raw.required_cpu_cycles, r.available_cpu_hz, computation_time_s),
                                  _seconds(raw.output_size_bits, r.estimated_downlink_rate_bps, transmission_time_s),
                                  wait, age)

    def idle_view(self):
        if self.idle is None:
            self.idle = idle_mec_view(self.raw)
        return self.idle

    def idle_cpu_s(self):
        return computation_time_s(self.raw.required_cpu_cycles, self.idle_view().mec.available_cpu_hz)

    def slack(self, a, *, idle=False):
        _, up, cpu, down, wait, _ = self.continuous[a]
        if idle:
            cpu, wait = self.idle_cpu_s(), 0.
        remaining = self.raw.deadline_slack_s - (up + wait + cpu + down)
        return max(-1., min(1., remaining / self.raw.deadline_s))

    def service(self, a, dt):
        if self.slotted[a] is None:
            dest, upload, compute, down, wait, age = self.continuous[a]
            up = _next_boundary(upload, dt)
            if a == 0 and (self.raw.mec.queue_workload_cycles or wait):
                compute = self.idle_cpu_s()
            self.slotted[a] = dest, up, _next_boundary(compute, dt), down, max(0., wait - age - up)
        return self.slotted[a]

    def select(self, actual, anchor, queue, now_s):
        raw, dt = self.raw, queue.slot_s

        def solo(a):
            _, up, cpu, down, _ = self.service(a, dt)
            return up + cpu + down

        choice = _screen(raw, actual, anchor, self.valid, solo)
        if raw.deadline_slack_s <= 0:
            return choice
        now = queue._time(raw, now_s)

        def estimate(a):
            return queue._forecast_service(raw, now, self.service(a, dt))

        return _forecast_choice(raw, actual, anchor, choice, estimate, lambda: self.valid)


def _matrix(layer):
    weight, bias = layer
    return bias, weight.t()


def _head(joint, layers):
    (bias, matrix), (out_bias, output) = layers
    hidden = torch.addmm(bias, joint, matrix).relu_()
    return torch.addmm(out_bias, hidden, output)


class PreparedLocalWaitPolicy(FastLocalWaitPolicy):
    """Reuse validated service times within a dispatch and pack its feature rows once."""

    def __init__(self, source):
        super().__init__(source)
        self.encoder._base = _BaseEncoder(max_server_vehicles=self.slots, scales=self.encoder.scales)
        self.embed = _matrix(self.embed)
        self.mec = tuple(map(_matrix, self.mec))
        self.sv = tuple(map(_matrix, self.sv))
        # Base encoding includes the history at the end. Append the slack coordinates
        # after it in private scratch space. The public schema 11 order is unchanged.
        prefix = list(range(SharedSVNetwork.prefix))
        self.tail = self.slack + SharedSVNetwork.history
        context = prefix + list(range(self.slack, self.tail)) + [self.tail]
        self.width = len(context)
        self.indices = np.array([context + list(range(block.start, block.stop)) + [self.tail+i+1]
                                 for i, block in enumerate(self.blocks)], dtype=np.intp)
        self.mec_indices = tuple(self.encoder._base.feature_names.index("mec." + key)
                                 for key in ("available_cpu", "queue_cycles", "queue_delay", "utilization"))
        self.mean_factor = self.zero_atoms.new_tensor(1. - self.risk_weight)
        self.tail_factor = self.zero_atoms.new_tensor(self.risk_weight)

    def _network(self, values, valid, mask):
        # One float32 conversion. Keep each linear operation at one row, since
        # using a larger batch can change the GEMM reduction and destination ties.
        if self.slots:
            packed = torch.from_numpy(values[self.indices])
            rows = packed.view(self.slots, 1, -1).unbind(0)
            x = rows[0][:, :self.width]
        else:
            x = torch.from_numpy(values).view(1, -1)
        embedded = [self.zero_embedding] * self.slots
        bias, matrix = self.embed
        for a in valid[1:]:
            embedded[a-1] = torch.addmm(bias, rows[a-1], matrix).relu_()
        n = len(valid) - 1
        if n <= 1:
            pooled = embedded[valid[1]-1] if n else self.zero_embedding
        elif n == 2:
            pooled = (embedded[valid[1]-1] + embedded[valid[2]-1]) / self.counts[2]
        else:
            pooled = torch.stack(embedded, dim=1).sort(dim=1).values.sum(dim=1) / self.counts[n]
        joint = torch.cat((x, pooled), dim=1)
        heads = [_head(joint, self.mec)] + [self.zero_atoms] * self.slots
        for a in valid[1:]:
            heads[a] = _head(torch.cat((joint, embedded[a-1]), dim=1), self.sv)
        atoms = torch.cat(heads)
        if self.risk_weight == 0.:
            costs = atoms.mean(dim=-1)
        else:
            ordered = atoms.sort(dim=-1, descending=True).values
            tail = (ordered * self.tail_weights).sum(dim=-1)
            costs = atoms.mean(dim=-1) * self.mean_factor + tail * self.tail_factor
        scores = tuple(c if ok else math.inf for c, ok in zip(costs.tolist(), mask, strict=True))
        if not all(math.isfinite(scores[a]) for a in valid):
            raise ValueError("nonfinite valid risk score")
        return Prediction(atoms, scores)

    def _prepare(self, raw, history, *, compare):
        base = OwnIssuedObservationEncoder.encode_with_context(self.encoder, raw, history)
        valid = tuple(i for i, ok in enumerate(base.action_mask) if ok)
        service = _Services(raw, valid)
        slack = [0.] * len(base.action_mask)
        for a in valid:
            slack[a] = service.slack(a)
        with np.errstate(over="ignore"):
            values = np.asarray(base.values + tuple(slack), dtype=np.float32)
        actual = self._network(values, valid, base.action_mask)
        anchor = None
        if (compare and len(valid) > 1 and self.limits.exceeded(
                raw.mec.estimated_queue_delay_s, history.issued_unfinished_count)):
            idle = service.idle_view()
            if idle is not raw:
                # The idle comparison changes only four MEC fields, its projected
                # slack and the two owner coordinates. No queue or other user changes.
                hz, work, wait, utilization = self.mec_indices
                values[hz] = idle.mec.available_cpu_hz / self.encoder.scales.cpu_hz
                values[work] = values[wait] = 0.
                values[utilization] = idle.mec_utilization
                values[self.slack:self.tail] = 0.
                values[self.tail] = service.slack(0, idle=True)
                anchor = self._network(values, valid, base.action_mask)
        return service, (actual, anchor)

    @torch.inference_mode()
    def predict(self, raw, history):
        return self._prepare(raw, history, compare=False)[1][0]

    @torch.inference_mode()
    def views(self, raw, history):
        return self._prepare(raw, history, compare=True)[1]

    @torch.inference_mode()
    def decision(self, raw, history, queue, now_s):
        """Return the destination and both views for exact replay diagnostics."""
        if queue.user_id != raw.user_vehicle_id:
            raise ValueError("foreign owner queue")
        service, views = self._prepare(raw, history, compare=True)
        return service.select(*views, queue, now_s), views

    def act(self, raw, history, queue, now_s):
        return self.decision(raw, history, queue, now_s)[0]
