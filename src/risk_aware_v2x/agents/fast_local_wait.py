"""Lightweight single-observation CPU inference for the frozen local_wait policy."""

import math

import torch
from torch.nn.functional import linear

from .congestion import Prediction
from .encoding import LogSNRObservationEncoder
from .local_queue import select_destination
from .neural import encoder_signature
from .own_context import LogDeadlineSlackEncoder
from .replay_congestion import ReplayCongestionPolicy
from .shared_sv import SharedDeadlineNetwork, SharedSVNetwork
from .updates import _scores_with_weights, _tail_weights


class _FloatEncoder(LogSNRObservationEncoder):
    """Reuse the original feature formulas and preserve diagnostics for unusual values."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.width = self.dimension

    def _validated_values(self, values):
        if (len(values) == self.width and all(type(x) is float for x in values)
                and all(map(math.isfinite, values))):
            return tuple(values)
        return super()._validated_values(values)


def _layer(module):
    """Copy only online parameters. No training state or live model references."""
    if type(module) is not torch.nn.Linear or module.bias is None:
        raise ValueError("expected a biased linear layer")
    for tensor in (module.weight, module.bias):
        if tensor.dtype != torch.float32 or tensor.device.type != "cpu":
            raise ValueError("single-vehicle inference requires CPU float32")
    return module.weight.detach().clone(), module.bias.detach().clone()


class FastLocalWaitPolicy(ReplayCongestionPolicy):
    """Snapshot of one QR-CVaR actor with the same replay limits and two-view rule.

    Only valid action atoms are defined. Masked slots have zero placeholders
    and infinite cost scores. Each valid row still uses a one-row linear call.
    """

    def __init__(self, source: ReplayCongestionPolicy):
        if type(source) is not ReplayCongestionPolicy:
            raise TypeError("expected a frozen replay-limited policy")
        agent = source.agent
        net = agent.online
        if (type(net) is not SharedDeadlineNetwork or net.training or not source.clear_history
                or agent.config.algorithm != "qr_dqn_cvar" or source.encoder.schema_version != 11):
            raise ValueError("expected a frozen schema 11 shared deadline model")
        opts = dict(max_server_vehicles=net.slots, scales=source.encoder.scales)
        self.encoder = LogDeadlineSlackEncoder(**opts, enabled=True)
        self.encoder._base = _FloatEncoder(**opts)
        if encoder_signature(self.encoder) != agent.signature or encoder_signature(source.encoder) != agent.signature:
            raise ValueError("mismatched feature contract")
        # Inherited views() uses only these two fields and the predict() override.
        self.limits, self.clear_history = source.limits, source.clear_history
        self.risk_weight = agent.config.effective_risk_weight
        self.slots = net.slots
        self.slack = net.prefix + net.slots * SharedSVNetwork.block
        self.blocks = tuple(slice(net.prefix+i*SharedSVNetwork.block, net.prefix+(i+1)*SharedSVNetwork.block)
                            for i in range(net.slots))
        self.embed = _layer(net.embed[0])
        self.mec = _layer(net.mec[0]), _layer(net.mec[2])
        self.sv = _layer(net.sv[0]), _layer(net.sv[2])
        self.zero_embedding = self.embed[0].new_zeros((1, net.embed[0].out_features))
        self.zero_atoms = self.embed[0].new_zeros((1, net.atom_count))
        self.tail_weights = _tail_weights(self.zero_atoms, agent.config.alpha)
        self.counts = tuple(torch.tensor([[max(1, n)]], dtype=torch.long, device="cpu")
                            for n in range(self.slots + 1))

    @staticmethod
    def _head(x, layers):
        hidden, output = layers
        return linear(linear(x, *hidden).relu(), *output)

    @torch.inference_mode()
    def predict(self, raw, history):
        obs = self.encoder.encode_with_context(raw, history)
        values, mask = obs.values, obs.action_mask
        valid = [i for i in range(self.slots) if mask[i+1]]
        # Same order as SharedDeadlineNetwork._parts, with MEC slack in context.
        context = (values[:SharedSVNetwork.prefix] + values[-SharedSVNetwork.history:]
                   + (values[self.slack],))
        x = torch.tensor([context], dtype=torch.float32, device="cpu")
        embedded = [self.zero_embedding] * self.slots
        for i in valid:
            row = context + values[self.blocks[i]] + (values[self.slack+1+i],)
            embedded[i] = linear(torch.tensor([row], dtype=torch.float32, device="cpu"), *self.embed).relu()
        # Keep the original padded width and sorted float32 reduction order.
        if valid:
            pooled = torch.stack(embedded, dim=1).sort(dim=1).values.sum(dim=1) / self.counts[len(valid)]
        else:
            pooled = self.zero_embedding
        joint = torch.cat((x, pooled), dim=1)
        heads = [self._head(joint, self.mec)] + [self.zero_atoms] * self.slots
        for i in valid:
            heads[i+1] = self._head(torch.cat((joint, embedded[i]), dim=1), self.sv)
        atoms = torch.stack(heads, dim=1)
        costs = _scores_with_weights(atoms, self.risk_weight, self.tail_weights)[0].tolist()
        scores = tuple(c if ok else math.inf for c, ok in zip(costs, mask, strict=True))
        if not all(math.isfinite(c) for c, ok in zip(scores, mask) if ok):
            raise ValueError("nonfinite valid risk score")
        return Prediction(atoms[0], scores)

    def act(self, raw, history, queue, now_s):
        """One local choice. Require the owner's queue and decision time in seconds."""
        if queue.user_id != raw.user_vehicle_id:
            raise ValueError("foreign owner queue")
        return select_destination(raw, [self.views(raw, history)], queue, now_s)
