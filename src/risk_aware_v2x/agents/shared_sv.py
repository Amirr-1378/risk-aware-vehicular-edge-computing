"""Mask-aware permutation-equivariant QR networks for own-history log-SNR observations."""

import torch
from torch import nn

from .neural import NeuralCostAgent
from .own_context import LogDeadlineSlackEncoder, OwnLogSNRObservationEncoder


class SharedSVNetwork(nn.Module):
    """Reuse the same embedding and quantile head for each valid SV.

    Schema 9 has a 36-value task/user/cache/MEC prefix, 15 values per
    candidate and two owner-history coordinates. No slot index is an input.
    """

    prefix = 36
    block = 15
    history = 2
    extra_context = 0

    def __init__(self, input_dimension, action_count, atom_count, hidden_sizes):
        super().__init__()
        self.slots = action_count - 1
        context = self.prefix + self.history + self.extra_context
        if self.slots < 0 or input_dimension != context + self.slots * self.block or len(hidden_sizes) != 2:
            raise ValueError("expected matching shared SV blocks and two hidden widths")
        self.input_dimension = input_dimension
        self.action_count = action_count
        self.atom_count = atom_count
        embedding, hidden = hidden_sizes
        options = {"device": "cpu", "dtype": torch.float32}
        self.embed = nn.Sequential(nn.Linear(context + self.block, embedding, **options), nn.ReLU())
        self.mec = nn.Sequential(nn.Linear(context + embedding, hidden, **options), nn.ReLU(),
                                 nn.Linear(hidden, atom_count, **options))
        self.sv = nn.Sequential(nn.Linear(context + 2 * embedding, hidden, **options), nn.ReLU(),
                                nn.Linear(hidden, atom_count, **options))

    @staticmethod
    def pool(embedded, valid):
        """Mean over valid vehicles, or zero when none are eligible."""
        masked = embedded.masked_fill(~valid.unsqueeze(-1), 0.)
        # Canonical addition order avoids permutation-dependent float32 rounding.
        total = masked.sort(dim=1).values.sum(dim=1)
        return total / valid.sum(dim=1, keepdim=True).clamp_min(1)

    @staticmethod
    def _each(module, rows):
        # Use the same matrix shape and row position for each SV, even in
        # batches whose final rows would use a different CPU matrix kernel.
        if rows.shape[1] == 0:
            return module(rows)
        return torch.stack([module(slot.contiguous()) for slot in rows.unbind(dim=1)], dim=1)

    def _parts(self, values):
        context = torch.cat((values[:, :self.prefix], values[:, -self.history:]), dim=1)
        records = values[:, self.prefix:-self.history].reshape(len(values), self.slots, self.block)
        return context, records

    def inputs(self, values, masks):
        if (values.ndim != 2 or values.shape[1] != self.input_dimension or masks.dtype != torch.bool
                or masks.shape != (len(values), self.action_count)):
            raise ValueError("inconsistent observation and mask shapes")
        valid = masks[:, 1:]
        context, records = self._parts(values)
        records = records.masked_fill(~valid.unsqueeze(-1), 0.)
        repeated = context.unsqueeze(1).expand(-1, self.slots, -1)
        embedded = self._each(self.embed, torch.cat((repeated, records), dim=2))
        joint = torch.cat((context, self.pool(embedded, valid)), dim=1)
        per_sv = torch.cat((joint.unsqueeze(1).expand(-1, self.slots, -1), embedded), dim=2)
        return joint, per_sv

    def forward(self, values, masks):
        joint, per_sv = self.inputs(values, masks)
        return torch.cat((self.mec(joint).unsqueeze(1), self._each(self.sv, per_sv)), dim=1)


class SharedSVAgent(NeuralCostAgent):
    """Opt-in individual-return agent. Schema 4 identifies its checkpoint layout."""

    _network_type = SharedSVNetwork
    _encoder_type = OwnLogSNRObservationEncoder
    _checkpoint_schema_version = 4

    def __init__(self, config, encoder, *, seed):
        if not isinstance(encoder, self._encoder_type) or config.algorithm != "qr_dqn_cvar":
            raise ValueError("shared SV scoring requires own log-SNR and QR-DQN + CVaR")
        super().__init__(config, encoder, seed=seed)


class SharedDeadlineNetwork(SharedSVNetwork):
    """Route MEC slack to global context and each SV slack to its own record."""

    block = SharedSVNetwork.block + 1
    extra_context = 1

    def _parts(self, values):
        end = self.prefix + self.slots * SharedSVNetwork.block
        records = values[:, self.prefix:end].reshape(len(values), self.slots, SharedSVNetwork.block)
        slack = values[:, end:end + self.action_count]
        context = torch.cat((values[:, :self.prefix], values[:, -self.history:], slack[:, :1]), dim=1)
        return context, torch.cat((records, slack[:, 1:].unsqueeze(-1)), dim=2)


class SharedDeadlineAgent(SharedSVAgent):
    """Paired architectures for the zero and projected slack observations."""

    _network_type = SharedDeadlineNetwork
    _encoder_type = LogDeadlineSlackEncoder
    _checkpoint_schema_version = 5
