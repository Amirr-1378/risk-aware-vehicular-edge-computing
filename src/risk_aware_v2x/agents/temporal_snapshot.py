"""Inference-only smoothing over two points on a single QR-CVaR training path."""

from copy import copy, deepcopy

import torch

from .prepared_local_wait import PreparedLocalWaitPolicy
from .replay_congestion import ReplayCongestionPolicy
from .shared_sv import SharedDeadlineNetwork


@torch.no_grad()
def midpoint_network(agent):
    """Average corresponding parameters from the final and last synchronized iterates.

    Use only the two networks inside the same agent. The result has the original
    architecture, with no interpolation of scores, actions or different seeds.
    """
    online, target = agent.online, agent.target
    if (type(online) is not SharedDeadlineNetwork or type(target) is not type(online)
            or online.training or agent.config.algorithm != "qr_dqn_cvar"
            or agent.gradient_updates < agent.config.target_update_interval):
        raise ValueError("expected a frozen, synchronized shared deadline agent")
    result = deepcopy(online)
    left, right = dict(result.named_parameters()), dict(target.named_parameters())
    if left.keys() != right.keys():
        raise ValueError("inconsistent network parameters")
    for name, value in left.items():
        older = right[name]
        if (value.shape != older.shape or value.device.type != "cpu" or older.device.type != "cpu"
                or value.dtype != torch.float32 or older.dtype != torch.float32):
            raise ValueError("expected matching float32 CPU tensors")
        value.copy_((value.double() + older.double()) * .5)
        if not torch.isfinite(value).all():
            raise ValueError("nonfinite midpoint")
    return result.requires_grad_(False)


def prepared_snapshot(source, network):
    """Pack one frozen network and the original replay limits without touching the source."""
    if type(source) is not ReplayCongestionPolicy:
        raise TypeError("expected a replay-limited policy")
    actor = copy(source)
    actor.agent = copy(source.agent)
    actor.agent.online = network
    return PreparedLocalWaitPolicy(actor)


def midpoint_policy(source):
    """Create once per checkpoint. Dispatch uses a single prepared policy."""
    return prepared_snapshot(source, midpoint_network(source.agent))
