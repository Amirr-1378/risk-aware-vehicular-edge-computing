"""Passive matched-state audit of the final hard-target interval, without optimizer steps."""

from statistics import mean, stdev

import torch

from experiments.analysis import evaluate_seed_stability as study
from risk_aware_v2x.agents.temporal_snapshot import midpoint_network
from risk_aware_v2x.agents.updates import cost_scores


def disagreement(actions):
    """Count states where at least one of the independently fitted networks disagrees."""
    if actions.ndim != 2 or actions.shape[0] != 3 or actions.shape[1] == 0:
        raise ValueError("need three matched action rows")
    return int((actions != actions[0]).any(dim=0).sum())


@torch.inference_mode()
def probe(actors):
    """Use training observations only. Never feed an aggregate score back into a policy."""
    seeds = study.study.SEEDS
    if set(actors) != set(seeds):
        raise ValueError("unexpected set of checkpoints")
    retained = {s: [x for x in actors[s].agent.replay if any(x.observation.action_mask[1:])] for s in seeds}
    items = [x.observation for s in seeds for x in retained[s]]
    x = torch.tensor([o.values for o in items], dtype=torch.float32)
    mask = torch.tensor([o.action_mask for o in items], dtype=torch.bool)
    rows, differences = [], []
    for phase in ("last_sync", study.CONTROL, study.MID):
        actions, margins = {}, {}
        for seed in seeds:
            agent = actors[seed].agent
            interval = agent.config.target_update_interval
            net = (agent.target if phase == "last_sync" else agent.online
                   if phase == study.CONTROL else midpoint_network(agent))
            z = net(x, mask).masked_fill(~mask.unsqueeze(-1), 0.)
            for weight in (0., agent.config.effective_risk_weight, 1.):
                scores = cost_scores(z, alpha=agent.config.alpha, risk_weight=weight).masked_fill(~mask, torch.inf)
                if not torch.isfinite(scores[mask]).all():
                    raise ValueError("invalid action score")
                gap = scores[:, 0] - scores[:, 1:].amin(dim=1)
                chosen = scores.argmin(dim=1)
                actions.setdefault(weight, []).append(chosen)
                margins.setdefault(weight, []).append(float(gap.double().mean()))
                rows.append(dict(phase=phase, seed=seed, risk_weight=weight, common_inputs=len(items),
                                 eligible_retained=len(retained[seed]),
                                 eligible_mec_actions=sum(x.action == 0 for x in retained[seed]),
                                 final_update=agent.gradient_updates,
                                 last_sync_update=agent.gradient_updates // interval * interval,
                                 fingerprint=study.fingerprint(net), mean_margin=margins[weight][-1],
                                 mec_choices=int((chosen == 0).sum())))
        for weight, group in actions.items():
            choices = torch.stack(group)
            gaps = margins[weight]
            differences.append(dict(phase=phase, risk_weight=weight, inputs=len(items), mean_margin=mean(gaps),
                                    margin_range=max(gaps)-min(gaps), margin_sd=stdev(gaps),
                                    all_disagreements=disagreement(choices),
                                    route_disagreements=disagreement(choices == 0)))
    return rows, differences
