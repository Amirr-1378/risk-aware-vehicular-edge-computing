# Projected deadline slack development pilot

The experiment tests one change to the User Vehicle's observation.
At each valid destination it estimates remaining service time as the
sum of upload, cached queue wait, compute and result download. It
uses the task and the cached snapshot already supplied to the actor.
The new coordinate is

```text
clip((current_deadline_slack_s - estimated_service_time_s) / deadline_s, -1, 1)
```

Positive values indicate projected time remaining at result delivery.
A masked slot has value zero and retains its original action mask.
An infinite service estimate maps to -1. The estimate excludes
already-incurred query time and does not forecast subsequent arrivals,
fading, contention or fallback. The actor receives the signed
projection per action and continues to select via QR-DQN + CVaR.

The two arms have equal input width and matching initial weights. The
control fills the five new action coordinates with zeros. The candidate
fills them with the projections above. Their separate encoder schemas
keep replay and checkpoint identities distinct. The cost function,
observation prefix, owner context, optimizer, action masks, fallback
and environment are shared. Training risk weight is 0.50 and validation
inference weight is 0.25 in both arms, with CVaR confidence 0.90.

## Bounded comparison

The pilot uses seed 11, the first 100 training episodes of the registered
mixed-arm schedule and 40 existing validation cases for nominal and
each of the four SV stress profiles. The two arms therefore run 200
training and 400 validation episodes in total. Both train from scratch.
The held-out test stays closed. This is a local development screen
using one seed and a shorter budget than the prior 500-episode study.

The endpoint is mean episode cost across the four stress profiles.
Judge the screen by lower stress mean cost and MEC CPU workload,
nonincreasing stress CVaR and nonincreasing nominal mean cost.
Report all five endpoints, the zero-coordinate feature control, and
the case-matched combined-cost greedy reference.

Forty-six focused tests passed. They cover the hand-computed slack
formula, unavailable rates, masked action coordinates, equal
initial weights, episode-boundary resume and the legacy paths.
Archives use a new source and output identity.
[Runner](../experiments/run_deadline_slack_pilot.py) ·
[Previous risk-weight pilot](sv_load_risk_weight_pilot_results.md)

## Result

The projected-slack arm fails the development screen. It reduces
stress MEC CPU workload by 1.34 percentage points and increases
deadline compliance by 0.38 points. Mean cost increases by 0.048,
CVaR by 0.599, and nominal mean cost by 0.102. Mean stress cost
improves in severe bursts by 0.049, while CVaR increases in all
four stress profiles. The following averages weight the four SV
stress profiles equally.

| Arm or reference | Mean cost | CVaR .9 | Energy per on-time result (mJ) | Deadline (%) | MEC CPU workload (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-coordinate control | 4.652107 | 7.274988 | 4.790778 | 95.048143 | 13.368245 |
| Projected slack | 4.700459 | 7.874408 | 4.857171 | 95.426410 | 12.025689 |
| Combined-cost greedy | 3.572531 | 5.234806 | 4.684150 | 99.896836 | 13.370029 |

These are paired differences, projected slack minus control. Deadline
and MEC workload differences are percentage points.

| Profile | Mean cost | CVaR .9 | Energy (mJ) | Deadline (pp) | MEC CPU workload (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | +0.101638 | +0.951192 | +0.126335 | -1.100413 | -1.582549 |
| Bursty moderate | +0.081132 | +0.750443 | +0.085215 | -0.137552 | -1.231888 |
| Bursty severe | -0.049002 | +0.454650 | +0.025267 | +0.962861 | -1.887420 |
| Busy-start moderate | +0.070164 | +0.559170 | +0.094884 | 0.000000 | -1.407675 |
| Busy-start severe | +0.091113 | +0.633420 | +0.060210 | +0.687758 | -0.843242 |

The task ledgers reconcile the cost difference. Higher weighted
compute and queue-wait costs contribute +0.042 and +0.029 per
episode under stress and outweigh the decrease in MEC charges.
The trial covers a single seed and a 100-episode budget. The feature
remains an experimental arm and does not qualify as a replacement
for the current model in this screen.

## Local verification

Both journals pass artifact and commit-chain verification. All 400
validation rollouts match the pinned case identities. Both arms have
1,860 transitions and 1,829 gradient updates. The verified summaries
and component averages are in the local
`reports/deadline-slack-pilot-v1-20261213/verified-comparison.json`.
The shared initial model hash starts with `e145c823` and the
scientific source SHA256 is
`d38da1c60bd80a8686b574993832d7d7212914cc613225a968190720a100727d`.
