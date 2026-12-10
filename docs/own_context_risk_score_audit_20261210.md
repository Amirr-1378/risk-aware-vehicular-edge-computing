# Archived destination scores and realized returns

The audit verified score arithmetic and destination selection for all 30,588
logged decisions from the 12 final own-context study models. The four original
validation profiles contribute 960 episodes. The ledger also gives 2,880
realized individual returns from first decisions. The later SV self-load
archive contains 112,140 learned decisions with route and load telemetry.
Its records lack the per-action network scores and quantiles.

## Destination score

The QR-CVaR selector minimizes an equal-weight average of predicted mean
cost and upper CVaR at 0.9 over mask-valid destinations. An independent
recalculation from the archived values found a maximum arithmetic discrepancy
of 1.20e-7. The logged scored minimum, with action index as tie-breaker, matched
every executed destination. The neutral QR models use effective risk weight
zero. This check covers the score mix and selection. Testing the calculation
of each CVaR from its original quantiles requires the quantile vectors.

The table rescored each proposed model's recorded decision using its own
predicted means on the same valid actions. The rescoring generated zero
trajectories. The separately trained neutral QR comparator remains distinct.

| Profile | Decisions | V2V to MEC | MEC to V2V | Different SV | Direct MEC, mean only | Direct MEC, QR-CVaR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | 1080 | 48 | 0 | 273 | 11.39% | 15.83% |
| High user arrivals | 4407 | 559 | 15 | 736 | 22.96% | 35.31% |
| Fast servers | 1080 | 53 | 0 | 276 | 11.57% | 16.48% |
| Harsh channel | 1080 | 51 | 1 | 275 | 12.96% | 17.59% |

Under high user arrivals the V2V-to-MEC switches by seeds 11, 29 and 47
were 14, 471 and 74, each out of 1469 decisions. Across the 559 switches,
the MEC choice had a mean prediction 0.04089 higher and an upper-CVaR
prediction 0.04674 lower than the displaced V2V action. The resulting
average score advantage was 0.00292 in favor of MEC. These are learned scores
at the recorded states. The cost of the unexecuted V2V alternative remains
unobserved. Under zero context, the direction reverses in this profile
with 49 switches to MEC and 308 away. The MEC effect depends on the learned
model and context.

## Predicted mean versus realized return

With per-slot discount 1, the archived sum of an owner's closed decision
intervals is the realized cost from that owner's first dispatch through
full drain. The audit checked discounted and undiscounted ledger parity,
the owner-level identity `total = prefix + closed`, and the episode
total for all 960 episodes. Each owner contributed one first decision.
The predicted mean is that of the action actually selected. It estimates
remaining individual return, encompassing more than one task.

Each cell below gives mean prediction / mean realization on 180 first
decisions, 60 per seed. The source rows preserve each seed and report signed
bias, mean absolute error and the count of underpredictions. In the high
user-arrival profile all 12 model-level means underpredicted by 6.36 to
9.96 cost units. For the proposed model all 180 selected cases in that
profile had an underprediction, with mean absolute error 6.77. In nominal,
the proposed model underpredicted in 111 of 180 cases, with mean absolute
error 0.60.

| Models | Nominal | High user arrivals | Fast servers | Harsh channel |
| --- | --- | --- | --- | --- |
| Own context, QR-CVaR | 1.087 / 1.397 | 1.092 / 7.863 | 1.081 / 1.390 | 1.068 / 1.386 |
| Own context, QR | 1.064 / 1.453 | 1.063 / 8.747 | 1.052 / 1.451 | 1.053 / 1.443 |
| Zero context, QR-CVaR | 1.117 / 1.400 | 1.121 / 7.813 | 1.106 / 1.407 | 1.099 / 1.403 |
| Zero context, QR | 1.109 / 1.366 | 1.108 / 7.621 | 1.094 / 1.383 | 1.097 / 1.365 |

The study trained these models on nominal only. The high user-arrival
profile increases user arrivals from 3 to 12 tasks/s per user and keeps
MEC background load at 10%. The larger number of future tasks can raise
each owner's remaining return. The similarly sized predictions despite
distinct realized returns show poor transfer of the return scale in this
profile. A shared error across candidate predictions could leave ranking
unchanged. The records therefore establish a prediction issue without
identifying the ranking loss it causes or attributing it to the new SV
stress profiles. Predicted CVaR of an individual return also differs from
reported episode-level CVaR, which uses realized aggregate costs.

## Follow-up check

The subsequent replay completed all 400 cases and recovered first-decision
underestimation under SV stress, with all learned rollouts matching their
original outputs. The measured result and follow-up are available in the
calibration report. [Frozen return calibration](sv_load_return_calibration_20261210.md)

Replay the same 400 SV self-load validation cases with the 12 frozen
checkpoints and the original paired case seeds. Write the audit to an
independent output identity. Capture valid action indices, all 51 predicted
quantiles per valid destination, decision-time snapshot age and the observed
SV state. Record owner-specific realized suffix returns after each episode
from the closed intervals. Verify exact action, task, and reporting-metric
parity with the original rollouts. Assess mean prediction error, quantile
loss and estimated 0.9-quantile coverage for executed actions, by profile and
seed. Include score margins, direction of rank switches and snapshot age.
These measurements describe selected-action predictions and the mechanical
ranking. They leave the realized costs of alternative actions unidentified.

If the replay shows a broad prediction mismatch under SV stress, the first
learning comparison should expose fresh QR-CVaR models to a predeclared mix
of nominal and SV stress training cases, using the current observations and
the same training budget as a matched nominal-only control. If error instead
concentrates when reported capacity has aged or recently changed, assess
history over received SV snapshots as a separate observation ablation.
Any future training protocol retains all seeds and profiles and reports
mean cost, episode CVaR, vehicle energy per on-time result, deadline
compliance and MEC workload. The User Vehicle's QR-DQN + CVaR selects the
destination. Greedy serves as a comparison policy.

## Provenance

The read-only audit verified the archived hashes for all twelve contracts
and all twelve final validation reports. Machine-readable 48-row results
and the analysis script are local under
`reports/own-context-risk-score-audit-20261210/`. The audit JSON SHA256 is
`9f13312d108c892e0d84b869612dcc174db8645826246242792b5be387bf3a23`.
The prior own-context source identity is
`4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd`.
The audit ran zero new episodes, loaded zero checkpoints and accessed zero
held-out test cases. All 82 targeted unit tests for risk scoring, agents,
return accounting and the slotted environment passed.

[Own-context results](own_context_results_20261206.md) ·
[Frozen SV self-load results](sv_load_frozen_results_20261210.md) ·
[Decision score implementation](../src/risk_aware_v2x/agents/updates.py) ·
[Return accounting](../src/risk_aware_v2x/agents/transitions.py)
