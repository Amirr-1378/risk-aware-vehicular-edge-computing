# Workload cost and QR-CVaR selector development pilot

## Audit and hypotheses

The active policy minimizes a positive cost. The score uses the mean and
the upper cost tail, integrates fractional tail mass, and masks unavailable
actions. The sigmoid compares scores for display. It has no effect on the
destination. The simulator reconciles elapsed time from arrival, vehicle
energy including query and discarded attempts, and one MEC charge whether
MEC was selected directly or reached through fallback.
[Reference objective and selector](objective_and_preferences.md)

Two design choices are worth testing. Cost v2 charges the same 0.15 for
every task finished at MEC. The project tracks MEC burden in completed CPU
cycles, so two MEC tasks of different sizes receive the same charge while
contributing different amounts to the workload endpoint. Also, the
selector sorts the 51 learned outputs before upper-tail integration. The
training loss assigns a fixed quantile level to each output head. Sorting
can move a high prediction from a low-level head into the tail when the
learned quantiles cross.

The archived risk-aware policy's v2 cost premium over combined-cost
greedy is already positive before the MEC charge. Under persistent
blockage, the mean per-episode gaps for weighted latency, vehicle energy
and MEC charges are +0.539, −0.019 and +0.375. Under synchronized arrivals
they are +0.805, −0.025 and +0.325. The residual latency term is recovered
from total cost using the common 0.10 J budget and the direct and fallback
MEC task counts. These are decompositions of recorded trajectories.
Retargeting the training objective can change future decisions and queues.

## Experimental changes

- **Training cost.** Replace the MEC term for a task with
  \(0.15\,M_i C_i/C_{\mathrm{ref}}\), where \(M_i\) is the existing final MEC
  indicator, \(C_i\) is its required CPU cycles, and \(C_{\mathrm{ref}}\) is
  32 million cycles. The reference equals the product of the nominal mean
  input size of 64,000 bits and independent nominal mean demand of
  500 cycles/bit. A reference-size task keeps its existing charge. Replace
  the charge at the same one-time event for either direct MEC or fallback.
  The experimental adapter changes replay cost and the TD target through
  the existing individual decision intervals. The v2 simulator ledger
  continues to report its original cost on every trajectory.
- **Inference score.** Project each valid action's predicted quantiles in
  head order onto a nondecreasing sequence using equal-weight isotonic
  regression. That is a least-squares projection that preserves the mean
  and pools adjacent violating heads. Then apply the same mean plus upper
  CVaR rule with confidence 0.90 and inference risk weight 0.25. It uses
  the original mask and tie-break. The intervention is an inference-only
  comparison on the same weights. The training collection and Bellman
  selector retain the original sorting rule and risk weight 0.50.

Each of the two training costs uses 200 new nominal development episodes
for each of seeds 11, 29 and 47. The two models within a seed start with
identical weights and use the same scene and channel sequences. Training
finishes at the declared budget. Each checkpoint is evaluated both ways
on the original 48 archived cases across persistent blockage, shuffled
blockage, synchronized arrivals and its uniform timing control. Each
scenario and its matched control preserve the original exogenous paths.
The workload-aware greedy comparator uses the same cached information
and MEC charge as the workload objective. The original greedy is replayed
on all 48 cases for exact comparison to its archive. Other original
baseline and historical checkpoint rows are carried over from the
verified case files.

Report cost v2 and its episode CVaR for every policy alongside vehicle
energy per on-time result, deadline compliance, and MEC CPU workload.
Report workload-weighted cost and its CVaR as additional endpoints for
the newly evaluated policies. To advance a change, require improvement
in v2 mean cost with no increase in v2 CVaR or MEC workload on either
of the two stress profiles relative to the newly trained fixed-charge
and sorted-quantile control. Check all seeds and matched controls for
tradeoffs. With twelve episodes per profile, the estimated tail is
descriptive. The held-out split stays closed. Each User Vehicle still
selects its own MEC or SV destination from received information.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m experiments.run_objective_selector_pilot --output reports/objective-selector-pilot-v1-20261215 --workers 6
```

## Verified results

Six chains completed 1,200 development training episodes and generated
672 new validation rollouts across the 48 pinned cases. Each pair starts
from an identical network. Each model records 3,578 gradient updates.
All 48 original greedy rollouts reproduced their archived metrics.
All six checkpoint hashes were verified and the endpoint summaries
recomputed from the episode records. Ninety-eight focused tests passed,
including checks of replay cost under direct MEC and fallback.

The table gives equal averages across the three training seeds. Cost
and CVaR are in v2 units. Mobile energy is in mJ per on-time result.

| Profile | Policy | Cost | CVaR .9 | Energy | Deadline (%) | MEC work (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Persistent blockage | Original combined-cost greedy | 3.661 | 5.332 | 4.835 | 100.000 | 10.193 |
| Persistent blockage | Workload-cost greedy | 3.717 | 5.535 | 4.977 | 99.558 | 6.449 |
| Persistent blockage | QR-CVaR fixed-charge control | 4.524 | 7.383 | 4.915 | 97.198 | 9.155 |
| Persistent blockage | QR-CVaR workload charge | 4.601 | 7.455 | 4.968 | 96.903 | 7.156 |
| Persistent blockage | QR-CVaR workload charge and isotonic selector | 4.603 | 7.483 | 4.967 | 96.903 | 7.156 |
| Shuffled blockage | Original combined-cost greedy | 3.666 | 5.289 | 5.122 | 100.000 | 11.884 |
| Shuffled blockage | Workload-cost greedy | 3.745 | 5.551 | 5.385 | 99.558 | 7.141 |
| Shuffled blockage | QR-CVaR fixed-charge control | 4.502 | 7.391 | 5.143 | 97.198 | 9.736 |
| Shuffled blockage | QR-CVaR workload charge | 4.567 | 7.588 | 5.251 | 96.755 | 7.889 |
| Synchronized arrivals | Original combined-cost greedy | 4.076 | 6.158 | 4.973 | 100.000 | 12.633 |
| Synchronized arrivals | Workload-cost greedy | 4.235 | 6.200 | 5.111 | 100.000 | 7.887 |
| Synchronized arrivals | QR-CVaR fixed-charge control | 5.151 | 8.471 | 5.124 | 97.126 | 10.270 |
| Synchronized arrivals | QR-CVaR workload charge | 5.090 | 8.233 | 4.976 | 97.414 | 9.669 |
| Uniform matched arrivals | Original combined-cost greedy | 3.704 | 5.605 | 4.788 | 100.000 | 12.116 |
| Uniform matched arrivals | Workload-cost greedy | 3.837 | 5.842 | 4.904 | 100.000 | 7.360 |
| Uniform matched arrivals | QR-CVaR fixed-charge control | 4.551 | 7.678 | 4.899 | 98.276 | 7.878 |
| Uniform matched arrivals | QR-CVaR workload charge | 4.527 | 7.055 | 4.829 | 98.420 | 7.963 |

Relative to the matched fixed-charge control, the workload charge reduces
MEC work by 2.00 percentage points under persistent blockage and 0.60 points
under synchronized arrivals. Seed 29 uses more MEC work in both profiles.
The average v2 cost improves by 0.061 under synchronized arrivals, where
all three seeds improve, and increases by 0.077 under persistent blockage.
The corresponding CVaR changes are −0.238 and +0.073. The workload-cost
mean remains higher than workload-cost greedy on every profile. For
persistent blockage it is 4.588 versus 3.706. For synchronized arrivals it
is 5.108 versus 4.217.

The projection sees a valid crossed head sequence on 657 of its 5,496
decisions and changes one action relative to sorting on the same input.
That switch occurs for workload-charge seed 47 on persistent blockage
case 9. Every other endpoint outside that model/profile is identical
between sorted and projected inference. The candidate fails the joint
promotion check, and none of the four experimental policy averages
dominates any fixed reference across all five endpoints on any profile.
The active experiment uses the original v2 objective and selector.

The local summary records every seed and profile, both cost definitions
where evaluated, and all historical baselines. Experimental checkpoint
metadata identifies its training objective. The workload-charge checkpoints
belong to this development study and should be interpreted with its contract.

| Artifact | SHA256 |
| --- | --- |
| Scientific source | 1c1dbaae89b9b3496c38d79393f8bbb1ad55c926291c57403c25d77a38504442 |
| Contract | 8542a6a2c59b5aad06dc863bf1c94e9a649cc37488b2bb27dbf6d3fea91e1d78 |
| Summary | 4e6343bd0daa8306ec7f17ea81a2cd96f2817303ad87f38697ae65830d45575e |
