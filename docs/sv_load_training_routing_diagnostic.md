# Routing and cost diagnostic for the SV-load training study

The six verified validation summaries expose the count of tasks selected
directly for MEC, the count that fell back to MEC after V2V and total
vehicle energy. Across the four SV stress profiles and three seeds, the
mean direct MEC task share rises from 7.74% to 44.77% under mixture
training. The fallback task share drops from 4.12% to 2.76%. Both are
ratios within a model/profile, averaged with equal weights over the
twelve matched rows. The route proportions describe task counts.

The recorded cost model charges 0.15 once per task completed at MEC
and uses a 0.10 J energy budget for all tasks in this validation
protocol. This gives the following cost decomposition from the
supplied summaries. The total weighted latency cost is recovered by
subtracting the mobile energy and MEC cost terms from total cost.
Each value is a mean dimensionless cost per episode, with equal
weight over the four stress profiles and three seeds.

| Cost term | Nominal-only | Mixture | Mixture minus nominal-only |
| --- | ---: | ---: | ---: |
| Normalized latency contribution | 4.203242 | 3.471151 | -0.732091 |
| Mobile energy contribution | 0.208433 | 0.159521 | -0.048912 |
| Direct MEC charge | 0.210938 | 1.220625 | +1.009688 |
| Fallback MEC charge | 0.112188 | 0.075313 | -0.036875 |
| Total | 4.734800 | 4.926609 | +0.191809 |

The extra direct MEC charge exceeds the observed decreases in latency,
mobile energy and fallback MEC charge. This is additive accounting of
observed outcomes. A causal estimate would require an intervention on
routing. The summaries give the total MEC share of completed CPU work.
Route-specific CPU shares require the task ledgers because task sizes
differ.

The [read-only analyzer](../notebooks/analyze_sv_load_routing.py) checks
the six final report hashes recorded in the verified receipt and
reconstructs the exact 400-case cohort for every model. It splits
completed CPU workload between direct MEC, fallback MEC and completed
V2V and checks the sum against the archived episode metric. It sums
weighted latency by ledger phase and verifies every task and episode
cost. It also reports direct selections of MEC with a valid SV
candidate. Paired differences retain all 30 seed/profile pairs and
use equal weights for the twelve SV stress pairs.

Local checks reconciled 204 archived rollouts from the frozen evaluation
covering all three routes. The returned Colab analysis covers all 2,400
study validation rollouts. All 60 model/profile rows reconcile with the
verified cost, MEC workload and task route summaries. All 30 paired
differences and the twelve-row stress average recompute from those rows.
The source analysis file SHA256 is
`03437af16a879b0da2521a0b141d60af9aac6615d539d2db4470a47ad28d8d12`.
The analysis ran zero new rollouts and kept the held-out split closed.
[Verified study results](sv_load_training_mixture_results.md)

## Completed CPU workload and latency phases

The shares below use each nonempty episode's completed CPU cycles
as the denominator. The averages weight the three seeds and four stress
profiles equally.

| Route | Nominal-only (%) | Mixture (%) | Difference (pp) |
| --- | ---: | ---: | ---: |
| Direct MEC | 7.79 | 44.77 | +36.97 |
| V2V fallback to MEC | 4.33 | 2.89 | -1.43 |
| Completed on V2V | 87.88 | 52.34 | -35.54 |

The share of all tasks sent directly to MEC with at least one valid SV
candidate increased from 7.29% to 44.50%. Direct MEC CPU workload rose
for all three seeds, by 33.09, 6.60 and 71.24 percentage points for seeds
11, 29 and 47. A valid action indicates feasibility under the recorded
mask. Its counterfactual cost is unobserved.

| Weighted latency phase | Mixture minus nominal-only cost per episode |
| --- | ---: |
| Compute | -0.558000 |
| Queue wait | -0.165792 |
| Upload | -0.009681 |
| Download | -0.000424 |
| Interrupted attempt | -0.005375 |
| Slot boundary wait | +0.007181 |
| Query and admission waits | 0.000000 |
| Total weighted latency | -0.732091 |

Compute and queue wait account for approximately 99% of the net latency
cost decrease. The follow-up ranking comparison uses the verified
decision summaries to quantify the mean-only MEC preference and the
net switches under the CVaR term.
[Score diagnostic](sv_load_training_score_diagnostic.md)
