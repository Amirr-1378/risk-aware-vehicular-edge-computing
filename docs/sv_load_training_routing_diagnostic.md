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
covering all three routes. The six Colab validation reports remain on
Drive. Their detailed route/workload and phase results are pending a
read-only Colab run. The analyzer does not execute any episodes, load
checkpoints or request held-out cases.
[Verified study results](sv_load_training_mixture_results.md)
