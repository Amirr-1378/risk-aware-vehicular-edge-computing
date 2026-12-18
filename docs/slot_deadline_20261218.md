# Deadline-aware destination eligibility with frozen QR-DQN + CVaR

**Decision.** Use `slot_deadline` as the working development policy. Keep
cost v2 and the existing reward. The ten-profile validation grid had 74 late
150 ms results after the change, down from 309, with **no newly late
150 ms result**. Across all deadlines the count fell from 342 to 95.
The updated policy reduces cost, tail cost and the reference energy
estimate in every profile on the three-seed mean. It increases the mean
share of work completed at MEC. The previous checkpoint files and
[original inference policy](replay_congestion_20261218.md) remain available.

This is exploratory development on reused validation cases. The time
projection was chosen after examining nominal and high-load trajectories.
The study kept all 448 scenarios, including 48 extra screens. It involved
no fitting, checkpoint selection, main training or held-out test access.

## What failed and what changed

The [dispatch audit](../experiments/analysis/audit_short_deadlines.py)
reproduced 240 original model episodes on the two focal profiles. The
[existing slack feature](shared_slack_pilot_20261217.md) estimates
continuous link and CPU time from a cached snapshot. The simulator starts
CPU service and download at slot boundaries. On the final download it
records receipt as soon as the last bit arrives. A projected positive
slack can therefore disappear even with accurate CPU estimates. Also,
a negative slack feature by itself leaves the action eligible. The
learner estimates remaining costs for the owner, which can include
other tasks.

For example, after a 30 ms query a 150 ms task has 120 ms left. With a
2 ms upload, 110 ms computation and 0.1 ms download, continuous solo
service takes 112.1 ms. The same upload occupies the first 10 ms slot,
so the result arrives after 120.1 ms of service. Query time already
appears in the remaining budget.

| Old late 150 ms executions | Nominal | High load |
| --- | ---: | ---: |
| Completed on SV without fallback | 20 | 53 |
| Direct MEC | 0 | 9 |
| V2V then fallback | 0 | 2 |
| Mean query time on late direct SV tasks (ms) | 27.0 | 20.9 |
| Mean slot boundary wait on those tasks (ms) | 12.1 | 11.3 |
| Mean waiting for service on those tasks (ms) | 7.0 | 19.6 |
| Continuous cached estimate already late on direct SV tasks | 7 | 26 |
| Late tasks flagged by the new screen across all routes | 18 | 39 |
| Total flags across all short tasks on the old path | 19 | 40 |

These are retrospective flags, distinct from realized outcomes on the
changed path. The ledger's waiting bucket includes periods without CPU
or radio service. It cannot separate all causes of contention.

### Local decision rule

The [policy](../src/risk_aware_v2x/agents/slot_deadline.py) uses the received
snapshot, remaining deadline slack and configured slot duration. For each
eligible action it estimates the service time in isolation. Write $h$ for
the slot duration in seconds, $B_u,B_d$ for bit counts, $R_u,R_d$ for
cached rates in bit/s, $C$ for cycles and $f$ for cycles/s.

$$
\widehat T = h\left\lceil B_u/(R_u h)\right\rceil
 + h\left\lceil C/(f h)\right\rceil + B_d/R_d .
$$

For a busy MEC the service capacity is inferred from cached workload
divided by cached wait, as in the original congestion policy. For an
SV the cached available rate is used. The screen omits queues and
contention because EDF can reorder service and the snapshot may be old.
On the high-load control path, adding the full cached queue before the
task would flag on-time MEC dispatches. The original network still
receives its normal queue and history features. Changing rates, shared
resources, queries or interruptions can invalidate a prediction.

1. Compute the original QR-CVaR decision from the same frozen views.
2. Keep it if the estimated receipt fits the remaining slack, including
   equality. Also keep it when no valid destination looks timely.
3. Otherwise exclude the predicted late options from the final score
   vectors and reuse the original QR-CVaR comparison on the remaining
   ones. The selected SV still follows the actual view's learned ranking.

This applies to every deadline. There is no 150 ms special case, tuned
safety margin or new observation. The network input mask and weights
stay fixed. An unavailable destination cannot enter the choice. If all
choices appear late, service continues and the normal MEC fallback remains.
Each user acts independently. No external policy, future observation,
local execution or task splitting enters the decision.

## Paired validation

Three frozen projected-slack models (11, 29 and 47) each ran both
policies on all 448 scenarios. The [runner](../experiments/analysis/evaluate_slot_deadline.py)
verified every original terminal metric and infrastructure counter
against the [previous study](mec_energy_20261218.md). The five fixed
references come from that verified archive. Each rollout evolves its own
queues under the same external traffic, channel, mobility and SV load.
`high_load` raises arrivals from 3 to 12 tasks/s per user with background
MEC load held at 10%. All 24 prespecified checks passed. They cover
miss reductions on both focal profiles and retention of comparative
advantages. Individual seed regressions are reported below.

### Counts, aggregated across model executions

| Cohort | 150 ms tasks | Short misses before → after | All misses before → after |
| --- | ---: | ---: | ---: |
| Nominal | 243 | 20 → 2 | 21 → 2 |
| High load | 840 | 64 → 25 | 77 → 35 |
| Ten profiles, seed 11 | 1,009 | 153 → 27 | 170 → 34 |
| Ten profiles, seed 29 | 1,009 | 106 → 20 | 117 → 29 |
| Ten profiles, seed 47 | 1,009 | 50 → 27 | 55 → 32 |
| Ten profiles, all seeds | 3,027 | 309 → 74 | 342 → 95 |
| Four extra screens | 270 | 16 → 0 | 16 → 0 |

Nominal and high load are included in the ten profiles. Task executions
repeat across paired settings and seeds. They are dependent. In the
ten-profile grid, 249 originally late results arrived on time and two
previously timely 600 ms results became late, both under high load at
seed 29. This gives a 72.22% net decrease in misses and a 76.05% decrease
for 150 ms tasks. The pooled short-task compliance rose from 89.79% to
97.56%. The four 12-case screens are separate.

### Matched profile means

Energy columns are mJ per result received by the deadline. They include
energy spent on all attempts through drain. System energy uses the
reference infrastructure assumptions. Each model contributes its own
ratio and upper CVaR at 0.90. Group rows weight each profile equally.
Nominal mean episode cost remains primary.

| Profile | Policy | Cost | CVaR | Vehicle | System | Timely (%) | MEC work (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | Previous | 3.523 | 5.367 | 4.848 | 5.887 | 99.037 | 9.847 |
| Nominal | **Slot screen** | 3.488 | 5.211 | 4.772 | 5.855 | 99.908 | 10.885 |
| Nominal | Greedy | 4.683 | 6.650 | 2.384 | 6.765 | 99.862 | 87.033 |
| High load | Previous | 17.393 | 23.475 | 4.500 | 6.086 | 99.084 | 34.593 |
| High load | **Slot screen** | 17.262 | 23.304 | 4.460 | 6.052 | 99.584 | 35.084 |
| High load | Greedy | 19.410 | 25.658 | 3.713 | 5.959 | 98.751 | 55.231 |
| Ten profiles | Previous | 5.073 | 7.406 | 4.706 | 5.894 | 98.693 | 14.276 |
| Ten profiles | **Slot screen** | 5.016 | 7.278 | 4.624 | 5.859 | 99.683 | 15.437 |
| Ten profiles | Greedy | 6.185 | 8.591 | 2.500 | 6.678 | 99.738 | 84.127 |
| Screens | Previous | 3.873 | 5.686 | 4.747 | 5.835 | 99.418 | 12.103 |
| Screens | **Slot screen** | 3.847 | 5.657 | 4.694 | 5.811 | 100.000 | 12.690 |
| Screens | Greedy | 4.957 | 6.889 | 2.808 | 6.963 | 99.892 | 82.379 |

The revised policy had lower mean cost and CVaR than every fixed
reference in all 14 profiles, and lower reference system energy in 13.
At high load it used 1.56% more system energy than Greedy. The grid
mean compliance still trails Greedy by 0.054 percentage points.
MEC work rose 1.16 points relative to the original policy on the grid
but remained 68.69 points below Greedy. Vehicle battery use stays higher
than Greedy's. The high-load fallback fraction rose from 1.880% to 2.046%.

Of 42 seed/profile combinations, 39 improved deadline compliance and
three tied. High-load seed 29 had a CVaR increase from 23.609 to 23.805.
High-load seed 47 had a system energy increase from 6.128 to 6.130 mJ.
With the larger literature CPU coefficient the grid system estimate
increased 2.67% against the previous model, while still below Greedy.
All seven assumptions are retained. The energy comparison depends on
hardware parameters.

## Is an explicit miss penalty necessary?

The cost is $0.60T/D+0.25E_{mobile}/B+0.15I_{MEC}$ and reward is its
negative. With a 150 ms deadline each additional millisecond adds 0.004
on both sides of the boundary. Holding mobile energy equal, the MEC
term corresponds to 37.5 ms. A slightly late SV can therefore be cheaper
than an on-time MEC. The objective has no hard deadline guarantee.

In the paired grid, **234 of the 235** short tasks that became timely
also had lower individual cost under the original formula. Different
actions can affect later queues. To isolate one dispatch, an additional
[offline diagnostic](../experiments/analysis/fork_slot_deadline.py)
recreated all 77 post-change model episodes with misses and checked
the original actions, slots and terminal metrics. For every remaining
late task, it copied the state before dispatch, changed that action
alone and kept simultaneous decisions fixed. Subsequent users followed
the same frozen policy through complete drain. All other eligible
destinations were tried, yielding 254 separate continuations.

| Remaining misses | Count | At least one timely alternative | Timely and lower task cost | Timely with lower episode cost and fewer misses |
| --- | ---: | ---: | ---: | ---: |
| 150 ms | 74 | 63 | 63 | 60 |
| 300 ms | 15 | 15 | 15 | 14 |
| 600 ms | 6 | 6 | 6 | 6 |
| All | 95 | 84 | 84 | 80 |

All 11 cases with no timely single-action alternative occurred in high
load at 150 ms, including two with no alternative eligible destination.
These are conditional findings on particular histories. The alternatives
are visible only in hindsight and cannot be combined into a single
policy outcome. A penalty was unnecessary for the observed improvement.
Its incremental value under retraining has not been measured. Adding a
term to a report alone cannot change frozen network outputs.

**Next priority.** Keep cost v2 and evaluate how much contention users
can predict from their own dispatches and receipts. Of the 25 remaining
high-load short misses, 15 completed on SVs with mean waiting for service
of 56.7 ms. The other ten completed on MEC, averaging 101.9 ms of CPU
service. New observations or training require a separate protocol.
Validate on fresh scenarios before making a generalization claim.

## Evidence and reproduction

* [Policy and reference means](slot_deadline_means_20261218.csv), [all seed results](slot_deadline_by_seed_20261218.csv)
  and [paired deadline changes](slot_deadline_changes_20261218.csv)
* [Timing and preservation checks](slot_deadline_diagnostics_20261218.json)
  and [alternative outcomes by profile and deadline](slot_deadline_forks_20261218.json)
* [Summary code](../experiments/analysis/summarize_slot_deadline.py) and
  [tests](../tests/test_slot_deadline.py). All 147 targeted tests passed.
  An independent check checked deadline labels on all 61,566
  task executions and reconstructed episode costs, CVaR and energy totals.

Use the same CPU runtime, LF script bytes and archived inputs described in
the [MEC energy study](mec_energy_20261218.md#scope-and-reproducibility)
at `d9914e5`. Keep the prior meter at
`reports/mec-energy-frozen-v1-20261218`. The two-profile audit originally
ran before adding the new policy module. Its complete control rows match
those in the paired run. With this revision use fresh output directories.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -B -m unittest test_slot_deadline test_mec_energy test_replay_congestion test_mec_congestion
.\.venv\Scripts\python.exe -B -m experiments.analysis.evaluate_slot_deadline --output reports/new-slot-pair --workers 4
.\.venv\Scripts\python.exe -B -m experiments.analysis.summarize_slot_deadline --source reports/new-slot-pair --output reports/new-slot-summary
.\.venv\Scripts\python.exe -B -m experiments.analysis.fork_slot_deadline --source reports/new-slot-pair --output reports/new-slot-forks --workers 4
```

The last step requires the exact paired manifest. Generated checkpoints,
task journals and alternative trajectories remain outside Git.

| Record | SHA-256 |
| --- | --- |
| Python sources | `7102fb9180d3f5bedeb946ed82f6cd4298947bc972928b1eb4f1e7c544fb990a` |
| Paired contract | `6e2f872e189e09b9802a50c1aedef15e388491d674633737f26ba61a24c4f386` |
| Paired manifest | `3865bbb77a3779bb139e79423c7789480a73cf49697013b980a0300ed70ef66f` |
| Fork contract | `f40d89df7c949d3088060c1a296696e57511c55c9b1d31aa080b3e7568798be9` |
| Fork outcomes | `cbda20765515e1e8cc9bc7307ed9786992ce53066047e6dbc677accf18ed47f9` |
