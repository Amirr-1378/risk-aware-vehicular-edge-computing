# Projected receipt time and queue redirects

**Decision.** Leave the research default (`local_wait`) unchanged
and preserve the [sharing-aware candidate](energy_guard_20261220.md).
The additional receipt check lowered high-load system energy, but
increased misses for 150 ms tasks and gave back some of the cost and
seed stability gains. It remains an evaluation option. No training
or access to held-out cases took place.

## What changed

One User Vehicle uses one prepared QR-DQN + CVaR network. Let `a0`
be the original local-wait choice, before any optional queue redirect.
For each eligible route, the vehicle estimates seconds from the current
decision until receipt using the existing local forecast.

```text
T(a) = upload + service + download + CPU delay + query allowance
H    = min(remaining deadline, T(a0))
```

[ReceiptGuard](../experiments/analysis/receipt_guard.py) passes `H` to
the existing eligibility check. It requires two or more outstanding
tasks, positive slack and a projected CPU stall at `a0`. Alternatives
must have zero projected stall, finite estimated sharing-aware energy
no higher than at `a0` and `T(a) <= H + 1e-12 s`. Equality is eligible.
The QR-CVaR scores select among surviving alternatives on the existing
views. With none, keep `a0`. The time ceiling does not rank routes.
The comparison uses the vehicle's current estimates for both routes.
It cannot guarantee an earlier realized result in a new queue trajectory.

No future channel, other user's ledger, Greedy choice or true server
queue enters the decision. Whole-task offloading, one MEC, eligible
SVs, EDF, recovery, cost v2 (0.60, 0.25, 0.15), reward, network weights,
CVaR level 0.90 and inference risk weight 0.25 are unchanged.

## High load

Each cohort contains 40 development cases with 12 arrivals/s per user
instead of 3, at 10% MEC background load. All 600 trajectories were
executed again. The table gives equal weights to the three cohorts
and the five fixed seeds. Cost is mean total episode cost and CVaR is
the average of each model's upper 10% episode cost tail. Work measures
the mean MEC share of completed CPU cycles. Both energy columns are
simulated mJ per result received by the deadline, using total activity
including queries, late jobs, failed attempts and fallback. System
energy adds modeled MEC energy. Inference and idle power are excluded.

| Policy | Cost | CVaR | MEC work % | Timely % | Vehicles | System | Late | Late at 150 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original online | 18.704 | 24.933 | 41.57 | 99.625 | 4.155 | 5.905 | 163 | 69 |
| Sharing-aware | 18.349 | 24.464 | 40.26 | 99.654 | 4.175 | 5.909 | 151 | 56 |
| Receipt ceiling | 18.505 | 24.747 | 41.38 | 99.654 | 4.142 | 5.886 | 150 | 67 |
| Greedy Lowest Compute Load | 20.342 | 26.721 | 55.01 | 98.725 | 3.756 | 5.979 | — | — |

The [paired task changes](receipt_guard_changes_20261220.csv) relative
to the sharing-aware policy explain the one fewer miss among 43,520
task executions. There were 31 rescues and 30 newly late deliveries.
For the 4,270 tasks with 150 ms deadlines, 3 became timely and 14 became
late. Among the latter 14, ten initially selected MEC in both trajectories.
None of the 14 used fallback. Their mean recorded queue wait rose from
2.14 to 22.14 ms. This is a descriptive comparison conditioned on a
changed outcome. A change in one user's routing can affect later tasks
even when their own destination stays the same. These pairs do not
identify a unique causal mechanism.

To reproduce that diagnostic, join the two high-load archives by
cohort, case, model seed and task ID. Restrict to deadline 0.15 s,
previously on time and now late. Count initial actions equal to zero
in both rows and average each row's task `wait` in seconds. The
diagnostic uses outcomes only after the episode ends.

The [cost intervals](receipt_guard_paired_intervals_20261220.csv)
use 4,000 paired within-group case draws with seed 20261220. In A, B,
C order, mean cost rose by 0.173, 0.158 and 0.138 against sharing.
All three conditional 95% case intervals excluded zero. Cost remained
lower than online in each cohort. The [high-load ranges of MEC
work](receipt_guard_dispersion_20261220.csv) across seeds were
29.59, 27.57 and 29.61 percentage points. The previous sharing ranges
were 27.18, 25.95 and 27.95. The range and sample SD failed to improve
against online in A, and the sample SD also failed in C.

## Full matched comparison

The [group means](receipt_guard_means_20261220.csv) and
[reference comparisons](receipt_guard_references_20261220.csv)
cover 14 profiles, grouped into 30 cohort and profile pairs. Both
the receipt check and the previous sharing policy beat all five fixed
references on mean cost and modeled system energy per timely result in
30/30 groups, and on CVaR in 26/30. Both beat Greedy on cost, CVaR,
system energy and MEC share in every group. Both have higher
vehicle-only energy than Greedy in all 30 groups. Deadline compliance
beats Greedy in 23 groups, ties in five and falls behind on
`sv_bursty_severe` in A and B.

The choice between the two candidates matters even where they retain
the same baseline wins. Relative to sharing, the receipt rule increased
mean cost in 23 groups, including all three nominal groups. Cost fell
in four groups and tied in three. System energy fell in ten groups,
rose in 17 and tied in three. The high-load energy advantage therefore
does not extend uniformly to other profiles. The receipt candidate
changed 687 episode decision traces relative to sharing.

| Late results across five models | Original online | Sharing-aware | Receipt ceiling |
| --- | ---: | ---: | ---: |
| All 122,385 task executions | 220 | 210 | 207 |
| 12,400 tasks due at 150 ms | 97 | 84 | 95 |

[Every seed](receipt_guard_members_20261220.csv) is included. Comparing
receipt against sharing, 33 late results became timely and 30 timely
results became late. The 11 additional misses among short tasks offset
most of the improvement for longer deadlines. The receipt rule meets
the original energy threshold, but misses the seed dispersion checks
and the short-deadline protection relative to sharing. Retain the
previous sharing-aware candidate for review. Its own small high-load
energy increase against online remains documented. Neither experimental
rule is promoted. Main Colab training stays on hold.

## Evidence and reproduction

[The evaluator](../experiments/analysis/receipt_guard.py) verifies the
original model journal, input identities and frozen sharing manifests
before use. The [summary](receipt_guard_summary_20261220.json) records
the stage-specific contracts, hashes, checks and execution counts.
It covers all 976 cases in A (448), B (448) and C (80), using seeds
883494, 517547, 251480, 503907 and 757057 without selection. High load
was checked first. The remaining cases were audited to measure
regressions even though the pilot prevented promotion.

* All 600 high-load executions were fresh. The other 856 cases have
  4,280 matched model trajectories, of which 709 were rerun and 3,571
  were verified identical. Combined coverage is 4,880 trajectories
  with 1,309 new executions.
* Outside high load, a cached trajectory qualifies only when the old
  redirect counter is zero and all recorded actions, task outcomes,
  energy counters and other fields equal the original online record.
  On any such path the old eligible set was empty at every possible
  redirect. Tightening the eligibility condition cannot add a route.
  From identical initial conditions and random streams, induction on
  decisions preserves all queues and receipts. Every prior trajectory
  with at least one redirect is re-evaluated. Prior records only control
  replay bookkeeping, never the actor.
* [The analysis](../experiments/analysis/summarize_receipt_guard.py)
  compares both controls on the same cases and checks all previously
  defined online requirements. It also checks retention of sharing's
  cost, tail and energy wins over each fixed reference, its timeliness
  and workload wins against Greedy, and non-increase in total and
  150 ms late counts. Passing those checks would still require review
  before promotion. No thresholds were adjusted for these outcomes.

Use the same CPU environment and verified original and sharing-aware
archives as in the [preceding experiment](energy_guard_20261220.md).
Use new output directories for each command.

```powershell
$env:PYTHONPATH = "src;tests"
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.receipt_guard --output reports/new-receipt-high --workers 6
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.summarize_receipt_guard --source reports/new-receipt-high --output reports/new-receipt-check
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.receipt_guard --output reports/new-receipt-other --workers 6 --remaining
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.summarize_receipt_guard --source reports/new-receipt-high --output reports/new-receipt-full --remaining reports/new-receipt-other
.\.venv\Scripts\python.exe -B -m unittest test_receipt_guard
```

[Tests](../tests/test_receipt_guard.py) cover time boundaries, queue
and energy vetoes, two-view masks, trace reuse, matched cases and
published outcomes. The development cases have informed multiple
comparisons. No claim about untouched test scenarios follows.
