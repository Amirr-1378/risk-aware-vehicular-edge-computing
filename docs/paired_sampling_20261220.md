# Seed sensitivity under traffic and a local queue screen

**Decision.** Keep the original prepared QR-DQN + CVaR policy available
as the default. The strongest development candidate is a local queue
eligibility check on the original independently trained agents. It
reduced mean episode cost and mean seed CVaR in all 30 cohort and profile
comparisons. It also reduced the high-load cost range across seeds by
50–71%. High-load system energy per timely result rose by 2.10% and
exceeded Greedy by 0.84%. The check remains opt-in.

We tested two separate changes. Fixing only the replay sampling stream
failed the primary nominal cost check. The queue screen uses the original
weights and independent replay histories. Both experiments retain all five
seeds, all 976 cases and the same five fixed references. No new main
training, held-out access or hardware measurements took place.

## Main results

Equal means across the three high-load cohorts. Each model contributes
one estimate per cohort. Costs are dimensionless. CVaR is the mean of
the per-model upper 10% episode tails. Work is the episode mean of the
MEC share of completed CPU cycles. Energy is modeled mJ per result the
user received by its deadline. Each ratio includes energy used on late
tasks, queries, failed attempts and fallback. System energy includes
MEC infrastructure. Inference energy is excluded.

| Policy | Mean cost | CVaR | Timely % | MEC work % | Vehicles | System |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original online | 18.704 | 24.933 | 99.625 | 41.57 | 4.155 | 5.905 |
| Paired sampling | 18.541 | 24.753 | 99.749 | 49.84 | 3.843 | 5.820 |
| Local queue screen | 17.406 | 22.755 | 99.842 | 40.10 | 4.212 | 6.029 |
| Greedy, lowest compute load | 20.342 | 26.721 | 98.725 | 55.01 | 3.756 | 5.979 |
| Uniform random | 18.668 | 24.567 | 98.197 | 40.75 | 4.294 | 6.196 |

Across the 30 paired comparisons, the queue screen had lower mean cost
than all five references in 30, lower CVaR in 28, and lower system energy
per timely result in 27. The corresponding original counts were 28, 25
and 29. Uniform random had lower CVaR on A uniform matched arrivals and
Always V2V on B uniform matched arrivals. Greedy used less vehicle energy
alone throughout. Relative to Greedy, the screen had lower mean cost,
CVaR and MEC share in every comparison. Deadline compliance was higher
in 23, tied in five and lower on the two severe bursty SV profiles.

### High-load results across initializations

The table compares independent online learning with the same five
trained agents using the queue screen. Ranges and sample SDs are across
seeds. MEC differences use percentage points. The last column gives the
paired 95% case interval for the change in mean cost.

| Cohort | Cost range | Cost SD | MEC work range | MEC work SD | Cost change and interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1.144 → 0.576 | 0.461 → 0.231 | 28.92 → 19.43 | 12.45 → 8.42 | −1.116 [−1.302, −0.947] |
| B | 1.482 → 0.437 | 0.564 → 0.170 | 28.54 → 16.65 | 11.78 → 6.81 | −1.348 [−1.537, −1.167] |
| C | 1.303 → 0.421 | 0.536 → 0.178 | 29.92 → 18.48 | 12.03 → 7.33 | −1.431 [−1.629, −1.248] |

Each of the 15 high-load seed and cohort pairs improved on both mean
cost and CVaR. Mean cost fell by 6.94% relative to the original policy
and 14.44% relative to Greedy. The high-load mean MEC share fell by
1.46 percentage points relative to the original. Five individual pairs
sent a greater share to MEC. Across all profiles the cost range fell
in 21 of 30 comparisons and the MEC share range fell in 26.
Substantial seed sensitivity remains.

| Training seed | High-load misses before | With screen | Change |
| --- | ---: | ---: | ---: |
| 883494 | 13 | 11 | −2 |
| 517547 | 91 | 20 | −71 |
| 251480 | 19 | 13 | −6 |
| 503907 | 26 | 14 | −12 |
| 757057 | 14 | 11 | −3 |

The screen reduced misses in all five high-load totals, though 71
of the 94 fewer misses came from 517547. One individual seed and
cohort pair had more misses. Out of 43,520 high-load executions, 120
became timely and 26 newly late. High-load 150 ms misses fell from
69 to 47 among 4,270 such tasks. Across all 122,385 task executions,
misses fell from 220 to 124 and 150 ms misses from 97 to 73. Counts
include the repeated inputs across models. The screen redirected 8,844
decisions across 1,780 changed rollouts.

### Energy trade-off

All three high-load comparisons lost the system energy advantage over
Greedy. B and C also lost it against minimum estimated latency. System
energy increased in 12 of the 15 high-load seed and cohort pairs. The
screen used less system energy than all five references on the remaining
27 profile and cohort pairs.

High-load means below use the original [infrastructure energy
model](../src/risk_aware_v2x/models/mec_energy.py). For each seed and
cohort, sum the activity counters over 40 cases, compute the component
joules, divide by the number of timely results, then average the 15
ratios. Query terms include query CPU, reception and transmission.

| Component, mJ per timely result | Online | Screen |
| --- | ---: | ---: |
| Vehicles, all activity | 4.15455 | 4.21168 |
| MEC task CPU | 0.83193 | 0.92406 |
| MEC task uplink reception | 0.40327 | 0.38574 |
| MEC task downlink | 0.19751 | 0.19060 |
| MEC query terms | 0.31763 | 0.31694 |

The largest increase was MEC task CPU energy. Across those 600 runs
MEC executed 583.81 → 562.95 billion cycles, while the cycle-weighted
RMS allocation, `sqrt(sum(cycles_hz2) / sum(cycles))`, rose from
0.786 to 0.845 GHz. The existing dynamic CPU model charges
`kappa * sum(cycles_hz2)`, so less total work can still cost more.
Fallback counts rose from 1,054 to 1,173. This decomposition does not
identify which reroutes caused each change or establish device energy.

## First experiment. Paired sampling in online learning

The [common replay study](common_replay_20261220.md) held the entire
training history fixed. It reduced variability, but sent much more work
to MEC. Here every learner collects its own experience. Only the stream
of random numbers used to sample uniform minibatches changes relative
to the [independent online controls](seed_replication_20261219.md).

The [training code](../experiments/analysis/train_paired_sampling.py)
preserves each seed's original initialization and exploration stream,
the same 500 nominal training scenes, 8,930 insertions, 8,899 optimizer
steps and 16 distinct draws per update. Each agent stores its own
transitions in its own ring of capacity 2,048 and derives its own
congestion limits. All five final online checkpoints enter the analysis.

The sampler uses the first previously drawn seed, 883494. Equal RNG
seeds alone can drift apart when a single slot adds multiple transitions.
For each update the learner draws from its local ring. If the population
sizes differ, the sampler restores its pre-draw random state and advances
it with a discarded sample of the reference size. It takes only the
reference count from the prior training log. This keeps positions
identical for equal sizes, including after ring wraparound. Matching a
physical position does not imply matching task, observation or action.

The [evaluation](../experiments/analysis/evaluate_paired_sampling.py)
keeps the original single prepared QR-DQN + CVaR actor. Each User
Vehicle chooses independently from its eligible SVs and one MEC.
The inference risk weight is 0.25, training risk weight 0.50 and CVaR
level 0.90. Cost v2, reward, weights (0.60, 0.25, 0.15), queue forecast,
EDF, deadline checks, whole-task fallback and observation access stay
fixed. There is no Greedy input, cross-model vote or centralized routing.

### Comparison and acceptance criteria

A and B are the original and fresh validation cohorts with 448 cases
each. C has 80 additional cases, split equally between nominal and
high load. High load raises each user's task rate from 3 to 12 per second
while background MEC use stays at 10%. Exogenous conditions match
across methods and each rollout produces its own queues.

* Compare all five paired models on all 976 cases. Seed 883494 is an
  unchanged control. Reuse its 976 archived outcomes only after verifying
  the final network, target, replay state and all case identities. Run
  the other 3,904 cases again. Give each seed equal weight and reuse
  the five archived fixed references.
* In each cohort, require no increase in nominal mean cost or the mean
  of the five upper-tail episode CVaRs. Require lower range and sample
  SD of the five mean MEC workload shares under high load.
* Retain previous wins over each reference on cost, CVaR and both
  energy measures, plus prior work and timeliness wins against Greedy.
  Check total and 150 ms late counts across all executions. Also check
  mean high-load MEC work and system energy per timely result across
  cohorts. Increases in these four quantities fail the retention check.
* The [analysis](../experiments/analysis/summarize_paired_sampling.py)
  resamples paired cases within profile and cohort 4,000 times with
  RNG seed 20261220. [Intervals](paired_sampling_paired_intervals_20261220.csv)
  condition on these fitted models and one sampling stream. The same
  development cases have informed earlier work. Sampling can change
  subsequent actions, experience and replay-derived thresholds.

### Sampling outcome

All 8,899 update populations happened to agree in this run. An
independent reconstruction using the archived reference ring verified
all 711,920 sampled positions. The correction for differing populations
is covered by tests. Five different replay contents were retained.
Only seed 883494 reproduced the original final network.

| Cohort | Nominal mean cost | Nominal CVaR | High-load MEC work range, pp |
| --- | ---: | ---: | ---: |
| A | 3.50167 → 3.58038 | 5.15627 → 5.34645 | 28.92 → 26.81 |
| B | 3.66367 → 3.69408 | 5.97534 → 5.93427 | 28.54 → 22.26 |
| C | 3.52590 → 3.58403 | 4.71617 → 4.82811 | 29.92 → 22.19 |

The high-load MEC work range and SD fell in each cohort, while the
mean share rose by 8.28 percentage points. The cost range fell in only
one of 30 pairs. Across all profiles, misses fell from 220 to 150,
but high-load 150 ms misses rose from 69 to 76. Nominal mean cost
increased in every cohort. Sampling alone did not reproduce the
stability observed with a common training history.

## A separate practical change to dispatch

After the first 40 nominal and 40 high-load sampler cases suggested
a nominal regression, we started a separate development pilot. It uses
the original five independently trained online agents. It does **not**
use any paired-sampler weights or any common training history.

The existing policy already uses a local EDF forecast for deadlines.
When several routes are timely, the previous choice can add avoidable
work behind the user's own earlier jobs. The
[queue screen](../experiments/analysis/evaluate_queue_screen.py)
reuses that forecast. With at least two unreturned owner tasks, the
user already has several jobs outstanding. We fixed two as the trigger
for the pilot and did not search over thresholds.

1. Compute the existing prepared QR-CVaR choice with the usual deadline,
   congestion and fallback logic. Keep it if fewer than two earlier tasks
   are outstanding, only one route is valid, slack is exhausted or the
   chosen route has no projected CPU stall.
2. Otherwise, among the valid routes retain those with zero predicted
   CPU delay and a predicted result by the remaining deadline. Receipt
   includes slotted upload and CPU service, download and the existing
   conditional query allowance. If none qualify, keep the previous choice.
3. Apply this mask to the same learned scores in both available views.
   Keep the existing QR-CVaR decision rule and tie breaking. The mask
   treats MEC and SVs symmetrically. It neither sorts by estimated latency
   nor observes actual server queues or future channel or task events.

The screen reuses the same network outputs. It can require more local
forecast calculations. No additional inference weights or training are
required. It can exclude a destination on an inaccurate prediction,
and simultaneous users can still choose the same server.

The first 240 cases cover nominal and high load in all three cohorts.
After the first cohort looked promising, the
[extension](../experiments/analysis/extend_queue_screen.py) kept the
same rule for all 736 other cases, including all six SV load profiles
and the additional traffic and channel screens. The combined comparison
includes 4,880 new single-model rollouts. Each case starts from the same
exogenous inputs as the archived control. A local redirect counts a
screen override on the **new** trajectory. Later actions may also change
because the queue evolves differently. With zero redirects the entire
episode must reproduce the archived row.

This is exploratory development using previously examined cases. No
profile, seed or checkpoint is excluded from the final comparison. The
[combined report generator](../experiments/analysis/summarize_queue_screen.py)
applies the same preservation checks to both parts together.

### What the screen preserved

| Cohort | Nominal cost, original → screened | Nominal CVaR | High-load cost | High-load CVaR |
| --- | ---: | ---: | ---: | ---: |
| A | 3.50167 → 3.48761 | 5.15627 → 5.13287 | 17.657 → 16.541 | 24.056 → 22.245 |
| B | 3.66367 → 3.65359 | 5.97534 → 5.96769 | 19.246 → 17.899 | 26.186 → 24.077 |
| C | 3.52590 → 3.50401 | 4.71617 → 4.68049 | 19.208 → 17.778 | 24.557 → 21.943 |

All nominal results remained timely. A's nominal cost change interval
included zero. Nominal MEC share increased slightly in each cohort.
The high-load work improvement therefore should not be extrapolated
to every scenario. The screen failed the system energy checks, even
though it passed the nominal cost, nominal CVaR, high-load dispersion,
mean workload and deadline checks. No change was made to the original
model or acceptance criteria.

**Next decision.** Retain the queue screen for one focused check of
energy eligibility before redirecting work. Test that check first on
the high-load cohorts. Use only locally available estimates and the
existing hardware assumptions. Preserve the same cost, tail, deadline
and workload checks alongside the system energy comparison. Avoid a
search over seeds or validation thresholds.

## Evidence

| Output | Paired sampling | Queue screen, nominal and high load | Queue screen, other profiles |
| --- | --- | --- | --- |
| Individual models | [CSV](paired_sampling_members_20261220.csv) | [CSV](queue_screen_members_20261220.csv) | [CSV](queue_screen_other_members_20261220.csv) |
| Means | [CSV](paired_sampling_means_20261220.csv) | [CSV](queue_screen_means_20261220.csv) | [CSV](queue_screen_other_means_20261220.csv) |
| Seed variation | [CSV](paired_sampling_dispersion_20261220.csv) | [CSV](queue_screen_dispersion_20261220.csv) | [CSV](queue_screen_other_dispersion_20261220.csv) |
| Changed decisions and deadlines | [CSV](paired_sampling_changes_20261220.csv) | [CSV](queue_screen_changes_20261220.csv) | [CSV](queue_screen_other_changes_20261220.csv) |
| Five fixed policies | [CSV](paired_sampling_references_20261220.csv) | [CSV](queue_screen_references_20261220.csv) | [CSV](queue_screen_other_references_20261220.csv) |
| Case intervals | [CSV](paired_sampling_paired_intervals_20261220.csv) | [CSV](queue_screen_paired_intervals_20261220.csv) | Outside interval plan |
| Checks and identities | [Checks](paired_sampling_summary_20261220.json) | [Checks](queue_screen_summary_20261220.json) | [Combined checks](queue_screen_other_summary_20261220.json) |

The paired-sampling tables include all 30 cohort and profile pairs.
Queue screen tables split the same grid into six pilot and 24 further
pairs. The additional summary applies the checks to the entire grid.
In both summaries the retention field `paired` denotes the candidate
compared with the corresponding original online run.

## Reproduce

Use the CPU runtime and the local archives described in the
[common replay report](common_replay_20261220.md). Keep the original
`reports/common-replay-train-v1-20261220` directory for the training
size schedule. Use unused output paths. The first command checks the plan.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -B -m experiments.analysis.train_paired_sampling --output reports/new-sampler --plan-only
.\.venv\Scripts\python.exe -B -m experiments.analysis.train_paired_sampling --output reports/new-sampler
.\.venv\Scripts\python.exe -B -m experiments.analysis.evaluate_paired_sampling --training reports/new-sampler --output reports/new-sampler-cases
.\.venv\Scripts\python.exe -B -m experiments.analysis.summarize_paired_sampling --training reports/new-sampler --source reports/new-sampler-cases --output reports/new-sampler-summary
.\.venv\Scripts\python.exe -B -m unittest test_paired_sampling
```

[Audit records](paired_sampling_summary_20261220.json) include hashes
for the scripts, input and output contracts, sampling records, individual
checkpoints and result tables. [Tests](../tests/test_paired_sampling.py)
cover local experience, unequal populations, synchronization, ring
wraparound, tampering, retention checks and the reported metrics.
Main training and the held-out test split remain closed.

Run the separate queue screen on the original online archive with the
same runtime. The last command reports joint checks and writes only the
additional rows so the two sets of tables are disjoint.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.analysis.evaluate_queue_screen --output reports/new-screen
.\.venv\Scripts\python.exe -B -m experiments.analysis.summarize_queue_screen --source reports/new-screen --output reports/new-screen-summary
.\.venv\Scripts\python.exe -B -m experiments.analysis.extend_queue_screen --output reports/new-other
.\.venv\Scripts\python.exe -B -m experiments.analysis.summarize_queue_screen --source reports/new-screen --remaining reports/new-other --output reports/new-other-summary
.\.venv\Scripts\python.exe -B -m unittest test_queue_screen
```

[Queue screen tests](../tests/test_queue_screen.py) exercise the trigger,
both route types, masking, query allowance, equality at the deadline,
empty alternatives and individual outcomes. To inspect one decision in
the experimental driver, wrap the existing single prepared policy once.
Use the same owner history, queue ledger, seconds and receipt handling
as the original policy.

```python
from experiments.analysis.evaluate_queue_screen import Screened

actor = Screened(prepared_policy)
destination, views = actor.decision(raw_observation, own_history, own_queue, now_s)
```
