# Replicating single-model seed sensitivity with five new training seeds

**Keep the prepared final online policy as the default.** The within-seed
midpoint failed the prespecified checks in all three development cohorts.
Across 30 paired comparisons by cohort and profile it raised mean cost,
mean MEC work share and the range and SD of that share every time.
Both methods still had lower mean cost, upper-tail cost, system energy
per timely result and MEC work than Greedy in all 30 comparisons.
The original three-seed result did not generalize to these five seeds.

## Frozen design

The [training entry point](../experiments/analysis/train_seed_replication.py)
drew five distinct agent seeds in order from the named stream
`replication:training-seeds:v1` of master 20261219. The draws were
883494, 517547, 251480, 503907 and 757057. The [earlier study](seed_stability_20261219.md)
used 11, 29 and 47. Its outcomes stay separate. No learner was selected
by its performance. The experiment varies the agent seed
under the same sequence of nominal training environments. This changes
initial weights, exploration and replay sampling together. Generalization
to independent training traffic remains open.

The training contract was fixed on disk before fitting. Its SHA-256 is
`9c5500bb98e5065ed55fa51a686b25e8ac1271b019cd12f14c87936906bfe06c`.
Each run started from scratch on the original shared projected slack
schedule. Each used 500 episodes, 8,930 transitions and 8,899 updates.
The original QR-DQN training configuration uses a 0.50 risk weight.
Both frozen policies use the same inference risk weight of 0.25 with
upper CVaR at 0.90 and 51 quantiles. The objective weights remain
0.60, 0.25 and 0.15 and reward is negative cost v2.

The [evaluation](../experiments/analysis/evaluate_seed_replication.py)
compares the final online parameters with the [arithmetic midpoint](../src/risk_aware_v2x/agents/temporal_snapshot.py)
of those parameters and the same agent's target from update 8,850.
The midpoint is computed once before inference. Each decision uses one
prepared network with the original replay limits, mask, own history,
local queue forecast and deadline checks. Both policies choose one MEC
or one eligible SV independently on each User Vehicle. MEC supplies
information and handles fallback. The policy has no Greedy input.

### Matching and acceptance

| Cohort | Validation environments | Cases | Learned rollouts |
| --- | --- | ---: | ---: |
| A | Original local wait grid and screens | 448 | 4,480 |
| B | Second local wait grid and screens | 448 | 4,480 |
| C | Interval validation, nominal and high load | 80 | 800 |

A and B each retain ten profiles with 40 cases each and four screens
with 12 each. C retains 40 cases per profile. All validation environments
were used previously. The training seeds are new. Cases share exogenous
conditions across methods and have independent queues per rollout. The
five [fixed reference means](seed_stability_means_20261219.csv) are
hash-checked and reused for these same cases. They cover Greedy (lowest
estimated compute load), Always MEC, Always V2V, minimum estimated latency
and uniform random. `high_load` changes the per-user arrival rate from
3 to 12 tasks/s while background MEC utilization remains 10%.

The [analysis](../experiments/analysis/summarize_seed_replication.py)
uses equal weight for each independently trained seed. Mean episode cost
on nominal is primary. Compute upper 0.90 CVaR of episode costs per seed
and then average. Compare the maximum minus minimum and the sample SD
of the five per-seed estimates. All three cohorts must pass each check.

1. Nominal mean cost and CVaR each stay at or below the corresponding
   final online result.
2. Both the range and SD of high-load MEC workload share decrease.
3. Keep all strict mean advantages of the online policy on these same
   seeds against the five references for cost, CVaR and both energy
   ratios. Keep the corresponding advantages in MEC work and deadline
   compliance against Greedy. Report all deadline counts and regressions.

The [paired intervals](seed_replication_paired_intervals_20261219.csv)
use 4,000 bootstrap draws of five training seeds with replacement
(RNG 20261219). The same indices apply to both policies and all cases
stay fixed. Each draw recomputes the mean and range before subtracting
the online statistic. Percentile intervals are descriptive. Five seeds
give limited support for inference on extremes, especially ranges.
The 30 cohort and profile pairs also share models and environments.

## Results

Arrows run from final online to midpoint. Work is the episode mean
fraction of completed workload served by MEC. Dispersion is measured
across training seeds in percentage points (pp).

| Cohort | Nominal mean cost | Nominal CVaR | High-load work range, pp | High-load work SD, pp |
| --- | ---: | ---: | ---: | ---: |
| A | 3.50167 → 3.52492 | 5.15627 → 5.19698 | 28.92 → 33.40 | 12.45 → 14.96 |
| B | 3.66367 → 3.69540 | 5.97534 → 6.00868 | 28.54 → 32.25 | 11.78 → 13.37 |
| C | 3.52590 → 3.54972 | 4.71617 → 4.79741 | 29.92 → 33.67 | 12.03 → 13.95 |

All nominal tasks were timely. The changes in high-load work range
with descriptive 95% intervals were +4.48 pp [0.09, 8.75] in A,
+3.71 pp [−0.22, 5.26] in B and +3.76 pp [0.69, 6.15] in C.
The midpoint lowered the range of cost in 5/30 comparisons, CVaR in
10/30 and system energy per timely result in 13/30. The
[dispersion table](seed_replication_dispersion_20261219.csv)
reports ranges and sample SDs separately.

### High-load trade-offs

These are descriptive equal averages across A, B and C for high load
only. CVaR averages the separate upper-tail estimates. Energy is modeled
mJ per timely delivery. Each ratio includes energy spent on late tasks,
queries, failed attempts and fallback. System energy includes the existing
matched infrastructure model. Inference energy and elapsed decision time
are excluded from the simulation.

| Policy | Mean cost | CVaR | Timely % | MEC work % | Vehicle | System |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Final online | 18.704 | 24.933 | 99.625 | 41.57 | 4.155 | 5.905 |
| Midpoint | 18.902 | 25.177 | 99.621 | 44.33 | 4.038 | 5.845 |
| Greedy | 20.342 | 26.721 | 98.725 | 55.01 | 3.756 | 5.979 |
| Uniform random | 18.668 | 24.567 | 98.197 | 40.75 | 4.294 | 6.196 |

* In the [method means](seed_replication_means_20261219.csv) the online
  model beat all five references on cost in 28/30 and CVaR in 25/30.
  With the midpoint these counts fell to 27 and 24. Uniform random
  had lower cost in high load on A and B. On C the ordering was
  19.208 online, 19.237 uniform random and 19.404 midpoint.
  B's high-load CVaR also lost its advantage over uniform random
  (26.186 → 26.384 versus 26.379).
* For system energy per timely delivery, the number of wins over all
  five rose from 29 to 30. The exception for online was minimum estimated
  latency on high load in A (5.92906 versus 5.92859 mJ). The midpoint
  lowered vehicle energy per timely delivery in all 30 comparisons.
  Greedy still used less vehicle energy in all 30. Against Greedy both
  learned methods had higher compliance in 23, tied in five and lower
  compliance under severe bursty SV load in A and B. See the
  [reference comparisons](seed_replication_references_20261219.csv).
* Each arm completed 122,385 task executions counting repetitions across
  seeds. Misses changed from 220 to 218 (66 rescued, 64 newly late).
  Among 12,400 tasks due in 150 ms, misses changed from 97 to 95
  (24 rescued, 22 newly late). High-load misses increased from 163 to
  165, with 69 short misses in each arm. At least one action or slot
  changed in 3,799 of 4,880 matched trajectories.
  [Paired counts](seed_replication_changes_20261219.csv) retain all seeds.

### What differed across training runs

| Seed | A high-load MEC % | B high-load MEC % | C high-load MEC % | High-load misses across A, B and C |
| --- | ---: | ---: | ---: | ---: |
| 883494 | 50.05 → 54.28 | 50.84 → 55.72 | 55.18 → 59.35 | 13 → 19 |
| 517547 | 21.13 → 20.89 | 22.30 → 23.47 | 25.27 → 25.68 | 91 → 81 |
| 251480 | 45.71 → 54.22 | 46.98 → 53.40 | 49.93 → 56.49 | 19 → 22 |
| 503907 | 48.11 → 49.85 | 48.63 → 49.58 | 50.87 → 51.96 | 26 → 27 |
| 757057 | 31.85 → 32.62 | 37.19 → 37.94 | 39.46 → 39.43 | 14 → 16 |

The [per-seed results](seed_replication_members_20261219.csv) show why
the averages need qualification. Seed 517547 accounts for 91 of 163
online high-load misses and routes the least work to MEC. The midpoint
reduced its misses by ten while adding twelve across the other four.
The dataset alone cannot establish that the choice of route caused the
difference. In C two midpoint models sent a higher work share to MEC
than Greedy's 55.73%.

**Exploratory follow-up.** After seeing the first cohort, we checked the
same score differences as in the earlier study, with 10,179 eligible
training observations pooled only for offline diagnosis. For each model,
take the mean predicted MEC score minus the best eligible SV score
before the local screens. The range of those five means was 0.20112
at the last target copy, 0.15341 at the final update and 0.16161
at the midpoint. The last 49 updates reduced a pre-existing difference
on these inputs. The earlier hypothesis that they amplify the difference
is seed-dependent. No validation result changed the trained policies.

### Inference check

The [interleaved CPU timing](../experiments/analysis/benchmark_seed_replication.py)
reused 807 common inputs from the earlier calibration trajectories.
Each policy was timed individually with 32 warm-up inputs per seed,
five passes and shuffle seed 20261218. Over the 636 high-load inputs,
at least one of the five seeds disagreed on MEC versus SV in 407
cases online and 441 at the midpoint. The corresponding counts on
171 nominal inputs were 61 and 61. No prediction was shared at inference.

Across 40,350 [timed calls](seed_replication_clock_20261219.json), the
high-load mean changed from 1.309 to 1.303 ms, median from 1.091 to 1.089 ms
and P95 from 2.665 to 2.647 ms. One online call and two midpoint calls
on high load exceeded 10 ms. The two versions had similar times within
this run. Both ran slower than the previous session's roughly 0.37 ms
mean. Host conditions were uncontrolled across sessions. These data do
not establish deployed device latency or inference energy.

### Next decision

Keep the existing single-network actor. Retain the midpoint results as
a failed replication. For a subsequent development check, separate
initialization from training data variability by holding the stream of
training transitions and update order fixed across initializations.
A common replay experiment can diagnose variation under equal experience.
A separate online study would still be needed to evaluate any training
change. Do not select or drop training seeds by validation performance.

## Reproduce

From the repository root, use the same CPU runtime and an unused output
path for each command. The original training and validation archives
must be available under `reports/` as in the
[earlier replication guide](seed_stability_20261219.md), together with
`seed-stability-confirm-v1-20261219`. The first command only prints the
protocol. The second runs the five development fits.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -B -m experiments.analysis.train_seed_replication --output reports/new-training --plan-only
.\.venv\Scripts\python.exe -B -m experiments.analysis.train_seed_replication --output reports/new-training
.\.venv\Scripts\python.exe -B -m experiments.analysis.evaluate_seed_replication --training reports/new-training --output reports/new-pairs
.\.venv\Scripts\python.exe -B -m experiments.analysis.summarize_seed_replication --training reports/new-training --source reports/new-pairs --output reports/new-summary
.\.venv\Scripts\python.exe -B -m experiments.analysis.benchmark_seed_replication --training reports/new-training --output reports/new-clock.json
.\.venv\Scripts\python.exe -B -m unittest test_seed_replication test_seed_stability
```

The [summary and model fingerprints](seed_replication_summary_20261219.json)
link the runs to their archives. The [tests](../tests/test_seed_replication.py)
check the design, fixed budgets, paired outcomes, bootstrap and report
arithmetic. All 273 targeted tests passed. A separate reconstruction
verified cost, CVaR, MEC work, compliance and both energy ratios from raw
outcomes for all 300 member rows. It also checked the ranges and sample
SDs in all 780 dispersion rows. All fitting here is development only.
Main Colab training and the held-out split remain closed.
