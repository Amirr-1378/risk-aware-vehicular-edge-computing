# Fresh validation and the cost of a vehicle's decision

**Development recommendation.** Carry the single-network policy
`local_wait` forward for runtime optimization and keep the three-member
`trio_wait` as a separate comparison. The trio won on nominal cost in the
simulator. Applying the measured median decision times to those same
outcomes reversed the difference by a small amount. The trio also took
about 2.9 times as long on average and still has a useful deadline and
MEC unloading advantage under high demand. We did not change the default
policy, training, observations, weights, cost v2 or the reward.

This is fresh development validation of frozen models. No final training
or held-out test access occurred. All five references were rerun, including
Greedy using the lowest estimated post-assignment compute load.

## Simulator results before decision overhead

The 5,376 simulations completed all 126,804 task executions. An independent
arithmetic check reconstructed cost, tail, energy and compliance per member
and 1,120 projected endpoints. All 170 targeted tests passed. Both forecast
policies met **eight of nine** earlier checks. The exception was upper-tail
cost on one screen. Full tables include all seeds and all profiles.

Energy is in mJ per timely delivery. Timely and MEC work are percentages.
The grid row is an equal average of 10 profiles. Single-network entries
average the three separate models. The trio makes one decision per task.

| Demand | Policy | Cost | CVaR | Timely | MEC work | Vehicle | System |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | Prior slot rule | 3.659 | 6.016 | 99.912 | 11.38 | 4.908 | 6.020 |
| Nominal | Single | 3.640 | 5.907 | 100 | 12.50 | 4.873 | 6.033 |
| Nominal | Trio | 3.591 | 5.810 | 100 | 8.28 | 5.021 | 6.001 |
| Nominal | Greedy | 4.900 | 7.364 | 99.736 | 86.30 | 2.537 | 6.894 |
| High load | Prior slot rule | 18.803 | 25.268 | 99.328 | 37.94 | 4.383 | 6.030 |
| High load | Single | 18.626 | 25.225 | 99.597 | 38.36 | 4.355 | 6.014 |
| High load | Trio | 18.677 | 25.486 | 99.731 | 35.58 | 4.445 | 6.030 |
| High load | Greedy | 20.819 | 27.304 | 98.791 | 54.06 | 3.877 | 6.042 |
| Grid | Prior slot rule | 5.340 | 8.144 | 99.792 | 16.67 | 4.740 | 6.023 |
| Grid | Single | 5.305 | 8.062 | 99.894 | 17.81 | 4.705 | 6.033 |
| Grid | Trio | 5.279 | 8.048 | 99.907 | 13.68 | 4.840 | 6.001 |
| Grid | Greedy | 6.524 | 9.431 | 99.588 | 83.39 | 2.643 | 6.794 |

* Both forecast policies beat all five references on mean cost and
  matched system energy in all 14 profiles, and on CVaR in 13. On
  `uniform_matched_arrivals`, always V2V achieved CVaR 4.33182 versus
  4.33303 for the single and 4.36831 for the trio. This 12-case tail
  has only 1.2 episodes of probability mass. Always V2V missed two
  deadlines there. Both forecast policies missed none.
* Across the ten profiles the single averaged 17 misses per 9,791 tasks,
  the trio had 13 and Greedy had 58. All four screens had zero misses
  for both forecast policies. In high load the single had 16, 11 and 9
  misses for seeds 11, 29 and 47. The trio missed 8 of 2,978 and Greedy
  missed 36. Among 284 short tasks (150 ms) the single missed 7, 5 and 7,
  the trio missed 4 and Greedy missed 15. The single reduced high-load
  mean final-attempt wait from 46.71 to 45.26 ms versus the previous
  slot rule. The trio averaged 48.80 ms. Single-model MEC work still
  ranged from 32.58% to 47.81%. New traffic draws do not resolve
  sensitivity to training seeds.
* Nominal paired episode cost differences (candidate minus comparator)
  for single versus Greedy and trio versus Greedy were −1.260
  [−1.396, −1.134] and −1.309 [−1.450, −1.175]. Trio minus single was
  −0.049 [−0.092, −0.009] at nominal demand and +0.051 [−0.176, +0.284]
  at high load. The latter interval spans zero.
* Vehicle energy alone was higher than Greedy in all profiles. The
  high-load system advantage was small, 0.47% for the single and 0.20%
  for the trio. On the [earlier cases](local_wait_20261218.md) the trio
  consumed 0.84% more system energy than Greedy. The sign changed across
  cohorts even before adding decision energy.

## Timing and practical trade-offs

| Method | Mean ms | Median ms | P95 ms | Max ms |
| --- | ---: | ---: | ---: | ---: |
| Single, seed 11 | 1.165 | 1.044 | 2.067 | 4.099 |
| Single, seed 29 | 1.166 | 1.046 | 2.063 | 4.053 |
| Single, seed 47 | 1.154 | 1.046 | 2.068 | 4.093 |
| Trio | 3.374 | 3.057 | 6.097 | 8.194 |
| Greedy | 0.01349 | 0.0133 | 0.0173 | 0.115 |

None of the 48,420 timed calls exceeded 10 ms in this run. Under the
additive calculation below, even the P95 delay left deadline counts
unchanged for both forecast policies. This does not certify real-time
execution on a vehicle.

| Demand | Policy | Original cost | With median time only | With median time and 1 W | System mJ at 1 W |
| --- | --- | ---: | ---: | ---: | ---: |
| Nominal | Single | 3.640 | 3.669 | 3.724 | 7.195 |
| Nominal | Trio | 3.591 | 3.676 | 3.836 | 9.376 |
| Nominal | Greedy | 4.900 | 4.900 | 4.901 | 6.907 |
| High load | Single | 18.626 | 18.742 | 18.958 | 7.181 |
| High load | Trio | 18.677 | 19.015 | 19.643 | 9.414 |
| High load | Greedy | 20.819 | 20.820 | 20.823 | 6.056 |

With median time and **hypothetical** 1 W, both methods retained lower
cost and CVaR than Greedy in all 14 profiles, but neither retained lower
system energy in any profile. The single retained lower cost than every
reference in 13 profiles, the trio in seven. At 5 W the trio also lost
its high-load cost advantage over Greedy. No power level here is a
measured hardware operating point.

| Equal-power crossover vs Greedy | Single | Trio |
| --- | ---: | ---: |
| Nominal system energy | 0.750 W | 0.266 W |
| High-load system energy | 0.0244 W | 0.00356 W |
| Nominal mean cost | 22.65 W | 7.70 W |
| High-load mean cost | 9.73 W | 2.89 W |

These thresholds use the median delay and the observed mean decision
duration for energy. Above each threshold the corresponding advantage
disappears under the assumed model. The tiny energy margins at high load
do not support a reliable energy superiority claim. The first practical
follow-up is to reduce single-model inference work, check action parity
on preserved inputs and measure incremental energy and scheduling on
target hardware before changing the algorithm or retraining.

## Protocol

The [validation runner](../experiments/analysis/evaluate_fresh_wait.py)
uses the same 10 profiles with 40 cases each and four 12-case screens as
the [earlier comparison](local_wait_20261218.md). All validation draws
are fresh under master seed 20261218 and namespace
`local-wait-fresh-validation-v1`. Within each of the three scenario
families, corresponding indices reuse exogenous seeds across profiles.
This gives 448 profile/case combinations and 64 distinct seed tuples.
The ten profiles share 40 tuples. The blockage pair and the arrival pair
each share 12. Do not treat 448 as an independent sample size. We checked
against the previous grid, screens and the underlying training and
validation seed lists without requesting any held-out seeds.

* Every case ran with identical initial tasks, mobility, external SV load
  and channel draws for all policies. Each policy created its own queues,
  congestion, retries and final deliveries. The runner verified task IDs,
  deadlines, energy budgets and full drain. In high load, user arrivals
  rise from 3 to 12 per second per vehicle. MEC background stays at 10%.
* Each case ran 12 times. The control `slot_deadline` and the forecast
  policy `local_wait` each ran with frozen models 11, 29 and 47. The
  equal-score ensemble `trio_wait` used all three on the vehicle.
  Greedy (lowest compute load), always MEC, always V2V, minimum estimated
  latency and uniform random each ran once. No reference chose a learned
  action. No seed or unfavorable profile was dropped.
* Nominal mean episode total cost remains primary. Tail cost is the upper
  CVaR at 0.90 of episode totals with fractional boundary mass. Each energy
  ratio includes all query, failed-attempt and fallback energy divided by
  on-time deliveries in the profile. The [matched infrastructure
  model](mec_energy_20261218.md) supplements vehicle energy. Group means
  give equal weight to profiles after averaging member-level metrics.
  Aggregate counts per run sum profile counts after averaging members.
  The trio counts as one policy. The earlier archive is preserved.
* The [analysis](../experiments/analysis/summarize_fresh_wait.py) reports
  95% percentile bootstrap intervals for differences in episode cost as
  exploratory diagnostics. It resamples paired episode indices within
  each profile 4,000 times using seed 20261218 after averaging members
  within each case. Intervals condition on these trained models, with
  no adjustment for multiple comparisons. They cannot establish variation
  across training runs.

## How to interpret decision overhead

The [clock benchmark](../experiments/analysis/benchmark_local_wait.py)
ran separately after the parallel validation jobs. It used the local
Intel Core i5-8365U, one PyTorch CPU thread, inference mode, one vehicle
at a time and no prediction caching. Calibration used earlier validation
inputs only. We reproduced the first three nominal and high-load cases
for each single-model forecast policy. We checked its decisions, metrics
and infrastructure activity against archived results before timing.

Each method saw all 807 saved observations including prepared local
history. We randomized method and input order with a fixed seed, warmed
each method on 32 calls and timed five passes (4,035 calls per method,
48,420 total). The timed interval includes observation encoding where
applicable, network views, feasibility checks and final selection.
It excludes model loading, creation of the raw observation, maintenance
of the owner ledger and simulator work. Tails include OS scheduling
noise. These are warm laptop wall times. No vehicle power meter or
on-board accelerator measurement was available.

### Supplementary fixed-path sensitivity

The unmodified simulator estimates above remain the official development
endpoints. A separate calculation uses each method's own pooled timing.
For the three single networks we apply their individual timings before
averaging. Let $d$ be either the median or the 95th percentile of
dispatch duration in seconds, $m$ its mean, and $P$ a common hypothetical
incremental active power in watts. For each task charge $Pm$ joules and
assign $d$ seconds of extra delay once, including fallback tasks. At
zero watts the delay remains. The unchanged cost formula gives

$$
\Delta C_i = 0.60 \frac{d}{D_i} + 0.25 \frac{Pm}{E_{i,\mathrm{budget}}}.
$$

Add the increments per episode before recomputing CVaR. A task stays
timely if its original deadline margin is at least $d$. For $N$ tasks
and $K_d$ timely results the adjusted energy ratio is
$(E + NPm)/K_d$. Undefined ratios stay empty. Given fixed delay, mean cost
and each energy ratio are affine in $P$. The crossover table solves for
nonnegative roots of the candidate minus comparator difference. A negative
difference favors the candidate. A blank root requires checking the
intercept and slope.

Power levels 0, 0.1, 1 and 5 W are sensitivity assumptions. The comparison
charges the reference policies too. Reported crossings assume equal
incremental power across methods. True hardware may use different active
powers. Applying a constant percentile is a stress calculation. Dispatches
stay fixed, with no simulation of slot shifts, overlap, new queues, cache
expiry, radio schedules or additional energy reserve checks. The simulated
slot length is 10 ms. Finishing within one slot alone does not guarantee
that inference fits the existing transmission schedule.

## Evidence and reproduction

* [Policy means](fresh_wait_means_20261218.csv) and [every model and reference](fresh_wait_members_20261218.csv)
* [Paired cost differences](fresh_wait_paired_cost_20261218.csv) and [CPU timings](fresh_wait_clock_20261218.csv)
* [Fixed-path sensitivity](fresh_wait_sensitivity_20261218.csv) and [power crossovers](fresh_wait_crossovers_20261218.csv)
* [Checks and table hashes](fresh_wait_summary_20261218.json) and [targeted tests](../tests/test_fresh_wait.py)

The runner uses the original `shared-slack-development-v1-20261217`
training inventory under `reports/`. The clock script additionally
requires `local-wait-v1-20261218` from the [prior validation](local_wait_20261218.md).
Keep the same CPU/runtime, LF script bytes and fresh output directories.
Run the benchmark after the parallel jobs finish. Repeated wall timings
and their dependent estimates will vary. Neither the decision rules nor
the physical simulation use those timings.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -B -m unittest test_fresh_wait test_local_queue test_slot_deadline test_mec_energy
.\.venv\Scripts\python.exe -B -m experiments.analysis.evaluate_fresh_wait --output reports/new-fresh-eval --workers 4
.\.venv\Scripts\python.exe -B -m experiments.analysis.benchmark_local_wait --output reports/new-fresh-clock
.\.venv\Scripts\python.exe -B -m experiments.analysis.summarize_fresh_wait --source reports/new-fresh-eval --timing reports/new-fresh-clock --output reports/new-fresh-summary
```
