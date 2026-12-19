# Reusing work inside one QR-DQN + CVaR decision

The [prepared CPU policy](../src/risk_aware_v2x/agents/prepared_local_wait.py)
is an opt-in implementation of the same single-network `local_wait` rule.
This study compares it with [the first optimization](fast_wait_20261219.md)
and the [original](fresh_wait_20261218.md) on matched development inputs.
No new training, checkpoint selection or held-out evaluation occurred.

## What changed

Profiling the first fast actor on 636 high-load decisions showed 4,966
action-mask checks and 2,324 per-action service estimates. The encoder,
slot screen and local queue forecast repeatedly looked up the same inputs.

1. Prepare upload, compute, download and cached wait estimates from the
   received observation once per eligible action. Use continuous times
   for the slack feature. Round upload and compute separately for the
   two slot-based screens. Keep the distinction between cached free CPU
   and the service rate implied by a busy MEC's reported work and wait.
2. Pack each decision's features into float32 rows in one conversion.
   Retain one-row matrix operations for each eligible SV. For pooling,
   zero or one eligible SV needs no summation and two need one addition.
   Larger sets keep the original padded, sorted reduction.
3. When a congestion comparison is required, reuse the unchanged features.
   Update only the four affected MEC coordinates, its projected slack and
   the two own-history entries in the temporary comparison input.
   The queue, observation and actual scores stay intact.

The caller supplies the same per-user ledger and history as before.
Create a single snapshot per frozen model and reuse it across decisions.
Temporary service estimates and predictions expire at the end of each call.

```python
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy

policy = PreparedLocalWaitPolicy(frozen_actor)
destination = policy.act(raw, history, queue, now_s)
```

Weights, float32 precision, eligibility, the 51-quantile mean and upper
CVaR mixture, independent destination choice, deadline screens, local EDF
forecast, MEC fallback, cost v2 and reward remain unchanged. There is no
cross-user batching or prediction sharing.

## Parity

The [replay check](../experiments/analysis/verify_prepared_wait.py)
compares both the final choice and the actual and optional congestion
views against the first fast actor for each live observation. Every
eligible quantile and the entire score vector must compare equal without
tolerance. Each dispatch is also checked against the archived task, slot
and action digest. Both cohorts must match the archived episode metrics,
infrastructure activity, deadline, wait and fallback records. The fresh
cohort additionally requires full record equality. The complete trajectory
and prediction count inventory must match the previous study's digest.

All 2,688 rollouts matched, including every one of 62,484 destinations
and dispatch slots (30,783 earlier and 31,701 fresh). The check covers
two 448-case cohorts, each with ten 40-case profiles and four 12-case
screens. All 12,314,868 eligible quantiles and 241,468 scores agreed,
including 1,282 extra congestion views. There were no dropped seeds or
cases. This evidence is specific to the tested inputs and CPU runtime.

The [fresh simulation endpoints](fresh_wait_means_20261218.csv) therefore
remain unchanged. Under high load, average cost was 18.626 versus
20.819 for Greedy, CVaR was 25.225 versus 27.304, timely delivery was
99.597% versus 98.791% and MEC work was 38.36% versus 54.06%. The
three models missed 16, 11 and 9 of 2,978 tasks, including 7, 5 and 7
of 284 short tasks (150 ms). Greedy missed 36, including 15 short
tasks. High load raises user arrivals from 3 to 12 tasks/s per user
and retains 10% MEC background load.

## Paired timing

The [benchmark](../experiments/analysis/benchmark_prepared_wait.py) runs
two separate clocks. The **views** clock includes raw feature encoding
and all required network calls through risk scores. The **decision** clock
also includes the deadline and queue checks through the final destination.
Only the latter enters the supplementary energy calculation. The two
durations overlap and must never be added.

Each implementation received the same 807 earlier observations (171 nominal
and 636 high load) with prepared user histories. Each clock used shuffled
orders with seed 20261218, 32 warm-up calls per entry, five measured passes,
one deterministic PyTorch CPU thread, inference mode and no prediction
caching. Timing excludes model construction, ledger updates, simulator
work and output verification. Each standalone call was checked against the
original after timing. The five fixed policies participated in the decision
clock. All three learned versions used seeds 11, 29 and 47 independently.

Mean and P95 wall times are in milliseconds. Each version had 9,540
high-load calls and 2,565 nominal calls per clock. The pooled rows weight
individual calls equally. Reductions compare the prepared implementation
with the first fast version on these same inputs.

| Clock | Inputs | Original mean | First fast mean | Prepared mean | Mean reduction | First fast P95 | Prepared P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision | High load | 1.1695 | 0.5572 | 0.3938 | 29.32% | 0.9312 | 0.5945 |
| Decision | Nominal | 1.0432 | 0.5395 | 0.3936 | 27.04% | 0.6234 | 0.4617 |
| Decision | Pooled | 1.1427 | 0.5534 | 0.3938 | 28.85% | 0.9208 | 0.5848 |
| Views | High load | 1.1254 | 0.5069 | 0.3703 | 26.95% | 0.8925 | 0.5778 |
| Views | Nominal | 1.0137 | 0.4982 | 0.3814 | 23.44% | 0.5966 | 0.4734 |
| Views | Pooled | 1.1017 | 0.5050 | 0.3726 | 26.21% | 0.8737 | 0.5653 |

The two clocks covered 56,490 decisions and 36,315 sets of views.
High-load mean decision time fell by 29.25%, 29.48% and 29.24% for
seeds 11, 29 and 47. High-load P95 fell by 36.16% and P99 went from
1.0848 to 0.7604 ms. Relative to the original, the prepared version
ran 2.97× faster under high load and 2.90× faster overall. Greedy still
averaged only 0.0136 ms under high load. Across both profiles, two
first-fast calls exceeded 10 ms and no prepared call did. The longest
prepared decision took 7.8567 ms. The sample maximum gives no real-time
guarantee.

These are warm wall times on an Intel Core i5-8365U, Windows, Python
3.12.16 and PyTorch 2.14.1+cpu. Matched comparisons use the new run of
each method. Other system loads and hardware can change the measurements.
Only nominal and high-load inputs were timed. The behavioral check covers
all 14 profiles.

## Supplementary energy sensitivity

Apply the [previous fixed-path formulas](fresh_wait_20261218.md#supplementary-fixed-path-sensitivity)
to the fresh trajectories, using each method's own pooled decision timings
and averaging the three learned seeds after the calculation. The common
incremental power assumption is 0, 0.1, 1 or 5 W. Each task incurs the
mean decision duration times assumed power, including late and fallback
tasks. Apply median or P95 delay once, keeping the schedule fixed.
This calculation omits rescheduling and feedback into queues or the cache.

At 1 W with median delay, estimated system energy per timely result
was as follows, in mJ. The grid weights each of the ten main profiles
equally.

| Inputs | Original | First fast | Prepared | Greedy |
| --- | ---: | ---: | ---: | ---: |
| High load | 7.161 | 6.570 | 6.409 | 6.056 |
| Nominal | 7.176 | 6.587 | 6.427 | 6.908 |
| Grid | 7.177 | 6.587 | 6.428 | 6.808 |

High-load excess over Greedy declined from 0.5135 to 0.3531 mJ per
timely result (31.2% smaller gap). The prepared estimate is still 5.83%
higher than Greedy. The common incremental power at which they break
even rose from 52.0 to 73.8 mW. The prepared policy retained lower
system energy in the other 13 profiles. Vehicle-only energy still
favored Greedy in all 14. The prepared policy had lower mean cost and
CVaR than Greedy in all 14 under both delay assumptions at 1 W.

These are projections. Target-device measurements are deferred.
Prioritize reducing the time spent producing the views if optimizing
further. Keep the same equality checks and the separate high-load report.

## Audit and reproduction

* [Trajectory checks](prepared_wait_parity_20261219.csv) and [fingerprints](prepared_wait_summary_20261219.json)
* [Timing results](prepared_wait_clock_20261219.csv) and [paired comparisons](prepared_wait_speedups_20261219.csv)
* [Sensitivity](prepared_wait_sensitivity_20261219.csv) and [crossovers](prepared_wait_crossovers_20261219.csv)
* [Regression tests](../tests/test_prepared_local_wait.py) and [analysis](../experiments/analysis/summarize_prepared_wait.py)

All 256 targeted tests passed. Independent calculations checked the
timing summaries, speedups, crossover points and 896 profile-level
sensitivity rows. Keep LF script bytes, the original CPU runtime and the
`shared-slack-development-v1-20261217`, `local-wait-v1-20261218` and
`fresh-wait-v1-20261218` archives under `reports/`. Run commands in order
with unused output directories. Timing-dependent results vary.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -B -m unittest test_prepared_local_wait test_fast_local_wait test_local_queue test_slot_deadline
.\.venv\Scripts\python.exe -B -m experiments.analysis.verify_prepared_wait --output reports/new-prepared-parity --workers 4
.\.venv\Scripts\python.exe -B -m experiments.analysis.benchmark_prepared_wait --parity reports/new-prepared-parity --output reports/new-prepared-clock
.\.venv\Scripts\python.exe -B -m experiments.analysis.summarize_prepared_wait --parity reports/new-prepared-parity --timing reports/new-prepared-clock --output reports/new-prepared-summary
```
