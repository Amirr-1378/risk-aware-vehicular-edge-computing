# Frozen SV self-load return calibration

The replay uses the 400 validation cases and the twelve 500-episode
checkpoints from the original frozen evaluation. It treats each of the
ten profiles equally in the design with 40 cases per profile. All model
seeds and both observation modes remain in the grid. The five fixed-policy
results are carried forward from the original evaluation. The new artifacts
contain learned-policy replay telemetry.

All 4,800 learned rollouts matched their archived outputs. The replay
stored 112,140 decisions. The new stress profiles show a larger
underestimation of remaining return at the first decisions than nominal.
Across the full episode, the proposed model slightly underestimates in
severe bursts and overestimates on average in the other three stress
profiles. The grouping by decision timing affects the sign of mean error.

## Results

The table gives equal averages across seeds 11, 29 and 47 for own-context
QR-CVaR. Cost quantities are dimensionless model costs. A positive signed
gap means that the cost was underestimated. The first-decision sample
contains 360 decisions in each profile. The full sample contains 2,181
in each profile except high user arrivals, which has 8,406.

| Profile | First mean prediction | First realized mean | First signed gap | First q90 coverage | All-decision signed gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 1.098 | 1.345 | +0.247 | 70.83% | -0.171 |
| High user arrivals | 1.092 | 7.467 | +6.375 | 0.00% | +3.377 |
| Fast servers | 1.090 | 1.372 | +0.282 | 69.72% | -0.129 |
| Harsh channel | 1.070 | 1.367 | +0.297 | 67.22% | -0.141 |
| Bursty SV load, moderate | 1.099 | 1.444 | +0.345 | 65.56% | -0.100 |
| Bursty SV load, severe | 1.102 | 1.599 | +0.497 | 57.50% | +0.018 |
| Busy-start SV load, moderate | 1.099 | 1.452 | +0.353 | 63.06% | -0.129 |
| Busy-start SV load, severe | 1.102 | 1.521 | +0.419 | 59.17% | -0.105 |
| Constant SV load, matched moderate | 1.100 | 1.435 | +0.335 | 66.39% | -0.111 |
| Constant SV load, matched severe | 1.103 | 1.515 | +0.412 | 62.22% | -0.059 |

Across each of the four stress profiles, all twelve model-level mean
errors show underestimation at first decisions. The proposed model's
first-decision underestimation increases relative to nominal in all
three seeds under each stress profile. First-decision errors increase by
0.249 in severe bursts and 0.172 in severe busy start. Relative to the
constant controls matched in expected load, the first-decision increase
is 0.085 for severe bursts and 0.010 for moderate bursts. Severe bursts
increase the error in all three seeds against the matched control.
The moderate contrast has mixed signs by seed. These are paired
descriptive effects on the validation cohort.

Every first decision for the proposed model in these profiles uses a
snapshot at most 20 ms old. Within the first 300 ms, restricting the
comparison to such snapshots still gives early underestimation of 0.600
under severe bursts and 0.619 under severe busy start, against 0.350 in
nominal. The empirical q90 covers 53.10% and 46.90% of these early,
fresh-snapshot realized returns, respectively. Snapshot staleness alone
cannot account for this pattern. In the high user-arrival profile the
gap is much larger. That profile raises user arrivals from 3 to 12
tasks/s per user and retains 10% MEC background load.

The next learning experiment to consider is a matched comparison of
nominal-only and mixed nominal/SV-stress training with the current
observations and equal budgets. Early shortfalls with fresh snapshots
motivate testing training exposure first. The replay evaluates realized
cost for executed destinations. A history-based observation ablation
can test a separate hypothesis if the training comparison leaves a
stress-specific gap. This replay trained zero models and accessed zero
held-out test cases.

## What is compared

Each user action first comes from its frozen actor with epsilon zero.
The audit then captures the 51 cost quantile outputs for every valid
destination on the same encoded observation and checks that the original
masked scorer recovers the action. It records received SV CPU availability
in Hz, queued work in CPU cycles, and snapshot and record ages in seconds.
The audit gathers realized slot costs through the adapter's closed
individual decision intervals. The realized target is the chosen user's
cost from its dispatch slot through full drain, with per-slot discount
one. The decision-interval cost and the remaining episode return are
both available for each decision. Before the owner's first action,
prefix costs are accounted for separately.

The complete original learned rollout is compared by canonical hash.
This covers decision timing and destination, task completion and
interruption details, latency and energy ledgers, terminal proof, and
episode metrics. Each case must also match the original exogenous
scenario, channel and SV-load identities. Five original performance
metrics remain available in the prior report, including vehicle energy
per on-time result and MEC CPU workload share.
[Original frozen results](sv_load_frozen_results_20261210.md)

The calibration report gives signed underestimation (realized minus
predicted mean), mean absolute error, mean native-head pinball loss,
and empirical 90% quantile coverage for executed actions. The coverage
threshold is the empirical quantile from the same distribution used by
the CVaR scorer. Statistics are retained by model seed and profile,
first decision, initial 300 ms, route, and cache freshness at 20 ms.
Bursty profiles are paired with both nominal and their mean-matched
constant controls. Busy-start profiles are paired with nominal.
Each paired shift weights the 40 matched cases equally.

These are on-policy realized returns. Different policies and profiles
can change queues, so observed errors are conditional on their behavior.
Unselected actions have predicted quantiles only. Predicted CVaR here
describes individual return at a decision. The original paper-facing
CVaR metric describes the distribution of aggregate episode costs.

## Reproduction

Run the diagnostic from the repository using the original archive and
verified checkpoint view. The runner writes its source and runtime
identity, immutable per-case files and the completion summary in a
separate directory. The analyzer verifies both sets of case hashes
before aggregating the calibration results.

| Verified artifact | SHA256 |
| --- | --- |
| Replay source | `dc9edeadfd089ecf06e704484b70e9a91f5397218f4b9a55b543c8c2df8b7340` |
| Replay contract | `3a310f181cbed3bdb7095b3f460bf0183f67f75512b870c144917b176d0f3024` |
| Replay summary | `6224b908983e64f6925460290b2a27b23fb3c9237f04e6ccd5c310d42745f8eb` |
| Calibration report | `ebd57aaf86097f6b59421c8eac2421e3551019145f1c9a64ef1e8fc60aacd569` |

The calibration report retains 840 model/profile/stratum rows.
The full test suite completed with 719 passes and one skip.

```powershell
$env:PYTHONPATH = 'src;.'
.\.venv\Scripts\python.exe -m experiments.run_sv_load_return_audit --archive reports/sv-load-frozen-development-v1-20261210 --checkpoint-root reports/colab-own-context-results-bc5c7ff-20261206/read-only-collection-view --output reports/sv-load-return-audit-v1-20261210 --workers 6
.\.venv\Scripts\python.exe -m experiments.analysis.sv_load_return_calibration --archive reports/sv-load-frozen-development-v1-20261210 --replay reports/sv-load-return-audit-v1-20261210
```

[Replay runner](../experiments/run_sv_load_return_audit.py) ·
[Calibration analyzer](../experiments/analysis/sv_load_return_calibration.py) ·
[Protocol](sv_load_frozen_evaluation_20261210.md)
