# Mean and CVaR contributions to MEC selection

This read-only analysis uses the six verified validation summaries from the
paired SV-load training study. The linked calibration telemetry ranks the same
valid actions on each recorded observation under two scores. The deployed
selector minimizes the equal-weight average of predicted mean cost and upper
CVaR at 0.9. The diagnostic recomputes the destination preference using
predicted mean alone on those same quantiles and masks. No policy executes the
diagnostic choice.

The supplied summary hashes match the six values pinned by the Drive verifier.
In every model/profile and decision subgroup, the direct-MEC count is the
mean-only MEC count plus changes to MEC minus changes away from MEC. The
all-decision rates also reconcile with direct MEC in the route diagnostic.
[Study results](sv_load_training_mixture_results.md) ·
[Verified route diagnostic](sv_load_training_routing_diagnostic.md)

## SV stress result

The table gives equal averages over the four SV stress profiles and three
seeds. The denominator for each row rate includes all recorded decisions in
the model/profile. A change to or away from MEC requires a valid V2V choice.

| Arm | Mean-only MEC (%) | V2V to MEC (%) | MEC to V2V (%) | QR-CVaR MEC (%) |
| --- | ---: | ---: | ---: | ---: |
| nominal_only | 7.061 | 1.100 | 0.424 | 7.737 |
| nominal_sv_mixture | 11.279 | 33.929 | 0.436 | 44.773 |

Direct MEC rises 37.04 percentage points. The difference in the
mean-only rate is 4.22 points. The remaining
32.82 points (88.6% of the observed
difference) arise from the change in net ranking switches under the CVaR
term. The rate of direct MEC selections with no valid SV falls by 0.17
points. Seed 47 has the largest switch rate from V2V to MEC in the mixed
arm at 67.57%, alongside 15.78% MEC in mean-only rescoring.

A similar pattern appears in early decisions using fresh snapshots. The
first-owner subgroup has 1,440 decisions per arm on stress. The early
fresh subgroup has 1,032 per arm and requires dispatch before 300 ms with
a snapshot at most 20 ms old.

| Subgroup | Arm | Mean-only MEC (%) | V2V to MEC (%) | MEC to V2V (%) | QR-CVaR MEC (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| first_owner_decisions | nominal_only | 6.667 | 0.764 | 0.069 | 7.361 |
| first_owner_decisions | nominal_sv_mixture | 9.583 | 30.486 | 0.347 | 39.722 |
| early_fresh_decisions | nominal_only | 7.074 | 0.291 | 0.097 | 7.267 |
| early_fresh_decisions | nominal_sv_mixture | 10.078 | 28.585 | 0.388 | 38.275 |

This is an arithmetic explanation of recorded rankings conditional on
each policy's own observations. Executing a different choice could change
queues, later observations and returns. These results leave the performance
of a mean-only policy and the realized costs of rejected destinations
unmeasured. The analysis changes no training, model, observation or deployed
action score and runs zero episodes.

## Verified margin check

The [read-only margin analyzer](../notebooks/analyze_sv_load_score_margins.py)
uses the original six pinned reports and reconstructs the recorded
mean and CVaR rankings from their quantiles. For a switch to MEC, it
measures the deployed score advantage over the best valid V2V under
the deployed score. It also compares MEC with the V2V destination
displaced by the switch. Those two V2V candidates can differ. The
decomposition for the displaced candidate reports the increase in
predicted mean cost and the decrease in predicted upper CVaR.

The analyzer reports decision counts, the empirical 10th percentile,
median and 90th percentile, and switch counts with a margin below
0.01 or 0.05 in cost-score units. The overall stress distributions
pool switches descriptively by arm and also retain every seed/profile
and first-decision and early-fresh strata. Reverse switches are retained.
Seven focused tests and a check of 2,790 archived decisions from the
earlier frozen replay passed. The returned Colab analysis covers all
2,400 validation rollouts and 56,070 decisions. All 180 model/profile/
subgroup switch counts and stress totals match the verified validation
summaries. The analysis file SHA256 is
`3ade0db369c43587a5a62c1e6380e9bcc9fa95aa3ad04215870c8cf91ab0c699`.

For CVaR switches to MEC under SV stress, the margins below compare MEC
with the best valid V2V under the deployed score. Thresholds refer to
dimensionless score units.

| Arm and subgroup | Switches to MEC | Median margin | 90th percentile | Margin below 0.01 |
| --- | ---: | ---: | ---: | ---: |
| Nominal-only, all | 96 | 0.01449 | 0.02184 | 11 (11.46%) |
| Mixture, all | 2960 | 0.00654 | 0.01368 | 2537 (85.71%) |
| Mixture, first decision | 439 | 0.00654 | 0.01368 | 391 (89.07%) |
| Mixture, early with fresh snapshot | 295 | 0.00654 | 0.01068 | 265 (89.83%) |

All 2960 mixed-arm switches to MEC under SV stress have a margin less
than 0.05. At the 0.01 threshold the rates for seeds 11, 29 and 47 are
99.18%, 93.61% and 79.64% (723/729, 249/266 and 1565/1965).
The stress distribution pools switches, so seed 47 contributes 1965
of the 2960 observations.

The best valid V2V under the deployed score differs from the displaced
mean-only V2V in 1860 of the 2960 switches. Relative to the displaced
V2V, MEC has a mean predicted-cost disadvantage of 0.01593 and a predicted
CVaR advantage of 0.04447. Their equal mix gives a 0.01427 average score
advantage over that displaced option, while the mean advantage over
the best V2V under the deployed score is 0.00774. The ranking margins
describe predictions and do not estimate the cost of a V2V action
that the policy did not execute.

## All model/profile rows

| Profile | Seed | Arm | Mean-only MEC (%) | V2V to MEC (%) | MEC to V2V (%) | QR-CVaR MEC (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| fast_servers | 11 | nominal_only | 4.127 | 0.413 | 0.413 | 4.127 |
| fast_servers | 11 | nominal_sv_mixture | 14.993 | 26.410 | 1.513 | 39.890 |
| fast_servers | 29 | nominal_only | 6.190 | 2.201 | 0.275 | 8.116 |
| fast_servers | 29 | nominal_sv_mixture | 3.576 | 9.629 | 0.138 | 13.067 |
| fast_servers | 47 | nominal_only | 8.116 | 0.688 | 0.550 | 8.253 |
| fast_servers | 47 | nominal_sv_mixture | 15.406 | 67.125 | 0.275 | 82.256 |
| harsh_channel | 11 | nominal_only | 4.677 | 0.275 | 0.688 | 4.264 |
| harsh_channel | 11 | nominal_sv_mixture | 14.030 | 26.547 | 0.963 | 39.615 |
| harsh_channel | 29 | nominal_only | 5.365 | 2.063 | 1.100 | 6.327 |
| harsh_channel | 29 | nominal_sv_mixture | 3.851 | 9.078 | 0.000 | 12.930 |
| harsh_channel | 47 | nominal_only | 7.840 | 0.688 | 0.138 | 8.391 |
| harsh_channel | 47 | nominal_sv_mixture | 18.157 | 66.437 | 0.138 | 84.457 |
| high_load | 11 | nominal_only | 22.377 | 0.428 | 0.678 | 22.127 |
| high_load | 11 | nominal_sv_mixture | 17.166 | 41.470 | 0.678 | 57.959 |
| high_load | 29 | nominal_only | 11.599 | 13.348 | 0.500 | 24.447 |
| high_load | 29 | nominal_sv_mixture | 10.421 | 28.622 | 0.321 | 38.722 |
| high_load | 47 | nominal_only | 22.769 | 0.964 | 0.214 | 23.519 |
| high_load | 47 | nominal_sv_mixture | 19.736 | 68.344 | 0.500 | 87.580 |
| nominal | 11 | nominal_only | 4.127 | 0.000 | 0.825 | 3.301 |
| nominal | 11 | nominal_sv_mixture | 11.829 | 24.484 | 0.825 | 35.488 |
| nominal | 29 | nominal_only | 4.677 | 2.338 | 0.275 | 6.740 |
| nominal | 29 | nominal_sv_mixture | 4.127 | 8.391 | 0.138 | 12.380 |
| nominal | 47 | nominal_only | 9.629 | 0.825 | 0.000 | 10.454 |
| nominal | 47 | nominal_sv_mixture | 14.993 | 67.675 | 0.138 | 82.531 |
| sv_bursty_moderate | 11 | nominal_only | 4.677 | 0.275 | 0.825 | 4.127 |
| sv_bursty_moderate | 11 | nominal_sv_mixture | 12.792 | 25.172 | 0.825 | 37.139 |
| sv_bursty_moderate | 29 | nominal_only | 5.227 | 2.201 | 0.550 | 6.878 |
| sv_bursty_moderate | 29 | nominal_sv_mixture | 4.814 | 8.941 | 0.000 | 13.755 |
| sv_bursty_moderate | 47 | nominal_only | 10.454 | 0.825 | 0.000 | 11.279 |
| sv_bursty_moderate | 47 | nominal_sv_mixture | 15.406 | 67.538 | 0.138 | 82.806 |
| sv_bursty_severe | 11 | nominal_only | 5.089 | 0.413 | 0.688 | 4.814 |
| sv_bursty_severe | 11 | nominal_sv_mixture | 13.755 | 26.960 | 0.550 | 40.165 |
| sv_bursty_severe | 29 | nominal_only | 6.190 | 2.751 | 0.275 | 8.666 |
| sv_bursty_severe | 29 | nominal_sv_mixture | 5.227 | 10.591 | 0.138 | 15.681 |
| sv_bursty_severe | 47 | nominal_only | 12.792 | 0.413 | 0.000 | 13.205 |
| sv_bursty_severe | 47 | nominal_sv_mixture | 16.231 | 67.400 | 0.138 | 83.494 |
| sv_busy_start_moderate | 11 | nominal_only | 3.439 | 0.275 | 0.963 | 2.751 |
| sv_busy_start_moderate | 11 | nominal_sv_mixture | 13.067 | 23.796 | 0.963 | 35.901 |
| sv_busy_start_moderate | 29 | nominal_only | 4.952 | 2.063 | 0.275 | 6.740 |
| sv_busy_start_moderate | 29 | nominal_sv_mixture | 4.127 | 8.253 | 0.138 | 12.242 |
| sv_busy_start_moderate | 47 | nominal_only | 10.729 | 0.963 | 0.000 | 11.692 |
| sv_busy_start_moderate | 47 | nominal_sv_mixture | 15.681 | 67.263 | 0.550 | 82.393 |
| sv_busy_start_severe | 11 | nominal_only | 4.264 | 0.138 | 1.100 | 3.301 |
| sv_busy_start_severe | 11 | nominal_sv_mixture | 13.480 | 24.347 | 0.963 | 36.864 |
| sv_busy_start_severe | 29 | nominal_only | 5.227 | 2.063 | 0.413 | 6.878 |
| sv_busy_start_severe | 29 | nominal_sv_mixture | 4.952 | 8.803 | 0.138 | 13.618 |
| sv_busy_start_severe | 47 | nominal_only | 11.692 | 0.825 | 0.000 | 12.517 |
| sv_busy_start_severe | 47 | nominal_sv_mixture | 15.818 | 68.088 | 0.688 | 83.219 |
| sv_constant_matched_moderate | 11 | nominal_only | 4.539 | 0.000 | 0.825 | 3.714 |
| sv_constant_matched_moderate | 11 | nominal_sv_mixture | 14.030 | 24.622 | 0.963 | 37.689 |
| sv_constant_matched_moderate | 29 | nominal_only | 4.814 | 2.613 | 0.138 | 7.290 |
| sv_constant_matched_moderate | 29 | nominal_sv_mixture | 4.264 | 9.078 | 0.138 | 13.205 |
| sv_constant_matched_moderate | 47 | nominal_only | 10.316 | 1.376 | 0.000 | 11.692 |
| sv_constant_matched_moderate | 47 | nominal_sv_mixture | 15.268 | 68.088 | 0.138 | 83.219 |
| sv_constant_matched_severe | 11 | nominal_only | 5.640 | 0.138 | 1.238 | 4.539 |
| sv_constant_matched_severe | 11 | nominal_sv_mixture | 14.856 | 25.309 | 0.963 | 39.202 |
| sv_constant_matched_severe | 29 | nominal_only | 5.365 | 3.576 | 0.413 | 8.528 |
| sv_constant_matched_severe | 29 | nominal_sv_mixture | 4.402 | 9.904 | 0.275 | 14.030 |
| sv_constant_matched_severe | 47 | nominal_only | 11.829 | 1.238 | 0.000 | 13.067 |
| sv_constant_matched_severe | 47 | nominal_sv_mixture | 15.818 | 68.226 | 0.275 | 83.769 |
