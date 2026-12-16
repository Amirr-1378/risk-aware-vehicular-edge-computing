# Own-issued history with log-SNR and compute-load greedy

## Scope and comparison

This development pilot changes the SNR transformation in the historical
own-issued encoder and introduces a separately named, compute-only greedy
reference. QR-DQN + CVaR still selects destinations on each user vehicle.
MEC supplies cached observations. The choice remains one MEC or a valid SV
for each indivisible task. The shared simulator retains mandatory queries,
EDF, channel and mobility dynamics, result delivery and MEC fallback.

| Run setting | Fixed value |
| --- | --- |
| Paired arms | Schema 6 linear own-issued control and schema 9 log-SNR own-issued candidate |
| Training | 500 nominal episodes per arm and seed, fresh weights, paired initialization and exogenous traces |
| Agent seeds | 11, 29, 47 |
| Network | 98 coordinates, two hidden layers of width 64, 51 quantiles |
| Risk settings | Upper CVaR at 0.90, training weight 0.50, evaluation weight 0.25 |
| Cost and reward | v2, latency 0.60, mobile energy 0.25, final MEC 0.15, reward equal to negative cost |
| Selection | Final checkpoint only, zero exploration in validation |
| Primary development check | Lower nominal mean episode cost than the paired linear control, with nonincreasing mean seed CVaR |
| Validation | 10 profiles × 40 cases plus 4 matched screen profiles × 12 cases |
| Fixed policies | Compute-load greedy, combined-cost greedy, minimum estimated latency, always MEC, always V2V, uniform random |

The learner sees only received metadata, task and user features, and
its own outstanding count and original cycles. The new encoder reuses
the v4 transformation for each cached linear SNR ratio `x` with
`x_ref = 100`. The control uses `x / x_ref` and the candidate uses
`log1p(x) / log1p(x_ref)`. Both remain zero at zero and one at the reference.
There is no clipping, fitting or change to physical rates. A separate
schema and checkpoint signature prevent silent cross-loading.

## What “greedy” means here

The main simple comparator for this pilot is `greedy_lowest_compute_load`.
The [Greedy Lowest Load comparator in GAPO](https://www.mdpi.com/1424-8220/25/15/4838)
selects the reachable node with the lowest expected computational load.
We adapt that principle to heterogeneous CPU rates and this project's
action space. Our definition uses the projected CPU time in seconds
after assigning the arriving task.

```text
score(j) = (cached queue cycles(j) + incoming task cycles) / cached available cycles per second(j)
```

A positive workload at zero CPU gives infinity. Ties use the smallest
valid action index, with MEC at index zero. Empty queues alone would
often tie, so task work is included. This is a local adaptation. GAPO
has a different network and includes local execution. The comparator
does not rank on radio delay, energy, deadlines, contact estimates or
MEC charges. All realized costs and failures are still measured in the
same environment. The original `minimum_estimated_combined_cost` is
retained as a stronger-information reference, with its published
history and versioned five-policy suite unchanged. Neither comparator
supplies training actions or scores to the neural actor.

Each of the six trained models and compute-load greedy ran on all 448
cases. The five earlier fixed policies contribute 2,240 archived
rollouts. We verified the parent archive hashes and matched scenario,
channel and load identities. The 48 additional cases include both
matched controls. The 12-task/s `high_load` setting refers to user
arrivals. Background MEC load stays at 10%. The new runs are development
validation only. No held-out cases or main paper training were used.

We average model-level metrics over all three seeds. CVaR uses the upper
10% of episode costs per model and profile, including fractional mass.
The energy measure divides total vehicle energy by on-time result count
within each model and profile. Query, unsuccessful attempts and fallback
remain in the numerator. MEC electricity is excluded. MEC work is the
mean fraction of CPU cycles executed at MEC over nonempty episodes.
Profile and seed counts are repeated observations on shared traces.

## Result

**Log-SNR passed the paired nominal development check.** Nominal mean
episode cost fell from 4.161 to 3.958, and the mean of the three seed
CVaRs fell from 6.670 to 6.224. All three seeds improved on both metrics
in nominal. Use schema 9 as the control for the next architecture pilot.
The historical default and old checkpoints remain available.

On the 400-case grid, the log arm had lower mean cost than the linear arm
in all 30 profile × seed comparisons. The equal-profile mean was 7.78%
lower. Upper-tail cost fell 9.81%, energy per on-time result fell 4.29%,
and mean compliance rose by 0.91 percentage points. The trade-off was
4.53 points more MEC work. Checkpoint selection never depended on these
results.

The compute-load comparator favors the high-rate MEC and routes 84.13%
of CPU work there on average. Log-SNR reduced mean cost by 6.64% relative
to this comparator and won on cost in 9/10 profiles. The exception was
high user arrivals (19.789 versus 19.410). Compute-load greedy had better
deadline compliance and vehicle energy in all ten profiles. Combined-cost
greedy retained lower cost and tail cost in every profile. Always V2V and
uniform random also had lower average cost across the ten profiles.
The change addresses one network failure and leaves a performance gap.

### 400 cases, equal weight for each of ten profiles

| Method | Mean episode cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Own linear | 6.262 | 10.047 | 4.778 | 95.758 | 15.468 |
| Own log-SNR | 5.775 | 9.061 | 4.573 | 96.668 | 19.997 |
| Compute-load greedy | 6.185 | 8.591 | 2.500 | 99.738 | 84.127 |
| Combined-cost greedy | 4.987 | 7.249 | 4.708 | 99.820 | 14.048 |
| Minimum estimated latency | 6.184 | 8.596 | 2.490 | 99.738 | 84.262 |
| Always MEC | 8.164 | 13.487 | 1.984 | 98.448 | 100.000 |
| Always V2V | 5.389 | 8.107 | 5.214 | 97.419 | 4.934 |
| Uniform random | 5.653 | 8.069 | 4.191 | 97.023 | 32.204 |

### Mechanism and remaining limitations

[The previous diagnosis](deadline_diagnosis_20261215.md) motivated a
controlled retraining test. Here both arms are fresh local runs. Earlier
Colab models and their validation numbers remain separate. The 400-case
and 48-case comparisons below use counts across all three seeds. The
first three probes use observations on each policy's own trajectories.
The absolute number of decisions with multiple valid SVs can therefore
differ. The additional probe inputs never change the dispatched action.

| Probe | Linear, 400 | Log, 400 | Linear, 48 | Log, 48 |
| --- | ---: | ---: | ---: | ---: |
| Last hidden vector entirely zero | 20,405 / 28,035 | 0 / 28,035 | 2,167 / 2,748 | 0 / 2,748 |
| Choice changes between 150 and 600 ms | 2.23% | 11.00% | 2.51% | 10.70% |
| Physical destination changes after reversing valid SVs | 78.04% | 70.42% | 78.46% | 74.31% |
| 150 ms deadline misses | 796 / 3,027 | 689 / 3,027 | 43 / 270 | 44 / 270 |
| 300 ms deadline misses | 210 / 5,487 | 115 / 5,487 | 5 / 594 | 3 / 594 |
| 600 ms deadline misses | 271 / 19,521 | 102 / 19,521 | 14 / 1,884 | 10 / 1,884 |

No zero final hidden state was observed for the new model in 30,783
decisions. A nonzero vector by itself does not demonstrate correct
ranking. Reversing valid SVs and mapping the chosen slot back to its
physical destination still changed 17,672/25,095 decisions on the
400-case grid. This motivates a shared per-SV scorer with symmetric
pooling over valid records and a separate MEC head as the next isolated
change. Keep log-SNR, own history, v2 costs, independent vehicle decisions
and QR-CVaR selection fixed for that comparison.

The on-time rate for the 150 ms group improved on the ten-profile grid
but slipped on the four additional screens. Shuffled blockage also lost
overall compliance. For nominal, seed 11 lost compliance, seed 29 tied
and seed 47 improved. The paired cost comparison therefore provides
stronger development evidence than a general deadline claim. No
significance or held-out generalization claim follows from these runs.

### Profile results

The [complete 168-row CSV](own_log_snr_by_profile_20261216.csv) includes
each seed separately and every reference. Its energy unit is joules,
and compliance and workload fractions run from 0 to 1. In this table,
Linear and Log denote the two own-history QR-CVaR arms, Load greedy
denotes the new compute-only policy, and Cost greedy is the historical
combined-cost rule. The last four profiles are separate development
screens and are excluded from the ten-profile means.

| Profile | Policy | Cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| nominal | Linear | 4.161 | 6.670 | 4.828 | 96.836 | 11.784 |
| nominal | Log | 3.958 | 6.224 | 4.712 | 97.203 | 14.821 |
| nominal | Load greedy | 4.683 | 6.650 | 2.384 | 99.862 | 87.033 |
| nominal | Cost greedy | 3.391 | 4.944 | 4.889 | 100.000 | 9.710 |
| high_load | Linear | 22.207 | 35.329 | 4.721 | 94.349 | 33.651 |
| high_load | Log | 19.789 | 30.518 | 4.430 | 97.121 | 38.133 |
| high_load | Load greedy | 19.410 | 25.658 | 3.713 | 98.751 | 55.231 |
| high_load | Cost greedy | 18.056 | 26.093 | 5.000 | 98.751 | 23.245 |
| fast_servers | Linear | 4.194 | 6.997 | 4.753 | 97.295 | 13.836 |
| fast_servers | Log | 4.015 | 6.306 | 4.433 | 97.616 | 20.704 |
| fast_servers | Load greedy | 4.703 | 6.685 | 2.393 | 99.862 | 87.499 |
| fast_servers | Cost greedy | 3.452 | 5.016 | 4.789 | 100.000 | 11.509 |
| harsh_channel | Linear | 4.176 | 6.690 | 4.784 | 97.020 | 14.227 |
| harsh_channel | Log | 4.018 | 6.268 | 4.644 | 97.066 | 18.689 |
| harsh_channel | Load greedy | 4.686 | 6.617 | 2.382 | 99.862 | 87.232 |
| harsh_channel | Cost greedy | 3.439 | 5.019 | 4.777 | 100.000 | 12.300 |
| sv_bursty_moderate | Linear | 4.477 | 7.165 | 4.769 | 95.873 | 12.716 |
| sv_bursty_moderate | Log | 4.230 | 6.755 | 4.638 | 96.699 | 17.037 |
| sv_bursty_moderate | Load greedy | 4.720 | 6.713 | 2.351 | 99.862 | 87.269 |
| sv_bursty_moderate | Cost greedy | 3.558 | 5.253 | 4.701 | 99.862 | 12.642 |
| sv_bursty_severe | Linear | 4.966 | 8.187 | 4.859 | 93.489 | 14.264 |
| sv_bursty_severe | Log | 4.636 | 7.658 | 4.583 | 95.002 | 20.182 |
| sv_bursty_severe | Load greedy | 4.778 | 6.806 | 2.356 | 99.725 | 87.507 |
| sv_bursty_severe | Cost greedy | 3.765 | 5.730 | 4.667 | 99.725 | 15.306 |
| sv_busy_start_moderate | Linear | 4.518 | 7.292 | 4.800 | 96.240 | 13.362 |
| sv_busy_start_moderate | Log | 4.175 | 6.628 | 4.661 | 96.882 | 16.296 |
| sv_busy_start_moderate | Load greedy | 4.691 | 6.649 | 2.371 | 99.862 | 87.288 |
| sv_busy_start_moderate | Cost greedy | 3.483 | 4.996 | 4.689 | 100.000 | 12.482 |
| sv_busy_start_severe | Linear | 4.743 | 7.653 | 4.870 | 95.094 | 13.362 |
| sv_busy_start_severe | Log | 4.261 | 6.709 | 4.627 | 96.378 | 18.083 |
| sv_busy_start_severe | Load greedy | 4.691 | 6.649 | 2.371 | 99.862 | 87.288 |
| sv_busy_start_severe | Cost greedy | 3.484 | 4.960 | 4.680 | 100.000 | 13.051 |
| sv_constant_matched_moderate | Linear | 4.459 | 7.137 | 4.743 | 96.011 | 13.168 |
| sv_constant_matched_moderate | Log | 4.211 | 6.691 | 4.562 | 96.699 | 16.570 |
| sv_constant_matched_moderate | Load greedy | 4.731 | 6.712 | 2.355 | 99.862 | 87.290 |
| sv_constant_matched_moderate | Cost greedy | 3.537 | 5.176 | 4.538 | 100.000 | 13.870 |
| sv_constant_matched_severe | Linear | 4.719 | 7.349 | 4.653 | 95.369 | 14.313 |
| sv_constant_matched_severe | Log | 4.454 | 6.855 | 4.443 | 96.011 | 19.456 |
| sv_constant_matched_severe | Load greedy | 4.762 | 6.777 | 2.320 | 99.862 | 87.631 |
| sv_constant_matched_severe | Cost greedy | 3.708 | 5.306 | 4.350 | 99.862 | 16.364 |
| persistent_blockage | Linear | 4.388 | 7.171 | 4.932 | 97.198 | 12.419 |
| persistent_blockage | Log | 4.216 | 6.663 | 4.791 | 97.493 | 12.921 |
| persistent_blockage | Load greedy | 4.840 | 6.541 | 2.778 | 100.000 | 83.831 |
| persistent_blockage | Cost greedy | 3.661 | 5.332 | 4.835 | 100.000 | 10.193 |
| shuffled_blockage | Linear | 4.346 | 6.716 | 5.165 | 97.935 | 12.970 |
| shuffled_blockage | Log | 4.233 | 6.650 | 5.104 | 97.345 | 13.363 |
| shuffled_blockage | Load greedy | 4.850 | 6.543 | 2.836 | 100.000 | 83.831 |
| shuffled_blockage | Cost greedy | 3.666 | 5.289 | 5.122 | 100.000 | 11.884 |
| synchronized_arrivals | Linear | 5.156 | 8.675 | 4.895 | 97.126 | 13.074 |
| synchronized_arrivals | Log | 4.658 | 7.615 | 4.676 | 97.989 | 17.094 |
| synchronized_arrivals | Load greedy | 5.118 | 7.481 | 2.985 | 99.569 | 76.752 |
| synchronized_arrivals | Cost greedy | 4.076 | 6.158 | 4.973 | 100.000 | 12.633 |
| uniform_matched_arrivals | Linear | 4.519 | 6.957 | 4.678 | 98.707 | 11.241 |
| uniform_matched_arrivals | Log | 4.217 | 6.485 | 4.536 | 98.851 | 12.857 |
| uniform_matched_arrivals | Load greedy | 5.020 | 6.990 | 2.633 | 100.000 | 85.100 |
| uniform_matched_arrivals | Cost greedy | 3.704 | 5.605 | 4.788 | 100.000 | 12.116 |

## Verification and reproduction

All six models completed 8,930 transitions and 8,899 updates each.
Training scene hashes matched across all six runs and initial model
hashes matched within every seed. The 3,136 new validation rollouts
were rejoined with the archives and the complete case digest, six
checkpoint files, per-deadline totals and all summary metrics were
verified. The full unit suite passed 753 tests. One symbolic-link
test was skipped because symlinks are unavailable for this account.

The measured source snapshot is commit `bac2678`. A subsequent change
updates the error text for unsupported replay schemas. To verify the
original training files with the strict source guard, use that commit.
Use fresh output names under `reports` with the original five-policy
archives in place. The evaluation verifies the training source and
runtime. Its own script has a separate fingerprint. These local runs
used CPU, Python 3.12.16 and PyTorch 2.14.1+cpu on Windows.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -m experiments.run_own_log_snr_pilot --output reports/new-own-log-train --workers 6
.\.venv\Scripts\python.exe -m experiments.analysis.evaluate_own_log_snr --training reports/new-own-log-train --output reports/new-own-log-validation --workers 7
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py'
```

| Evidence | SHA-256 |
| --- | --- |
| Scientific Python sources | `2e48e3751a07b315862545e3cd3d4db3ed3a11fea645cbfe36926c1f27ecfa53` |
| Evaluation script bytes | `b3492fd0840e192bfdca7cf57faaad478ac3c8608d6cb999505896842c726920` |
| Training contract | `0947ca140624a15069b8b47883d0195b91f18469b74af2711f4c9ebe986cbd68` |
| Training record | `891f7a607ed39ad3d24f3e315c28d2624777304a986d51b5ee6baf818c411398` |
| Evaluation contract | `83da41cb1d7354d612b256973d38722703f273fbaa41e9e991c55be41692f60e` |
| Evaluation summary | `c6747bf2ab18ea48f841de61303a9c1eb1870939cdb9415679c195a7fee19bc7` |
