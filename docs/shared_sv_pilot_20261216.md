# Shared SV scoring with QR-DQN + CVaR

## Question and protocol

The [log-SNR pilot](own_log_snr_pilot_20261216.md) found that reversing
the valid SV records changed the chosen physical destination in 70.42%
of decisions with multiple eligible vehicles on the 400-case grid.
This pilot tests whether sharing the SV weights removes this dependence
and improves realized service. The predeclared performance check uses
lower nominal mean episode cost and a nonincreasing mean of the three
nominal CVaRs relative to the flat log-SNR network. The mechanism check
requires identical mapped valid quantiles and no physical changes except
exact score ties. The probes only rescore inputs and never change dispatch.

Each user independently selects one valid destination for a whole task.
MEC provides information and remains the fallback. Both actors use the same
schema 9 observation, own-issued history, mask, EDF queues, query rules,
propagation, dynamics and individual returns. Cost v2 retains the weights
0.60 for latency, 0.25 for vehicle energy and 0.15 for final MEC use.
Reward remains negative cost. There is no separate deadline penalty or
greedy input to the learned selector. Both networks emit 51 cost quantiles
per action. They use upper CVaR at 0.90 with risk weight 0.50 during
training and 0.25 during validation with zero exploration.

### Network

Let `g` concatenate the 36 task, user, cache, query and MEC coordinates
and the two owner-history coordinates. Each of four slots has a 15-value
record `x_j`. Both hidden widths are 64. Each function below has its own
parameters. All SVs share the same embedding and SV head.

```text
h_j      = ReLU(W_e [g, x_j] + b_e)
pool     = sum(h_j for valid j) / max(1, count of valid SVs)
Z_MEC    = W_m2 ReLU(W_m1 [g, pool] + b_m1) + b_m2
Z_SV(j)  = W_s2 ReLU(W_s1 [g, pool, h_j] + b_s1) + b_s2
```

The implementation zeroes invalid records before embedding and removes
their embeddings from the mean. It sums each coordinate in sorted order
to avoid order-dependent float32 summation. With no valid SV, the pool
is zero and the only available action is MEC. All terminal bootstrap
discounts are zero. The same masking rule applies during inference,
learning and target computation. The lowest valid action index still
breaks exact score ties. A tie can change the physical vehicle after a
permutation even when the network scores are identical.

The shared network has 27,366 trainable parameters versus 27,071 in the
flat control (+1.09%). It also excludes masked records from aggregation.
These differences limit attribution of service changes to symmetry alone.
The checkpoint schema is 4 for the shared agent and 2 for the flat agent.

### Paired runs and metrics

- Three new nominal development runs used seeds 11, 29 and 47 and 500
  episodes each. Only final checkpoints were evaluated. Seeds and
  exogenous training traces match the archived control. Weight tensors
  differ by architecture. Queues and trajectories depend on each policy.
- Each checkpoint ran on all 448 validation cases. The 1,344 new
  rollouts were matched to 4,032 verified archived rollouts from three
  flat checkpoints and six fixed policies. Each of ten grid profiles has
  40 cases. Four separate blockage and arrival screens have 12 each.
  `high_load` increases user arrivals from 3 to 12 tasks/s per user.
  MEC background load stays at 10%.
- [Compute-load greedy](own_log_snr_pilot_20261216.md) minimizes the
  projected CPU time using cached queue work and arriving task cycles.
  Combined-cost greedy keeps the original delay, energy and MEC estimate.
  Neither reference changed. The [full CSV](shared_sv_by_profile_20261216.csv)
  retains each seed and fixed policy for every profile, in original units.
- CVaR uses the upper 10% of episode costs per model and profile with
  fractional mass. The supplementary energy measure divides all vehicle
  energy including queries, unsuccessful attempts and fallback by the
  number of results delivered by the deadline within a model and profile.
  It excludes MEC electricity. MEC work averages the MEC fraction of
  executed CPU cycles over nonempty episodes. We average each metric over
  seeds, then equally over profiles within each group. The grid and
  screens stay separate. These are repeated development comparisons on
  shared cases. They provide no held-out estimate of generalization.

## Findings and decision

**Keep the shared architecture as the development control.** The primary
nominal check passed. Mean cost fell from 3.958 to 3.634 (8.18%) and
CVaR from 6.224 to 5.610 (9.87%). All 30 paired seed-by-profile
comparisons on the 400-case grid showed lower cost and CVaR than the
flat model. These comparisons share traces and are descriptive.

Reversing the valid SV records produced zero quantile mismatches,
zero physical switches and zero tie switches across 24,486 eligible
decisions on the grid and 2,572 on the additional screens. This addresses
the prior order sensitivity for the tested cases. The unit test also
checks all 24 permutations of a four-slot batch including partial masks.

- Relative to flat log-SNR, the grid mean cost fell 9.27%, CVaR fell
  13.38%, deadline compliance rose 1.11 percentage points and MEC work
  fell 10.15 points. The mean fallback fraction fell from 3.82% to 2.10%.
  Vehicle energy per on-time result **rose 5.26%** and was higher in
  every grid profile after averaging the three seeds. More V2V execution
  shifts work to vehicles, whose energy is counted in this measure.
- Relative to compute-load greedy, shared scoring lowered grid cost by
  15.30% and CVaR by 8.65%. Both were lower in every grid profile.
  Compliance was 1.96 points lower and energy per on-time result was
  92.59% higher. Compute-load greedy sent 84.13% of work to MEC.
- Relative to combined-cost greedy, grid cost was 5.05% higher, CVaR
  8.27% higher, energy per on-time result 2.25% higher and compliance
  2.04 points lower. MEC work was 4.20 points lower. The shared agent
  also had lower grid mean cost than always V2V, but beat it on cost in
  only one of ten profiles. Higher episode totals in `high_load` give
  that profile a large influence on absolute cost differences.
- The exception against combined-cost greedy was `high_load`. Shared
  scoring had lower mean cost (17.900 vs 18.056), CVaR (24.726 vs 26.093)
  and energy per on-time result (4.833 vs 5.000 mJ). Compliance was lower
  (98.30% vs 98.75%) and MEC work higher (27.20% vs 23.25%). The cost
  difference was only 0.0016 for seed 11. The overall result does not
  establish superiority across scenarios or metrics.

### Next proposed check

Of 590 late deliveries across the three shared agents on the grid, 522
had a 150 ms deadline. Test a per-destination estimate of remaining
deadline slack from cached service times, keeping log-SNR and the shared
heads. The [earlier one-seed pilot](sv_load_deadline_slack_pilot_20261213.md)
increased cost on a different architecture and training schedule.
This is a new hypothesis. Use paired equal-width zero-feature controls,
all three seeds and the same validation grid. Track energy and MEC work
alongside short-deadline misses. Keep the primary cost check and CVaR
guard. No new feature, default replacement, main training or held-out
evaluation has been initiated.

## Detailed results

### 400 validation cases, ten profiles

| Policy | Cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat log-SNR | 5.775 | 9.061 | 4.573 | 96.668 | 19.997 |
| Shared SV | 5.239 | 7.849 | 4.814 | 97.780 | 9.851 |
| Compute-load greedy | 6.185 | 8.591 | 2.500 | 99.738 | 84.127 |
| Combined-cost greedy | 4.987 | 7.249 | 4.708 | 99.820 | 14.048 |
| Always MEC | 8.164 | 13.487 | 1.984 | 98.448 | 100.000 |
| Always V2V | 5.389 | 8.106 | 5.214 | 97.419 | 4.934 |
| Minimum estimated latency | 6.184 | 8.596 | 2.490 | 99.738 | 84.262 |
| Uniform random | 5.653 | 8.069 | 4.191 | 97.023 | 32.204 |

### 48 additional cases, four profiles

| Policy | Cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat log-SNR | 4.331 | 6.853 | 4.777 | 97.919 | 14.059 |
| Shared SV | 3.943 | 5.856 | 4.941 | 98.869 | 5.899 |
| Compute-load greedy | 4.957 | 6.889 | 2.808 | 99.892 | 82.379 |
| Combined-cost greedy | 3.777 | 5.596 | 4.930 | 100.000 | 11.707 |
| Always MEC | 5.435 | 7.825 | 2.196 | 100.000 | 100.000 |
| Always V2V | 4.037 | 6.323 | 5.356 | 98.687 | 2.594 |
| Minimum estimated latency | 4.954 | 6.889 | 2.757 | 99.892 | 82.569 |
| Uniform random | 4.368 | 6.024 | 4.372 | 97.813 | 28.615 |

### Nominal results by agent seed

| Network and seed | Cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat log-SNR 11 | 3.964 | 6.356 | 4.684 | 96.974 | 16.186 |
| Flat log-SNR 29 | 3.946 | 6.185 | 4.870 | 96.974 | 7.989 |
| Flat log-SNR 47 | 3.963 | 6.132 | 4.583 | 97.662 | 20.289 |
| **Flat log-SNR mean** | 3.958 | 6.224 | 4.712 | 97.203 | 14.821 |
| Shared SV 11 | 3.597 | 5.480 | 4.955 | 98.349 | 3.427 |
| Shared SV 29 | 3.649 | 5.653 | 4.853 | 98.349 | 10.757 |
| Shared SV 47 | 3.656 | 5.696 | 4.928 | 97.799 | 3.971 |
| **Shared SV mean** | 3.634 | 5.610 | 4.912 | 98.166 | 6.052 |

### Episode cost by profile

| Profile | Flat log-SNR | Shared SV | Compute-load greedy | Combined-cost greedy |
| --- | ---: | ---: | ---: | ---: |
| nominal | 3.958 | 3.634 | 4.683 | 3.391 |
| high_load | 19.789 | 17.900 | 19.410 | 18.056 |
| fast_servers | 4.015 | 3.692 | 4.703 | 3.452 |
| harsh_channel | 4.018 | 3.646 | 4.686 | 3.439 |
| sv_bursty_moderate | 4.230 | 3.881 | 4.720 | 3.558 |
| sv_bursty_severe | 4.636 | 4.130 | 4.778 | 3.765 |
| sv_busy_start_moderate | 4.175 | 3.757 | 4.691 | 3.483 |
| sv_busy_start_severe | 4.261 | 3.778 | 4.691 | 3.484 |
| sv_constant_matched_moderate | 4.211 | 3.865 | 4.731 | 3.537 |
| sv_constant_matched_severe | 4.454 | 4.112 | 4.762 | 3.708 |
| persistent_blockage | 4.216 | 3.761 | 4.840 | 3.661 |
| shuffled_blockage | 4.233 | 3.749 | 4.850 | 3.666 |
| synchronized_arrivals | 4.658 | 4.285 | 5.118 | 4.076 |
| uniform_matched_arrivals | 4.217 | 3.978 | 5.020 | 3.704 |

### Behavior and deadline checks

Counts cover all three agent seeds on each policy's own trajectories.
The reversal denominator includes only decisions with at least two valid SVs.
The deadline probe changes the relative deadline, remaining slack and
elapsed fraction on the same input. Actual misses use the original tasks.

| Probe | Flat, 400 | Shared, 400 | Flat, 48 | Shared, 48 |
| --- | ---: | ---: | ---: | ---: |
| Physical change on reversal | 17,672 / 25,095 | 0 / 24,486 | 1,921 / 2,585 | 0 / 2,572 |
| Different action for 150 vs 600 ms | 3,083 / 28,035 | 6,070 / 28,035 | 294 / 2,748 | 645 / 2,748 |
| 150 ms misses | 689 / 3,027 | 522 / 3,027 | 44 / 270 | 30 / 270 |
| 300 ms misses | 115 / 5,487 | 51 / 5,487 | 3 / 594 | 1 / 594 |
| 600 ms misses | 102 / 19,521 | 17 / 19,521 | 10 / 1,884 | 0 / 1,884 |

## Verification and reproduction

The training command requires the local archives described in the
[log-SNR report](own_log_snr_pilot_20261216.md), including the parent
training and validation directories dated 20261216. It verifies the
parent digests, training traces, runtime and control checkpoints.
Evaluation checks scenario identities, channel and SV load seeds, model
fingerprints and update counters. Use fresh output directories to avoid
overwriting evidence. The digests below identify the measured run.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -m experiments.run_shared_sv_pilot --output reports/new-shared-train --workers 3
.\.venv\Scripts\python.exe -m experiments.analysis.evaluate_shared_sv --training reports/new-shared-train --output reports/new-shared-validation --workers 3
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py'
```

Each model completed 8,930 transitions and 8,899 updates. We reloaded
the three saved result files, checked each checkpoint digest and task
accounting by deadline, rejoined all archived records and recomputed
the complete case digest and summary. All matched. The full unit run
passed 760 tests with one skip because symbolic links were unavailable.
The separate nine-test architecture run also passed, including two
additional checks for zero slots and tied SV scores.

### Run identities

| Evidence | SHA-256 |
| --- | --- |
| Scientific Python sources | `bd9ed5e51b628ac333ae7da2faea6ec026c5d3244f7985ae3dfe13b699e04fd0` |
| evaluate_own_log_snr.py | `ad668ffaadf15417704675936e93d1825c6c94e263314e5224392c73155b77cd` |
| evaluate_shared_sv.py | `a851243d07fd4d12b5953dbd763fbf5576a3164199c58c89ab3e035f0a712dd2` |
| Parent training record | `891f7a607ed39ad3d24f3e315c28d2624777304a986d51b5ee6baf818c411398` |
| Parent validation summary | `c6747bf2ab18ea48f841de61303a9c1eb1870939cdb9415679c195a7fee19bc7` |
| Training contract | `855dbd033786120e2222399240ac54dc74ce477040af46b829cffd12ff8fb3d9` |
| Training record | `17ac440e80918d643681e8ac910e189cbe03dfd9acd6cfced0f08fd285558dfe` |
| Validation contract | `610f7bcd17dfa64bc2d27da58976ea9e4c9d95948ed086e8f15fa74452fe4e30` |
| All matched cases | `4a0c00670990386be1f7bd264213ede47d1f1c5299aae0e83582b63cb1a9c1a3` |
| Validation summary | `e94f07ab7d6d162983e5e952adc3c41346633ce041f5b6cce7adce0fd814d060` |
