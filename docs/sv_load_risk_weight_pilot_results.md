# Frozen inference risk-weight pilot results

All 600 paired validation rows matched the pinned 200 distinct scenario
fingerprints and the three verified models' original validation summaries.
The five endpoints were recomputed from the per-episode metrics, including
the ratios of summed energy to on-time result count. The Colab runner
checks checkpoint identity and consistency of frozen learner state.
The exercise ran no training and did not open the held-out
test split. [Pilot protocol](sv_load_risk_weight_pilot.md)

## Result

At inference weight 0.25, the frozen mixed-arm models pass all four
predeclared aggregate checks versus inference weight 0.50. Mean episode
cost falls by 0.0474 and CVaR by 0.1525 under stress. Nominal mean cost
falls by 0.0949. MEC workload under stress falls 10.05 percentage points.

The table reports an equal average over the four SV stress profiles
and three seeds. Greedy uses the identical 40 cases per profile.

| Policy | Mean cost | CVaR .9 | Energy per on-time result (mJ) | Deadline (%) | MEC CPU workload (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| QR-CVaR 0.50 | 4.927 | 8.445 | 3.660 | 96.424 | 47.660 |
| QR-CVaR 0.25 | 4.879 | 8.292 | 4.030 | 95.965 | 37.605 |
| Combined-cost greedy | 3.573 | 5.235 | 4.684 | 99.897 | 13.370 |

The pilot increases vehicle energy per on-time result by 0.370 mJ and
reduces deadline compliance by 0.46 percentage points relative to 0.50.
It still uses about 14% less vehicle energy per on-time result than
greedy. Compared with greedy, its mean cost is about 37% higher, the
deadline rate is 3.93 points lower and MEC workload is 24.24 points
higher. Seed 29 has higher stress mean cost at 0.25 and seed 47 has
higher stress CVaR. This is a bounded validation result for the five
declared profiles.

## Paired differences

Values are inference weight 0.25 minus 0.50. Deadline and MEC workload
differences are percentage points.

| Seed | Mean cost | CVaR .9 | Energy per on-time result (mJ) | Deadline (%) | MEC CPU workload (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| seed-11 | -0.155 | -0.462 | 0.725 | -0.722 | -20.376 |
| seed-29 | 0.022 | -0.015 | 0.374 | -0.653 | -9.190 |
| seed-47 | -0.009 | 0.019 | 0.010 | 0.000 | -0.598 |

| Profile | Seed | Mean cost | CVaR .9 | Energy per on-time result (mJ) | Deadline (%) | MEC CPU workload (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| nominal | seed-11 | -0.245 | -0.557 | 0.695 | -0.413 | -20.487 |
| nominal | seed-29 | -0.035 | -0.023 | 0.301 | -0.138 | -7.805 |
| nominal | seed-47 | -0.005 | -0.017 | 0.012 | 0.000 | -0.733 |
| sv_bursty_moderate | seed-11 | -0.196 | -0.451 | 0.747 | -0.413 | -20.980 |
| sv_bursty_moderate | seed-29 | 0.031 | -0.033 | 0.408 | -1.100 | -9.056 |
| sv_bursty_moderate | seed-47 | -0.001 | 0.053 | 0.009 | 0.000 | -0.678 |
| sv_bursty_severe | seed-11 | -0.149 | -0.601 | 0.790 | -0.963 | -22.061 |
| sv_bursty_severe | seed-29 | 0.119 | 0.262 | 0.430 | -1.376 | -10.321 |
| sv_bursty_severe | seed-47 | -0.018 | 0.025 | 0.002 | 0.000 | -0.572 |
| sv_busy_start_moderate | seed-11 | -0.151 | -0.347 | 0.685 | -0.550 | -19.350 |
| sv_busy_start_moderate | seed-29 | -0.028 | -0.095 | 0.319 | -0.138 | -8.428 |
| sv_busy_start_moderate | seed-47 | -0.007 | 0.000 | 0.005 | 0.000 | -0.301 |
| sv_busy_start_severe | seed-11 | -0.124 | -0.450 | 0.680 | -0.963 | -19.115 |
| sv_busy_start_severe | seed-29 | -0.035 | -0.193 | 0.342 | 0.000 | -8.955 |
| sv_busy_start_severe | seed-47 | -0.009 | 0.000 | 0.023 | 0.000 | -0.841 |

## Evidence

The supplied pilot artifact SHA256 is
`696c67e9dcda6a2c7e7654d56b798612620ddafeb509e5666dbb92f4d689bac4`.
The original source and the baseline checksums are recorded in the
[verified mixture results](sv_load_training_mixture_results.md) and
the [frozen reference report](sv_load_frozen_results_20261210.md).
