# SV-load training-mixture development results

All six Colab summaries report 500 training episodes and 400 validation
rollouts, for totals of 3,000 and 2,400. The pairs match in initial
weights, scientific source, study protocol and CPU runtime. Each chain
reports 8,979 gradient updates. The six summaries cover all ten profiles
and indicate that the held-out split remained closed. The Colab receipt
confirms verification of all six Drive journals, with 312 journal steps
and 306 checkpoint files. Each recomputed validation summary matched the
summary used in this report. The verification ran zero episodes.
[Drive verifier](../notebooks/verify_sv_load_colab.py)

## Predeclared outcome

Equal weighting across three seeds and four SV stress profiles gives
a mean episode cost increase of 0.192 (+4.05%) and a CVaR increase of
0.448 (+5.60%) under mixture training. In the nominal profile mean cost
rises from 4.222 to 4.592 (+8.76%). The mixture fails the overall
improvement criterion in the paired protocol.

The stress averages below use separate model/profile CVaRs and equal
profile weights for the energy ratios. Fixed policies are shared
references on the same validation cohort.

| Training arm or fixed policy | Mean cost | CVaR .9 | Energy per on-time result (mJ) | Deadline (%) | MEC CPU workload (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| nominal_only | 4.735 | 7.996 | 4.858 | 94.475 | 12.120 |
| nominal_sv_mixture | 4.927 | 8.445 | 3.660 | 96.424 | 47.660 |
| always_mec | 4.977 | 7.035 | 1.907 | 100.000 | 100.000 |
| always_v2v | 3.851 | 6.138 | 5.203 | 97.146 | 3.611 |
| minimum_estimated_combined_cost | 3.573 | 5.235 | 4.684 | 99.897 | 13.370 |
| minimum_estimated_latency | 4.721 | 6.714 | 2.360 | 99.828 | 87.407 |
| uniform_random | 4.436 | 6.658 | 4.194 | 96.527 | 30.896 |

Mixture training lowers energy per on-time result by 24.65% against the
nominal-only arm and 21.86% against combined-cost greedy on the stress
average. Deadline compliance rises 1.95 percentage points against
nominal-only and trails greedy by 3.47 points. The share of task CPU
workload executed by MEC rises from 12.12% to 47.66%, against greedy's
13.37%. The mixed arm beats greedy on energy in 28 of 30 seed/profile
rows and has zero mean-cost or CVaR wins in those rows.

## Paired seed differences on SV stress

Values are mixture minus nominal-only. The energy difference is in mJ per
on-time result. Deadline and workload differences are percentage points.

| Seed | Mean cost | CVaR .9 | Energy per on-time result (mJ) | Deadline (%) | MEC CPU workload (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 0.299 | 1.557 | -1.171 | 1.547 | 32.568 |
| 29 | -0.030 | 0.163 | -0.315 | 0.722 | 7.579 |
| 47 | 0.306 | -0.377 | -2.107 | 3.576 | 66.474 |

Seed 47 has the largest routing shift. Its stress MEC CPU-workload share
rises from 18.22% to 84.69%. The energy benefit appears in all three paired
stress averages, accompanied by greater MEC reliance. In the separate
high user-arrival profile, the mixed arm's mean cost rises from 21.687
to 26.152 and CVaR rises from 32.606 to 49.752.

Mean first-decision underestimation on stress falls from 0.502 to 0.448,
and q90 coverage rises from 57.36% to 62.57%. The signed underestimation
decreases for seeds 11 and 29. It increases slightly for seed 47. These
are realized returns conditional on executed actions. Improved average
calibration coexists with the higher system-level cost.

## All learned rows

Energy is total task-attributable vehicle energy divided by all
on-time results within the model and profile. MEC is final CPU-workload
share averaged across nonempty episodes. The final column is the signed
first-decision underestimation, actual minus predicted.

| Profile | Seed | Arm | Mean cost | CVaR .9 | Energy per on-time result (mJ) | Deadline (%) | MEC CPU workload (%) | First-decision gap |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fast_servers | 11 | nominal_only | 4.207 | 6.704 | 4.968 | 96.424 | 7.675 | 0.329 |
| fast_servers | 11 | nominal_sv_mixture | 4.627 | 7.837 | 3.785 | 96.974 | 42.735 | 0.351 |
| fast_servers | 29 | nominal_only | 4.359 | 7.476 | 4.676 | 96.286 | 12.646 | 0.440 |
| fast_servers | 29 | nominal_sv_mixture | 4.358 | 7.722 | 4.643 | 96.424 | 16.968 | 0.269 |
| fast_servers | 47 | nominal_only | 4.164 | 6.470 | 4.794 | 97.524 | 14.328 | 0.286 |
| fast_servers | 47 | nominal_sv_mixture | 4.778 | 6.782 | 2.530 | 99.312 | 83.548 | 0.418 |
| harsh_channel | 11 | nominal_only | 4.173 | 6.500 | 5.024 | 96.561 | 9.478 | 0.317 |
| harsh_channel | 11 | nominal_sv_mixture | 4.572 | 7.990 | 3.733 | 97.111 | 42.869 | 0.352 |
| harsh_channel | 29 | nominal_only | 4.228 | 7.431 | 4.802 | 96.424 | 12.305 | 0.401 |
| harsh_channel | 29 | nominal_sv_mixture | 4.287 | 7.734 | 4.549 | 96.836 | 18.810 | 0.264 |
| harsh_channel | 47 | nominal_only | 4.042 | 6.139 | 4.719 | 97.387 | 16.020 | 0.240 |
| harsh_channel | 47 | nominal_sv_mixture | 4.793 | 6.797 | 2.400 | 99.725 | 86.263 | 0.419 |
| high_load | 11 | nominal_only | 21.772 | 32.839 | 4.999 | 94.218 | 26.924 | 6.137 |
| high_load | 11 | nominal_sv_mixture | 24.307 | 46.017 | 3.627 | 95.218 | 61.145 | 6.909 |
| high_load | 29 | nominal_only | 21.640 | 33.303 | 4.842 | 94.076 | 30.781 | 6.183 |
| high_load | 29 | nominal_sv_mixture | 22.489 | 34.866 | 4.225 | 94.718 | 43.605 | 6.303 |
| high_load | 47 | nominal_only | 21.650 | 31.677 | 4.820 | 94.397 | 30.035 | 6.105 |
| high_load | 47 | nominal_sv_mixture | 31.660 | 68.372 | 2.926 | 89.757 | 88.588 | 9.364 |
| nominal | 11 | nominal_only | 4.186 | 6.529 | 5.063 | 96.011 | 6.332 | 0.306 |
| nominal | 11 | nominal_sv_mixture | 4.589 | 8.062 | 3.969 | 96.836 | 37.231 | 0.339 |
| nominal | 29 | nominal_only | 4.386 | 7.607 | 4.874 | 95.461 | 10.034 | 0.442 |
| nominal | 29 | nominal_sv_mixture | 4.379 | 7.669 | 4.629 | 96.011 | 16.598 | 0.275 |
| nominal | 47 | nominal_only | 4.094 | 6.222 | 4.622 | 97.662 | 16.165 | 0.254 |
| nominal | 47 | nominal_sv_mixture | 4.808 | 6.946 | 2.490 | 99.450 | 84.291 | 0.413 |
| sv_bursty_moderate | 11 | nominal_only | 4.572 | 7.436 | 4.982 | 94.360 | 7.197 | 0.435 |
| sv_bursty_moderate | 11 | nominal_sv_mixture | 4.847 | 8.520 | 3.862 | 96.286 | 39.110 | 0.423 |
| sv_bursty_moderate | 29 | nominal_only | 4.712 | 8.012 | 4.936 | 93.948 | 10.594 | 0.550 |
| sv_bursty_moderate | 29 | nominal_sv_mixture | 4.745 | 8.570 | 4.589 | 95.048 | 18.372 | 0.398 |
| sv_bursty_moderate | 47 | nominal_only | 4.422 | 6.957 | 4.575 | 96.149 | 16.966 | 0.361 |
| sv_bursty_moderate | 47 | nominal_sv_mixture | 4.857 | 6.978 | 2.472 | 99.175 | 84.633 | 0.419 |
| sv_bursty_severe | 11 | nominal_only | 5.079 | 8.742 | 5.056 | 92.435 | 8.090 | 0.605 |
| sv_bursty_severe | 11 | nominal_sv_mixture | 5.187 | 9.353 | 3.817 | 94.911 | 41.899 | 0.535 |
| sv_bursty_severe | 29 | nominal_only | 5.260 | 9.164 | 4.946 | 91.884 | 12.304 | 0.727 |
| sv_bursty_severe | 29 | nominal_sv_mixture | 5.171 | 9.374 | 4.595 | 92.847 | 20.404 | 0.541 |
| sv_bursty_severe | 47 | nominal_only | 4.853 | 7.487 | 4.689 | 93.260 | 19.117 | 0.504 |
| sv_bursty_severe | 47 | nominal_sv_mixture | 4.929 | 7.094 | 2.469 | 99.037 | 85.089 | 0.438 |
| sv_busy_start_moderate | 11 | nominal_only | 4.431 | 7.032 | 5.107 | 95.461 | 6.068 | 0.388 |
| sv_busy_start_moderate | 11 | nominal_sv_mixture | 4.874 | 9.247 | 3.959 | 96.011 | 37.583 | 0.428 |
| sv_busy_start_moderate | 29 | nominal_only | 4.777 | 9.026 | 4.856 | 95.048 | 10.931 | 0.566 |
| sv_busy_start_moderate | 29 | nominal_sv_mixture | 4.750 | 8.929 | 4.608 | 95.186 | 17.771 | 0.396 |
| sv_busy_start_moderate | 47 | nominal_only | 4.422 | 7.196 | 4.508 | 96.974 | 18.196 | 0.361 |
| sv_busy_start_moderate | 47 | nominal_sv_mixture | 4.853 | 6.898 | 2.487 | 99.587 | 84.181 | 0.415 |
| sv_busy_start_severe | 11 | nominal_only | 4.647 | 7.443 | 5.135 | 94.498 | 6.034 | 0.459 |
| sv_busy_start_severe | 11 | nominal_sv_mixture | 5.018 | 9.763 | 3.957 | 95.736 | 39.066 | 0.477 |
| sv_busy_start_severe | 29 | nominal_only | 5.010 | 9.669 | 4.958 | 93.398 | 11.351 | 0.641 |
| sv_busy_start_severe | 29 | nominal_sv_mixture | 4.975 | 9.651 | 4.647 | 94.085 | 18.951 | 0.471 |
| sv_busy_start_severe | 47 | nominal_only | 4.632 | 7.794 | 4.543 | 96.286 | 18.589 | 0.431 |
| sv_busy_start_severe | 47 | nominal_sv_mixture | 4.915 | 6.956 | 2.459 | 99.175 | 84.860 | 0.434 |
| sv_constant_matched_moderate | 11 | nominal_only | 4.420 | 6.933 | 4.904 | 96.011 | 6.732 | 0.382 |
| sv_constant_matched_moderate | 11 | nominal_sv_mixture | 4.827 | 8.571 | 3.871 | 96.561 | 38.517 | 0.416 |
| sv_constant_matched_moderate | 29 | nominal_only | 4.687 | 8.110 | 4.879 | 94.911 | 9.956 | 0.539 |
| sv_constant_matched_moderate | 29 | nominal_sv_mixture | 4.693 | 8.261 | 4.608 | 95.736 | 16.903 | 0.380 |
| sv_constant_matched_moderate | 47 | nominal_only | 4.362 | 6.765 | 4.526 | 96.699 | 16.744 | 0.342 |
| sv_constant_matched_moderate | 47 | nominal_sv_mixture | 4.858 | 6.978 | 2.451 | 99.450 | 84.861 | 0.424 |
| sv_constant_matched_severe | 11 | nominal_only | 4.765 | 7.498 | 4.954 | 93.810 | 7.355 | 0.496 |
| sv_constant_matched_severe | 11 | nominal_sv_mixture | 4.962 | 8.505 | 3.786 | 95.873 | 39.643 | 0.457 |
| sv_constant_matched_severe | 29 | nominal_only | 4.937 | 8.482 | 4.758 | 93.122 | 11.393 | 0.619 |
| sv_constant_matched_severe | 29 | nominal_sv_mixture | 4.934 | 8.762 | 4.551 | 93.810 | 17.794 | 0.458 |
| sv_constant_matched_severe | 47 | nominal_only | 4.625 | 7.268 | 4.475 | 95.598 | 18.499 | 0.429 |
| sv_constant_matched_severe | 47 | nominal_sv_mixture | 4.907 | 7.090 | 2.424 | 99.312 | 85.084 | 0.437 |

## Evidence

The Colab verification used scientific source
`06146374b75136946cc06366eb19a05bf2a0de2ca8a5e54362100202e8947f2f`.
All six terminal commit and summary hashes in the returned receipt
match the values pinned in the verifier. These artifact hashes were
reported by the verifier running against the original Drive directories.

| Seed | Arm | Final checkpoint SHA256 | Final validation report SHA256 |
| ---: | --- | --- | --- |
| 11 | nominal_only | `b76cc404c503545a37f8788a9a1bf7225ee30fabd78f4bc6c604732c9ff5727d` | `99b22523cadff657645b6dc79df496235b9bb6680d7f61b900abe5f6000039b5` |
| 11 | nominal_sv_mixture | `8a7cc54d2553b07b802c328587ddbf6ff89ed1545fff977bb8d44d553f435ea8` | `2756b4a71354d9356c569623b9e8195798fd48d8e7b7aed19ff97c59cd27b903` |
| 29 | nominal_only | `5aa01912eff4ef13fcd8e2115b1ec0a91dee27671468971fe4f407daa455117d` | `1401411bd1f92c4d7c7ed6dcbed27db161effe032eff39bef0578b13773d0c69` |
| 29 | nominal_sv_mixture | `09511d856542a72271030ace0929a137ebf383ca3d713a3e24b74a0a5c18d6e6` | `7873f62d073502d6ecf1890f83c805dc2ea199d05e2424c1b048ade0caf521e9` |
| 47 | nominal_only | `f6d636359b2c50f2e58d754ed981eeeee60e4ce34915a013cca3da87bc2161ae` | `8c1a5e28eb1d2e137f1401b0c895599625e205647759e2267d882f8ee11b2aae` |
| 47 | nominal_sv_mixture | `487e7a5201a5374ef7c2714e58db60bd702830c20e7d81f866dd48edf3a43f22` | `f60db46a6355fb4a1782091d862400e7d60ff0fc0fc69353c7fd2c27369757a3` |

The hashes below identify the supplied summary files. The original
frozen evaluation contains the detailed comparisons and case-level
records of the fixed policies. No new episode was run for this summary.
[Paired study protocol](sv_load_training_mixture_plan_20261212.md) ·
[Frozen reference results](sv_load_frozen_results_20261210.md)

| Seed | Arm | Supplied summary SHA256 |
| ---: | --- | --- |
| 11 | nominal_only | `d214247937dc28c951b0bb46c519e8d32b5e9012e08b264102ad13f1423d4763` |
| 11 | nominal_sv_mixture | `ca10d5ef6a08470eea278a94c5a31411aeb387633579ab3fcdd7049ae5793801` |
| 29 | nominal_only | `ab222b7c00d2754842dccce452f153729f5d922dea9802c1a380b827176a155d` |
| 29 | nominal_sv_mixture | `3036fede8a6b33fbde28e3879a10f6a86e13cc1b16ff189c4c2c6f0408cfc185` |
| 47 | nominal_only | `ac9653b6e9a20da945d1735f94e610abf2501bdd903c1aa5c8457510a4165f66` |
| 47 | nominal_sv_mixture | `a4491f4da1845a9ade69c6b103c7bdd6bc5b38f03c5c2511494761063f3eb2a3` |
