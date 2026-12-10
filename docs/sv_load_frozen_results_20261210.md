# Frozen SV self-load evaluation results

Verified 10 December 2026. All 400 matched validation cases completed,
with 4,800 frozen-model and 2,000 fixed-policy rollouts. The study retains
all 12 final models, all five references, all three seeds and all ten profiles.
It uses the target data and budgets in the [frozen protocol](sv_load_frozen_evaluation_20261210.md).
Training and held-out testing remain outside this evaluation.

Own-context QR-CVaR uses less mean vehicle energy per result delivered
by its deadline in all four SV stress profiles. The same models have
higher mean cost, higher mean model CVaR, lower deadline compliance
and a greater final MEC CPU-workload share than combined-cost greedy.
The first follow-up should test how destinations are ranked using
the current received information.

## Paired performance against combined-cost greedy

Differences are own-context QR-CVaR minus greedy. Learned results are
arithmetic means over seeds 11, 29 and 47. Energy is mJ per result
delivered by its deadline. Deadline and MEC differences are percentage
points. CVaR is computed per model/profile from its upper four of 40
episode costs at alpha .9, then averaged across the three models.

| Profile | Mean episode cost | CVaR | Energy (mJ) | Deadline (pp) | MEC CPU share (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| nominal | +0.7913 | +1.3169 | -0.3498 | -2.5218 | +9.7037 |
| high_load | +4.4886 | +9.3135 | -0.5268 | -3.6522 | +16.4502 |
| fast_servers | +0.8108 | +1.4912 | -0.4064 | -2.4759 | +11.7835 |
| harsh_channel | +0.8079 | +1.4440 | -0.3658 | -2.4301 | +12.0485 |
| sv_bursty_moderate | +0.9211 | +1.4178 | -0.2237 | -3.2554 | +7.7407 |
| sv_bursty_severe | +1.1785 | +2.0097 | -0.0837 | -5.9147 | +7.0541 |
| sv_busy_start_moderate | +1.0202 | +1.8946 | -0.1937 | -3.2095 | +8.1269 |
| sv_busy_start_severe | +1.2258 | +2.4037 | -0.1727 | -4.0807 | +8.3920 |
| sv_constant_matched_moderate | +0.9151 | +1.5046 | -0.1040 | -3.3929 | +6.7125 |
| sv_constant_matched_severe | +0.9834 | +1.5880 | +0.0352 | -4.0348 | +4.9136 |

In the four SV stress profiles the relative energy change is -1.79%
to -4.76%. The relative mean-cost increase is 25.88% to 35.18%
and the relative CVaR increase is 26.99% to 48.46%. Across the
120 learned seed/profile rows, none has lower mean cost, lower CVaR
or strictly higher deadline compliance than greedy. The energy
improvement occurs in 19 of 30 own-context QR-CVaR seed/profile rows.
The small seed count and synthetic development cohort limit inference.

The predeclared nominal representation comparison (own minus zero,
both QR-CVaR) is -0.108913 mean cost (seed SD 0.119309) and -1.258349
mean model CVaR (SD 0.216716). Mean cost decreases for two seeds and
increases for seed 47. This comparison uses zero-context as its
reference. Greedy is the reference in the table above.

## What should change first

Compare the same offered tasks when both policies made their decisions
in the same slot, used snapshots at most 20 ms old, and each had at
least one unmasked V2V destination. The task percentage is a mean
over seeds. Each cost contribution divides the sum on this subset by
all 40 episodes per seed. The two policy-specific observations can
still represent different queues and different sets of SVs.

| Profile | Tasks in subset (%) | Subset contribution to full cost gap | Total cost gap |
| --- | ---: | ---: | ---: |
| nominal | 83.45 | +0.6206 | +0.7913 |
| high_load | 53.46 | +2.5403 | +4.4886 |
| fast_servers | 82.85 | +0.6351 | +0.8108 |
| harsh_channel | 83.17 | +0.6345 | +0.8079 |
| sv_bursty_moderate | 82.90 | +0.7153 | +0.9211 |
| sv_bursty_severe | 82.81 | +0.9484 | +1.1785 |
| sv_busy_start_moderate | 83.45 | +0.8168 | +1.0202 |
| sv_busy_start_severe | 83.40 | +1.0010 | +1.2258 |
| sv_constant_matched_moderate | 82.99 | +0.7111 | +0.9151 |
| sv_constant_matched_severe | 82.99 | +0.7667 | +0.9834 |

The gap persists under comparable decision timing and fresh information.
In severe bursty load the subset contributes +0.948 of the +1.179 cost
gap per episode. In severe busy start it contributes +1.001 of +1.226.
The subset covers about 83% of tasks in each scenario, so its share
of the gap is consistent with the number of tasks it contains. The
finding establishes that stale observations alone cannot explain the
gap. It cannot attribute the gap to a single causal mechanism.

In those two severe scenarios, own-context QR-CVaR initially chooses
MEC for 17.19% and 16.32% of tasks, versus 11.28% and 9.35% for greedy.
The weighted compute and queue cost increases are +0.729 and +0.221
under severe bursts, and +0.680 and +0.252 under severe busy start.
Interrupted attempts and slot-boundary waiting together contribute
+0.013 and +0.034. These are signed per-episode cost components.
The queue and compute findings suggest evaluating how the method
ranks V2V destinations as well as how often it uses direct MEC.

Cache degradation remains a plausible secondary issue. Severe bursty
load widens the cost gap by +0.195 versus the constant mean-matched
control. Moderate bursts change it by +0.006. In the 101 tasks
arriving within 300 ms of severe busy start, greedy delivers 100%
by deadline and the three-model mean is 89.11%. This documents an
early-service gap under the imposed load.

First test a fixed, greedy-anchored destination ranking on the same
cached action estimates and frozen QR-CVaR scores. Keep the current
frozen model and original greedy in the comparison. Freeze one
combination rule, deterministic tie-breaking and handling of infeasible
greedy estimates before making new comparisons. Compare on separate
paired development cases and check all five reporting metrics. If the
ranking experiment supports the hypothesis, learning downstream
cost residuals relative to greedy is a separate follow-up. Adding
capacity-history features is a separate observation experiment.

## Verification and provenance

All 400 files matched the run contract, exact case identities and
summary hashes. Task and episode ledgers reconciled for all 6,800
rollouts. Hashes below use the canonical JSON representation for
the protocol, contract and summary.

| Identity | SHA256 |
| --- | --- |
| Evaluation source | `6a672b8e2a6dc625f9731d4391520e6337ab1ad3ef8164c9810df795572acb93` |
| Protocol | `d852299a8234515b6a80d8e690fdf7dabc47b4fd448432129a6c8aee13168ee8` |
| Run contract | `07f0f7044c92daa25137078f4a825818571d9376c5baa8da52b6d42b1010d003` |
| Complete summary | `048615e9ce37ca86ac295a8ac8f1d698a0da5bf6f786a3b2b69bb6a420304946` |

Local run and analysis files are under
`reports/sv-load-frozen-development-v1-20261210/` and
`reports/sv-load-diagnostics-20261210/`. The full test run completed
with 715 passes and one skip. Old model files and source attestations
were verified by the read-only evaluation runner.

## All frozen models and reference policies

Per-method/profile records below retain all 120 seed/profile model
rows and 50 shared reference rows. Units are the same across methods.

| Profile | Method | Mean episode cost | CVaR | Energy (mJ) | Deadline (%) | MEC CPU share (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| nominal | always_mec | 4.9769 | 7.0354 | 1.9068 | 100.0000 | 100.0000 |
| nominal | always_v2v | 3.5756 | 5.4654 | 5.3044 | 98.0743 | 2.5349 |
| nominal | minimum_estimated_combined_cost | 3.3912 | 4.9441 | 4.8890 | 100.0000 | 9.7104 |
| nominal | minimum_estimated_latency | 4.6838 | 6.6583 | 2.3778 | 99.8624 | 87.1025 |
| nominal | own_issued_context/qr_dqn/seed-11 | 4.1562 | 6.6437 | 4.6831 | 96.9739 | 16.1016 |
| nominal | own_issued_context/qr_dqn/seed-29 | 4.1365 | 6.3413 | 5.0306 | 96.6988 | 8.0343 |
| nominal | own_issued_context/qr_dqn/seed-47 | 4.8121 | 6.8271 | 2.4688 | 99.7249 | 85.9283 |
| nominal | own_issued_context/qr_dqn_cvar/seed-11 | 4.1121 | 6.2897 | 4.8428 | 96.9739 | 8.2909 |
| nominal | own_issued_context/qr_dqn_cvar/seed-29 | 4.1600 | 6.6379 | 4.7048 | 96.6988 | 16.2208 |
| nominal | own_issued_context/qr_dqn_cvar/seed-47 | 4.2752 | 5.8552 | 4.0700 | 98.7620 | 33.7304 |
| nominal | uniform_random | 4.1137 | 5.9874 | 4.2099 | 97.2490 | 30.7033 |
| nominal | zero_context/qr_dqn/seed-11 | 4.2361 | 6.8990 | 5.1108 | 95.8735 | 6.1212 |
| nominal | zero_context/qr_dqn/seed-29 | 4.3296 | 7.0591 | 4.4039 | 96.5612 | 21.1347 |
| nominal | zero_context/qr_dqn/seed-47 | 4.1784 | 6.5830 | 4.6239 | 96.5612 | 16.9776 |
| nominal | zero_context/qr_dqn_cvar/seed-11 | 4.2442 | 7.3778 | 4.9575 | 96.1486 | 9.1520 |
| nominal | zero_context/qr_dqn_cvar/seed-29 | 4.3749 | 7.8225 | 4.6638 | 96.0110 | 15.6485 |
| nominal | zero_context/qr_dqn_cvar/seed-47 | 4.2549 | 7.3575 | 5.0981 | 95.5983 | 5.2694 |
| high_load | always_mec | 36.8438 | 71.5508 | 2.6755 | 84.4754 | 100.0000 |
| high_load | always_v2v | 19.7251 | 27.8403 | 5.4115 | 96.7523 | 16.8312 |
| high_load | minimum_estimated_combined_cost | 18.0555 | 26.0929 | 5.0004 | 98.7509 | 23.2453 |
| high_load | minimum_estimated_latency | 19.3863 | 25.6451 | 3.6690 | 98.7509 | 55.6429 |
| high_load | own_issued_context/qr_dqn/seed-11 | 22.3574 | 35.9813 | 4.8863 | 93.8615 | 29.1610 |
| high_load | own_issued_context/qr_dqn/seed-29 | 21.4248 | 29.0537 | 5.1165 | 94.0757 | 23.7224 |
| high_load | own_issued_context/qr_dqn/seed-47 | 31.5400 | 68.3553 | 2.9370 | 90.5425 | 87.9501 |
| high_load | own_issued_context/qr_dqn_cvar/seed-11 | 21.9499 | 34.1158 | 5.3522 | 93.3976 | 21.3576 |
| high_load | own_issued_context/qr_dqn_cvar/seed-29 | 22.2237 | 36.1586 | 4.3022 | 95.2534 | 42.2266 |
| high_load | own_issued_context/qr_dqn_cvar/seed-47 | 23.4586 | 35.9447 | 3.7665 | 96.6453 | 55.5024 |
| high_load | uniform_random | 17.6029 | 23.4589 | 4.2948 | 98.2869 | 39.4248 |
| high_load | zero_context/qr_dqn/seed-11 | 21.1286 | 31.2499 | 5.3194 | 94.9322 | 19.3741 |
| high_load | zero_context/qr_dqn/seed-29 | 22.1828 | 35.4240 | 4.3833 | 94.3612 | 38.5436 |
| high_load | zero_context/qr_dqn/seed-47 | 21.8068 | 34.9878 | 4.8053 | 94.2541 | 29.6558 |
| high_load | zero_context/qr_dqn_cvar/seed-11 | 21.3845 | 31.6922 | 5.1427 | 94.6110 | 22.4297 |
| high_load | zero_context/qr_dqn_cvar/seed-29 | 22.9674 | 34.9054 | 4.0886 | 94.6824 | 45.6071 |
| high_load | zero_context/qr_dqn_cvar/seed-47 | 21.9381 | 32.5500 | 5.5837 | 93.2191 | 16.8729 |
| fast_servers | always_mec | 4.9769 | 7.0354 | 1.9068 | 100.0000 | 100.0000 |
| fast_servers | always_v2v | 3.6364 | 5.5235 | 5.1920 | 98.2118 | 4.8150 |
| fast_servers | minimum_estimated_combined_cost | 3.4518 | 5.0156 | 4.7889 | 100.0000 | 11.5094 |
| fast_servers | minimum_estimated_latency | 4.7043 | 6.6994 | 2.3788 | 99.8624 | 87.6657 |
| fast_servers | own_issued_context/qr_dqn/seed-11 | 4.2583 | 6.7320 | 4.6965 | 97.2490 | 15.9263 |
| fast_servers | own_issued_context/qr_dqn/seed-29 | 4.1655 | 6.5140 | 4.8900 | 96.5612 | 11.2010 |
| fast_servers | own_issued_context/qr_dqn/seed-47 | 4.8458 | 6.9143 | 2.3768 | 99.4498 | 87.6824 |
| fast_servers | own_issued_context/qr_dqn_cvar/seed-11 | 4.0994 | 6.5788 | 4.7352 | 97.5241 | 9.5687 |
| fast_servers | own_issued_context/qr_dqn_cvar/seed-29 | 4.2807 | 6.5645 | 4.5094 | 97.1114 | 22.0405 |
| fast_servers | own_issued_context/qr_dqn_cvar/seed-47 | 4.4079 | 6.3770 | 3.9029 | 97.9367 | 38.2695 |
| fast_servers | uniform_random | 4.1485 | 5.9803 | 4.1838 | 97.5241 | 31.8063 |
| fast_servers | zero_context/qr_dqn/seed-11 | 4.2724 | 7.3747 | 4.9900 | 95.8735 | 8.9432 |
| fast_servers | zero_context/qr_dqn/seed-29 | 4.2920 | 7.1273 | 4.5497 | 96.9739 | 17.3644 |
| fast_servers | zero_context/qr_dqn/seed-47 | 4.1989 | 6.4793 | 4.6482 | 97.2490 | 18.6155 |
| fast_servers | zero_context/qr_dqn_cvar/seed-11 | 4.3184 | 7.0960 | 4.9357 | 96.1486 | 11.2466 |
| fast_servers | zero_context/qr_dqn_cvar/seed-29 | 4.4602 | 8.2468 | 4.6184 | 95.8735 | 16.9035 |
| fast_servers | zero_context/qr_dqn_cvar/seed-47 | 4.3101 | 7.3775 | 4.9318 | 96.2861 | 9.6760 |
| harsh_channel | always_mec | 4.9769 | 7.0354 | 1.9068 | 100.0000 | 100.0000 |
| harsh_channel | always_v2v | 3.6311 | 5.5108 | 5.2081 | 98.0743 | 5.0257 |
| harsh_channel | minimum_estimated_combined_cost | 3.4393 | 5.0192 | 4.7765 | 100.0000 | 12.3002 |
| harsh_channel | minimum_estimated_latency | 4.6848 | 6.6167 | 2.3796 | 99.8624 | 87.2319 |
| harsh_channel | own_issued_context/qr_dqn/seed-11 | 4.1222 | 6.4190 | 4.6537 | 97.2490 | 18.2093 |
| harsh_channel | own_issued_context/qr_dqn/seed-29 | 4.1647 | 6.2458 | 4.9724 | 96.5612 | 12.1342 |
| harsh_channel | own_issued_context/qr_dqn/seed-47 | 4.8591 | 6.8617 | 2.3604 | 99.7249 | 88.9813 |
| harsh_channel | own_issued_context/qr_dqn_cvar/seed-11 | 4.1766 | 6.4949 | 4.8568 | 96.6988 | 12.4905 |
| harsh_channel | own_issued_context/qr_dqn_cvar/seed-29 | 4.2317 | 6.7262 | 4.5188 | 97.2490 | 21.1015 |
| harsh_channel | own_issued_context/qr_dqn_cvar/seed-47 | 4.3333 | 6.1684 | 3.8565 | 98.7620 | 39.4541 |
| harsh_channel | uniform_random | 4.1241 | 5.8225 | 4.1117 | 98.0743 | 34.1532 |
| harsh_channel | zero_context/qr_dqn/seed-11 | 4.1740 | 6.6816 | 5.0288 | 96.8363 | 9.5598 |
| harsh_channel | zero_context/qr_dqn/seed-29 | 4.2957 | 6.9844 | 4.5809 | 96.4237 | 16.7632 |
| harsh_channel | zero_context/qr_dqn/seed-47 | 4.1236 | 6.1669 | 4.6063 | 97.1114 | 19.0371 |
| harsh_channel | zero_context/qr_dqn_cvar/seed-11 | 4.2422 | 7.4138 | 4.8191 | 96.1486 | 12.9264 |
| harsh_channel | zero_context/qr_dqn_cvar/seed-29 | 4.3304 | 7.8976 | 4.6035 | 96.4237 | 18.4224 |
| harsh_channel | zero_context/qr_dqn_cvar/seed-47 | 4.2115 | 7.2344 | 5.0846 | 96.4237 | 7.7213 |
| sv_bursty_moderate | always_mec | 4.9769 | 7.0354 | 1.9068 | 100.0000 | 100.0000 |
| sv_bursty_moderate | always_v2v | 3.8269 | 6.0647 | 5.1832 | 97.1114 | 3.9641 |
| sv_bursty_moderate | minimum_estimated_combined_cost | 3.5584 | 5.2527 | 4.7012 | 99.8624 | 12.6415 |
| sv_bursty_moderate | minimum_estimated_latency | 4.7206 | 6.7224 | 2.3472 | 99.8624 | 87.3383 |
| sv_bursty_moderate | own_issued_context/qr_dqn/seed-11 | 4.4467 | 7.1456 | 4.6540 | 96.2861 | 16.7365 |
| sv_bursty_moderate | own_issued_context/qr_dqn/seed-29 | 4.5860 | 7.4594 | 5.0900 | 94.4979 | 8.4437 |
| sv_bursty_moderate | own_issued_context/qr_dqn/seed-47 | 4.8884 | 6.8862 | 2.4799 | 99.3122 | 85.0352 |
| sv_bursty_moderate | own_issued_context/qr_dqn_cvar/seed-11 | 4.4751 | 6.9328 | 4.7484 | 96.1486 | 9.5737 |
| sv_bursty_moderate | own_issued_context/qr_dqn_cvar/seed-29 | 4.4697 | 6.7785 | 4.6406 | 95.8735 | 17.8741 |
| sv_bursty_moderate | own_issued_context/qr_dqn_cvar/seed-47 | 4.4937 | 6.3004 | 4.0433 | 97.7992 | 33.6990 |
| sv_bursty_moderate | uniform_random | 4.3211 | 6.4229 | 4.1879 | 96.6988 | 30.6729 |
| sv_bursty_moderate | zero_context/qr_dqn/seed-11 | 4.6948 | 7.8226 | 5.0482 | 94.0853 | 7.4455 |
| sv_bursty_moderate | zero_context/qr_dqn/seed-29 | 4.6959 | 7.8348 | 4.3654 | 95.1857 | 22.6767 |
| sv_bursty_moderate | zero_context/qr_dqn/seed-47 | 4.4343 | 6.9732 | 4.5593 | 95.8735 | 18.3186 |
| sv_bursty_moderate | zero_context/qr_dqn_cvar/seed-11 | 4.6074 | 7.7933 | 4.9228 | 94.4979 | 10.4212 |
| sv_bursty_moderate | zero_context/qr_dqn_cvar/seed-29 | 4.7233 | 8.3134 | 4.6093 | 94.9106 | 17.0685 |
| sv_bursty_moderate | zero_context/qr_dqn_cvar/seed-47 | 4.5932 | 7.7912 | 5.0993 | 93.6726 | 5.5169 |
| sv_bursty_severe | always_mec | 4.9769 | 7.0354 | 1.9068 | 100.0000 | 100.0000 |
| sv_bursty_severe | always_v2v | 4.1272 | 6.7651 | 5.1895 | 96.1486 | 4.5072 |
| sv_bursty_severe | minimum_estimated_combined_cost | 3.7648 | 5.7303 | 4.6665 | 99.7249 | 15.3060 |
| sv_bursty_severe | minimum_estimated_latency | 4.7785 | 6.8152 | 2.3523 | 99.7249 | 87.5764 |
| sv_bursty_severe | own_issued_context/qr_dqn/seed-11 | 4.9298 | 7.6457 | 4.7623 | 93.2600 | 19.8062 |
| sv_bursty_severe | own_issued_context/qr_dqn/seed-29 | 5.2293 | 9.7622 | 5.1067 | 91.8845 | 10.6110 |
| sv_bursty_severe | own_issued_context/qr_dqn/seed-47 | 5.0063 | 7.0298 | 2.4698 | 98.7620 | 84.9779 |
| sv_bursty_severe | own_issued_context/qr_dqn_cvar/seed-11 | 4.9463 | 8.0636 | 4.8872 | 93.5351 | 9.9360 |
| sv_bursty_severe | own_issued_context/qr_dqn_cvar/seed-29 | 4.9539 | 7.7475 | 4.7546 | 92.8473 | 20.6541 |
| sv_bursty_severe | own_issued_context/qr_dqn_cvar/seed-47 | 4.9299 | 7.4089 | 4.1066 | 95.0481 | 36.4903 |
| sv_bursty_severe | uniform_random | 4.6687 | 6.9561 | 4.2087 | 95.7359 | 31.3336 |
| sv_bursty_severe | zero_context/qr_dqn/seed-11 | 5.2285 | 9.2993 | 5.1012 | 92.1596 | 8.2004 |
| sv_bursty_severe | zero_context/qr_dqn/seed-29 | 5.0918 | 8.7427 | 4.3562 | 93.5351 | 24.2487 |
| sv_bursty_severe | zero_context/qr_dqn/seed-47 | 4.9060 | 7.8247 | 4.6374 | 93.2600 | 19.7877 |
| sv_bursty_severe | zero_context/qr_dqn_cvar/seed-11 | 5.0201 | 7.9867 | 4.9518 | 93.1224 | 11.4842 |
| sv_bursty_severe | zero_context/qr_dqn_cvar/seed-29 | 5.1141 | 8.8590 | 4.5900 | 92.9849 | 20.3773 |
| sv_bursty_severe | zero_context/qr_dqn_cvar/seed-47 | 5.0546 | 8.2653 | 5.1660 | 91.8845 | 5.7983 |
| sv_busy_start_moderate | always_mec | 4.9769 | 7.0354 | 1.9068 | 100.0000 | 100.0000 |
| sv_busy_start_moderate | always_v2v | 3.7122 | 5.7921 | 5.2220 | 97.6616 | 3.0492 |
| sv_busy_start_moderate | minimum_estimated_combined_cost | 3.4825 | 4.9960 | 4.6889 | 100.0000 | 12.4817 |
| sv_busy_start_moderate | minimum_estimated_latency | 4.6924 | 6.6583 | 2.3701 | 99.8624 | 87.3575 |
| sv_busy_start_moderate | own_issued_context/qr_dqn/seed-11 | 4.4963 | 7.4512 | 4.6132 | 96.0110 | 16.9186 |
| sv_busy_start_moderate | own_issued_context/qr_dqn/seed-29 | 4.3770 | 6.6905 | 5.0606 | 96.0110 | 8.7402 |
| sv_busy_start_moderate | own_issued_context/qr_dqn/seed-47 | 4.8507 | 6.9243 | 2.4635 | 99.5873 | 85.5285 |
| sv_busy_start_moderate | own_issued_context/qr_dqn_cvar/seed-11 | 4.4381 | 6.7396 | 4.8689 | 96.5612 | 9.5631 |
| sv_busy_start_moderate | own_issued_context/qr_dqn_cvar/seed-29 | 4.5136 | 7.2886 | 4.6224 | 95.8735 | 17.1955 |
| sv_busy_start_moderate | own_issued_context/qr_dqn_cvar/seed-47 | 4.5563 | 6.6437 | 3.9945 | 97.9367 | 35.0674 |
| sv_busy_start_moderate | uniform_random | 4.2970 | 6.4845 | 4.1776 | 97.1114 | 31.0226 |
| sv_busy_start_moderate | zero_context/qr_dqn/seed-11 | 4.5857 | 8.0666 | 5.1240 | 94.9106 | 6.6734 |
| sv_busy_start_moderate | zero_context/qr_dqn/seed-29 | 4.5569 | 7.7978 | 4.4010 | 96.0110 | 21.3883 |
| sv_busy_start_moderate | zero_context/qr_dqn/seed-47 | 4.5025 | 7.8065 | 4.5101 | 95.8735 | 18.3528 |
| sv_busy_start_moderate | zero_context/qr_dqn_cvar/seed-11 | 4.6692 | 8.7610 | 4.8753 | 95.8735 | 9.9702 |
| sv_busy_start_moderate | zero_context/qr_dqn_cvar/seed-29 | 4.7626 | 9.1416 | 4.6280 | 95.0481 | 16.8941 |
| sv_busy_start_moderate | zero_context/qr_dqn_cvar/seed-47 | 4.6521 | 8.7087 | 5.0377 | 95.3232 | 5.4935 |
| sv_busy_start_severe | always_mec | 4.9769 | 7.0354 | 1.9068 | 100.0000 | 100.0000 |
| sv_busy_start_severe | always_v2v | 3.7387 | 5.9301 | 5.2161 | 97.6616 | 2.9219 |
| sv_busy_start_severe | minimum_estimated_combined_cost | 3.4844 | 4.9602 | 4.6800 | 100.0000 | 13.0508 |
| sv_busy_start_severe | minimum_estimated_latency | 4.6924 | 6.6583 | 2.3701 | 99.8624 | 87.3575 |
| sv_busy_start_severe | own_issued_context/qr_dqn/seed-11 | 4.7049 | 8.1369 | 4.5974 | 95.3232 | 17.7952 |
| sv_busy_start_severe | own_issued_context/qr_dqn/seed-29 | 4.5716 | 6.8284 | 5.0615 | 95.1857 | 9.1827 |
| sv_busy_start_severe | own_issued_context/qr_dqn/seed-47 | 4.9090 | 6.9819 | 2.4689 | 99.1747 | 85.3345 |
| sv_busy_start_severe | own_issued_context/qr_dqn_cvar/seed-11 | 4.6118 | 6.9899 | 4.8834 | 95.5983 | 9.9325 |
| sv_busy_start_severe | own_issued_context/qr_dqn_cvar/seed-29 | 4.7286 | 7.8790 | 4.6394 | 94.9106 | 17.9108 |
| sv_busy_start_severe | own_issued_context/qr_dqn_cvar/seed-47 | 4.7899 | 7.2228 | 3.9990 | 97.2490 | 36.4851 |
| sv_busy_start_severe | uniform_random | 4.4552 | 6.7693 | 4.2015 | 96.5612 | 30.5543 |
| sv_busy_start_severe | zero_context/qr_dqn/seed-11 | 4.8547 | 8.6749 | 5.1256 | 93.3975 | 7.5888 |
| sv_busy_start_severe | zero_context/qr_dqn/seed-29 | 4.7486 | 8.1777 | 4.4005 | 94.7730 | 21.7468 |
| sv_busy_start_severe | zero_context/qr_dqn/seed-47 | 4.7258 | 8.4341 | 4.5331 | 95.0481 | 18.6741 |
| sv_busy_start_severe | zero_context/qr_dqn_cvar/seed-11 | 4.9172 | 9.4974 | 4.9623 | 94.6355 | 10.6143 |
| sv_busy_start_severe | zero_context/qr_dqn_cvar/seed-29 | 5.0129 | 9.7842 | 4.6705 | 93.9477 | 18.2310 |
| sv_busy_start_severe | zero_context/qr_dqn_cvar/seed-47 | 4.8681 | 9.2068 | 5.1446 | 94.4979 | 5.1955 |
| sv_constant_matched_moderate | always_mec | 4.9769 | 7.0354 | 1.9068 | 100.0000 | 100.0000 |
| sv_constant_matched_moderate | always_v2v | 3.8280 | 5.8852 | 5.1683 | 97.5241 | 2.7002 |
| sv_constant_matched_moderate | minimum_estimated_combined_cost | 3.5373 | 5.1761 | 4.5376 | 100.0000 | 13.8703 |
| sv_constant_matched_moderate | minimum_estimated_latency | 4.7325 | 6.7120 | 2.3437 | 99.8624 | 87.4437 |
| sv_constant_matched_moderate | own_issued_context/qr_dqn/seed-11 | 4.4148 | 7.0173 | 4.6498 | 96.4237 | 16.7878 |
| sv_constant_matched_moderate | own_issued_context/qr_dqn/seed-29 | 4.3823 | 6.8720 | 4.9253 | 96.0110 | 7.7032 |
| sv_constant_matched_moderate | own_issued_context/qr_dqn/seed-47 | 4.8645 | 6.8518 | 2.4351 | 99.4498 | 85.4634 |
| sv_constant_matched_moderate | own_issued_context/qr_dqn_cvar/seed-11 | 4.4154 | 6.7468 | 4.7454 | 96.2861 | 8.9090 |
| sv_constant_matched_moderate | own_issued_context/qr_dqn_cvar/seed-29 | 4.4424 | 6.9319 | 4.5424 | 96.0110 | 18.3998 |
| sv_constant_matched_moderate | own_issued_context/qr_dqn_cvar/seed-47 | 4.4994 | 6.3634 | 4.0132 | 97.5241 | 34.4394 |
| sv_constant_matched_moderate | uniform_random | 4.2969 | 6.3014 | 4.1475 | 97.2490 | 31.3508 |
| sv_constant_matched_moderate | zero_context/qr_dqn/seed-11 | 4.5215 | 7.7925 | 5.0032 | 95.0481 | 6.8765 |
| sv_constant_matched_moderate | zero_context/qr_dqn/seed-29 | 4.5905 | 7.9277 | 4.2824 | 95.8735 | 21.7290 |
| sv_constant_matched_moderate | zero_context/qr_dqn/seed-47 | 4.4221 | 6.9539 | 4.5096 | 95.5983 | 19.1774 |
| sv_constant_matched_moderate | zero_context/qr_dqn_cvar/seed-11 | 4.5330 | 7.8082 | 4.8492 | 95.7359 | 10.0493 |
| sv_constant_matched_moderate | zero_context/qr_dqn_cvar/seed-29 | 4.6608 | 8.3948 | 4.5745 | 96.0110 | 16.5993 |
| sv_constant_matched_moderate | zero_context/qr_dqn_cvar/seed-47 | 4.5869 | 7.8256 | 5.0399 | 94.7730 | 5.3262 |
| sv_constant_matched_severe | always_mec | 4.9769 | 7.0354 | 1.9068 | 100.0000 | 100.0000 |
| sv_constant_matched_severe | always_v2v | 4.0849 | 6.2877 | 5.0494 | 96.9739 | 2.9871 |
| sv_constant_matched_severe | minimum_estimated_combined_cost | 3.7077 | 5.3056 | 4.3499 | 99.8624 | 16.3637 |
| sv_constant_matched_severe | minimum_estimated_latency | 4.7599 | 6.7771 | 2.3140 | 99.8624 | 87.9043 |
| sv_constant_matched_severe | own_issued_context/qr_dqn/seed-11 | 4.6143 | 6.9840 | 4.4722 | 96.4237 | 18.0183 |
| sv_constant_matched_severe | own_issued_context/qr_dqn/seed-29 | 4.6925 | 7.3466 | 4.9539 | 94.2228 | 8.4750 |
| sv_constant_matched_severe | own_issued_context/qr_dqn/seed-47 | 4.9153 | 6.9259 | 2.4539 | 99.1747 | 85.1169 |
| sv_constant_matched_severe | own_issued_context/qr_dqn_cvar/seed-11 | 4.7108 | 7.0850 | 4.7640 | 94.9106 | 9.2973 |
| sv_constant_matched_severe | own_issued_context/qr_dqn_cvar/seed-29 | 4.6534 | 6.9854 | 4.4566 | 95.7359 | 19.4477 |
| sv_constant_matched_severe | own_issued_context/qr_dqn_cvar/seed-47 | 4.7092 | 6.6104 | 3.9347 | 96.8363 | 35.0868 |
| sv_constant_matched_severe | uniform_random | 4.5052 | 6.5079 | 4.1895 | 95.7359 | 31.0163 |
| sv_constant_matched_severe | zero_context/qr_dqn/seed-11 | 4.8704 | 8.0240 | 5.0322 | 93.1224 | 7.4914 |
| sv_constant_matched_severe | zero_context/qr_dqn/seed-29 | 4.8441 | 8.2829 | 4.3298 | 94.6355 | 22.4254 |
| sv_constant_matched_severe | zero_context/qr_dqn/seed-47 | 4.6241 | 7.0956 | 4.4283 | 95.5983 | 19.6411 |
| sv_constant_matched_severe | zero_context/qr_dqn_cvar/seed-11 | 4.7937 | 8.0233 | 4.7557 | 94.2228 | 11.6285 |
| sv_constant_matched_severe | zero_context/qr_dqn_cvar/seed-29 | 4.9254 | 8.6685 | 4.5487 | 93.9477 | 17.4737 |
| sv_constant_matched_severe | zero_context/qr_dqn_cvar/seed-47 | 4.8684 | 8.0549 | 5.0819 | 92.8473 | 5.6025 |
