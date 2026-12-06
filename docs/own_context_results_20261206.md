# Complete own-context development study: verified results 2026 12 06

The received references complete the fixed study: twelve independently trained
chains, all 612 previously inspected checkpoints, 6000 training episodes,
960 learned-validation episodes and 400 shared fixed-policy episodes
(7360 physical episodes already executed in Colab). The unchanged collector
reports `complete`; no new training, simulation, evaluation or test trajectory
was executed by this receipt/collection audit. All seeds 11/29/47 and all four
profiles remain included. Main paper training and held-out testing are unstarted.

The candidate own-context QR-DQN + CVaR has lower mean vehicle energy per
on-time delivered result than combined-cost greedy in each profile, but higher
mean cost and mean model CVaR, lower deadline compliance and greater MEC
workload share. This is a measured tradeoff, not overall superiority or
achievement of the goal to reduce MEC load. The primary method/endpoint,
cost/reward/weights, budgets, architecture and physical assumptions are unchanged.

## Provenance and verification

Original Downloads ZIP/receipt are preserved. Independent copies, received
report, read-only collection view and full JSON/Markdown evidence remain under
ignored `reports/colab-own-context-results-bc5c7ff-20261206/`.

| Identity | Value |
| --- | --- |
| Archive | `own-context-references-6bb6eed39018440ab18dfc8cea651c2f.zip` |
| Archive bytes / payload files / ZIP members | 604463 / 1 / 2 |
| Archive SHA256 | `715c0e955e32267c9ba3ff2161203db4608d3ec081b2974cb10ec58bf671b10f` |
| Received report SHA256 | `ad86b99d312254820a8623e874cf21225a276552a69f242b36d4629027b9c8b3` |
| Producer commit | `bc5c7ff05e15efa61a15d0c9dc2d073f7825830a` |
| Python source | `4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd` |
| Own-context protocol | `e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e` |
| Scenario protocol | `0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22` |
| Producer runtime | `f42fedce041862a177f3cd7fb86fefbd53557342af970b898cfd86e95f5b8463` |

The producer remains Linux/x86_64 CPython 3.13.18, Torch 2.14.1+cpu,
NumPy 2.4.6, deterministic CPU with one thread. Windows is only the auditor;
no cross-platform training reproduction or relaxed resume guard is claimed.

Receipt verification checked archive hashes, bounded paths/inventory/CRC,
manifest identity, recorded scenario manifests, full-drain/client proofs and
owner cost accounting. The 80 manifest cohorts and all five-policy settings
match public static hardware and objective constants. All 20 producer cost
summaries match recomputation. The 400 reference episodes retain 12745 task
instances; this includes reuse of the same scenes by five distinct policies.

All learned/fixed cohorts pair in scenario identity and seed/order. Each
model/profile uses twenty episodes with 360/1469/360/360 task instances in
nominal/high_load/fast_servers/harsh_channel respectively. Scenarios are paired
inputs; realized queues, channel draws and outcomes need not be identical.

The unchanged collector produces 48 model/profile rows, 20 fixed-policy/profile
rows, 24 paired representation rows and 16 seed groups. Independent arithmetic
checks reconcile energy/count ratios, compliance, mean MEC shares and every
greedy difference in all 68 rows; the twenty fixed cost means and upper-tail
values were independently checked as well. Across-seed means/sample SDs were
checked against all retained per-seed rows. No learner was constructed, no
checkpoint tensor loaded, and acting/learning/scenario generation were blocked.
All producer payloads and global RNG/settings stayed unchanged. Earlier receipt
milestones already inspected all 612 checkpoint tensors; this collection hashes
and verifies the journals without repeating tensor loading. No scientific code
or formula changed, so preparation tests were not rerun for this data-only step.

## Fixed definitions and aggregation

- Primary cost is the unchanged dimensionless episode sum of task costs:
  `.60 * T/D + .25 * E_mobile/E_budget + .15 * M`; reward is negative cost.
  No deadline surcharge or manual task class was added.
- CVaR is the empirical upper-cost tail at alpha .9 within each model/profile.
  Twenty episodes give approximately two episode-equivalents of tail mass.
  Across seeds we average separate model CVaRs; no pooled seed tail is used.
- Supplementary energy is all modeled UV+SV task-attributable joules through
  complete drain, divided by results delivered to their owners at or before
  deadline. Query, interrupted attempts, fallback and late-task energy remain
  included. MEC infrastructure, traction and unmodeled background energy are
  excluded. The cohort ratio is sum energy / sum on-time results, not an
  average of episode ratios. Each seed ratio stays separate before mean/SD.
- Deadline compliance is on-time results / offered tasks. Eventual completion
  does not imply on-time completion. MEC workload is mean nonempty-episode
  final-MEC CPU-workload share, not utilization or absolute infrastructure work.
- Zero on-time denominators remain null with counts/status and no row omitted.
  This collection retains 0 zero-on-time episode rows;
  the tables do not filter outcomes on this basis.
- The five fixed policies use the same mandatory query/cache protocol.
  `always_mec` here is query-inclusive; a query-free MEC baseline and the
  adapted paper best-response baseline remain separate future work.

## Predeclared primary comparison: own context versus zero context

Nominal QR-CVaR, three paired model seeds, fixed final budget:

| Seed | Own minus zero mean cost | Own minus zero model CVaR |
| ---: | ---: | ---: |
| 11 | -0.082107 | -0.764147 |
| 29 | -0.199002 | -0.213749 |
| 47 | +0.254754 | -0.791378 |
| Mean +/- sample SD | -0.008785 +/- 0.235596 | -0.589758 +/- 0.325918 |

Mean cost changes from 4.352893 to 4.344108 (-0.202%); the mean-of-model-CVaRs
changes from 7.685985 to 7.096227 (-7.673%). The descriptive mean direction
and nonincreasing tail guard are met. Cost improves in two seeds and worsens
in seed 47; all three nominal model-CVaR differences are negative. The cost
difference is small relative to the paired seed SD. These development data
do not establish significance, robust generalization, automatic adoption or
superiority over greedy. In high_load the own-context QR-CVaR mean cost is
higher than zero-context, despite a lower mean model CVaR.

## Own-context QR-CVaR versus combined-cost greedy

Learned values are arithmetic means across all three seeds. Percent changes
compare the seed mean to the single shared fixed-policy statistic. Deadline
and MEC differences use percentage points (pp), not relative percentages.

| Profile | Energy greedy / learned (mJ per on-time result) | Energy change | Cost change | Model CVaR change | Deadline greedy / learned (%) | MEC share greedy / learned (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nominal | 4.957 / 4.746 | -4.27% | +19.88% | +22.57% | 100.00 / 97.31 | 12.52 / 17.36 |
| high_load | 5.164 / 4.553 | -11.84% | +25.81% | +23.08% | 98.77 / 95.23 | 23.26 / 39.60 |
| fast_servers | 4.865 / 4.690 | -3.61% | +17.96% | +21.02% | 100.00 / 97.87 | 14.60 / 18.50 |
| harsh_channel | 4.886 / 4.631 | -5.22% | +17.33% | +17.38% | 100.00 / 97.69 | 17.39 / 22.93 |

Energy is lower in the three-seed mean in every profile, by 3.61-11.84%.
It is lower in only 7/12 individual own-context QR-CVaR seed/profile rows,
not every seed. Mean cost remains 17.33-25.81% higher and mean model CVaR
17.38-23.08% higher. Compliance is 2.13-3.54 pp lower and MEC share is
3.89-16.33 pp higher. No learned configuration wins on cost or CVaR in any
of the 48 seed/profile rows. None has strictly greater deadline compliance
in those rows. This precludes an overall-win claim on the current objective.

Lower vehicle-only energy can coexist with greater MEC use because MEC
infrastructure energy is excluded by the agreed definition. The observed
coexistence is consistent with a routing tradeoff; this audit does not prove
a causal explanation. It neither changes the metric nor satisfies the
original aim of reducing MEC workload without degrading service.

## All seed-group summaries

Each entry is mean +/- sample SD across three independent model seeds.
Energy is mJ/on-time result; compliance and MEC share are percentages.
No seed/model/profile is selected or pooled into a new risk estimate.

| Mode | Algorithm | Profile | Mean cost | Mean model CVaR | Energy (mJ) | Deadline (%) | MEC share (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| zero_context | qr_dqn | nominal | 4.2511 +/- 0.1334 | 7.5620 +/- 0.3500 | 4.934 +/- 0.168 | 97.69 +/- 0.32 | 15.89 +/- 5.59 |
| own_issued_context | qr_dqn | nominal | 4.5127 +/- 0.3803 | 7.2126 +/- 0.3297 | 4.275 +/- 1.532 | 97.22 +/- 1.73 | 35.48 +/- 42.45 |
| zero_context | qr_dqn | high_load | 23.0254 +/- 0.4196 | 34.9006 +/- 2.2743 | 5.078 +/- 0.515 | 94.30 +/- 0.70 | 28.00 +/- 9.52 |
| own_issued_context | qr_dqn | high_load | 26.4036 +/- 5.9893 | 40.3929 +/- 11.3625 | 4.408 +/- 1.217 | 93.31 +/- 1.64 | 46.47 +/- 35.41 |
| zero_context | qr_dqn | fast_servers | 4.3030 +/- 0.0783 | 7.5031 +/- 0.4067 | 4.762 +/- 0.156 | 97.31 +/- 0.58 | 15.59 +/- 3.87 |
| own_issued_context | qr_dqn | fast_servers | 4.5062 +/- 0.3164 | 7.0837 +/- 0.1351 | 4.208 +/- 1.444 | 97.59 +/- 1.63 | 34.94 +/- 42.53 |
| zero_context | qr_dqn | harsh_channel | 4.2467 +/- 0.0110 | 7.2965 +/- 0.2773 | 4.857 +/- 0.283 | 97.78 +/- 0.56 | 18.71 +/- 6.17 |
| own_issued_context | qr_dqn | harsh_channel | 4.4829 +/- 0.4449 | 6.9656 +/- 0.1095 | 4.084 +/- 1.372 | 98.24 +/- 1.05 | 40.27 +/- 41.16 |
| zero_context | qr_dqn_cvar | nominal | 4.3529 +/- 0.0992 | 7.6860 +/- 0.2098 | 5.053 +/- 0.194 | 96.11 +/- 0.48 | 10.36 +/- 6.41 |
| own_issued_context | qr_dqn_cvar | nominal | 4.3441 +/- 0.1967 | 7.0962 +/- 0.1289 | 4.746 +/- 0.455 | 97.31 +/- 0.16 | 17.36 +/- 11.70 |
| zero_context | qr_dqn_cvar | high_load | 23.6032 +/- 0.8161 | 36.7120 +/- 4.1241 | 5.226 +/- 0.736 | 93.44 +/- 1.45 | 26.39 +/- 14.38 |
| own_issued_context | qr_dqn_cvar | high_load | 23.7527 +/- 1.0683 | 34.2749 +/- 2.1522 | 4.553 +/- 0.817 | 95.23 +/- 0.90 | 39.60 +/- 17.82 |
| zero_context | qr_dqn_cvar | fast_servers | 4.3733 +/- 0.1646 | 7.5275 +/- 0.0644 | 4.910 +/- 0.231 | 96.30 +/- 0.70 | 12.91 +/- 9.21 |
| own_issued_context | qr_dqn_cvar | fast_servers | 4.3228 +/- 0.1249 | 7.0549 +/- 0.3636 | 4.690 +/- 0.466 | 97.87 +/- 0.32 | 18.50 +/- 12.45 |
| zero_context | qr_dqn_cvar | harsh_channel | 4.3616 +/- 0.1084 | 7.5849 +/- 0.2466 | 4.857 +/- 0.244 | 96.39 +/- 0.28 | 15.22 +/- 6.68 |
| own_issued_context | qr_dqn_cvar | harsh_channel | 4.3109 +/- 0.1433 | 6.8933 +/- 0.1470 | 4.631 +/- 0.512 | 97.69 +/- 0.42 | 22.93 +/- 12.15 |

## Every model and fixed-policy row

The following unchanged collector table retains all 48 model/profile and
20 fixed-policy/profile rows. Fixed policies are shared once per profile;
no fictitious three-seed replication is assigned to them. Complete precision,
per-episode counts/energy, all paired differences and seed-statistic values
are retained in `complete_grid.json` in the evidence directory.

| Mode / fixed policy | Algorithm | Seed | Profile | Mean cost | Model CVaR | mJ/on-time result | Deadline % | MEC workload % |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| zero_context | qr_dqn | 11 | nominal | 4.104857 | 7.368115 | 5.072696 | 97.500000 | 11.437270 |
| zero_context | qr_dqn | 11 | high_load | 23.100540 | 35.518300 | 5.624187 | 93.533016 | 18.887883 |
| zero_context | qr_dqn | 11 | fast_servers | 4.223689 | 7.344036 | 4.878177 | 97.500000 | 12.199406 |
| zero_context | qr_dqn | 11 | harsh_channel | 4.242932 | 7.374425 | 5.054033 | 97.222222 | 14.921346 |
| zero_context | qr_dqn | 29 | nominal | 4.366053 | 7.965939 | 4.746847 | 98.055556 | 22.165780 |
| zero_context | qr_dqn | 29 | high_load | 23.402377 | 36.802253 | 4.601298 | 94.486045 | 37.877354 |
| zero_context | qr_dqn | 29 | fast_servers | 4.380229 | 7.965334 | 4.584471 | 97.777778 | 19.806990 |
| zero_context | qr_dqn | 29 | harsh_channel | 4.259094 | 7.526558 | 4.532126 | 98.333333 | 25.832750 |
| zero_context | qr_dqn | 47 | nominal | 4.282255 | 7.351798 | 4.982051 | 97.500000 | 14.070819 |
| zero_context | qr_dqn | 47 | high_load | 22.573310 | 32.381326 | 5.010009 | 94.894486 | 27.246834 |
| zero_context | qr_dqn | 47 | fast_servers | 4.304935 | 7.200052 | 4.824022 | 96.666667 | 14.756723 |
| zero_context | qr_dqn | 47 | harsh_channel | 4.238076 | 6.988568 | 4.984724 | 97.777778 | 15.382469 |
| zero_context | qr_dqn_cvar | 11 | nominal | 4.279910 | 7.750090 | 5.020914 | 96.388889 | 9.848150 |
| zero_context | qr_dqn_cvar | 11 | high_load | 22.680063 | 32.194137 | 5.447881 | 94.281824 | 21.545327 |
| zero_context | qr_dqn_cvar | 11 | fast_servers | 4.299328 | 7.453378 | 5.006872 | 96.388889 | 9.039772 |
| zero_context | qr_dqn_cvar | 11 | harsh_channel | 4.274748 | 7.645336 | 4.831044 | 96.666667 | 13.237074 |
| zero_context | qr_dqn_cvar | 29 | nominal | 4.465797 | 7.451651 | 4.877097 | 95.555556 | 17.017966 |
| zero_context | qr_dqn_cvar | 29 | high_load | 24.228714 | 40.274663 | 4.404479 | 94.281824 | 42.566206 |
| zero_context | qr_dqn_cvar | 29 | fast_servers | 4.561864 | 7.560750 | 4.646011 | 95.555556 | 23.424125 |
| zero_context | qr_dqn_cvar | 29 | harsh_channel | 4.483060 | 7.313686 | 4.626464 | 96.111111 | 22.668399 |
| zero_context | qr_dqn_cvar | 47 | nominal | 4.312971 | 7.856214 | 5.261463 | 96.388889 | 4.224250 |
| zero_context | qr_dqn_cvar | 47 | high_load | 23.900716 | 37.667249 | 5.824404 | 91.763104 | 15.064970 |
| zero_context | qr_dqn_cvar | 47 | fast_servers | 4.258645 | 7.568516 | 5.075712 | 96.944444 | 6.263392 |
| zero_context | qr_dqn_cvar | 47 | harsh_channel | 4.326885 | 7.795558 | 5.112727 | 96.388889 | 9.766776 |
| own_issued_context | qr_dqn | 11 | nominal | 4.401342 | 7.576403 | 5.220407 | 95.833333 | 11.982163 |
| own_issued_context | qr_dqn | 11 | high_load | 22.895499 | 32.960300 | 5.049570 | 94.417971 | 27.686835 |
| own_issued_context | qr_dqn | 11 | fast_servers | 4.345017 | 7.234678 | 5.229617 | 96.388889 | 9.233132 |
| own_issued_context | qr_dqn | 11 | harsh_channel | 4.227575 | 6.847729 | 4.933698 | 97.500000 | 16.395909 |
| own_issued_context | qr_dqn | 29 | nominal | 4.200506 | 6.933591 | 5.097999 | 96.666667 | 9.978755 |
| own_issued_context | qr_dqn | 29 | high_load | 22.996131 | 34.745800 | 5.170551 | 94.077604 | 24.416319 |
| own_issued_context | qr_dqn | 29 | fast_servers | 4.302728 | 7.042299 | 4.837320 | 96.944444 | 11.550499 |
| own_issued_context | qr_dqn | 29 | harsh_channel | 4.224588 | 7.064267 | 4.815633 | 97.777778 | 16.614248 |
| own_issued_context | qr_dqn | 47 | nominal | 4.936199 | 7.127796 | 2.507511 | 99.166667 | 84.481406 |
| own_issued_context | qr_dqn | 47 | high_load | 33.319301 | 53.472651 | 3.004890 | 91.422737 | 87.312755 |
| own_issued_context | qr_dqn | 47 | fast_servers | 4.870723 | 6.974204 | 2.555614 | 99.444444 | 84.028531 |
| own_issued_context | qr_dqn | 47 | harsh_channel | 4.996645 | 6.984656 | 2.501208 | 99.444444 | 87.787593 |
| own_issued_context | qr_dqn_cvar | 11 | nominal | 4.197804 | 6.985943 | 5.139233 | 97.500000 | 6.897962 |
| own_issued_context | qr_dqn_cvar | 11 | high_load | 23.257564 | 36.630934 | 5.450614 | 94.213751 | 20.562129 |
| own_issued_context | qr_dqn_cvar | 11 | fast_servers | 4.202871 | 7.450832 | 4.987793 | 98.055556 | 8.587653 |
| own_issued_context | qr_dqn_cvar | 11 | harsh_channel | 4.194975 | 6.888515 | 5.055592 | 98.055556 | 12.740124 |
| own_issued_context | qr_dqn_cvar | 29 | nominal | 4.266795 | 7.237902 | 4.850138 | 97.222222 | 15.182171 |
| own_issued_context | qr_dqn_cvar | 29 | high_load | 23.021913 | 33.781496 | 4.354980 | 95.575221 | 42.338161 |
| own_issued_context | qr_dqn_cvar | 29 | fast_servers | 4.313373 | 6.977894 | 4.928037 | 97.500000 | 14.422047 |
| own_issued_context | qr_dqn_cvar | 29 | harsh_channel | 4.266482 | 7.042720 | 4.774311 | 97.222222 | 19.668669 |
| own_issued_context | qr_dqn_cvar | 47 | nominal | 4.567725 | 7.064836 | 4.247348 | 97.222222 | 29.996531 |
| own_issued_context | qr_dqn_cvar | 47 | high_load | 24.978732 | 32.412170 | 3.853019 | 95.915589 | 55.889528 |
| own_issued_context | qr_dqn_cvar | 47 | fast_servers | 4.452111 | 6.735878 | 4.152744 | 98.055556 | 32.477056 |
| own_issued_context | qr_dqn_cvar | 47 | harsh_channel | 4.471098 | 6.748760 | 4.062793 | 97.777778 | 36.375009 |
| always_mec | fixed | shared | nominal | 5.078268 | 7.039196 | 2.015695 | 100.000000 | 100.000000 |
| always_v2v | fixed | shared | nominal | 3.739904 | 6.477254 | 5.442096 | 99.166667 | 3.826512 |
| minimum_estimated_latency | fixed | shared | nominal | 4.755266 | 6.691461 | 2.578161 | 100.000000 | 83.265402 |
| uniform_random | fixed | shared | nominal | 4.077992 | 6.561900 | 4.338976 | 98.333333 | 31.322826 |
| minimum_estimated_combined_cost | fixed | shared | nominal | 3.623737 | 5.789487 | 4.957152 | 100.000000 | 12.519141 |
| always_mec | fixed | shared | high_load | 39.977720 | 69.367593 | 2.732779 | 84.343091 | 100.000000 |
| always_v2v | fixed | shared | high_load | 21.494654 | 33.548591 | 5.691153 | 94.962560 | 15.968381 |
| minimum_estimated_latency | fixed | shared | high_load | 20.664001 | 28.347877 | 3.803925 | 98.570456 | 54.445199 |
| uniform_random | fixed | shared | high_load | 18.438627 | 25.996143 | 4.398310 | 98.706603 | 39.645971 |
| minimum_estimated_combined_cost | fixed | shared | high_load | 18.880151 | 27.846714 | 5.164058 | 98.774677 | 23.262780 |
| always_mec | fixed | shared | fast_servers | 5.078268 | 7.039196 | 2.015695 | 100.000000 | 100.000000 |
| always_v2v | fixed | shared | fast_servers | 3.815587 | 6.563719 | 5.357977 | 99.166667 | 5.347192 |
| minimum_estimated_latency | fixed | shared | fast_servers | 4.744336 | 6.670399 | 2.580445 | 100.000000 | 83.202271 |
| uniform_random | fixed | shared | fast_servers | 4.077865 | 6.612774 | 4.245378 | 98.611111 | 29.636467 |
| minimum_estimated_combined_cost | fixed | shared | fast_servers | 3.664535 | 5.829414 | 4.865079 | 100.000000 | 14.602941 |
| always_mec | fixed | shared | harsh_channel | 5.078268 | 7.039196 | 2.015695 | 100.000000 | 100.000000 |
| always_v2v | fixed | shared | harsh_channel | 3.806347 | 6.445030 | 5.325411 | 98.611111 | 7.668709 |
| minimum_estimated_latency | fixed | shared | harsh_channel | 4.771755 | 6.731203 | 2.533944 | 100.000000 | 84.506074 |
| uniform_random | fixed | shared | harsh_channel | 3.997987 | 6.117699 | 4.114001 | 98.611111 | 33.981541 |
| minimum_estimated_combined_cost | fixed | shared | harsh_channel | 3.674053 | 5.872849 | 4.886078 | 100.000000 | 17.385169 |


## Interpretation and next milestone

This completes the declared synthetic development study, including the
new supplementary metric. It is not the final calibrated paper experiment
or evidence of publication readiness. Neither risk-neutral QR, a
particular seed, a changed endpoint nor a different checkpoint is adopted
from these outcomes. The proposed QR-DQN + CVaR and independent UV actors
remain the research method; MEC still only supplies information.

Commit/push the verified results after user authorization before advancing.
The next review should explain the energy/deadline/MEC tradeoff using existing
logged/accounting information and identify physical assumptions needing
calibration. Then specify and freeze the paper protocol, including adapted
paper best-response and query-free MEC comparisons, before main Colab training.
Any new hypothesis, observation/objective change or additional training budget
needs a separate declared protocol; do not extend losing runs or select seeds
to make a win. Keep current producer artifacts immutable, retain held-out
data closure, and notify Amir before main paper training starts.

Evidence: original/copy ZIP+receipt, received `report.json`,
`reference_semantic_audit.json`, `collection_audit.json`, `complete_grid.json`,
`complete_grid.md`, `interpretation.json`, audit scripts and `verification.json`.
The collection view uses 1873 NTFS hard links (1872 learned payload files plus
one reference report). Never train into it or alter bytes/attributes through
aliases. Uploaded/input-copy bytes remain independent and unchanged.
