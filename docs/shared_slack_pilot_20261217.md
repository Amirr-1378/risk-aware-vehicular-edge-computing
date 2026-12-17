# Projected deadline slack with shared SV scoring

## Purpose

The [shared SV development run](shared_sv_pilot_20261216.md) recorded
522 of its 590 grid deadline misses on tasks with a 150 ms deadline.
Here we test whether an explicit estimate of the time left after service
helps the same type of QR-DQN + CVaR controller. Each user selects a
single destination for the whole task from one MEC and the eligible SVs.
MEC supplies cached information and remains the fallback. No external
policy participates in the learned decision.

## Information available at dispatch

Let `s` be the time left until the absolute deadline at dispatch and `D`
the task's original relative deadline, both in seconds. From the received
snapshot, the vehicle estimates each valid destination's service time
using input and output bits, link rates in bits/s and CPU rates in cycles/s.

```text
queue_s(MEC) = cached MEC queue delay in seconds
queue_s(SV)  = cached queued cycles / cached available cycles per second
service_s(j) = input_bits / uplink_bps(j) + queue_s(j)
             + task_cycles / available_cpu_hz(j) + output_bits / downlink_bps(j)
slack(j)     = clip((s - service_s(j)) / D, -1, 1)
```

A negative coordinate predicts a late result. An infinite service time
maps to -1. Masked destinations have zero coordinates and remain
ineligible. Query time already spent is reflected in `s`. Future arrivals,
realized contention, fading and future fallback are unavailable to the
projection. The projection does not reserve capacity or reject actions.

The comparison uses two 103-value encoders. Schema 10 supplies five
zeros and schema 11 supplies the five projected values. Both retain the
98 previous log-SNR and owner-history features. The MEC coordinate
enters the shared context, and each SV coordinate travels with its own
15-value record before embedding. A masked mean still combines valid
embeddings. Matching the widths controls for the extra 256 parameters
and the effect of initialization. Both networks have 27,622 parameters,
51 quantiles and separate checkpoint signatures. The original 98-input
shared network is shown separately as **Shared SV**.

## Protocol

- Each arm used seeds 11, 29 and 47, with identical initial weights
  within each pair, the same 500 nominal training scenarios and the
  same channel seeds. Queue evolution follows each agent's actions.
  Only final checkpoints enter validation. The shared network uses
  individual returns, upper CVaR at 0.90, training risk weight 0.50
  and validation risk weight 0.25 with zero exploration.
- The predeclared check is lower nominal mean episode cost versus
  matched zeros and a nonincreasing nominal mean of seed CVaRs.
  The mechanism check requires equal mapped valid quantiles on reversal
  and no destination changes except exact ties. The previous Shared SV
  model is a separate practical comparison.
- Greedy means **Greedy Lowest Compute Load**. It minimizes
  `(cached queued cycles + incoming cycles) / cached available CPU Hz`
  over valid destinations. The other fixed references are always MEC,
  always V2V, minimum estimated latency and uniform random.
- The grid includes the same ten profiles with 40 cases each. Four
  separate blockage and arrival screens have 12 cases each. In
  `high_load` user arrivals rise from 3 to 12 tasks/s per user and
  background MEC load stays at 10%. There are 2,688 new rollouts and
  3,584 verified archived outcomes from five fixed policies and three
  prior checkpoints. The [complete CSV](shared_slack_by_profile_20261217.csv)
  retains each agent seed and policy in all 14 profiles.
- Cost v2 keeps latency, vehicle energy and final MEC weights of
  0.60, 0.25 and 0.15. Reward remains negative cost, with no separate
  deadline penalty. CVaR uses the worst 10% of episode costs per
  seed and profile with fractional mass. Supplementary energy divides
  all vehicle energy, including queries, failed attempts and fallback,
  by results delivered by the deadline. It excludes MEC electricity.
  Compliance uses all arrivals. MEC work averages the MEC fraction
  of executed cycles over nonempty episodes. We average model metrics
  across seeds, then equally across profiles in each group.
- All results are development comparisons on reused scenarios. The
  profiles and seeds share traces. The held-out split stayed closed
  and main paper training did not begin.

## Findings and decision

**Projected slack passed the registered nominal check.** Relative to
matched zeros, mean episode cost fell 4.31% (3.683 to 3.524) and mean
CVaR fell 2.26% (5.491 to 5.367). Seeds 11 and 29 improved on both
measures. Seed 47 had slightly higher cost and CVaR. Slot reversal
preserved the mapped valid quantiles and physical destinations in every
eligible probe. Keep projected slack as a candidate and retain the prior
Shared SV model as a robustness reference.

On the 400-case grid, the choice of comparison matters.

- **Matched zeros** isolate the information added by the projection.
  Projected slack lowered mean cost 6.17% and MEC work 13.23 percentage
  points. Energy per on-time result increased 10.66% and CVaR increased
  1.49%. Late 150 ms results fell from 369 to 311 out of 3,027, a
  reduction of 15.72%. Adding the feature helped short deadlines, with
  substantial variation between initializations.
- **Shared SV** is the preceding model with 98 inputs. Against this
  model, grid cost fell 0.18%, energy per on-time result fell 2.57% and
  compliance rose 0.81 points. Misses fell from 590 to 432 across
  28,035 task executions, including a reduction from 522 to 311 at
  150 ms. Part of that change was already present with matched zeros.
  MEC work rose 4.97 points and CVaR increased 8.77%. The candidate
  had lower mean cost and CVaR than Shared SV in nine grid profiles.
- **Greedy Lowest Compute Load** had higher mean cost in all ten grid
  profiles. Projected slack lowered grid cost by 15.45% and CVaR by
  0.63%. MEC work fell from 84.13% to 14.82%. Energy per on-time
  result was 87.63% higher and compliance was 1.15 points lower.
- Across the 14 profiles, projected slack had the lowest mean cost
  among all reported policies in nine of ten grid profiles and all four
  additional screens. Uniform random had the lowest mean cost in
  `high_load`. Profiles cover different conditions and share scenarios.
  Counting wins does not establish statistical significance.

### Why the grid CVaR rose

Under `high_load`, mean CVaR rose from 24.726 for Shared SV to 34.787
for projected slack (+40.69%). Greedy Lowest Compute Load achieved
25.658. The increase against Shared SV occurred for every agent seed.
Of 68 late 600 ms deliveries for the candidate, 66 came from this profile.
The grid mean uses absolute episode totals, so a large tail increase in
one profile can outweigh smaller decreases elsewhere.

| Seed | Shared SV CVaR | Matched zeros CVaR | Projected slack CVaR | Shared SV MEC work (%) | Projected slack MEC work (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 24.618 | 25.773 | 30.564 | 23.535 | 30.915 |
| 29 | 24.889 | 46.173 | 42.641 | 32.136 | 40.227 |
| 47 | 24.671 | 24.618 | 31.155 | 25.931 | 48.252 |

A post-run inspection found the same 84-task episode,
`high_load:validation:1`, at the top of each candidate's cost tail.
It carried 83.03–87.41% of work at MEC with 21–30 late results per
seed. On the same arrivals, Shared SV placed 38.37–46.65% of work at
MEC and recorded 0–2 late results. This association motivates testing
whether exposure to higher arrival rates during training reduces concentrated
routing. It does not establish the causal mechanism. All cases remain
in the totals.

### Next proposed step

Compare nominal-only training with a fixed mix of nominal and higher
user arrival rates for the projected-slack actor. Match the optimizer
update budget and seed grid and draw fresh training traces exclusively
from the training split. Keep the nominal cost and tail check and
report high-load CVaR, deadline classes, energy and MEC work explicitly.
Retain all 448 validation cases. The mixture experiment has not started.

## Detailed results

### 400 validation cases, ten profiles

| Policy | Cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) | Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared SV | 5.239 | 7.849 | 4.814 | 97.780 | 9.851 | 2.104 |
| Matched zeros | 5.574 | 8.412 | 4.238 | 98.391 | 28.046 | 2.042 |
| Projected slack | 5.230 | 8.537 | 4.690 | 98.586 | 14.817 | 2.245 |
| Greedy Lowest Compute Load | 6.185 | 8.591 | 2.500 | 99.738 | 84.127 | 0.331 |
| Always MEC | 8.164 | 13.487 | 1.984 | 98.448 | 100.000 | 0.000 |
| Always V2V | 5.389 | 8.106 | 5.214 | 97.419 | 4.934 | 3.538 |
| Minimum estimated latency | 6.184 | 8.596 | 2.490 | 99.738 | 84.262 | 0.296 |
| Uniform random | 5.653 | 8.069 | 4.191 | 97.023 | 32.204 | 3.466 |

### 48 additional cases, four profiles

| Policy | Cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) | Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared SV | 3.943 | 5.856 | 4.941 | 98.869 | 5.899 | 1.081 |
| Matched zeros | 4.037 | 5.954 | 4.511 | 99.236 | 23.366 | 1.370 |
| Projected slack | 3.873 | 5.686 | 4.747 | 99.418 | 12.103 | 0.937 |
| Greedy Lowest Compute Load | 4.957 | 6.889 | 2.808 | 99.892 | 82.379 | 0.652 |
| Always MEC | 5.435 | 7.825 | 2.196 | 100.000 | 100.000 | 0.000 |
| Always V2V | 4.037 | 6.323 | 5.356 | 98.687 | 2.594 | 2.391 |
| Minimum estimated latency | 4.954 | 6.889 | 2.757 | 99.892 | 82.569 | 0.652 |
| Uniform random | 4.368 | 6.024 | 4.372 | 97.813 | 28.615 | 2.830 |

### Nominal results by agent seed

| Network and seed | Cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) | Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared SV 11 | 3.597 | 5.480 | 4.955 | 98.349 | 3.427 | 1.376 |
| Shared SV 29 | 3.649 | 5.653 | 4.853 | 98.349 | 10.757 | 2.063 |
| Shared SV 47 | 3.656 | 5.696 | 4.928 | 97.799 | 3.971 | 1.926 |
| **Shared SV mean** | 3.634 | 5.610 | 4.912 | 98.166 | 6.052 | 1.788 |
| Matched zeros 11 | 3.658 | 5.534 | 5.178 | 97.662 | 2.797 | 2.338 |
| Matched zeros 29 | 3.884 | 5.726 | 3.307 | 99.862 | 55.199 | 2.476 |
| Matched zeros 47 | 3.505 | 5.213 | 4.614 | 98.900 | 11.169 | 0.688 |
| **Matched zeros mean** | 3.683 | 5.491 | 4.366 | 98.808 | 23.055 | 1.834 |
| Projected slack 11 | 3.542 | 5.532 | 4.922 | 98.487 | 5.541 | 2.751 |
| Projected slack 29 | 3.524 | 5.329 | 4.736 | 99.037 | 10.228 | 1.376 |
| Projected slack 47 | 3.506 | 5.239 | 4.881 | 99.587 | 13.983 | 2.063 |
| **Projected slack mean** | 3.524 | 5.367 | 4.847 | 99.037 | 9.917 | 2.063 |
| Greedy Lowest Compute Load | 4.683 | 6.650 | 2.384 | 99.862 | 87.033 | 0.000 |

### Mean episode cost by profile

| Profile | Shared SV | Matched zeros | Projected slack | Greedy Lowest Compute Load |
| --- | ---: | ---: | ---: | ---: |
| nominal | 3.634 | 3.683 | 3.524 | 4.683 |
| high_load | 17.900 | 21.035 | 18.963 | 19.410 |
| fast_servers | 3.692 | 3.782 | 3.594 | 4.703 |
| harsh_channel | 3.646 | 3.725 | 3.564 | 4.686 |
| sv_bursty_moderate | 3.881 | 3.883 | 3.757 | 4.720 |
| sv_bursty_severe | 4.130 | 4.076 | 3.994 | 4.778 |
| sv_busy_start_moderate | 3.757 | 3.797 | 3.633 | 4.691 |
| sv_busy_start_severe | 3.778 | 3.792 | 3.628 | 4.691 |
| sv_constant_matched_moderate | 3.865 | 3.890 | 3.721 | 4.731 |
| sv_constant_matched_severe | 4.112 | 4.072 | 3.921 | 4.762 |
| persistent_blockage | 3.761 | 3.870 | 3.747 | 4.840 |
| shuffled_blockage | 3.749 | 3.904 | 3.749 | 4.850 |
| synchronized_arrivals | 4.285 | 4.357 | 4.127 | 5.118 |
| uniform_matched_arrivals | 3.978 | 4.017 | 3.870 | 5.020 |

### Delivered results and decision probes

Counts cover all three agent seeds on their respective trajectories.
The reversal probe uses decisions with two or more valid SVs. It
compares mapped quantiles and physical destinations. The deadline
probe changes the relative deadline, remaining time and elapsed
fraction, then recomputes each feature. Neither probe changes dispatch.
The miss counts below come from actual result delivery.

| Cases and policy | 150 ms late | 300 ms late | 600 ms late | Action changes at 150 vs 600 ms | Reversal switches | Quantile mismatches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 400, Shared SV | 522 / 3,027 | 51 / 5,487 | 17 / 19,521 | 6,070 / 28,035 | 0 / 24,486 | 0 / 24,486 |
| 400, Matched zeros | 369 / 3,027 | 45 / 5,487 | 82 / 19,521 | 6,922 / 28,035 | 0 / 25,534 | 0 / 25,534 |
| 400, Projected slack | 311 / 3,027 | 53 / 5,487 | 68 / 19,521 | 8,567 / 28,035 | 0 / 25,322 | 0 / 25,322 |
| 48, Shared SV | 30 / 270 | 1 / 594 | 0 / 1,884 | 645 / 2,748 | 0 / 2,572 | 0 / 2,572 |
| 48, Matched zeros | 21 / 270 | 0 / 594 | 0 / 1,884 | 723 / 2,748 | 0 / 2,614 | 0 / 2,614 |
| 48, Projected slack | 16 / 270 | 0 / 594 | 0 / 1,884 | 800 / 2,748 | 0 / 2,575 | 0 / 2,575 |

## Verification and reproduction

Use the local archives described in the [preceding report](shared_sv_pilot_20261216.md)
including the original shared-SV training and validation directories.
The commands below use fresh output names. Each worker uses one CPU
thread. The measured runtime used Python 3.12.16 and PyTorch 2.14.1+cpu
on Windows. No checkpoints or task-level logs are committed.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -m experiments.run_shared_slack_pilot --output reports/new-slack-train --workers 6
.\.venv\Scripts\python.exe -m experiments.analysis.evaluate_shared_slack --training reports/new-slack-train --output reports/new-slack-validation --workers 6
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py'
```

The evaluator verifies the archived case digest before selecting the
registered references. The worker receives only case inputs. It checks
the checkpoint, configuration, training counters and model hash, then
reproduces each scenario and channel seed. We reloaded all six result
files and reconstructed the full case digest and summary. Independent
calculations from raw episode metrics matched all six columns of all
196 CSV rows, including the fractional tail for the 12-case screens.

All six runs completed 8,930 transitions and 8,899 updates per model.
The test suite passed 767 tests. One symbolic-link check was skipped
because the Windows account could not create symbolic links.

### Run identities

| Evidence | SHA-256 |
| --- | --- |
| Scientific Python sources | `f54aee0a510a77b00fbf48bb2d01755aca7b280b2d8c4def9e200ddcd4c75cd5` |
| evaluate_own_log_snr.py | `962383f0b8294cb92596d02fc66df5a1615d7eb3969b0e7af1c9dff719aa9040` |
| evaluate_shared_slack.py | `0c80817093da4b24a3a207bc2e558488a23d591a54e24220c17b5c15c84150f3` |
| evaluate_shared_sv.py | `a851243d07fd4d12b5953dbd763fbf5576a3164199c58c89ab3e035f0a712dd2` |
| Parent training record | `17ac440e80918d643681e8ac910e189cbe03dfd9acd6cfced0f08fd285558dfe` |
| Parent validation summary | `e94f07ab7d6d162983e5e952adc3c41346633ce041f5b6cce7adce0fd814d060` |
| Training contract | `5c71e740cf09eb4f413fc525843c0c0c049f1b5f58102c950bc9e648d750b37d` |
| Training record | `30d617bd4ea2c1d93da1b92959d21d6f2ea5924851f305a18d9ac850e1099319` |
| Validation contract | `5d771b78d87e90ace85a71dfa631a7a95a2d6d2dccf4e3d9c110d54140fbdf67` |
| All matched cases | `c24679be28365688e8d5edc94652b71fb755c76edc2dfdce01a5e9bc66c3e3ae` |
| Validation summary | `273918447f20dee8f14e1991f19b6de0f9f4ca5ed51bfb35a1b467bf77e2ac31` |
| CSV with LF line endings | `2fb4f80f2d745d227a2ab6dc99b201bd2a3a59bb1632a6df143fb5e79a43adaf` |
