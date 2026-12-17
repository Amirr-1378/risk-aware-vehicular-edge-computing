# Mixing nominal and high user arrivals for the shared slack actor

## Question and protocol

The [projected slack pilot](shared_slack_pilot_20261217.md) improved many
short-deadline outcomes, but its mean high-load CVaR reached 34.787.
This development experiment tests whether exposure to frequent arrivals
during training reduces that risk without losing nominal performance.

- **Nominal only** uses the three archived projected-slack QR-DQN + CVaR
  models. **Arrival mix** trains from scratch with the same initial weights
  for each seed (11, 29 and 47). Both use the same schema 11 features,
  51 quantiles, own-issued history, log-SNR, projected slack, shared SV
  weights and separate MEC head. The older 98-input **Shared SV** network
  provides additional context.
- The primary comparison requires lower nominal mean episode cost versus
  nominal-only training and a nonincreasing nominal mean of seed CVaRs.
  The separate stress check requires lower mean CVaR in `high_load`.
  Only the final checkpoint enters validation. No validation result
  changes the training schedule or checkpoint choice.
- Each user independently chooses one valid destination for the whole
  task. MEC provides cached information and remains the fallback.
  Neither the arrival profile label nor the future arrival trace enters
  the policy. EDF, query overhead, mobility and channel models are
  unchanged. Cost v2 uses weights 0.60, 0.25 and 0.15 for latency,
  vehicle energy and final MEC use. Reward remains negative cost.
  The controller uses individual returns, upper CVaR at 0.90 and
  risk weights 0.50 during training and 0.25 at validation.

### Exposure and optimizer budget per agent seed

Both arms use the same 500 training scenario and channel seed pairs.
In each consecutive block of five, one position drawn from a separate
seeded stream (master seed 20261217) uses 12 tasks/s per user in place
of 3 tasks/s. The profile sequence is identical across agent seeds.
The MEC background load stays at 10%. The 4 to 1 episode ratio aims to
divide training tasks roughly equally between the two arrival rates.

| Quantity | Nominal only | Arrival mix |
| --- | ---: | ---: |
| Nominal episodes | 500 | 400 |
| High-load episodes | 0 | 100 |
| Nominal tasks | 8,930 | 7,112 |
| High-load tasks | 0 | 7,315 |
| Total replay insertions | 8,930 | 14,427 |
| Eligible insertions after warm-up | 8,899 | 14,396 |
| Optimizer steps | 8,899 | 8,899 |

Every scene drains fully. The first update opportunity occurs on the
32nd insertion. After all transitions for a slot enter replay, the
cumulative number of updates in the mixed arm follows

```text
U(n) = floor(n × 8,899 / 14,396)
steps in this slot = U(eligible_after) - U(eligible_before)
```

The nominal-only arm uses one step per eligible insertion. The mixed
arm counts its train-only tasks in advance to spread the same update
budget through the last episode. A different number of training tasks
changes replay turnover, updates per insertion and experience under the
slot-based exploration schedule. The comparison measures this training
recipe at equal optimizer steps and episodes. It cannot isolate the
effect of profile diversity from the extra transitions.

### Validation and reporting

All three mixed checkpoints replay the same 400 validation cases (ten
profiles with 40 cases each) and 48 additional screens (four profiles
with 12 cases each). The evaluator verifies the predecessor archive
before comparing 1,344 new rollouts with 4,928 archived outcomes.
The fixed references are Greedy Lowest Compute Load, always MEC, always
V2V, minimum estimated latency and uniform random. Greedy minimizes
cached queue cycles plus incoming work divided by cached available
CPU rate. The [full CSV](shared_arrival_mix_by_profile_20261217.csv)
retains every seed, profile and reference in the original metric units.

CVaR uses the upper 10% of episode costs per seed and profile with
fractional mass. Vehicle energy per on-time result divides all vehicle
energy, including query, failed attempts and fallback, by the number
of results delivered by the deadline. It excludes MEC electricity.
Deadline compliance uses all arrivals. MEC work averages the MEC fraction
of CPU cycles over nonempty episodes. We average per-model metrics over
seeds and then equally over profiles within each group. All comparisons
are descriptive development results on reused validation cases. The
held-out split stayed closed and main paper training did not begin.

## Findings and decision

**Keep the nominal-only projected-slack actor as the development reference.**
The mixture met the high-load stress check. It failed both nominal checks.
In `nominal`, mean cost increased from 3.524 to 4.001 (+13.54%) and
mean seed CVaR increased from 5.367 to 5.938 (+10.66%). Both increased
for each of the three seeds. Valid SV reversal preserved quantiles and
destinations on every eligible probe.

### High user arrival rate

In `high_load`, the mixture reduced mean CVaR from 34.787 to 25.968
(25.35%). All three seeds improved. Mean cost rose 1.63%, from 18.963
to 19.271. Compliance rose from 98.013% to 98.346%. The number of late
results across the three models fell from 167 to 139. This includes
**more** late 150 ms results (66 to 82) alongside fewer late 300 ms
results (35 to 17) and 600 ms results (66 to 40).

The 84-task episode `high_load:validation:1` was identified in the
previous report as the worst episode for each nominal-only seed. It
remains in all aggregates. In this example the mix reduced mean MEC
work from 85.00% to 44.61% and mean cost from 52.781 to 27.663.
Total late results over the three runs fell from 72 to 15. Across the
entire high-load profile, however, mean MEC work rose from 39.80% to
40.99%. The example illustrates the change in the upper tail and does
not represent the whole profile.

| Seed | Nominal-only cost | Mixed cost | Nominal-only late | Mixed late | Nominal-only MEC work (%) | Mixed MEC work (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 51.552 | 28.229 | 21 | 5 | 83.03 | 60.92 |
| 29 | 57.278 | 28.564 | 30 | 6 | 87.41 | 33.62 |
| 47 | 49.511 | 26.196 | 21 | 4 | 84.55 | 39.30 |

### Grid trade-offs and seed sensitivity

The mixture had higher mean episode cost in all ten grid profiles and
all four additional screens versus nominal-only training. On the grid,
cost increased 8.13%, mean CVaR fell 4.53%, energy per on-time result
fell 13.62% and MEC work rose 22.44 percentage points. CVaR improved
in only one grid profile. The large `high_load` reduction outweighed
increases in the other nine. In the four additional screens, cost and
CVaR increased by 13.24% and 13.43%, respectively.

The apparent grid energy benefit was concentrated in seed 11. That
model placed 93.14% of work at MEC. Vehicle energy excludes MEC
electricity, so this metric can improve when work moves off vehicles.
The other two seeds had higher grid energy per on-time result. The
variation is large relative to the improvements, and all three models
are retained. No single seed is selected for promotion.

| Seed | Nominal-only grid cost | Mixed grid cost | Nominal-only mJ / on-time result | Mixed mJ / on-time result | Nominal-only MEC work (%) | Mixed MEC work (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 5.180 | 6.445 | 4.839 | 2.147 | 9.40 | 93.14 |
| 29 | 5.361 | 5.412 | 4.590 | 5.228 | 14.48 | 4.48 |
| 47 | 5.149 | 5.108 | 4.641 | 4.779 | 20.57 | 14.16 |

Relative to **Greedy Lowest Compute Load**, the mixture lowered grid
cost by 8.58% and CVaR by 5.14%. It used 46.87 percentage points less
MEC work, with 62.07% higher energy per on-time result and 1.04 points
lower compliance. In high load alone, the mixture's cost was lower
than Greedy's (19.271 vs 19.410) and its CVaR was higher (25.968 vs
25.658). Uniform random had the lowest cost and CVaR in that profile.

### Next proposed check

Test one lighter mixture with 450 nominal and 50 high-load episodes.
One high-load episode per ten would put roughly 31% of arrivals under
high load in expectation, compared with 50.70% observed here. Retain the
same actor, seeds, update budget and nominal and high-load checks. Report
MEC work and energy separately by seed. The hypothesis is that less
frequent exposure may preserve nominal performance while retaining some
tail improvement. This additional experiment has not started.

## Detailed results

### 400 validation cases, ten profiles

| Policy | Cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) | Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared SV | 5.239 | 7.849 | 4.814 | 97.780 | 9.851 | 2.104 |
| Nominal only | 5.230 | 8.537 | 4.690 | 98.586 | 14.817 | 2.245 |
| Arrival mix | 5.655 | 8.150 | 4.051 | 98.693 | 37.258 | 1.409 |
| Greedy Lowest Compute Load | 6.185 | 8.591 | 2.500 | 99.738 | 84.127 | 0.331 |
| Always MEC | 8.164 | 13.487 | 1.984 | 98.448 | 100.000 | 0.000 |
| Always V2V | 5.389 | 8.106 | 5.214 | 97.419 | 4.934 | 3.538 |
| Minimum estimated latency | 6.184 | 8.596 | 2.490 | 99.738 | 84.262 | 0.296 |
| Uniform random | 5.653 | 8.069 | 4.191 | 97.023 | 32.204 | 3.466 |

### 48 additional cases, four profiles

| Policy | Cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) | Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared SV | 3.943 | 5.856 | 4.941 | 98.869 | 5.899 | 1.081 |
| Nominal only | 3.873 | 5.686 | 4.747 | 99.418 | 12.103 | 0.937 |
| Arrival mix | 4.386 | 6.450 | 4.226 | 99.235 | 34.171 | 0.762 |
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
| Nominal only 11 | 3.542 | 5.532 | 4.922 | 98.487 | 5.541 | 2.751 |
| Nominal only 29 | 3.524 | 5.329 | 4.736 | 99.037 | 10.228 | 1.376 |
| Nominal only 47 | 3.506 | 5.239 | 4.881 | 99.587 | 13.983 | 2.063 |
| **Nominal only mean** | 3.524 | 5.367 | 4.847 | 99.037 | 9.917 | 2.063 |
| Arrival mix 11 | 4.855 | 6.853 | 2.061 | 100.000 | 95.150 | 0.000 |
| Arrival mix 29 | 3.624 | 5.620 | 5.284 | 97.662 | 1.979 | 1.788 |
| Arrival mix 47 | 3.524 | 5.342 | 4.973 | 99.312 | 9.446 | 1.651 |
| **Arrival mix mean** | 4.001 | 5.938 | 4.106 | 98.991 | 35.525 | 1.146 |
| Greedy Lowest Compute Load | 4.683 | 6.650 | 2.384 | 99.862 | 87.033 | 0.000 |

### High-load results by agent seed

| Network and seed | Cost | CVaR .90 | mJ / on-time result | On time (%) | MEC work (%) | Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared SV 11 | 18.054 | 24.618 | 4.953 | 98.180 | 23.535 | 3.676 |
| Shared SV 29 | 17.728 | 24.889 | 4.706 | 98.608 | 32.136 | 2.391 |
| Shared SV 47 | 17.917 | 24.671 | 4.840 | 98.108 | 25.931 | 3.533 |
| **Shared SV mean** | 17.900 | 24.726 | 4.833 | 98.299 | 27.201 | 3.200 |
| Nominal only 11 | 18.128 | 30.564 | 4.685 | 98.001 | 30.915 | 2.605 |
| Nominal only 29 | 20.252 | 42.641 | 4.217 | 97.359 | 40.227 | 0.714 |
| Nominal only 47 | 18.508 | 31.155 | 4.138 | 98.680 | 48.252 | 1.713 |
| **Nominal only mean** | 18.963 | 34.787 | 4.347 | 98.013 | 39.798 | 1.677 |
| Arrival mix 11 | 20.602 | 26.456 | 3.061 | 98.858 | 71.505 | 0.286 |
| Arrival mix 29 | 19.419 | 27.060 | 5.358 | 97.109 | 18.385 | 4.640 |
| Arrival mix 47 | 17.793 | 24.390 | 4.509 | 99.072 | 33.081 | 1.713 |
| **Arrival mix mean** | 19.271 | 25.968 | 4.309 | 98.346 | 40.990 | 2.213 |
| Greedy Lowest Compute Load | 19.410 | 25.658 | 3.713 | 98.751 | 55.231 | 2.070 |

### Mean episode cost by profile

| Profile | Shared SV | Nominal only | Arrival mix | Greedy Lowest Compute Load |
| --- | ---: | ---: | ---: | ---: |
| nominal | 3.634 | 3.524 | 4.001 | 4.683 |
| high_load | 17.900 | 18.963 | 19.271 | 19.410 |
| fast_servers | 3.692 | 3.594 | 4.046 | 4.703 |
| harsh_channel | 3.646 | 3.564 | 4.027 | 4.686 |
| sv_bursty_moderate | 3.881 | 3.757 | 4.180 | 4.720 |
| sv_bursty_severe | 4.130 | 3.994 | 4.383 | 4.778 |
| sv_busy_start_moderate | 3.757 | 3.633 | 4.076 | 4.691 |
| sv_busy_start_severe | 3.778 | 3.628 | 4.089 | 4.691 |
| sv_constant_matched_moderate | 3.865 | 3.721 | 4.160 | 4.731 |
| sv_constant_matched_severe | 4.112 | 3.921 | 4.317 | 4.762 |
| persistent_blockage | 3.761 | 3.747 | 4.257 | 4.840 |
| shuffled_blockage | 3.749 | 3.749 | 4.275 | 4.850 |
| synchronized_arrivals | 4.285 | 4.127 | 4.677 | 5.118 |
| uniform_matched_arrivals | 3.978 | 3.870 | 4.333 | 5.020 |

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
| 400, Nominal only | 311 / 3,027 | 53 / 5,487 | 68 / 19,521 | 8,567 / 28,035 | 0 / 25,322 | 0 / 25,322 |
| 400, Arrival mix | 315 / 3,027 | 32 / 5,487 | 41 / 19,521 | 3,870 / 28,035 | 0 / 25,380 | 0 / 25,380 |
| 48, Shared SV | 30 / 270 | 1 / 594 | 0 / 1,884 | 645 / 2,748 | 0 / 2,572 | 0 / 2,572 |
| 48, Nominal only | 16 / 270 | 0 / 594 | 0 / 1,884 | 800 / 2,748 | 0 / 2,575 | 0 / 2,575 |
| 48, Arrival mix | 21 / 270 | 0 / 594 | 0 / 1,884 | 338 / 2,748 | 0 / 2,604 | 0 / 2,604 |

## Verification and reproduction

The training command requires the local archives from the
[projected slack pilot](shared_slack_pilot_20261217.md) and its parent
experiments. It authenticates the archived control, runtime and initial
weights. The three mixed runs must match the precomputed training
scene digest, task counts, optimizer budget and seed grid. The validation
workers receive only the scenario inputs, and the evaluator verifies
model hashes and training counters before joining results.

Use fresh output names on the same runtime. These runs used Python
3.12.16 and PyTorch 2.14.1+cpu on Windows with one CPU thread per worker.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -m experiments.run_shared_arrival_mix --output reports/new-arrival-mix-train --workers 3
.\.venv\Scripts\python.exe -m experiments.analysis.evaluate_shared_arrival_mix --training reports/new-arrival-mix-train --output reports/new-arrival-mix-validation --workers 3
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py'
```

We verified the three checkpoint files and reloaded their outcomes,
checked the digests, reconstructed the 448-case cohort and recomputed
the summary. Independent calculations from episode records matched
all six metric columns of the 196 CSV rows.

The full unit run passed 772 tests. One symbolic-link check was
skipped because the Windows account could not create symbolic links.

### Run identities

| Evidence | SHA-256 |
| --- | --- |
| Scientific Python sources | `bb7de8a36b844b99df8452deae6bb9b280720470e93834609a51d4c3233965e4` |
| evaluate_own_log_snr.py | `962383f0b8294cb92596d02fc66df5a1615d7eb3969b0e7af1c9dff719aa9040` |
| evaluate_shared_arrival_mix.py | `8a103481615b0d4900c854480218d4f1ecc37bcf60a58c0bd313964d74f9a12c` |
| evaluate_shared_slack.py | `7560ec32bc66948987fb1699c1978b52f8e32d1ac492223245870c1e376b9275` |
| evaluate_shared_sv.py | `a851243d07fd4d12b5953dbd763fbf5576a3164199c58c89ab3e035f0a712dd2` |
| Parent training record | `30d617bd4ea2c1d93da1b92959d21d6f2ea5924851f305a18d9ac850e1099319` |
| Parent validation summary | `273918447f20dee8f14e1991f19b6de0f9f4ca5ed51bfb35a1b467bf77e2ac31` |
| Training contract | `5e77c4b79036c4472ec9b0ed9b9cd8776e1029d46ca1666308ff90a3725f9660` |
| Training record | `b7167315e4c810db5c307c7429fab116a25e6b80b929426ab4f1537e18ed82da` |
| Validation contract | `4f1337bad7318ffe10843713e5bca2a4c179e21ab786623fac862bd49b9ef229` |
| All matched cases | `c062d2cb3367006ae9765b2561eb55d58c156ed914b75b5547d1c53a8f472cff` |
| Validation summary | `8dad1c0518b973dab68a31825042eb365ddf59230853985920474a7b7933bf31` |
| CSV with LF line endings | `2a546dd8c20bf3232a4081a8b388d945e08496af77de00b351455236d0048ea8` |
