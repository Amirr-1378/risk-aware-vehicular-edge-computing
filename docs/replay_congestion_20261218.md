# Limiting the cached MEC comparison to unfamiliar congestion

**Development decision.** Use `mec_replay_limits` as the working high-load
candidate for the next study. The frozen QR-DQN + CVaR policy reduced
high-load mean episode cost by 8.28% and mean seed CVaR by 32.52% versus
the original shared projected-slack actor. Its nominal cost decreased by
0.019% and its nominal CVaR was unchanged. These results meet the four
development checks. The original actor remains separately reproducible.

This is an exploratory follow-up. We chose to try the restriction after
the [unrestricted comparison](mec_congestion_20261218.md) increased
nominal cost. The validation cases have been reused. The thresholds
below were computed entirely from the respective training checkpoints.
No new training, held-out evaluation or checkpoint selection occurred.

## What changes in a decision

[ReplayCongestionPolicy](../src/risk_aware_v2x/agents/replay_congestion.py)
computes two limits once from each frozen model's 2,048 retained
training transitions. It uses only observations that offered an SV.
For each observation, convert the cached MEC queue delay to seconds
and the owner's pending count to tasks using the schema 11 scales.
Take the maximum of each coordinate independently.

| Model seed | Eligible transitions | Max wait (ms) | Max pending tasks |
| --- | ---: | ---: | ---: |
| 11 | 2,040 | 63.18 | 4 |
| 29 | 2,029 | 65.31 | 3 |
| 47 | 2,038 | 75.31 | 4 |

For a task with a valid SV and positive cached MEC workload, use the
[second prediction](../src/risk_aware_v2x/agents/congestion.py) only if
the cached wait **or** the current owner's pending count strictly exceeds
its limit. Equality alone leaves the original decision intact. The policy
uses full-precision values. These limits characterize only the retained sample. They can change with the replay buffer
size, training distribution and seed.

The second input represents an idle MEC at its inferred service capacity
and zero outstanding requests from this owner. The network scores each
view with 51 quantiles, upper CVaR at 0.90 and risk weight 0.25. For each
view take MEC score minus the lowest eligible SV score. If the larger
of these margins is positive, select the SV preferred by the actual
view. Otherwise choose MEC. All other states use ordinary QR-CVaR
selection. This is a local change to inference only. It introduces no
extra network message, label, future observation, external policy or
controller. Each user selects a single destination for the whole task.
The MEC supplies information and remains available for fallback.

The primary metric is still nominal mean episode cost. Training, the
reward, objective v2 (0.60 latency, 0.25 vehicle energy, 0.15 final MEC
use), EDF, observation schema and the five fixed references are unchanged.
`high_load` raises arrivals from 3 to 12 tasks/s per user with MEC
background CPU load fixed at 10%.

## Matched evaluation

[Full results by profile and seed](replay_congestion_by_profile_20261218.csv)
cover all 400 validation cases and 48 additional screens. There are 20
rows per profile, including the three seeds for each learned policy
and the five fixed references. All metrics retain the
[original aggregation](mec_congestion_20261218.md#validation-design).
The following high-load results use the same 40 scenes with 2,802
arrivals per model. The fixed references each have one run per scene.

| Policy | Mean cost | CVaR | mJ / timely result | Timely (%) | MEC work (%) | Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original shared projected slack | 18.963 | 34.787 | 4.347 | 98.013 | 39.80 | 1.68 |
| Joint view on every eligible busy snapshot | 17.491 | 23.873 | 4.702 | 98.882 | 29.48 | 2.64 |
| **Joint view beyond replay limits** | **17.393** | **23.475** | **4.500** | **99.084** | **34.59** | **1.88** |
| Greedy Lowest Compute Load | 19.410 | 25.658 | 3.713 | 98.751 | 55.23 | 2.07 |
| Uniform random | 17.603 | 23.459 | 4.295 | 98.287 | 39.42 | 3.71 |
| Minimum estimated latency | 19.386 | 25.645 | 3.669 | 98.751 | 55.64 | 1.86 |
| Always MEC | 36.844 | 71.551 | 2.676 | 84.475 | 100.00 | 0.00 |
| Always V2V | 19.725 | 27.840 | 5.412 | 96.752 | 16.83 | 6.35 |

Compared with Greedy, high-load cost was 10.39% lower, CVaR 8.51%
lower, compliance 0.33 percentage points higher and MEC work 20.64
points lower. **Vehicle energy per timely result was 21.19% higher**
than Greedy and 3.52% higher than the original actor. More work on SVs
incurs vehicle CPU energy while MEC electricity is excluded. Fallback
rose 0.20 points versus the original. Uniform random retained a slightly
lower high-load CVaR. Four episodes per model determine the high-load
tail, so this small difference is descriptive.

| Seed | Original cost | Limited cost | Original CVaR | Limited CVaR | Timely before (%) | Timely after (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 18.128 | 17.345 | 30.564 | 23.777 | 98.001 | 98.751 |
| 29 | 20.252 | 17.598 | 42.641 | 23.609 | 97.359 | 99.036 |
| 47 | 18.508 | 17.235 | 31.155 | 23.039 | 98.680 | 99.465 |

On the new high-load trajectories there were 484 second predictions
and 301 changes to the first prediction's destination out of 8,406
decisions. Comparing seed-mean episode cost to the original, 27 cases
improved, eight were equal and five worsened. The previous worst
episode `high_load:validation:1` accounted for 44.7% of the total
cost reduction. Its mean cost fell from 52.781 to 24.710, mean MEC
work from 85.00% to 50.67% and late results across three runs from
72 to three. Every case remains in the totals.

| High-load deadline | Task executions across seeds | Late before | Late after |
| --- | ---: | ---: | ---: |
| 150 ms | 840 | 66 | 64 |
| 300 ms | 1,680 | 35 | 7 |
| 600 ms | 5,886 | 66 | 6 |
| All | 8,406 | 167 | 77 |

These executions repeat the same workloads across agent seeds.
The 150 ms class accounts for 64 of the remaining 77 misses.
The bounded second prediction reduces concentration on MEC and does
little for this short-deadline class.

### Preservation outside the stress profile

| Group | Policy | Mean cost | CVaR | mJ / timely result | Timely (%) | MEC work (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | Original | 3.523962 | 5.366531 | 4.847 | 99.037 | 9.92 |
| Nominal | Limited | 3.523297 | 5.366531 | 4.848 | 99.037 | 9.85 |
| Ten profiles | Original | 5.230 | 8.537 | 4.690 | 98.586 | 14.82 |
| Ten profiles | Limited | 5.073 | 7.406 | 4.706 | 98.693 | 14.28 |
| Four extra screens | Both | 3.873 | 5.686 | 4.747 | 99.418 | 12.10 |

Only one nominal decision required the second view. Outside high
load, only one seed-29 episode each in nominal, harsh channel and
moderate busy-start changed metrics. The small nominal change is
evidence of preservation. The limited policy's mean cost was below
the five fixed references in all 14 profiles, after averaging the
three models. This does not imply dominance on other metrics.

## Execution and integrity

The [runner](../experiments/analysis/evaluate_replay_congestion.py)
reconstructs the first comparison, verifies its digest and records the
new execution plan before running a policy. It keeps all 1,344 candidate
model-case pairs. Every episode whose unrestricted joint policy used
a second view at least once was rerun from its initial state. This gave
393 new rollouts (95, 133 and 165 by seed).

In the other 951 runs, the unrestricted joint policy never had a busy
MEC and eligible SV simultaneously. The restricted policy cannot use
a second view on those observations either. Starting from the same
state and random streams, identical choices imply identical next states
by induction. All 951 reused records matched the original control metrics.
The deadline and SV permutation probes preserve the activation inputs.
As a separate check we physically replayed the sole reused high-load
case (seed 29, index 2) and verified its full result including the
probe counts. This check earned no additional experimental credit.

The input, result and CSV hashes were verified after the run. All
six metrics on all 280 rows matched independent calculations from
episode records. All valid SV permutation checks passed.

### Reproduction

The archived model files stay outside Git. Use the same verified
training and validation archives and LF line endings for the analysis
scripts. The previous run was produced at commit `164b828` before the
addition of the replay-limit module. To recreate it, use that revision
and the [original run instructions](mec_congestion_20261218.md#reproduction).
Its exact summary digest is required in
`reports/mec-congestion-v1-20261218`. Then use this revision and a fresh
output directory for the follow-up.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -m experiments.analysis.evaluate_replay_congestion --output reports/new-replay-congestion --workers 3
.\.venv\Scripts\python.exe -m unittest test_mec_congestion test_replay_congestion test_shared_slack_pilot test_shared_arrival_mix test_shared_sv_pilot
```

All 31 focused regression tests passed on the follow-up. The previous
revision passed 780 tests with one Windows symlink test skipped.

| Record | SHA-256 |
| --- | --- |
| Python sources | `fad1b3803fcf7f740e0a15b93551fe9f68214ae3317fd14eee6a83d91f55a4f3` |
| Evaluation script | `2ac6bcb8338ef3cd2f372c1a15a7db3448bb7a08b379601f1454383f740c72ab` |
| Parent summary | `aff5459c8101b475ecc2732b9685d5d14fc8f81f16c63d8995eb892a0498f8d8` |
| Contract | `6abf4d1ccf32f4a4b61e7dfcb44461c8bcd756c0d9587d5de3d12abf8e3b09d1` |
| Summary | `c7549cba377b4150d3f4d20f68a5e9b8c8036c6f8be6f43ad06502458f6bf2e7` |
| CSV (LF) | `25b33de636d0381b4bece55e45fc4a16e5f1a2734f68ae7631d83e9f5d87d8a6` |

The next development question is whether the energy gap can be reduced
while preserving these congestion and deadline gains. Fresh evaluation
will be needed before making a generalization claim.
