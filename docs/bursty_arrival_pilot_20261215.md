# Synchronized task-arrival development screen

This pilot tests the second proposed scenario, short simultaneous
bursts of user tasks. Every 1 s cycle contains 250 ms of elevated
offered arrival intensity at 9 tasks/s per user and 750 ms at
1 task/s per user. The nominal mean intensity is 3 tasks/s per user.
The common phase is drawn independently for each case. Each user's
individual Bernoulli arrivals remain independent conditional on
the schedule, with at most one task per user in each 10 ms slot.
The per-user slot probabilities are 0.09 and 0.01.

The matched control distributes each user's realized tasks uniformly
across the same 200 slots, conditional on that user's realized count.
The count, ownership, sizes, CPU cycles, deadlines and energy budgets
remain paired. Conditional matching holds the workload fixed across
the two profiles. The nominal fleet, CPU resources, MEC background
load, channel process, queue and fallback behavior are shared.
The actor receives its existing own context and cached observations.
It receives no burst phase or future arrival schedule.

The exploratory hypothesis is that shared bursts can concentrate
decisions and create contention on apparently available destinations.
Identical channel seeds and tasks are used for each policy in a case.
This pilot uses twelve fresh cases in each profile and the same
five fixed policies and six historical 500-episode own-context
checkpoints used in the blockage screen. QR-DQN + CVaR uses
inference weight 0.25 and confidence 0.90. No training is run.
The held-out split stays closed. CVaR at 0.9 is descriptive with only
twelve cases per profile.

The comparison requires at least one endpoint to improve and every
other endpoint to be at least as good to claim dominance over a
baseline. Metrics are mean episode cost, episode CVaR, vehicle energy
per on-time result, deadline compliance and completed MEC CPU workload.
[Pilot runner](../experiments/run_bursty_arrival_pilot.py) ·
[Earlier V2V blockage screen](v2v_blockage_pilot_20261215.md)

## Results

All 24 cases completed, with 264 validation rollouts across
11 policies. The 24 persisted case hashes and summaries were verified
locally. Each matched pair preserves its task attributes and seeds.
Forty-nine targeted tests passed.

Both profiles offer a mean of 19.33 tasks per episode. Under synchronized
arrivals, the mean peak number of arrivals in a 100 ms window is
5.67, compared with 3.75 under uniform matched timing. The mean number
of slots with arrivals from multiple users rises from 0.50 to 1.25.

The proposed models use 7.05% less vehicle energy per on-time result
than combined-cost greedy under synchronized arrivals. Their mean cost
is about 27% higher, their deadline compliance is 3.30 percentage points
lower and their MEC workload is 10.41 points higher. Their fallback
rate is 4.89%, compared with 3.45% for greedy. The frozen risk-aware
average does not dominate any of the reference averages in the two
profiles. Results are specific to these frozen nominal-trained models
and the twelve-case screen.

## Complete performance grid

Energy is in mJ per result delivered by its deadline. MEC is final CPU
workload share. QR seed means weight all three seed-level endpoints
equally.


### synchronized_arrivals

| Policy | Mean cost | CVaR .9 | Energy (mJ) | Deadline (%) | MEC work (%) | Fallback (%) | Multiple valid V2V (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qr_cvar_seed_mean | 5.181 | 8.990 | 4.622 | 96.695 | 23.047 | 4.885 | 93.534 |
| qr_seed_mean | 5.304 | 8.673 | 4.110 | 97.845 | 38.154 | 2.443 | 93.678 |
| always_mec | 5.838 | 9.288 | 2.237 | 100.000 | 100.000 | 0.000 | 99.569 |
| always_v2v | 4.394 | 6.555 | 5.417 | 98.707 | 3.532 | 3.448 | 93.966 |
| minimum_estimated_combined_cost | 4.076 | 6.158 | 4.973 | 100.000 | 12.633 | 3.448 | 95.690 |
| minimum_estimated_latency | 5.113 | 7.481 | 2.927 | 99.569 | 77.514 | 0.862 | 98.707 |
| own_issued_context/qr_dqn/seed-11 | 5.279 | 8.840 | 4.997 | 96.121 | 15.308 | 5.603 | 90.086 |
| own_issued_context/qr_dqn/seed-29 | 4.967 | 7.891 | 4.797 | 97.414 | 9.273 | 1.724 | 91.810 |
| own_issued_context/qr_dqn/seed-47 | 5.666 | 9.288 | 2.537 | 100.000 | 89.882 | 0.000 | 99.138 |
| own_issued_context/qr_dqn_cvar/seed-11 | 4.952 | 9.072 | 5.268 | 96.983 | 14.935 | 7.759 | 92.241 |
| own_issued_context/qr_dqn_cvar/seed-29 | 5.238 | 9.634 | 4.892 | 95.259 | 15.124 | 4.741 | 93.966 |
| own_issued_context/qr_dqn_cvar/seed-47 | 5.352 | 8.265 | 3.707 | 97.845 | 39.083 | 2.155 | 94.397 |
| uniform_random | 4.517 | 6.164 | 4.368 | 97.845 | 27.001 | 3.879 | 93.534 |

### uniform_matched_arrivals

| Policy | Mean cost | CVaR .9 | Energy (mJ) | Deadline (%) | MEC work (%) | Fallback (%) | Multiple valid V2V (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qr_cvar_seed_mean | 4.528 | 7.073 | 4.435 | 98.276 | 16.680 | 3.592 | 96.983 |
| qr_seed_mean | 4.700 | 6.964 | 3.814 | 98.994 | 39.336 | 2.586 | 97.270 |
| always_mec | 5.323 | 7.708 | 2.102 | 100.000 | 100.000 | 0.000 | 100.000 |
| always_v2v | 4.016 | 5.992 | 5.171 | 99.138 | 2.779 | 3.017 | 95.259 |
| minimum_estimated_combined_cost | 3.704 | 5.605 | 4.788 | 100.000 | 12.116 | 1.724 | 97.414 |
| minimum_estimated_latency | 5.020 | 6.990 | 2.605 | 100.000 | 85.100 | 0.862 | 100.000 |
| own_issued_context/qr_dqn/seed-11 | 4.490 | 7.073 | 4.486 | 98.707 | 15.182 | 3.448 | 96.121 |
| own_issued_context/qr_dqn/seed-29 | 4.388 | 6.112 | 4.622 | 98.707 | 10.076 | 3.879 | 95.690 |
| own_issued_context/qr_dqn/seed-47 | 5.222 | 7.708 | 2.333 | 99.569 | 92.751 | 0.431 | 100.000 |
| own_issued_context/qr_dqn_cvar/seed-11 | 4.329 | 7.254 | 5.097 | 97.845 | 7.759 | 4.310 | 98.707 |
| own_issued_context/qr_dqn_cvar/seed-29 | 4.415 | 6.808 | 4.409 | 98.707 | 9.625 | 3.017 | 95.690 |
| own_issued_context/qr_dqn_cvar/seed-47 | 4.839 | 7.157 | 3.799 | 98.276 | 32.655 | 3.448 | 96.552 |
| uniform_random | 4.247 | 5.465 | 4.363 | 98.276 | 24.848 | 3.017 | 98.707 |

## Evidence

Local case files and summaries are in
reports/bursty-arrival-pilot-v1-20261215.

| Artifact | SHA256 |
| --- | --- |
| Scientific source | c9ed6671cd32bcc5ba366de0fee6f6d07f4be913f060e2e341f1c6e883ed825e |
| Contract | 53e2fdca2ad747c004106c84dc3f1b90310488e508421e89d5d0ff8c8b77cc95 |
| Summary | 53ed3d514648460c966d9abc3f15d28e9ecb073ddc94528df44f887cd152d08e |
