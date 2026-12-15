# V2V blockage development screen

The pilot tests whether the trained QR-DQN + CVaR policies route more
effectively than the existing fixed policies when V2V attenuation
persists. It holds the nominal task mix, arrivals, initial fleet,
CPU capacities, MEC settings, objective, observations and fallback
logic fixed. It uses synthetic blockage and its parameters are
development assumptions.

## Physical cases

At initialization, the two SV links with largest relative speed
for each user can become blocked. This makes relative speed a
potentially relevant cue that is already in the received snapshot.
Server identifiers are not assigned a fixed role across cases.
At 10 ms boundaries, these links enter blockage with probability
1/30 from the clear state and leave with probability 1/10. The
chains start in stationarity, giving expected clear and blocked
durations of 300 and 100 ms and mean blockage occupancy of 25%.
The blocked state adds 18 dB of attenuation to both directions.
The existing fading and shadowing streams persist and V2I is unchanged.

The matched control shuffles blocked and clear slots within fixed
200-slot windows, preserving each link's realized blockage count
per window. All policies share the scene, channel seeds and blockage
path for a given case. The actor sees only its existing snapshots
and action mask. The design exposes two potentially vulnerable links
per user. Which one is fastest or valid at a decision depends on
the realized channel, movement and available candidates.

## Scope and comparison

The two profiles each use 12 fresh development cases. Each case
includes the five fixed policies (combined-cost greedy, delay
greedy, always MEC, always V2V and uniform random) and the six
historical own-context models, QR-DQN and QR-DQN + CVaR for seeds
11, 29 and 47. The risk-aware models use inference weight 0.25
and confidence 0.90. These are the locally available 500-episode
own-context checkpoints trained on nominal from the earlier study.
The later SV-load mixture checkpoints remain on Drive. This is a
screen of transfer to the new cases with models held fixed.

The screen reports all five project endpoints and fallback and
V2V availability rates. Strict dominance requires all five endpoints
to be at least as good as the reference and at least one to improve.
Learned averages weight the three seeds equally. The CVaR at 0.9
uses only 12 episode costs per model and profile, so tail findings
here are descriptive. No training or held-out test is run.

[Pilot runner](../experiments/run_v2v_blockage_pilot.py)

## Results

All 24 cases completed, with 264 validation rollouts across 11
policies. The 24 persisted case hashes and summaries were verified
locally. Each matched pair preserves its initial scene, exogenous
seeds, task counts, and per-link blocked-slot counts during arrivals.
Forty-six targeted tests passed.

The risk-aware models do not dominate combined-cost greedy or the
other reference averages in either profile. Under persistent blockage,
their average vehicle energy per on-time result is 6.65% lower than
combined-cost greedy. Their mean cost is 24.42% higher and their
fallback rate is 3.10% versus 1.33% for combined-cost greedy. At
95.13% of their decisions, at least two V2V actions were valid.
This cohort therefore offered V2V alternatives, but the predicted
reduction in fallback did not appear.

## Complete performance grid

Energy is in mJ per result delivered by its deadline. MEC is the
mean fraction of final CPU workload executed on MEC. QR seed means
weight all three seed-level endpoints equally.


### persistent_blockage

| Policy | Mean cost | CVaR .9 | Energy (mJ) | Deadline (%) | MEC work (%) | Fallback (%) | Multiple valid V2V (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qr_cvar_seed_mean | 4.555 | 6.910 | 4.514 | 98.083 | 23.325 | 3.097 | 95.133 |
| qr_seed_mean | 4.867 | 7.481 | 4.118 | 97.345 | 39.159 | 2.212 | 94.690 |
| always_mec | 5.289 | 7.153 | 2.223 | 100.000 | 100.000 | 0.000 | 97.345 |
| always_v2v | 3.867 | 6.455 | 5.199 | 98.230 | 1.779 | 1.327 | 93.805 |
| minimum_estimated_combined_cost | 3.661 | 5.332 | 4.835 | 100.000 | 10.193 | 1.327 | 94.248 |
| minimum_estimated_latency | 4.840 | 6.541 | 2.769 | 100.000 | 83.831 | 0.442 | 97.345 |
| own_issued_context/qr_dqn/seed-11 | 4.659 | 7.613 | 4.864 | 96.460 | 12.892 | 3.097 | 93.363 |
| own_issued_context/qr_dqn/seed-29 | 4.767 | 7.714 | 5.064 | 95.575 | 11.595 | 3.540 | 93.363 |
| own_issued_context/qr_dqn/seed-47 | 5.174 | 7.115 | 2.426 | 100.000 | 92.991 | 0.000 | 97.345 |
| own_issued_context/qr_dqn_cvar/seed-11 | 4.205 | 6.337 | 5.100 | 98.230 | 6.776 | 1.770 | 94.690 |
| own_issued_context/qr_dqn_cvar/seed-29 | 4.462 | 6.910 | 4.949 | 97.345 | 11.833 | 3.982 | 94.248 |
| own_issued_context/qr_dqn_cvar/seed-47 | 4.999 | 7.484 | 3.493 | 98.673 | 51.366 | 3.540 | 96.460 |
| uniform_random | 4.363 | 6.137 | 4.263 | 97.345 | 31.966 | 2.655 | 95.133 |

### shuffled_blockage

| Policy | Mean cost | CVaR .9 | Energy (mJ) | Deadline (%) | MEC work (%) | Fallback (%) | Multiple valid V2V (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qr_cvar_seed_mean | 4.561 | 6.973 | 4.718 | 97.788 | 23.482 | 2.950 | 94.543 |
| qr_seed_mean | 4.871 | 7.585 | 4.257 | 97.493 | 40.471 | 2.655 | 94.248 |
| always_mec | 5.289 | 7.153 | 2.223 | 100.000 | 100.000 | 0.000 | 97.788 |
| always_v2v | 3.872 | 6.288 | 5.636 | 98.673 | 2.285 | 1.770 | 94.248 |
| minimum_estimated_combined_cost | 3.666 | 5.289 | 5.122 | 100.000 | 11.884 | 1.770 | 94.248 |
| minimum_estimated_latency | 4.843 | 6.542 | 2.724 | 100.000 | 83.831 | 0.442 | 97.788 |
| own_issued_context/qr_dqn/seed-11 | 4.648 | 7.752 | 5.024 | 96.903 | 16.558 | 3.982 | 92.478 |
| own_issued_context/qr_dqn/seed-29 | 4.792 | 7.876 | 5.323 | 95.575 | 12.275 | 3.982 | 92.478 |
| own_issued_context/qr_dqn/seed-47 | 5.174 | 7.126 | 2.425 | 100.000 | 92.581 | 0.000 | 97.788 |
| own_issued_context/qr_dqn_cvar/seed-11 | 4.335 | 6.771 | 5.290 | 97.345 | 6.544 | 0.442 | 92.920 |
| own_issued_context/qr_dqn_cvar/seed-29 | 4.404 | 6.703 | 5.265 | 97.345 | 12.761 | 3.982 | 93.363 |
| own_issued_context/qr_dqn_cvar/seed-47 | 4.944 | 7.444 | 3.601 | 98.673 | 51.141 | 4.425 | 97.345 |
| uniform_random | 4.347 | 6.329 | 4.494 | 97.788 | 30.646 | 1.770 | 91.593 |

## Evidence

Local case files and verified restatements are in
reports/v2v-blockage-pilot-v1-20261215. The source and summary
SHA256 values are listed below.

| Artifact | SHA256 |
| --- | --- |
| Scientific source | bbf6355e6c977fd0620bd6e4994dbbf3a78b6b8928bb8b159c4ae9190d42a8af |
| Contract | 675da847cdf9a5a65abc6e1e830956a41c24183015f7cc59c508abc56ca346ae |
| Summary | 5b7d1452c27053c66311eaa8b5fc19f2ca67d338ba02ef39ba3b4f8bcaa368b4 |
