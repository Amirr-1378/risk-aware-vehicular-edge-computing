# Existing-record own-context tradeoff diagnostics 2026 12 06

The [complete study](own_context_results_20261206.md) was committed and pushed
as `8fb172f` before this next audit. This post-hoc diagnostic explains the
observed cost/energy/service/MEC tradeoff using only the already recorded
validation outcomes and manifests. All 48 learned model/profile rows and
20 fixed-policy/profile rows remain included; all three seeds and four
profiles are preserved. No new trajectory, training, learner, checkpoint load,
model selection or held-out test access occurred. Scientific source, cost,
reward, weights and primary endpoint remain unchanged.

The arithmetic explanation is that normalized latency cost and per-task MEC
cost increase more than energy cost falls. The extra MEC task count comes
mainly from initial MEC selections. Fallback incidence changes only slightly
and is lower in fast_servers. Query counts and recorded per-episode mean
query RTT are identical to greedy on every paired case. These observations
do not identify a causal queue/channel mechanism; phase ledgers were not
archived in the received reports.

## Inputs, scope and verification

Inputs are the complete result JSON, one received fixed reference report,
and twelve final validation report JSON files from
`reports/colab-own-context-results-bc5c7ff-20261206/`. These fourteen files
are hashed before and after the audit. Reference manifests supply the
unchanged task energy budgets, deadlines and configuration; static manifest
fields are not mistaken for realized final task states. No task outcomes
are generated or reconstructed from a new simulator run.

Ignored evidence is under `reports/own-context-tradeoff-bc5c7ff-20261206/`:
`audit_existing.py`, `tradeoff_audit.json`, `query_pairing_audit.json`,
document-generation/final-verification scripts and `verification.json`.
The audit blocked learner construction/acting/learning, tensor loading and
scenario/episode generation. Global RNG/settings and all input bytes stayed
unchanged. All cohort ratios, direct-action counts, integer route counts,
fallback/interruption reconciliation and component sums were checked.
All 68 summaries reconcile to the unchanged complete-study collector.

## Cost accounting recovered from the archived metrics

The producer definition in `environment/accounting.py` is:
`C = .60 * sum(T_i / D_i) + .25 * sum(E_i / B_i) + .15 * N_MEC`.
Cost is a dimensionless episode sum, T and D are seconds, E and B joules,
and N_MEC counts tasks eventually executed at MEC. It is not the CPU-workload
fraction shown as the separate MEC-load metric. The source charges MEC once
per direct/fallback task, and fallback restarts the full task at MEC.

Every paired validation manifest has B_i = 0.1 J. Therefore the energy term
is exactly `.25 * total_mobile_energy_j / .1`. Full-drain direct/fallback
fractions give integer counts and `N_MEC = N_direct + N_fallback`.
Normalized-latency cost is recovered as `C - C_energy - C_MEC`. It is an
algebraic residual under the verified producer contract, not an independent
measurement of per-task T/D or queue/upload/compute/download delay. The
residual is nonnegative, matches the total and lies within the bounds implied
by the recorded sum of actual task latencies and min/max task deadlines in
every episode. The constant-budget shortcut must fail closed if a future
cohort uses heterogeneous energy budgets.

For mean costs the difference in each component adds exactly to the total
cost difference. For tail costs components are averaged on the same two
episodes selected by each model's total episode cost (20 episodes, alpha .9).
We do not sum independently ranked component CVaRs; model and greedy tail
episodes need not be the same cases. Tail bookkeeping is descriptive and
does not select or retrain a model.

## Mean cost gap: own-context QR-CVaR minus greedy

Values below are means of the three per-seed episode-mean differences.
All columns are dimensionless cost units; negative energy differences are
savings. No rows from other modes/algorithms were excluded from the raw audit.

| Profile | Total gap | Normalized-latency residual gap | Energy-cost gap | MEC-cost gap |
| --- | ---: | ---: | ---: | ---: |
| nominal | +0.720371 | +0.548110 | -0.015239 | +0.187500 |
| high_load | +4.872586 | +2.943928 | -0.141342 | +2.070000 |
| fast_servers | +0.658250 | +0.500664 | -0.012414 | +0.170000 |
| harsh_channel | +0.636799 | +0.453100 | -0.016301 | +0.200000 |

In nominal, +0.548110 latency cost and +0.187500 MEC cost outweigh the
-0.015239 energy saving, yielding +0.720371 total cost per episode. In
high_load the corresponding values are +2.943928, +2.070000 and -0.141342,
giving +4.872586. The same sign pattern holds in the other two profiles.
Across profiles, the energy term accounts for only 3.35-4.78% of this
candidate's mean total cost, despite the nominal energy coefficient .25.
Coefficient sizes are not the realized shares of an objective: normalization
and operating ranges also matter. This is a reason to document/calibrate
normalization, not an authorization to retune it to make an observed win.

| Profile | Total-cost CVaR gap | Latency residual in total-cost tails | Energy in total-cost tails | MEC in total-cost tails |
| --- | ---: | ---: | ---: | ---: |
| nominal | +1.306740 | +1.576469 | +0.030271 | -0.300000 |
| high_load | +6.428153 | +4.235899 | -0.307746 | +2.500000 |
| fast_servers | +1.225455 | +1.468079 | +0.032376 | -0.275000 |
| harsh_channel | +1.020483 | +1.255858 | +0.039625 | -0.275000 |

## Routing, delay and queries

Each cell below shows greedy / own-context QR-CVaR seed mean. Routing
fractions are percentages of tasks; these are distinct from the existing
CPU-workload share. Latency is task-weighted milliseconds. Fallback fractions
and interruption counts reconcile exactly in every full-drain episode.

| Profile | Direct MEC (%) | Fallback (%) | Mean task latency (ms) | Queries/task | Episode mean query RTT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| nominal | 9.17 / 15.83 | 1.94 / 2.22 | 122.57 / 138.02 | 0.7361 / 0.7361 | 30.00 / 30.00 |
| high_load | 16.75 / 35.31 | 4.36 / 4.58 | 164.52 / 192.22 | 0.4105 / 0.4105 | 30.00 / 30.00 |
| fast_servers | 9.72 / 16.48 | 2.50 / 2.04 | 123.23 / 137.53 | 0.7361 / 0.7361 | 30.00 / 30.00 |
| harsh_channel | 10.28 / 17.59 | 5.00 / 5.09 | 120.26 / 131.42 | 0.7361 / 0.7361 | 30.00 / 30.00 |

Direct MEC selection rises by 6.67/18.56/6.76/7.31 percentage points in
nominal/high_load/fast_servers/harsh_channel. Fallback changes by
+0.28/+0.23/-0.46/+0.09 points. The additional final MEC task fraction is
mostly initial routing, not increased fallback alone. In fast_servers,
fallback is lower while mean latency and deadline misses remain worse.
Attributing all service loss to failed V2V attempts is therefore unsupported.
No per-task linkage between deadline misses and route is archived here.

Queries/task and recorded per-episode mean query RTT match greedy for every
paired case in all 68 cohort rows. RTT is 30 ms in these records. Query
count/RTT differences do not explain this observed gap. Phase-specific query
energy is not archived, so equal counts/mean RTT do not establish equal
query-energy attribution for each task. The fixed information lifetime is
100 ms and slot duration is 10 ms; these settings stay unchanged.

Energy/on-time result is exactly energy/offered task divided by compliance
in every full-drain cohort. Late-task energy remains in the numerator.
The candidate saves vehicle energy per offered task too; its lower compliance
partly offsets that saving when expressed per on-time result. MEC energy
remains excluded by agreement. Neither measure establishes lower total
network energy or achievement of reduced MEC workload.

## All model groups and seed variation

Means +/- sample SD across seeds 11/29/47. Direct and fallback percentages
are task-based; the CPU-share column preserves the existing mean nonempty-
episode MEC metric. All model groups are retained in this table and JSON.

| Mode | Algorithm | Profile | Direct MEC (%) | Fallback (%) | Mean latency (ms) | MEC CPU share (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| zero_context | qr_dqn | nominal | 10.65 +/- 6.11 | 3.61 +/- 1.73 | 140.29 +/- 1.70 | 15.89 +/- 5.59 |
| zero_context | qr_dqn | high_load | 23.35 +/- 9.68 | 3.93 +/- 0.24 | 199.42 +/- 8.65 | 28.00 +/- 9.52 |
| zero_context | qr_dqn | fast_servers | 11.57 +/- 4.03 | 3.80 +/- 1.16 | 139.28 +/- 0.72 | 15.59 +/- 3.87 |
| zero_context | qr_dqn | harsh_channel | 10.46 +/- 6.11 | 6.57 +/- 2.25 | 136.64 +/- 4.31 | 18.71 +/- 6.17 |
| zero_context | qr_dqn_cvar | nominal | 5.83 +/- 6.94 | 4.17 +/- 1.21 | 145.90 +/- 4.45 | 10.36 +/- 6.41 |
| zero_context | qr_dqn_cvar | high_load | 23.37 +/- 15.82 | 3.72 +/- 0.99 | 203.40 +/- 13.66 | 26.39 +/- 14.38 |
| zero_context | qr_dqn_cvar | fast_servers | 7.22 +/- 9.41 | 4.17 +/- 0.73 | 145.44 +/- 3.93 | 12.91 +/- 9.21 |
| zero_context | qr_dqn_cvar | harsh_channel | 7.78 +/- 7.88 | 6.94 +/- 0.48 | 140.82 +/- 4.19 | 15.22 +/- 6.68 |
| own_issued_context | qr_dqn | nominal | 32.69 +/- 45.07 | 1.76 +/- 1.05 | 127.04 +/- 32.06 | 35.48 +/- 42.45 |
| own_issued_context | qr_dqn | high_load | 42.95 +/- 37.52 | 2.93 +/- 1.59 | 218.97 +/- 32.40 | 46.47 +/- 35.41 |
| own_issued_context | qr_dqn | fast_servers | 32.13 +/- 45.33 | 2.50 +/- 2.10 | 127.06 +/- 33.31 | 34.94 +/- 42.53 |
| own_issued_context | qr_dqn | harsh_channel | 35.09 +/- 44.42 | 4.72 +/- 2.82 | 121.69 +/- 26.97 | 40.27 +/- 41.16 |
| own_issued_context | qr_dqn_cvar | nominal | 15.83 +/- 12.28 | 2.22 +/- 0.28 | 138.02 +/- 5.90 | 17.36 +/- 11.70 |
| own_issued_context | qr_dqn_cvar | high_load | 35.31 +/- 18.58 | 4.58 +/- 0.62 | 192.22 +/- 13.51 | 39.60 +/- 17.82 |
| own_issued_context | qr_dqn_cvar | fast_servers | 16.48 +/- 13.07 | 2.04 +/- 1.16 | 137.53 +/- 7.34 | 18.50 +/- 12.45 |
| own_issued_context | qr_dqn_cvar | harsh_channel | 17.59 +/- 14.34 | 5.09 +/- 1.37 | 131.42 +/- 8.46 | 22.93 +/- 12.15 |

Nominal own-context QR-CVaR direct-MEC fractions are 5.00%, 13.33%, 29.17%
for seeds 11/29/47. This documents substantial seed-dependent routing;
it does not identify a faulty representation or prove unstable learning.
No seed, checkpoint, endpoint or algorithm is selected from these outcomes.

## What remains unidentifiable and calibration agenda

Archived final metrics and decision records do not contain realized per-task
latency/energy phase ledgers, final task-to-route/deadline pairs, link-loss
reason/timing histories, or all queue/channel observations at each event.
They cannot determine how much of the latency residual comes from query
attribution, EDF waiting, upload, compute, result download or interrupted
attempts. Initial scenario manifests are not final outcome telemetry.
This analysis is post hoc on reused development validation traces and is
not a causal experiment or held-out confirmation.

Before specifying another run, prepare a calibration specification that
keeps current values visible and identifies supporting measurements or
primary sources. Do not select parameters from whether the method wins:

| Item | Current development setting / evidence | Required calibration decision |
| --- | --- | --- |
| Workload and deadlines | Three users, four SVs; 32-96 kbit inputs, 512-4096 bit results, deadline profiles 0.15/0.30/0.60 s | Tie task distributions and deadlines to a specified application and source; retain indivisible offloading |
| Energy normalization | Every task budget 0.1 J; vehicle-energy term is 3.35-4.78% of candidate mean cost | Separate a physical energy allowance from a normalization reference and justify both; retain approved objective until a new protocol is agreed |
| Hardware and loads | MEC 1.2 GHz with 10% background; SV capacities 0.3-0.8 GHz with self load | Justify capacities, service concurrency and offered load independently of current outcomes |
| Radio and motion | V2V Rayleigh/shadowing; V2I deterministic with no shadowing/fading in these manifests | Establish comparable realism, mobility/channel timing and measurement provenance |
| Time and information | 10 ms slots, 100 ms cache lifetime, observed 30 ms query RTT | Justify these against deadlines and radio/control overhead; assess discretization assumptions |
| Fallback and service | Full MEC restart after interrupted V2V; eventual drain with late results retained | Document restart/failure semantics and deadline-service requirement without adding hidden penalties or task labels |
| Telemetry for a future protocol | Aggregate outcomes and decision records suffice for this arithmetic, not phase attribution | Specify complete per-task phase/energy and event logging in a separately identified source revision if needed; preserve old artifacts |

This is an agenda for a review, not newly adopted parameters, simulator
instrumentation or a training request. If another hypothesis or model change
is justified, define a separate protocol, source identity and validation
procedure first. Retain the existing cost/reward and proposed QR-DQN + CVaR,
independent UV decisions, MEC information-only role, no local/partial
offloading and closed test split. Notify Amir before main Colab training.

Commit/push this verified diagnostic milestone after authorization before
advancing to the calibration specification. The previous complete-results
commit remains `8fb172f`; no completed producer artifacts were changed.
