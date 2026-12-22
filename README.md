# Risk-Aware Vehicular Edge Computing

Independent research implementation of dynamic, risk-aware computation
offloading in vehicular edge networks.

The project will study a learning-based offloading policy built around
QR-DQN and CVaR. The reconstructed game-theoretic method from the base
paper is treated as a comparison baseline, not as the implementation
foundation of this repository.

## Current status

Validated `Task`, `UserVehicle`, `ServerVehicle`, and `MECServer` entities and
immutable MEC snapshots are implemented. The physical-model layer now provides
mobility, channels, latency, energy, EDF scheduling, explicit unit conversions,
and independent seeded RNG streams with numeric and state-transition tests.
The time-slotted multi-user environment now joins those components, with
cached observations, batched actions, queries, MEC recovery, slot costs, and
drain-to-completion tests. Fixed-size observation encoding, complete
decision-epoch transitions, five analytical comparison policies, and exact
finite-distribution CVaR scoring are implemented and tested. CPU DQN,
Double DQN, QR-DQN, and mean-CVaR-distorted QR agents now include replay,
training updates, greedy evaluation, and resumable episode-boundary checkpoints.
Seeded stochastic development scenarios, disjoint split/seed plans, terminal
metrics, and paired analytical-policy audits are also implemented. Their
parameters are explicitly synthetic. A bounded multi-seed neural audit now
connects those scenarios to fixed-final-model training/validation and matched
analytical baselines, with separate per-model risk and conditional seed
variation. Calibrated paper-scale experiments remain a subsequent milestone.
From the shared deadline-slack study onward, **Greedy** means
**Greedy Lowest Compute Load** (`greedy_lowest_compute_load`). It chooses
the eligible destination with the shortest projected CPU time using
cached queue work, incoming cycles and available CPU rate. The other
fixed references are always MEC, always V2V, minimum estimated latency
and uniform random. Earlier studies retain their original definitions
and results. Raw and vector schema v3 include the task deadline and
omit manual priority labels. We preserve older checkpoints separately.

The approved 2026-11-02 revision uses exactly
`z=.60*T/D+.25*E_mobile/E_budget+.15*M`, without a manual task multiplier or
deadline surcharge. Queues use plain EDF. QR-CVaR uses alpha=.9 and
training risk weight .5. The shared SV development pilots use weight .25
for validation. The original policy selects the valid destination with
minimum J. The opt-in congestion variant in step 52 compares the same
network's MEC-versus-SV margins on two views when a busy snapshot and
the replay limits warrant a second prediction. The sigmoid of beta times
the SV-to-MEC score difference reports preference only.

The [study reporting plan](docs/colab_candidate_protocol_20261221.md#six-comparison-outcomes)
limits comparisons to **mean episode cost, episode cost CVaR(0.90),
system joules per timely result, deadline compliance, MEC workload share
and fallback to MEC**. System energy includes vehicles and modeled MEC
activity. The cost function still uses vehicle energy. Other recorded
quantities remain available for auditing.

The approved design baseline is documented in:

- [`docs/objective_and_preferences.md`](docs/objective_and_preferences.md):
  authoritative current objective, risk score, sigmoid meaning, selector and version contract;
- [`docs/scientific_model.md`](docs/scientific_model.md): scientific
  assumptions, entities, units, formulas, information lifetime, and metrics;
- [`docs/mdp_specification.md`](docs/mdp_specification.md): observations,
  actions, slot ordering, query lifecycle, CVaR control, fallback, and the
  transition-test matrix.
- [`docs/physical_models.md`](docs/physical_models.md): implemented formulas,
  allocation conventions, accounting boundaries, and modeling limitations.
- [`docs/simulation_environment.md`](docs/simulation_environment.md): simulator
  API, timing, resource sharing, causal energy escrow, and completion assumptions.
- [`docs/learning_interface.md`](docs/learning_interface.md): vector schema,
  decision-gap/prefix accounting, simple baselines, and cost/reward CVaR conventions.
- [`docs/neural_agents.md`](docs/neural_agents.md): exact learning updates,
  optional CPU dependencies, exploration, checkpoint/resume, and scientific limits.
- [`docs/development_protocol.md`](docs/development_protocol.md): stochastic
  scenarios, parameter provenance/gaps, split/seed plan, metrics, and paired audits.
- [`docs/learning_development_protocol.md`](docs/learning_development_protocol.md):
  bounded multi-seed training, final-model validation, pairing, and statistical units.
- [`docs/learning_diagnostics.md`](docs/learning_diagnostics.md): read-only
  per-model development summaries, aggregation units, and the Colab main-training boundary;
- [`docs/greedy_improvement_plan.md`](docs/greedy_improvement_plan.md): offline
  action comparisons, owner/system credit alignment, and evidence-based development priorities;
- [`docs/team_returns.md`](docs/team_returns.md): independent User Vehicle
  actors, opt-in cooperative-return records, and global/per-user accounting rules;
- [`docs/return_scope_development.md`](docs/return_scope_development.md): matched
  stochastic individual/team-return training, paired episode costs and fixed budgets;
- [`docs/behavior_warmup_development.md`](docs/behavior_warmup_development.md):
  optional causal training behavior warmup, core-method boundaries and matched budgets;
- [`docs/learning_budget_development.md`](docs/learning_budget_development.md):
  fixed 20/100/500-episode learning curves, chunked Colab continuation and complete-grid reporting;
- [`docs/combined_cost_baseline.md`](docs/combined_cost_baseline.md): combined-cost
  heuristic formulas, public calibration assumptions, and input/baseline version 2.

The implementation milestones are:

1. **complete:** task, user-vehicle, server-vehicle, and MEC entities;
2. **complete:** latency, energy, queue, mobility, and channel primitives;
3. **complete:** the time-slotted dynamic environment kernel;
4. **complete:** raw observations, batched actions, slot costs/rewards, and drain;
5. **complete:** learning vector/transition adapters, simple baselines, and risk utilities;
6. **complete:** DQN/Double DQN/QR-DQN updates, replay, checkpoints, and a
   reproducible CPU training/evaluation audit;
7. **complete:** synthetic stochastic development scenarios, versioned split/seed
   plans, terminal metrics, and paired fixed-policy evaluation infrastructure;
8. **complete:** bounded multi-seed stochastic neural training/validation pilot
   infrastructure, final-model artifacts, and conditional training-seed diagnostics;
9. **complete:** cached combined-cost greedy baseline, shared fixed-policy suite,
   explicit own-deadline inputs, and versioned comparison integration;
10. **complete:** approved label-free three-term cost revision, plain EDF,
   sigmoid preference diagnostics, schema/checkpoint guards, and regression tests;
11. **complete:** read-only development diagnostics, per-model validation cost
   risk, task/workload aggregation, and training-clock/update consistency checks;
   the [complete cost-model-2 pilot](docs/development_pilot_20261117.md) is recorded
   as development evidence, with no main-training/convergence claim;
12. **complete:** offline action-audit infrastructure with cloned RNG/state,
   greedy continuation, and separate owner/system cost comparisons;
13. **complete:** opt-in team-return interface and matched accounting tests
   for independent local-observation actors;
14. **complete:** team-compatible neural learning, typed replay and checkpoint
   contracts, frozen evaluation, and exact episode-boundary resume verification;
15. **complete:** versioned stochastic return-scope ablation infrastructure,
   matched model/scene budgets, frozen-state checks and descriptive comparisons;
16. **complete:** opt-in greedy training-behavior warmup infrastructure with
   unchanged core QR/CVaR math, teacher-free evaluation and matched ordinary-training controls;
17. **complete:** Colab preparation and independently verified small execution/
   checkpoint continuation; main training remains unstarted;
18. **complete:** training-only input/target diagnostics without model, replay
   or RNG mutation; the [executed audit](docs/training_input_validation_20261121.md)
   identifies SNR scale imbalance, with no encoder or objective change;
19. **complete:** opt-in normalized-log1p SNR encoder, explicit schema/replay/
   checkpoint guards and matched representation-comparison infrastructure;
   the [executed pilot](docs/snr_representation_validation_20261121.md) improves
   numerical scale without consistent mean-cost gains; schema-3 defaults remain unchanged;
20. **complete:** preparation of a fixed 12-chain, 20/100/500-episode development
   study with expanded trace capacity, resumable chunks, frozen validation and
   complete-grid collection;
21. **complete:** all twelve representation/QR-risk/seed chains completed
   500 training episodes and all three fixed evaluation points. Archives,
   checkpoints, input/seed controls and runtime identities passed
   [verification](docs/colab_budget_chain_12_20261128.md). All twelve chains
   and 612 checkpoints are verified. The
   [400 fixed-reference executions](docs/colab_budget_references_verification_20261128.md)
   also passed checks, completing all 9280 planned physical executions;
   [complete-grid analysis](docs/learning_budget_results_20261128.md) retains
   every model, budget and profile and finds no mean-cost or CVaR gain over
   cached combined-cost greedy;
22. **complete:** [training-only budget diagnostics](docs/budget_training_diagnostic_results_20261128.md)
   inspect all twelve initial/final models on the same 339 task keys from the
   last twenty complete training episodes, with unchanged learner/RNG state
   and 25 passing targeted tests;
23. **complete:** [logged training-return checks](docs/logged_training_return_results_20261128.md)
   reconstruct the same 339 decisions and 60 owner chains per arm, reconcile
   complete cost ledgers, and compare initial/final recorded-action quantiles
   without training, with fourteen new passing tests;
24. **complete:** [causal observation/return review](docs/causal_observation_review_20261128.md),
   eight new information-boundary witnesses and 72 passing targeted tests;
   a [matched own-task-context experiment](docs/own_pending_context_development_design.md)
   is designed only, with no new inputs, training or default changes;
25. **complete:** [optional own issued-task context](docs/own_pending_context_implementation_20261128.md),
   matched schemas 5/6, filtered result receipts, individual replay/checkpoint
   guards, thirty new tests and exact prior-source physical checks;
26. **complete:** [own-context protocol and resumable sessions](docs/own_pending_context_sessions_20261128.md),
   final-only evaluation, client full-drain checkpoint proofs, matched
   continuation and unchanged shared fixed-policy integration;
27. **complete:** [supplementary vehicle energy per on-time result](docs/deadline_energy_metric.md),
   derived from existing full-drain metrics with all query/interrupted/fallback
   energy; reports retain every seed/profile alongside deadline compliance and
   MEC workload, with unchanged objective, rewards and primary criterion;
   [historical supplementary results](docs/deadline_energy_results_20261130.md)
   preserve all 144 learned rows and 20 shared fixed-policy rows; all 112
   targeted tests passed;
28. **complete:** [own-context artifact receipt and collection](docs/own_context_results_20261130.md),
   immutable session/reference ZIP round trips, whole-grid source/runtime/drain
   checks, final-only paired cost and supplementary energy/deadline/MEC reports;
   missing chains expose progress only; the full suite passed 691 tests with
   one existing Windows symbolic-link skip, with no research study launched;
29. **complete:** [fresh Colab handoff preparation](docs/own_context_colab_handoff_20261130.md),
   pinned producer ZIP, separately hashed notebook/helper, Persian guide,
   isolated eight-episode runtime check and 77 passing targeted tests;
   no user Colab run or new research training has started;
30. **complete:** [received own-context Colab runtime check](docs/own_context_colab_smoke_verification_20261201.md),
   four training/four frozen validation episodes, explicit saved-prefix
   continuation, five verified checkpoints, 75 transitions and 44 updates;
   supplementary energy/deadline/MEC fields verified without new training;
31. **verified complete:** the fixed own-context development study;
   [chain 1](docs/own_context_chain_1_20261201.md), own context/QR-CVaR/seed 11,
   passed receipt/journal/all-51-checkpoint checks at 500 training and 80 final
   validation episodes. Its [matched zero-context control](docs/own_context_chain_2_20261201.md)
   also passed all 51 checkpoint checks and initial-state/scene pairing.
   The [neutral QR zero-context control](docs/own_context_chain_3_20261201.md)
   also passed all 51 checkpoint checks and matched-input/initial-state checks.
   The [neutral QR own-context control](docs/own_context_chain_4_20261201.md)
   completed the paired seed-11 block, with all 51 checkpoints verified.
   The [first seed-29 replication](docs/own_context_chain_5_20261201.md)
   passed all 51 checkpoint checks and shared-scene pairing.
   Its [matched zero-context control](docs/own_context_chain_6_20261201.md)
   passed all 51 checkpoint checks and same-seed initial-state pairing.
   The [neutral QR seed-29 control](docs/own_context_chain_7_20261206.md)
   passed all 51 checkpoint checks and paired initial-state/scene checks.
   The [own-context neutral QR seed-29 control](docs/own_context_chain_8_20261206.md)
   completed the paired seed-29 block with all 51 checkpoints verified.
   The [first seed-47 replication](docs/own_context_chain_9_20261206.md)
   passed all 51 checkpoint checks and shared-scene/fresh-seed checks.
   Its [matched zero-context control](docs/own_context_chain_10_20261206.md)
   passed all 51 checkpoint checks and same-seed initial-state pairing.
   The [neutral QR zero-context seed-47 control](docs/own_context_chain_11_20261206.md)
   passed all 51 checkpoint checks and paired initial-state/scene checks.
   The [final own-context neutral QR control](docs/own_context_chain_12_20261206.md)
   completed the paired seed-47 block and the full learned grid.
   The [complete results](docs/own_context_results_20261206.md) verify all
   twelve chains, 612 checkpoints and 400 shared references (7360 episodes).
   Own-context QR-CVaR mean energy/on-time result is 3.61-11.84% below greedy
   across profiles, but mean cost/CVaR are higher, deadline compliance lower
   and MEC workload share greater. All seeds/profiles remain included;
32. **verified:** the [existing-record tradeoff diagnostic](docs/own_context_tradeoff_diagnostics_20261206.md)
   reconciles all 68 cohorts. Increased normalized-latency and per-task MEC
   cost outweigh energy savings; extra MEC use is mainly direct selection.
   Query counts/recorded mean RTT match per case; missing phase ledgers
   prevent a causal queue/channel attribution. No new episode or source change;
33. **verified complete:** the [frozen SV self-load evaluation](docs/sv_load_frozen_results_20261210.md)
   adds bursty and busy-start scenarios and mean-matched controls. The 12
   existing models and five fixed policies use 40 paired validation cases
   per profile. `high_load` remains higher user task arrival intensity,
   with 10% MEC background load. All 400 paired cases and 6800 rollouts are
   verified. Own-context QR-CVaR uses less mean vehicle energy per on-time
   result in all four SV stress profiles, with higher cost/CVaR, lower
   deadline compliance and greater MEC workload share than greedy.
34. **verified:** the [archived risk-score audit](docs/own_context_risk_score_audit_20261210.md)
   reconciles all 30,588 destination decisions and 2,880 first-decision
   individual returns. Under high user arrivals, the proposed models predict
   a mean remaining return of 1.09 versus 7.86 realized;
35. **verified complete:** the [frozen SV-load return replay](docs/sv_load_return_calibration_20261210.md)
   reproduces all 4,800 learned rollouts and records 112,140 decisions.
   The proposed models underestimate first-decision remaining returns more
   under all four SV stress profiles than in nominal, including with fresh
   snapshots. A matched training-distribution comparison is the next
   proposed experiment. QR-DQN + CVaR remains the User Vehicle's selector;
36. **plan verified:** the [paired SV-load training plan](docs/sv_load_training_mixture_plan_20261212.md)
   compares nominal-only and 60% nominal / 40% SV stress at the same
   500-episode budget for each of three seeds. It reuses 400 paired
   validation cases and the verified fixed-policy archive. Preparation
   of the Colab driver follows this plan;
37. **handoff ready:** the [paired SV-load Colab handoff](docs/sv_load_colab_handoff_20261212.md)
   provides one resumable session per arm/seed and a separate four-episode
   checkpoint check. Local and Colab resume checks passed;
38. **Drive verified:** the [paired SV-load training results](docs/sv_load_training_mixture_results.md)
   include all six completed Colab summaries. Mixture training reduces
   vehicle energy per on-time result under SV stress, with higher mean
   cost, CVaR and MEC workload. The six Colab journals passed byte and
   validation-summary verification;
39. **routing diagnostic verified:** the [ledger decomposition](docs/sv_load_training_routing_diagnostic.md)
   attributes the increase in combined cost to the direct MEC charge,
   with reductions in latency, energy and fallback charges. Direct MEC
   CPU-workload share rises 36.97 points and fallback share falls 1.43
   points. All 60 model/profile rows reconcile with the verified summaries;
40. **score diagnostic verified:** the [archived ranking comparison](docs/sv_load_training_score_diagnostic.md)
   attributes 32.82 of the 37.04-point increase in direct MEC decisions
   under SV stress to the change in net ranking switches under the CVaR
   term. The comparison evaluates the same valid actions at each recorded
   decision and runs zero episodes. The completed margin check finds
   that 85.71% of mixed-arm switches to MEC under stress have a score
   margin below 0.01 against the best valid V2V;
41. **pilot complete:** the [frozen risk-weight results](docs/sv_load_risk_weight_pilot_results.md)
   evaluates one candidate inference weight of 0.25 on 600 matched
   validation rollouts across the three mixed models. It changes no
   training state or held-out cohort. Stress cost and MEC workload
   decrease against weight 0.50, and greedy retains lower cost and tail cost;
42. **pilot complete:** the [projected deadline-slack test](docs/sv_load_deadline_slack_pilot_20261213.md)
   compares two equal-width arms with matched initial weights. The feature
   reduces MEC workload but increases mean and tail costs in the 100-episode
   development screen. The default observation is unchanged;
43. **pilot complete:** the [V2V blockage screen](docs/v2v_blockage_pilot_20261215.md)
   compares persistent blockage with a matched-order control on 264
   validation rollouts. The frozen QR-CVaR models use less vehicle energy
   per on-time result than combined-cost greedy but have higher mean
   cost, CVaR and MEC workload.
44. **pilot complete:** the [synchronized-arrival screen](docs/bursty_arrival_pilot_20261215.md)
   compares bursts with uniform timing for the same tasks on 264 validation
   rollouts. The frozen QR-DQN + CVaR models use 7.05% less vehicle energy
   per on-time result under bursts. Combined-cost greedy achieves lower mean
   cost, CVaR and MEC workload and higher deadline compliance.
45. **pilot complete:** the [workload cost and selector screen](docs/objective_selector_pilot_20261215.md)
   compares a CPU-proportional MEC charge and isotonic quantile selection on
   the same 48 archived cases. The charge cuts mean MEC workload in both
   stress profiles, with higher cost and CVaR under persistent blockage.
   Quantile projection changes one of 5,496 decisions. The default objective
   and selector remain in use.
46. **diagnosis complete.** The [frozen deadline and ranking audit](docs/deadline_diagnosis_20261215.md)
   reconciles 158,865 task executions. On the 48 blockage and arrival
   cases the final hidden vector is zero on 82.21% of QR-CVaR decisions.
   The separate 400-case archive shows exact output-bias matches on 70.54%
   of own-context QR-CVaR decisions. Averaging over SV orders reduces misses
   but increases MEC work. These findings motivated the paired log-SNR pilot.
47. **pilot complete.** The [own-context log-SNR comparison](docs/own_log_snr_pilot_20261216.md)
   trained six paired development models and evaluated 448 validation cases.
   The last hidden vector was never entirely zero in 30,783 log-SNR decisions.
   Across the ten 40-case profiles, mean cost fell 7.78% versus the paired
   linear control and 6.64% versus compute-load greedy. Combined-cost greedy
   retained lower cost. MEC work rose 4.53 percentage points versus linear.
   This motivated testing a shared SV scorer with the log-SNR inputs.
48. **pilot complete.** The [shared SV architecture](docs/shared_sv_pilot_20261216.md)
   produced identical mapped quantiles and destinations in all 27,058
   valid reversal probes. Across the ten 40-case profiles, mean cost fell
   9.27% and CVaR fell 13.38% versus flat log-SNR. On-time delivery rose
   from 96.67% to 97.78% and MEC work fell from 20.00% to 9.85%.
   Vehicle energy per on-time result rose 5.26%. Grid cost was 15.30%
   below compute-load greedy and 5.05% above combined-cost greedy.
   The remaining 150 ms misses motivated a matched deadline-slack test.
49. **pilot complete.** The [projected slack comparison](docs/shared_slack_pilot_20261217.md)
   passed the nominal cost and CVaR check against matched zero inputs.
   On the 400-case grid, 150 ms misses fell from 369 to 311 versus
   matched zeros and from 522 to 311 versus the prior shared network.
   Grid cost was 15.45% below Greedy Lowest Compute Load, with higher
   energy per on-time result and lower deadline compliance. The candidate
   had the lowest mean cost in 13 of 14 profiles, including all four
   additional screens. In `high_load`, CVaR rose 40.69% versus the prior
   network. This motivated a fixed-update comparison of training arrival rates.
50. **pilot complete.** The [arrival mixture experiment](docs/shared_arrival_mix_pilot_20261217.md)
   trained three projected-slack models on 400 nominal and 100 high-load
   episodes each, with 8,899 updates per model. Mean high-load CVaR fell
   25.35% versus nominal-only training. Nominal mean cost rose 13.54%
   and nominal CVaR rose 10.66%, failing both nominal checks. Grid MEC
   work ranged from 4.48% to 93.14% among the mixed seeds. Keep nominal-only
   projected slack as the development reference. This prompted a direct
   check of the network's response to congestion before further training.
51. **inference pilot complete.** The [MEC congestion study](docs/mec_congestion_20261218.md)
   reproduced 240 control episodes and evaluated two local QR-CVaR
   comparisons with frozen weights. The joint view lowered high-load cost
   from 18.963 to 17.491 and CVaR from 34.787 to 23.873. More SV work
   raised vehicle energy per timely result. Nominal cost rose 0.008%,
   missing the preservation check. This motivated limits based on each
   model's retained training observations.
52. **high-load development checks passed.** The
   [replay-limited comparison](docs/replay_congestion_20261218.md)
   keeps QR-DQN + CVaR in control on each user vehicle. With 12 arrivals/s
   per user and 10% background MEC load, mean cost fell from 18.963 to
   17.393 and CVaR from 34.787 to 23.475. Late results fell from 167 to
   77 across the three seeds. Nominal cost decreased 0.019% with unchanged
   CVaR. This established `mec_replay_limits` as the congestion control.
   Vehicle energy per timely result remained 21.19% above Greedy in
   high load. Of the 77 misses, 64 have a 150 ms deadline.
53. **MEC energy accounting.** The [frozen energy comparison](docs/mec_energy_20261218.md)
   keeps vehicle battery use visible and adds the estimated energy of MEC
   processing, access radio and queries for every policy. With the reference
   hardware assumptions, combined energy per timely result was 12.98% below
   Greedy at nominal demand and 2.13% above Greedy in high load. The
   high-load ranking reverses with a shared CPU clock. Both energy ratios
   remain supplementary. Cost v2, reward and destination choices are unchanged.
   Hardware conclusions require measuring MEC power during concurrent work.
54. **Short deadlines.** The [slot-aware comparison](docs/slot_deadline_20261218.md)
   uses the frozen QR-DQN + CVaR scores on each vehicle. It accounts for
   slot boundaries before CPU service and download. Across all three seeds
   on the ten-profile grid, late 150 ms results fell from 309 to 74 and
   total misses from 342 to 95. Cost, CVaR and reference system energy fell
   in every profile on the seed mean. Grid MEC work rose from 14.28% to
   15.44%, compared with 84.13% for Greedy. This became the control
   for investigating contention with cost v2 and no extra miss penalty.
55. **Local wait prediction and seed sensitivity.** The [paired follow-up](docs/local_wait_20261218.md)
   used 448 validation scenarios and all three frozen seeds. Owner dispatch
   history and aged queue reports reduced high-load CPU wait MAE from
   38.16 ms (cached) to 19.66 ms. With a conditional radio allowance,
   single-model grid misses fell from 95 to 38 across the three runs.
   The three-model policy `trio_wait` averaged learned action scores on each
   vehicle. Its nominal cost was 3.421 and high-load compliance was 99.822%.
   Cost and CVaR beat all five references across all 14 profiles. High-load
   system energy still exceeded Greedy by 0.84%. The trio increased mean
   waiting relative to the prior single-model average. These results
   informed the fresh validation and decision timing study.
56. **Fresh validation and inference overhead.** On [448 new development
   cases](docs/fresh_wait_20261218.md), both `local_wait` and `trio_wait`
   beat all five references on mean cost and matched system energy in
   all 14 profiles before inference overhead. They led on CVaR in 13.
   The trio missed 8 of 2,978 high-load tasks. The single models averaged
   12 misses and Greedy had 36. Mean warm CPU decision time was 1.16 ms
   for a single model and 3.37 ms for the trio. Adding median delay to
   fixed trajectories reversed the small nominal cost advantage of the
   trio. Under a hypothetical 1 W, both retained lower cost and CVaR than
   Greedy across profiles but lost the system energy advantage.
57. **Faster single-model decisions.** The opt-in [fast CPU path](docs/fast_wait_20261219.md)
   reproduced all 62,484 destinations and dispatch slots from both
   development cohorts. All eligible quantiles and scores matched exactly.
   On matched inputs, mean decision time fell from 1.195 to 0.572 ms
   (52.1% less) and P95 from 2.071 to 0.945 ms. With a hypothetical
   common 1 W and median delay, estimated system energy per timely
   result was below Greedy in 13 of 14 profiles. High load remained
   the exception.
58. **Reusing service estimates within one decision.** The opt-in
   [prepared single-model path](docs/prepared_wait_20261219.md)
   reproduced all 62,484 decisions and eligible quantiles in both
   cohorts. Under high load, mean decision time fell another 29.3%
   from 0.557 to 0.394 ms and P95 fell 36.2%. In the same run it was
   2.97× faster than the original. The estimated high-load system
   energy gap to Greedy narrowed by 31.2% under a common 1 W and
   median delay. Greedy still used less in that projection. Target
   hardware measurements are deferred.
   Main training and the held-out split remain closed.
59. **Reducing seed sensitivity with one network.** The opt-in
   [within-seed midpoint](docs/seed_stability_20261219.md) averages the
   final weights and last target copy once per frozen run. The range of
   MEC workload shares across seeds 11, 29 and 47 fell in all 30 profile
   and cohort pairs. On 40 fresh high-load cases it fell from 15.59 to
   5.62 percentage points. Mean MEC use rose to 40.60% versus 55.73%
   for Greedy. Mean cost remained below all five references in every
   comparison. Cost dispersion was mixed and one nominal cohort missed
   the cost and tail checks. This study used only existing checkpoints.
60. **Replication with five new training seeds.** The
   [five-seed comparison](docs/seed_replication_20261219.md) retained the
   original prepared single-model policy. The midpoint increased mean
   cost and the range and SD of MEC work share on all 30 cohort and
   profile pairs. Both policies still beat Greedy on cost, CVaR, MEC work
   and modeled system energy per timely result in all 30 comparisons.
   The online model beat all five references on cost in 28, with uniform
   random lower on two high-load cohorts.
61. **Five initializations with the same training experience.** In the
   [common replay diagnostic](docs/common_replay_20261220.md), fixing the
   experience and replay order reduced the range of high-load MEC work
   shares by 72–74% across the five seeds. Mean cost was lower than
   all five references in all 30 cohort and profile pairs. High-load
   misses fell from 163 to 80, but mean MEC work rose from 41.57% to
   51.22%. System energy per timely result rose in 25 of 30 comparisons
   with the independent online models.
62. **Replay sampling and local queue eligibility.** The
   [two single-model experiments](docs/paired_sampling_20261220.md)
   retained all five seeds and 976 development cases. Fixing replay
   sampling increased nominal cost in all three cohorts. A separate
   queue screen on the original online agents reduced high-load cost
   by 6.94%, CVaR by 8.74% and misses from 163 to 69. The range of MEC
   work across seeds fell by 33–42% at high load. Mean cost beat all
   five references in all 30 comparisons. High-load system energy per
   timely result increased by 2.10% and exceeded Greedy by 0.84%.
   The energy follow-up is in step 63.
63. **Energy checks for local queue redirects.** The
   [sharing-aware check](docs/energy_guard_20261220.md) retained the
   original five single-model agents on 976 development cases. Mean
   cost and simulated system energy per timely result beat all five
   fixed references in 30 of 30 cohort and profile pairs. CVaR beat
   all five in 26. Vehicle energy alone favored Greedy. At high load
   system energy fell from 6.029 to 5.909 mJ, below Greedy's 5.979 but
   above the original 5.905. Overall misses were 210 versus 220 online
   and 124 with the queue screen alone. Keep the original default.
   The receipt-time follow-up is in step 64.
64. **Projected receipt time on energy-eligible redirects.** The
   [matched evaluation](docs/receipt_guard_20261220.md) retained all
   976 cases and five single-model seeds. Lower mean cost and lower
   modeled system energy than all five fixed references held in all
   30 comparisons. High-load system energy fell from 5.909 to 5.886 mJ
   per timely result versus step 63. Total late results fell from 210
   to 207, but late 150 ms results rose from 84 to 95. Cost increased
   in 23 groups relative to step 63 and seed dispersion checks failed.
   Keep the original default. The receipt ceiling remains opt-in.
65. **Candidate freeze and Colab preparation.** The
   [prospective protocol](docs/colab_candidate_protocol_20261221.md)
   selects the step 63 sharing-aware policy from `48cb81d`. Its
   high-load energy increase against the online control remains a
   recorded failure. The [local audit](docs/colab_candidate_readiness_20261221.json)
   matched all 1,535 decisions in 70 sampled development trajectories.
   A four-episode rehearsal resumed exactly on local CPU. The planned
   independent study uses five fresh seeds and 40 cases in each of 14
   synthetic profiles. The [Colab guide](notebooks/main_candidate_fa.md)
   starts with code cells 1 and 2. Verify Colab and Drive before a main
   launch. Main training and held-out evaluation remain closed.
66. **Six comparison outcomes.** The [comparison table](docs/overlap_guard_six_metrics/means.csv)
   and [per-seed results](docs/overlap_guard_six_metrics/members.csv)
   retain every archived development row. The [reporting contract](experiments/colab_main/reporting_v2.json)
   replaces the earlier supplemental list for the upcoming study.
   The same Colab rehearsal and seed plan remain valid.
67. **Colab rehearsal verified.** The [Drive recovery check](experiments/README.md#colab-rehearsal-evidence)
   matched uninterrupted execution after four smoke episodes.
   All 14 probe digests were present.
68. **Main Colab bundle prepared.** The [execution guide](notebooks/study_fa.md)
   and [study driver](experiments/colab_main/study.py) use the frozen
   single-network actor, five independent fits and 560 paired cases.
   Local checks covered recovery, case pairing and the six-outcome export.
   The next step is the main notebook's plan-only check in Colab, code
   cells 1 and 2. No main training or held-out evaluation has started.

Main training is planned for Google Colab. Notify Amir before starting that
milestone; local training runs are bounded development checks.
Each User Vehicle selects its own destination; MEC supplies information only.
Remind Amir about commit/push at each completed verified milestone before
advancing; pushing still requires explicit user authorization.

## Repository layout

```text
src/risk_aware_v2x/
  agents/        Learning agents such as DQN and QR-DQN
  baselines/     Paper best response and simple comparison policies
  blockchain/    Reserved for optional, non-core comparison extensions
  entities/      Tasks, vehicles, and MEC entities
  environment/   Time-slotted simulation environment
  models/        Channel, latency, energy, mobility, and queue models
  risk/          CVaR and distributional-risk utilities
  scenarios/     Seeded synthetic workloads and versioned development plans
experiments/     Reproducible experiment entry points and configurations
tests/           Unit and integration tests
```

## Baseline separation

The base-paper reconstruction remains in its own repository. This project
may reimplement documented equations and baseline behavior with explicit
provenance, but it must not silently depend on or modify that repository.
Its native internal objective must not be silently replaced by our common
evaluation cost. Faithful reconstruction/action-space adaptation is still pending.

## Development

Colab preparation now has an output-empty, opt-in
[`notebook`](notebooks/colab_development.ipynb) and an episode-boundary resumable
single-model development runner. Source/runtime/protocol guards and immutable
checkpoint reports preserve the existing method. This does not start main
training or enable greedy warmup. See [`docs/colab_development.md`](docs/colab_development.md)
for private-source upload, fixed budgets and explicit interruption recovery.

The small Colab plan completed through one episode followed by explicit
checkpoint continuation: four training episodes, eight frozen validation cases,
75 transitions and 44 updates. The received archive, all five checkpoints and
episode records passed independent verification; main training remains unstarted. See
[`docs/colab_execution_20261121.md`](docs/colab_execution_20261121.md).

The development learning-budget study has a separate opt-in
[`Colab notebook`](notebooks/colab_learning_budget.ipynb) and fixed learning-budget
plan. It advances one selected chain through 20, 100 and 500 training episodes,
with the same validation cohort at each point. Twelve declared chains and shared
fixed references total 9280 planned physical episodes; these are planning counts,
not completed results. Main training and held-out evaluation remain unstarted.
See [`docs/learning_budget_development.md`](docs/learning_budget_development.md).
The [local preparation verification](docs/learning_budget_preparation_20261121.md)
records the fixed identities, small-fixture checks and passing test suites.
The [first log-SNR chain](docs/colab_budget_chain_1_20261122.md), its
[linear CVaR control](docs/colab_budget_chain_2_20261122.md), the
[linear risk-neutral QR control](docs/colab_budget_chain_3_20261122.md), and its
[matched log-SNR QR control](docs/colab_budget_chain_4_20261122.md) each
completed 500 training episodes and 240 validation executions. All four
archives and 204 checkpoints passed verification; the seed-11 factor grid's
inputs and initial states match. Complete-grid
performance comparisons remain unavailable. A browser disconnection during
the third chain was reported without a training-cell rerun; journal integrity
passed, while runtime interruption/checkpoint recovery remains unverified.
The fourth chain's reported fresh runtime has the same exact recorded
software/build/driver identity as previous chains.
The [log-SNR QR-CVaR/seed-29 chain](docs/colab_budget_chain_5_20261122.md) also
passed archive/history/all-51-checkpoint checks. Its scenario inputs match
seed 11 while initial weights and replay RNG differ.
An auxiliary Windows-versus-Colab initialization comparison found first-layer
differences up to `7.45e-9`; exact archive fingerprints and producer-runtime
guards were retained, with the discrepancy documented separately.
The [linear QR-CVaR/seed-29 control](docs/colab_budget_chain_6_20261122.md) also
passed all checks, with inputs and initial producer states exactly matching
its log-SNR counterpart. The
[linear neutral QR/seed-29 control](docs/colab_budget_chain_7_20261128.md) also
passed archive/history/all-51-checkpoint checks. Inputs and initial producer
states match its linear CVaR counterpart, with algorithm as the sole nested
configuration difference and effective risk weight zero. The
[log-SNR neutral QR/seed-29 control](docs/colab_budget_chain_8_20261128.md)
also passed archive/history/all-51-checkpoint checks, completing the seed-29
factor grid with matched inputs and initial producer states. This completed
verification of all four factor combinations at seeds 11 and 29.

The [ninth-chain audit](docs/colab_budget_chain_9_20261128.md) verifies
`log_snr_v4 / qr_dqn_cvar / seed 47`: 500 training episodes, all three fixed
budget points, 240 validation executions and all 51 checkpoints. Exogenous
inputs match the seed-11 and seed-29 CVaR controls, while initial weights and
replay RNG differ; only learner seed differs in the full contracts.

The [tenth-chain audit](docs/colab_budget_chain_10_20261128.md) verifies
`linear_v3 / qr_dqn_cvar / seed 47`: 500 training episodes, all three fixed
budget points, 240 validation executions and all 51 checkpoints. Inputs and
initial producer states exactly match its log-SNR counterpart; full contracts
differ only in the declared representation fields.

The [eleventh-chain audit](docs/colab_budget_chain_11_20261128.md) verifies
`linear_v3 / qr_dqn / seed 47`: 500 training episodes, all three fixed budget
points, 240 validation executions and all 51 checkpoints. Inputs and initial
producer states match its linear CVaR counterpart, with algorithm as the sole
nested configuration difference and effective risk weight zero.

The [twelfth-chain audit](docs/colab_budget_chain_12_20261128.md) verifies
`log_snr_v4 / qr_dqn / seed 47`: 500 training episodes, all three fixed budget
points, 240 validation executions and all 51 checkpoints. All four seed-47
factor combinations share inputs and initial producer states, completing
verification of all twelve chains and 612 checkpoints. The learning runs
account for 6000 training episodes and 2880 validation executions.

The [shared-reference Colab handoff](docs/colab_budget_references_handoff_20261128.md)
is prepared and its launch guards were checked with a mocked evaluator.
The existing five-policy runner and scientific source remain unchanged.
The first user-reported reference invocation reached a saved-report comparison
error after the evaluator returned. A tuple/list JSON-comparison bug in the
external launcher was reproduced and corrected with a regression check;
scientific source and saved evidence remain unchanged. The original saved
report was retrieved without repeating evaluation. Its
[received-report audit](docs/colab_budget_references_verification_20261128.md)
verifies all 400 records, 80 static manifests, pairing with all twelve chains
and complete task drain. The report confirms that serialization, rather than
the physical run, caused the launcher rejection. All 9280 planned physical
executions are verified.

The [complete study analysis](docs/learning_budget_results_20261128.md) and
[all-row tables](docs/learning_budget_results_tables_20261128.md) now retain
all 144 learned model/budget/profile rows and 20 fixed-policy/profile rows.
The unchanged collector returned `complete`. No learned row at any declared
budget has lower mean episode cost or CVaR .9 than matched combined-cost
greedy. At budget 500, log-SNR QR-CVaR has mean cost 6.30â€“13.76% higher than
greedy across profiles; the linear counterpart is 18.55â€“26.35% higher.
These ranges describe three-seed profile averages, not confidence intervals.
Mean model CVaR also remains higher, and the CVaR-versus-neutral-QR effect is
profile-dependent. Both QR-CVaR representations use a smaller mean SV-workload
fraction than greedy. The study remains synthetic development evidence;
representation defaults, objective and method are unchanged. The next step
was the declared training-only diagnosis below. Main training and held-out
paper evaluation remain unstarted.

The [budget training-input reader](docs/budget_training_diagnostics.md) and
[executed diagnostic](docs/budget_training_diagnostic_results_20261128.md)
now verify the same final-training cohort across all twelve arms without
training, simulation, replay sampling or validation analytics. Linear SNR
still dominates input magnitude, but initially huge atom predictions have
become bounded at the final checkpoint; continuing numerical explosion is
not established as the cause of the greedy gap. Log-SNR controls initial
scale, while risk-driven action changes vary strongly by seed. Quantile
crossing and bootstrap residuals alone do not establish return calibration.
Archived producer source remains separately bound to the old checkpoints;
the new experiment-side reader has its own auditor fingerprint. Method,
physical models, objective and learner code remain unchanged.

The [declared logged-return reader](docs/logged_training_return_diagnostics.md)
and [executed twelve-arm comparison](docs/logged_training_return_results_20261128.md)
now reconstruct complete per-user behavior returns on those same task keys.
Every arm has 60 terminal and 279 nonterminal transitions; prefix and
discounted/ordinary ledgers reconcile. Final predictions track the logged
returns better than initialization, with remaining mean absolute discrepancies
of .486â€“.527 for linear and .394â€“.464 for log-SNR. Terminal predictions are
higher on average, but retrospective termination and historical exploration
prevent interpreting this as a proven boundary bug or current-policy
calibration. Only historically taken actions have observed returns. No
training, simulation, teacher, actor feature or method change was introduced.
Fourteen new tests and the prior twenty-five targeted checks passed.
The [causal information review](docs/causal_observation_review_20261128.md)
now verifies that the actor receives unassigned own backlog and stale
snapshots, without remote progress or future-arrival truth. It omits previously
dispatched own tasks awaiting results and absolute arrival-phase context;
missing phase alone does not prove a boundary bug or warrant an end-time
oracle. Eight executable witnesses plus 64 existing checks passed.

The [matched study design](docs/own_pending_context_development_design.md)
tests two causal summaries of the user's own already-issued requests against
an equal-width zero-context control. It preserves the linear base, independent
actors, individual costs, QR-CVaR and strong greedy.

The [opt-in implementation](docs/own_pending_context_implementation_20261128.md)
now tracks original work from local dispatch until an own final result is
received. It adds two matched input coordinates with distinct mode schemas,
while default v3/v4 signatures remain unchanged. No hidden remote progress,
future arrivals or simulation end-time enters the new client summary.
Fallback/deadline misses preserve outstanding requests; zero-output tasks
require a future acknowledgement model and are rejected by this candidate.
At that implementation milestone the full suite completed 635 tests: 634 passed and one Windows symbolic-link
check skipped. Twelve fixed-action comparisons also matched the prior
simulator's physical costs, transitions, ledgers, events and RNG states exactly.
The optional context has not been adopted or evaluated for performance.
The [candidate session integration](docs/own_pending_context_sessions_20261128.md)
now binds a separate protocol/purpose/source identity, validates full-drain
client proofs in episode reports and checkpoints, and supports exact
episode-boundary continuation on the same runtime. Its shared references
retain all five original policy rules. Evaluation occurs only at the final
500-episode budget; planning declares 6000 training, 960 learned validation
and 400 reference executions. Twenty-one new tests were added; the current
full suite completed 656 tests with 655 passes and one Windows symbolic-link
skip. Only planning and tiny software fixtures have run.
A fresh Colab bundle/handoff and result-collection checks come next.
Main training remains unstarted and the held-out split stays closed.

The package uses a `src` layout and will target Python 3.11 or newer.

Install the package with development dependencies and run the tests with:

```text
python -m pip install -e ".[dev]"
python -m pytest
```

The current tests also run with the Python standard library (PowerShell):

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Neural training requires the optional `learning` dependencies; without them,
the core tests run and the neural tests explicitly skip. For a full CPU setup,
see [`docs/neural_agents.md`](docs/neural_agents.md). In the configured local
virtual environment, run:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m experiments.run_learning_smoke --algorithm qr_dqn_cvar --episodes 4
.\.venv\Scripts\python.exe -m experiments.run_learning_audit --output-dir reports/learning-pilot-v3
```

Run a synthetic environment integration demonstration (not a paper benchmark):

```powershell
$env:PYTHONPATH = "src"
python -m experiments.run_environment_smoke --seed 7 --policy first_cached_server
python -m experiments.run_environment_smoke --seed 7 --policy mec
python -m experiments.run_baseline_smoke --seed 7 --policy-seed 17
python -m experiments.run_scenario_audit --profile nominal --cases 2
```

The JSON report includes configuration, seed, initial scenario, per-task
accounting, and timestamped events. Read the environment contract before
using this simulator for comparisons: completion depends on the explicit
single-cell service and energy-envelope assumptions.
The baseline smoke report also checks raw/discounted prefix and transition
accounting. Neither smoke entry point is a scientific performance benchmark.
The neural smoke runner likewise checks training/evaluation mechanics rather
than providing learning-performance or static-CVaR-optimality evidence.
The stochastic audit uses validation scenarios by default and keeps the test
split closed. Its small-sample risk/interval summaries are development
diagnostics, not paper-level evidence of improvement.
The multi-seed neural audit likewise keeps test closed and uses a tiny explicit
development budget; it does not establish convergence or risk reduction.
