# Experiments

This directory contains experiment entry points and versioned configurations.
Generated figures, checkpoints, and reports are intentionally ignored by Git.

Starting with the shared slack pilot, **Greedy** refers to
`greedy_lowest_compute_load` (Greedy Lowest Compute Load). It ranks cached
CPU service times including queue work and arriving task cycles. Keep
the same five fixed references as `run_shared_slack_pilot.REFERENCES`
for subsequent comparisons. Archived runs retain their own contracts.

`run_environment_smoke.py` is a synthetic integration demonstration with two
fixed rules (`mec` and `first_cached_server`). It prints a reproducibility
manifest and complete task ledgers as JSON. It is not a calibrated benchmark
or an algorithm-performance claim. Run it from the repository root with the
package installed, or set PowerShell's `$env:PYTHONPATH = "src"` first:

```text
python -m experiments.run_environment_smoke --seed 7 --policy first_cached_server
```

`run_baseline_smoke.py` runs AlwaysMEC, AlwaysV2V, UniformRandom, and the
supplementary MinimumEstimatedLatency rule on the same synthetic scenario.
It audits the learning adapter's raw and slot-discounted prefix/transition
decomposition and records explicit encoder configuration and independent seeds:

```text
python -m experiments.run_baseline_smoke --seed 7 --policy-seed 17 --gamma-per-slot 1
```

No learned policy or statistical performance claim is included. See
[`../docs/learning_interface.md`](../docs/learning_interface.md) for limitations
and the distinction between minimum latency and combined-cost control.

`run_learning_smoke.py` trains/evaluates an optional CPU neural agent and can
save/resume complete episode boundaries. It is also an integration audit, not
a calibrated benchmark. Install the `learning` dependencies first:

```text
python -m experiments.run_learning_smoke --algorithm qr_dqn_cvar --episodes 4
python -m experiments.run_learning_smoke --episodes 2 --checkpoint artifacts/learning/first.pt
python -m experiments.run_learning_smoke --episodes 2 --resume artifacts/learning/first.pt --checkpoint artifacts/learning/continued.pt
```

Choose `dqn`, `double_dqn`, `qr_dqn`, or `qr_dqn_cvar`. Reports distinguish
training updates from frozen greedy evaluation and preserve complete costs,
including pre-decision prefixes and variable drain. Separate seed labels in
this deterministic smoke scene are not independent stochastic evaluation
trials. See [`../docs/neural_agents.md`](../docs/neural_agents.md).

`run_scenario_audit.py` evaluates five analytical policies on shared stochastic
development scenarios from `configs/development_v2.json`. It has no neural
dependency. The default split is validation; test access is closed unless
explicitly enabled. No offered task or difficult episode is silently removed.

```text
python -m experiments.run_scenario_audit --profile nominal --cases 2
python -m experiments.run_scenario_audit --profile high_load --cases 2 --output reports/development-high-load-v1.json
```

Other profiles are `fast_servers` and `harsh_channel`. Outputs include scenario
manifests, paired seeds, full-drain metrics, episode-level cost risk, and paired
mean-cost bootstrap intervals. These uncalibrated small development samples
are not learned-policy, standards-compliance, or final paper evidence. See
[`../docs/development_protocol.md`](../docs/development_protocol.md).

`run_learning_audit.py` connects the stochastic plan to 4 neural algorithms x
2 agent seeds. The explicit `configs/learning_pilot_v3.json` fixes 4 nominal
training episodes, final-model-only selection, and 2 validation cases in each
profile. It never constructs/evaluates the test split. Install `learning` first:

```text
python -m experiments.run_learning_audit --output-dir reports/learning-pilot-v3
```

Choose an unused output directory; reports/checkpoints are never overwritten.
The report preserves per-model episode risk and separates conditional training
seed variation from scenario uncertainty. There is no pooled-policy CVaR,
best-seed selection, convergence claim, or sweep-resume driver. The core CPU
loop is shared with the old smoke runner in `learning_runtime.py`. See
[`../docs/learning_development_protocol.md`](../docs/learning_development_protocol.md)
for exact budgets, pairing, artifacts, and methodological limitations.

`comparison_policies.py` centralizes fixed-policy suite v3, including
`MinimumEstimatedCombinedCost`. It validates homogeneous static radio/kappa
constants and records matching environment weights. Raw/encoded observations
are version 3, retaining the deadline but removing manual label inputs. Shared
cost model 2 has exactly three terms and no independent deadline penalty;
misses/tardiness remain metrics. Old
v1/v2 learning configurations/checkpoints remain on disk but are rejected by the
current contract. See [`../docs/combined_cost_baseline.md`](../docs/combined_cost_baseline.md).

The canonical control contract is
[`../docs/objective_and_preferences.md`](../docs/objective_and_preferences.md).
QR-CVaR keeps lambda=.5; positive `sigmoid_beta=1` only controls the reported
MEC preference curve. Evaluation still chooses masked argmin J, never samples
from sigmoid values, and never transforms actual costs/TD targets with them.

`summarize_learning_audit.py` reads a completed v3 report without importing
Torch or running training. It writes per-model/per-profile cost risk, task
latency/energy/miss rates, episode-mean workload shares, and training-update
traces to a new directory, preserving input/source/protocol hashes:

```text
python -m experiments.summarize_learning_audit reports/learning-pilot-v3/report.json --output-dir reports/NEW-diagnostics
```

It rejects missing runs, incompatible contracts, mismatched paired scenes,
incomplete drain, and validation updates. Seeds are not pooled into a policy
CVaR; fixed-policy results are not duplicated across agent seeds. The complete
v3 pilot remains development training. Main training must run in Colab, and
Amir must be notified before that milestone starts. See
[`../docs/learning_diagnostics.md`](../docs/learning_diagnostics.md).

`run_action_audit.py` performs offline action comparisons on a declared prefix
of unchanged greedy validation trajectories. Each branch changes one user's
action, fixes other users' simultaneous actions, and then fully drains with
greedy continuation. It preserves cloned state/RNGs and records owner versus
global cost differences. There is no neural dependency, training or test option:

```text
python -m experiments.run_action_audit --profiles nominal high_load --cases 2 --decisions-per-episode 8 --output reports/NEW-action-audit/report.json
```

Ex-post minima use hidden future trajectories for offline diagnosis. They are
not deployable decisions, expected Q values, CVaR estimates, or improvement
bounds. Gains at different forks cannot be added. See
[`../docs/greedy_improvement_plan.md`](../docs/greedy_improvement_plan.md).

`run_team_return_audit.py` verifies an opt-in cooperative-return data interface
while keeping decisions independent in each User Vehicle. Five fixed policies
run through matched individual/team interfaces with identical local inputs,
actions and physics; global ledger costs are counted once, while per-user
team-return intervals may overlap and are never summed as episode cost:

```text
python -m experiments.run_team_return_audit --output reports/NEW-team-return-audit/report.json
```

This interface audit has no neural training, controller at MEC, extra actor
input or test option. Team records have a distinct type/scope and are rejected
by legacy replay; see [`../docs/team_returns.md`](../docs/team_returns.md).

The neural smoke runner now has an explicit `--return-scope team` path:

```text
python -m experiments.run_learning_smoke --return-scope team --algorithm qr_dqn_cvar --episodes 4 --checkpoint artifacts/team/NEW-first.pt
python -m experiments.run_learning_smoke --return-scope team --episodes 2 --resume artifacts/team/NEW-first.pt --checkpoint artifacts/team/NEW-continued.pt
```

The default remains `individual`; the stochastic learning v3 JSON/protocol
remains individual-return only. Team smoke run kind v1/report schema 3 binds
the return contract, source/configuration and seeds, uses team replay schema 1
and checkpoint schema 3, and rejects individual checkpoints/replay. Resume is
only at complete episode boundaries with the exact PyTorch/source/protocol.
The inherited DQN/QR loss, mask/risk/argmin and local actor input are unchanged.
Reports use unique physical team accounting, not summed overlapping replay
costs. This is a bounded mechanics check, not main training or evidence of
beating greedy. See [`../docs/team_learning_validation_20261120.md`](../docs/team_learning_validation_20261120.md).

`run_return_scope_audit.py` implements the explicit paired stochastic return-
scope protocol in `configs/return_scope_pilot_v1.json`: QR/QR-CVaR x individual/
team returns x seeds11/29, with 20 shared nominal training scenes and four
validation cases per known profile. All controls/hyperparameters are shared;
the current v3 learning JSON remains unchanged. Run with a new output directory:

```text
python -m experiments.run_return_scope_audit --output-dir reports/NEW-return-scope-pilot
```

Checkpoints are saved before frozen greedy validation. Complete model-state
guards, pristine scene pairing, exact offered-task/update budgets and exclusive
outputs are enforced. Fixed policies run once per validation scene, not per
scope/seed. `report.json` includes analytical baselines; `summary.md` compares
per-model risk and paired scope differences. No seed pooling, significance,
test access, adaptive stopping or sweep resume is implemented. This remains
bounded synthetic development, not main Colab training. See
[`../docs/return_scope_development.md`](../docs/return_scope_development.md).

`run_behavior_warmup_audit.py` adds a separately named optional training-
behavior ablation. Its `greedy_warmup` arm uses ordinary causal cached greedy
actions only during the first two of the same 20 training episodes, followed
by ordinary learned epsilon behavior. The standard arm remains unchanged.
QR/CVaR losses/targets, actual costs, masks and learned evaluation stay the same:

```text
python -m experiments.run_behavior_warmup_audit --output-dir reports/NEW-behavior-warmup-pilot
```

Both variants receive identical total task/update budgets and initial weight
streams; no extra teacher episodes or offline updates are added. Teacher
parameters, action source, scheduled-but-unused epsilon and the phase clock
are recorded. Runtime rejects teachers at evaluation. The new protocol/loader
binds behavior variant and checkpoint phase; existing configurations/checkpoints
and default collection remain supported. This experiment does not implicitly
adopt a new final paper method. See
[`../docs/behavior_warmup_development.md`](../docs/behavior_warmup_development.md).

`runtime_preflight.py` checks compatible installed package metadata without
importing learning libraries or starting training. `run_resumable_development.py`
advances one standard-behavior model under an existing fixed development plan:

```text
python -m experiments.runtime_preflight --require-learning
python -m experiments.run_resumable_development --output-dir reports/NEW-session --max-additional-episodes 1
python -m experiments.run_resumable_development --output-dir reports/NEW-session --resume --max-additional-episodes 1
```

Each complete episode has an immutable report/checkpoint/commit; final validation
is frozen and published only after the fixed training budget. Source, expanded
protocols, encoder, scope, seed and exact CPU runtime must match on resume.
Interrupted final writes fail closed; explicit verified-prefix recovery copies
to a fresh directory and preserves original evidence. This path has no teacher,
held-out test, automatic best-model selection or main-training launcher. See
[`../docs/colab_development.md`](../docs/colab_development.md) and the opt-in Colab
notebook. The paper's main protocol is still pending.

`run_training_input_audit.py` inspects a previously saved session's retained
training replay, feature magnitudes, first-layer input contributions and
initial/final cost predictions/targets on the same fixed replay cohort:

```text
python -m experiments.run_training_input_audit --session-dir reports/RECEIVED/session --output reports/NEW-training-input-audit/report.json
```

It validates checkpoint/journal identities, preserves all learner and RNG state,
and excludes validation outcomes from analysis. No new training, sampling,
feature transformation or scale fitting is performed. Archived training
provenance and auditor provenance remain separate. See
[`../docs/training_input_diagnostics.md`](../docs/training_input_diagnostics.md).

`run_snr_representation_audit.py` compares the unchanged linear schema-3
encoder with opt-in normalized-log1p schema 4 under an explicit shared plan:

```text
python -m experiments.run_snr_representation_audit --output-dir reports/NEW-snr-representation-pilot
```

Both QR and QR-CVaR are retrained from paired initial weights, with the same
scenes, task/update budgets and frozen final-model validation. The existing
greedy and other fixed policies remain unchanged. The new outer protocol
records actual per-run encoders separately from the nested learning-v3 budget
template. No fitted statistics, teacher, main training or held-out evaluation
is added. See [`../docs/snr_representation_development.md`](../docs/snr_representation_development.md).

`learning_budget_protocol.py` declares a separate development study in
`configs/learning_budget_v1.json`, bound to expanded synthetic traces in
`configs/development_budget_v1.json`. Two SNR representations x QR/QR-CVaR x
seeds 11/29/47 create 12 continuing chains, each evaluated after 20, 100 and
500 training episodes on the same 20 validation cases in each of four profiles.
The legacy encoder remains the default elsewhere; both representation arms
remain required here. Inspect the plan without constructing trajectories or
a learner:

```text
python -m experiments.run_learning_budget_session --plan
```

`run_learning_budget_session.py` advances only one selected chain, normally in
chunks of at most ten complete training episodes:

```text
python -m experiments.run_learning_budget_session --variant log_snr_v4 --algorithm qr_dqn_cvar --agent-seed 11 --output-dir reports/NEW-budget-study/log_snr_v4/qr_dqn_cvar/seed-11 --max-additional-episodes 10
python -m experiments.run_learning_budget_session --variant log_snr_v4 --algorithm qr_dqn_cvar --agent-seed 11 --output-dir reports/NEW-budget-study/log_snr_v4/qr_dqn_cvar/seed-11 --resume --max-additional-episodes 10
```

The cap counts training episodes only: a call reaching a budget point also
runs its complete 80-episode frozen validation cohort. Source/runtime/protocol,
encoder and model identities are strict resume inputs. Interrupted unpublished
chunks repeat the same scene seeds from the last committed checkpoint; no
scene is skipped or rerolled. Existing journals are never overwritten.

`learning_budget_results.py` runs the five unchanged shared references once
and separately collects a complete grid without learning or scene generation:

```text
python -m experiments.learning_budget_results --study-dir reports/NEW-budget-study --references
python -m experiments.learning_budget_results --study-dir reports/NEW-budget-study --output reports/NEW-budget-study/summary.json
```

Incomplete grids produce progress only. All budgets are predeclared; there is
no validation-driven stopping, extension, best-checkpoint/seed selection or
pooled-policy CVaR. The full plan counts 6000 training, 2880 learned validation
and 400 fixed-policy episodes, 9280 total; the larger study has not been run
during preparation. Its manual one-chain
[`Colab notebook`](../notebooks/colab_learning_budget.ipynb) keeps all action
gates false. Commit/push the verified milestone with Amir's authorization
before obtaining a pinned source ZIP for Colab. This remains synthetic
development; main training, calibration and held-out evaluation are later work.
See [`../docs/learning_budget_development.md`](../docs/learning_budget_development.md).
The local planning and fixture-test record is
[`../docs/learning_budget_preparation_20261121.md`](../docs/learning_budget_preparation_20261121.md).
The received `log_snr_v4` and `linear_v3` QR-CVaR/seed-11 chains each completed
500 training episodes and all 240 declared validation executions. Their
[first-chain verification](../docs/colab_budget_chain_1_20261122.md) and
[linear-chain/input-pairing verification](../docs/colab_budget_chain_2_20261122.md)
preserve archive/source/session identities and confirm all 102 checkpoints.
The 500 training inputs, fixed validation cohort and initial states match.
The [linear risk-neutral QR/seed-11 control](../docs/colab_budget_chain_3_20261122.md)
also passed archive/history/all-51-checkpoint checks at the same budgets, with
effective risk weight zero and inputs/initial states paired to the linear
CVaR chain. Its [matched log-SNR QR control](../docs/colab_budget_chain_4_20261122.md)
also passed all checks, including exact recorded runtime identity after fresh
setup. All four seed-11 combinations and 204 checkpoints are verified, with
matched initial states and inputs across the factor grid. Progress records
are combined after separate checks, retaining null performance curves and
comparisons for the incomplete grid. The third chain's browser disconnection and complete
output on reconnect were reported without rerunning the training cell;
preserved journal integrity does not establish runtime interruption or recovery.
The [log-SNR QR-CVaR/seed-29 audit](../docs/colab_budget_chain_5_20261122.md)
also passed all archive, history and 51-checkpoint checks. Only the learner
seed differs from the matched seed-11 contract: exogenous inputs are shared,
while initial weights and replay RNG differ. A failed
auxiliary cross-runtime bitwise-initialization assumption was diagnosed and
preserved: first-layer differences reach `7.45e-9`, with later layers exact.
Archive tensor fingerprints and exact producer-runtime guards were unchanged;
no training rerun or partial-grid performance comparison was performed.
The [linear QR-CVaR/seed-29 audit](../docs/colab_budget_chain_6_20261122.md)
also passed all archive/history/51-checkpoint checks. Initial producer states
and inputs exactly match the log-SNR counterpart, without a Windows-reference
initialization comparison.

The [seventh-chain audit](../docs/colab_budget_chain_7_20261128.md) verifies
`linear_v3 / qr_dqn / seed 29`: 500 training episodes, all three budget points,
240 validation executions, 104206 training slots, 8930 transitions and 8899
updates. Its archive, recorded history and all 51 checkpoints passed checks.
Inputs and initial producer states match the linear CVaR/seed-29 chain;
only algorithm differs in the nested configuration. Effective risk weight
is zero for this QR control. The final verified
checkpoint is `steps/000052/agent.pt`, with model fingerprint
`0d610b07d24d89db44171c75c4a12ae9b0803164e937a7d68b37765df9ddddb4`.

The [eighth-chain audit](../docs/colab_budget_chain_8_20261128.md) verifies
`log_snr_v4 / qr_dqn / seed 29`: 500 training episodes, the fixed 20/100/500
budget points, 240 validation executions, 103623 training slots, 8930
transitions and 8899 updates. Archive, recorded history and all 51 checkpoints
passed checks. Its final verified checkpoint is `steps/000052/agent.pt`,
with model fingerprint
`fa10b23373c42c22a122d3be40ec15096ee14f3893d2b44b8de6c9f68228378e`.
The four seed-29 factor combinations share exogenous inputs and initial
producer network/optimizer/replay/RNG states; full contracts differ only by
the declared representation/algorithm factors. Effective risk weight is
zero for this QR control. This completed verification of all four factor
combinations at seeds 11 and 29.

The [ninth-chain audit](../docs/colab_budget_chain_9_20261128.md) verifies
`log_snr_v4 / qr_dqn_cvar / seed 47`: 500 training episodes, the fixed
20/100/500 budget points, 240 validation executions, 103341 training slots,
8930 transitions and 8899 updates. Archive, recorded history and all 51
checkpoints passed checks. Its final verified checkpoint is
`steps/000052/agent.pt`, with model fingerprint
`e2badfc2fc26d75a1180bd8b8ec13d36acc473c35c8b3dc1c3fa72d8febdfdc6`.
Full contracts differ from the matched seed-11 and seed-29 CVaR controls only
by learner seed. Exogenous inputs match; initial weights and replay RNG
differ. Effective risk weight remains .5.

The [tenth-chain audit](../docs/colab_budget_chain_10_20261128.md) verifies
`linear_v3 / qr_dqn_cvar / seed 47`: 500 training episodes, the fixed
20/100/500 budget points, 240 validation executions, 104128 training slots,
8930 transitions and 8899 updates. Archive, recorded history and all 51
checkpoints passed checks. Its final verified checkpoint is
`steps/000052/agent.pt`, with model fingerprint
`e7c33dbd1bdb5506b7cce1707431b383b290d3669adf428917b342162aa7840d`.
Inputs and initial producer network/optimizer/replay/RNG states exactly match
the log-SNR CVaR/seed-47 chain; full contracts differ only in the three
representation fields. Against the matched linear CVaR seed-11 and seed-29
controls, only learner seed differs in the contract and inputs are shared.

The [eleventh-chain audit](../docs/colab_budget_chain_11_20261128.md) verifies
`linear_v3 / qr_dqn / seed 47`: 500 training episodes, the fixed 20/100/500
budget points, 240 validation executions, 104170 training slots, 8930
transitions and 8899 updates. Archive, recorded history and all 51 checkpoints
passed checks. Its final verified checkpoint is `steps/000052/agent.pt`,
with model fingerprint
`db76dc634faabea59887d79422a6663946d606c8c84236773b0a38797025c9d6`.
Inputs and initial producer states match the linear CVaR/seed-47 counterpart;
only algorithm differs in the nested configuration, with effective risk
weight zero for this QR control. Against the matched neutral seed-11 and
seed-29 contracts, only learner seed differs and inputs are shared.

The [twelfth-chain audit](../docs/colab_budget_chain_12_20261128.md) verifies
`log_snr_v4 / qr_dqn / seed 47`: 500 training episodes, the fixed 20/100/500
budget points, 240 validation executions, 103497 training slots, 8930
transitions and 8899 updates. Archive, recorded history and all 51 checkpoints
passed checks. Its final verified checkpoint is `steps/000052/agent.pt`,
with model fingerprint
`e232f2c32b120883e79c65bf0c484b72189e5795a4ed8c7c891ba1974e990c9d`.
The four seed-47 factor combinations share exogenous inputs and initial
producer network/optimizer/replay/RNG states; contracts differ only by the
declared representation/algorithm factors. Effective risk weight is zero
for this QR control. All twelve chains and 612 checkpoints are verified,
covering 6000 training episodes and 2880 validation executions. At that
milestone the merged progress status was `awaiting_references`.

The [shared-reference handoff](../docs/colab_budget_references_handoff_20261128.md)
prepares one explicit Colab invocation of the unchanged five-policy reference
runner. An external launcher verifies exact source/runtime/protocol identity,
Drive readiness and the twelve chain-contract identities before creating a
fresh `references` directory. Guard and saved-byte checks used a mocked
evaluator only: zero real evaluation episodes or training updates ran.
The first reported Colab invocation reached an erroneous post-save comparison:
the launcher compared JSON lists with the in-memory tuple-bearing protocol.
This was reproduced using the actual protocol and fixed with exact serializer
byte comparison. A regression fixture checks real protocol tuples, the eleven
pre-execution guards and rejection of altered saved bytes. No scientific
source, greedy policy, objective or runtime identity changed. The already
saved report was retrieved without repeating evaluation. No real episodes
ran locally during the diagnosis, correction or received-report audit.

The [fixed-reference verification](../docs/colab_budget_references_verification_20261128.md)
passed all 400 records, 80 static manifests and cohort pairings with all
twelve chains and 2880 learned validation executions. Recorded costs and
task accounting reconcile; all 12745 offered reference task instances
eventually completed. The received bytes also confirm the original
tuple/list comparison diagnosis. All 9280 planned physical executions are
verified, with 612 learning checkpoints. At that milestone the merged
progress was `executions_verified_awaiting_analysis`.

The [complete-grid analysis](../docs/learning_budget_results_20261128.md)
now records the unchanged collector's `complete` status, all 144 learned
model/budget/profile rows, all 20 fixed-policy/profile rows, and representation
comparisons at 20/100/500. The [full tables](../docs/learning_budget_results_tables_20261128.md)
retain every seed and budget. Raw-record checks independently verify means,
upper-two CVaRs, task-weighted metrics and paired greedy cost differences.
There are zero mean-cost and zero CVaR wins over combined-cost greedy in all
144 learned rows, including all 48 final-budget rows. Across-seed averages
keep individual model CVaRs separate; no policy/seed tail pooling or
significance claim is made.

At 500 episodes, linear QR-CVaR mean cost is 18.55â€“26.35% above greedy across
profiles, and log-SNR QR-CVaR is 6.30â€“13.76% above. Corresponding mean-of-model
CVaR gaps are 19.60â€“30.64% and 10.71â€“15.51%. These are profile ranges of three
seed averages, not confidence intervals. Log-SNR improves the QR-CVaR
representation comparison in those averages, but is not adopted as a new
default. QR-CVaR-versus-neutral-QR effects vary by profile and seed. Lower
mobile energy and some latency gains coexist with higher cost and lower SV
workload than greedy. No new physical evaluation, model training, checkpoint
loading or held-out access occurred during collection or analysis. Scientific
source, weights, budgets, greedy and method remain unchanged. The next step
was the predeclared training-only checkpoint diagnosis below; main training
and paper evaluation await calibration and a frozen paper protocol.

`run_budget_training_input_audit.py` adds the separate budget-journal adapter
described in [the fixed diagnostic specification](../docs/budget_training_diagnostics.md).
It validates chunk/budget/encoder/individual-return identities, reconstructs
wrapped replay chronology, requires every task in the last twenty complete
training episodes, and compares initialization/final models on that same
cohort. Numerical analytics exclude validation outcomes; integrity scans
still read and hash all committed files. It does not resume a learner.

The [executed twelve-chain check](../docs/budget_training_diagnostic_results_20261128.md)
selected exactly 339 episode/user/task keys from training indices 480â€“499 in
every arm. All weights, targets, optimizer/replay/exploration state and global
RNG/settings stayed unchanged. Real audit calls to acting, sampling,
backward/optimizer steps, simulation and scenario generation were blocked.
All 25 targeted tests passed, including new hand-calculated ranking/crossing/
residual formulas, ring chronology, scope/completeness rejection and
validation-value isolation. Small synthetic training fixtures belong to unit
tests only; the real diagnostic generated no new trajectories or updates.

Linear inputs retain extreme SNR mass, but final valid-action atom maxima
are 2.347â€“2.651, versus initial maxima about 164145â€“188265. Log-SNR initial
and final maxima remain of order one. CVaR ranking effects differ greatly
by seed, and more crossings in log-SNR do not establish worse calibration.
Each chain has 8899 recorded updates and 177 target refreshes. The audit
does not identify a unique cause of the greedy gap or alter the completed
performance result. Producer source/runtime are retained separately from
the new auditor provenance; exact checkpoint/resume guards are unchanged.
The subsequent logged training-return diagnostic is recorded below.

`run_logged_training_return_audit.py` is a separate read-only reader of those
same twelve journals. The [fixed specification](../docs/logged_training_return_diagnostics.md)
requires all 339 task keys from complete training episodes 480â€“499, matches
historical action/epsilon clocks, verifies exact owner-chain continuity and
terminal boundaries, and reconciles all ordinary/discounted/prefix ledgers.
It reconstructs individual logged returns using the actual decision-gap
discount. Initial/final networks score only historically taken actions.
Ordinary mean pinball, mean discrepancies and strict/inclusive quantile
coverage retain original quantile indices and exact ties. No current-policy,
counterfactual action-value or held-out calibration claim follows.

The [executed results](../docs/logged_training_return_results_20261128.md)
retain every arm and full diagnostics. All 60 owner chains per arm passed;
60 terminal and 279 nonterminal observations enter the fixed strata. Final
predictions agree more closely with historical returns than initialization,
but final absolute discrepancies remain .486â€“.527 for linear and .394â€“.464
for log-SNR. The positive terminal mean discrepancy is a prediction/
observability question, not proof of faulty terminal bootstrapping. Historical
epsilon is .05; present choices match 170â€“289 of 339 recorded decisions.
Changing validation outcomes in a correctly rehashed test fixture leaves
returns and prediction analytics unchanged.

Fourteen new tests passed alongside the prior twenty-five targeted checks.
Real acting, sampling, backward/optimizer operations, simulator steps and
scenario generation were blocked. Source journals, all learner states and
global RNG/settings stayed unchanged. Producer source/runtime are separately
bound from auditor provenance. The ignored pre-forward declaration, full
reports, execution controls, independent numerical verification and hashes
are retained under `reports/logged-training-return-diagnostics-v1-20261128/`.

For another independently declared read-only audit, select a fresh output
outside the evidence collection; this does not resume or train the models:

```text
python -m experiments.run_logged_training_return_audit --study-dir reports/READ-ONLY-COLLECTION --output-dir reports/NEW-LOGGED-RETURN-AUDIT --cohort-episodes 20 --expected-archive-source-sha256 2abe684318cd33323bb2e94a5db41a2bef7e974028fc56355a607b8bde8a50a6 --expected-cohort-sha256 4aed54b18ef631861008a7a34f0edf7d745dbc8bc75ae4228ecd3785b5c06738
```

The subsequent [causal observation review](../docs/causal_observation_review_20261128.md)
traces raw/snapshot/vector/transition information and adds eight executable
witnesses. Time-shifted valid histories can have identical neural values but
different remaining arrival-phase time; future random arrivals remain hidden.
The waiting-task summary excludes already dispatched own tasks, even though
their costs enter individual returns. True remote work and MEC load are not
substituted for cached information. Snapshot ages evolve without a resource
refresh; query fields at eligible decisions are CACHE_VALID/zero remaining
time. All 72 targeted encoder/adapter/environment tests passed. No scientific
Python source, configuration, checkpoint or research execution changed.

The [matched development design](../docs/own_pending_context_development_design.md)
specifies one opt-in factor: count and original requested work of own issued
tasks still awaiting results, reconstructed from local admissions/result
receipts. It has not been trained or adopted. The default linear encoder
stays fixed, with two appended coordinates versus two zero coordinates in
equal-width candidate controls. Neutral QR and QR-CVaR receive the same
treatment; all twelve future chains must be initialized/trained afresh.
The proposed final-only budget is 6000 training, 960 learned validation and
400 unchanged fixed-policy episodes, not an extension of the completed study.
Primary nominal mean-cost differences, tail guards and all-seed/profile
reporting are fixed in the design; no claim over greedy is presumed.

The [optional client-history implementation](../docs/own_pending_context_implementation_20261128.md)
now provides a functional owner ledger, typed final-result receipts, matched
linear-base encoders (schema 5 zero / 6 own context), and an individual-return
decision adapter. It consumes only received request inputs, accepted local
dispatches and filtered own result downloads. No remote task/progress table,
global event stream or horizon is read to construct context. Both modes reject
zero-output tasks rather than assume a free unmodeled acknowledgement.

Replay rejects wrong-mode/legacy mixtures; checkpoint signatures retain mode
and context semantics while legacy formats remain intact. Team-return agents
and transitions reject the candidate family. Episode-boundary metadata requires
full drain/empty outstanding history; same-mode agent checkpoint next-update
continuation was verified. The full candidate resumable experiment driver is
not implemented yet and generic agent saves alone do not certify full drain.

Thirty new tests and the full repository suite passed: 634 passes, one existing
Windows symbolic-link skip out of 635 tests. Twelve fixed-action witnesses
against the previous simulator also preserve all physical costs, transitions,
events, entity and named-RNG states exactly, including fading and fallback.
These are mechanical unit/regression checks, not a candidate performance run.
No new candidate configuration, study execution or Colab bundle was launched.

The [candidate protocol/session integration](../docs/own_pending_context_sessions_20261128.md)
is now implemented in `own_context_protocol.py` and
`run_own_context_session.py`, with `configs/own_context_v1.json`. It preserves
the common learning/physical controls, uses distinct own-context contract
keys/purpose and enforces final-only validation at 500 episodes. Each chunk
ends at complete episodes; report and checkpoint client proofs certify full
drain and the correct context mode. Resume checks the whole journal and
loaded checkpoint metadata before new episode work. Failure recovery uses
the same fresh-directory verified-prefix mechanism as budget-v1.

Private engine hooks share journal/checkpoint and fixed-policy mechanics;
legacy public APIs and report contracts retain their original meaning.
The new references use the own-context adapter while keeping all five
original raw-policy rules/resources/query costs unchanged. Saved JSON
bytes, policy assumptions, static manifests and full episode accounting
are covered by regression fixtures. Candidate code has no held-out option,
teacher behavior or validation-driven checkpoint selection.

Print the fixed plan without creating a learner, trajectory or directory:

```text
python -m experiments.run_own_context_session --plan
```

Actual session/reference execution requires the separate explicit
`--run-session` or `--references` mode and a fresh output directory. The
planned 7360 physical episodes have not run; only tiny software fixtures
exercised training/resume/references. No fresh Colab bundle or notebook has
been launched by this milestone. Twenty-one new tests were added and the
full suite at that milestone completed 656 tests: 655 passes and one existing Windows
symbolic-link skip. Next is a fresh source/runtime-pinned
Colab development handoff and result receiving/collection checks.
Independent actors, information-only MEC, individual returns, current objective,
default encoder, QR-CVaR and physical models remain preserved. Main training
and held-out evaluation stay closed; announce the main Colab milestone before
starting it.

`deadline_energy_metrics.py` derives the supplementary total modeled UV+SV
energy per task whose result arrives by deadline, using saved full-drain
terminal metrics. Query, interrupted-attempt, fallback and late-task energy
remain in the numerator. Zero on-time denominators are null with explicit
counts/status; no episode or seed is removed. Within a model/budget/profile,
the ratio is sum energy / sum on-time results, not mean episode ratios.

`report_deadline_energy.py` verifies the entire historical learning-budget
grid and shared fixed references before publishing a separate read-only
analysis. It keeps all model/seed/budget/profile rows, paired greedy energy
gaps, per-episode records and separate across-seed statistics. Reports show
deadline compliance, mean final-MEC workload share and direct-MEC/fallback
task fractions together. Output must be fresh and outside the input grid:

```text
python -m experiments.report_deadline_energy --study-dir PATH_TO_COMPLETE_BUDGET_GRID --output-dir reports/NEW-deadline-energy
```

No producer/session/physical-model/objective/primary-criterion code or JSON
protocol is changed. Original source/runtime identities remain recorded
separately from the auditor. Incomplete grids fail without partial comparison;
the CLI never trains, resumes, constructs test scenarios or deserializes
checkpoints. The generic metric functions support future own-context
collection using its existing terminal records; the new Colab handoff remains
pending. See the
[definition and aggregation contract](../docs/deadline_energy_metric.md) and
[complete historical supplementary results](../docs/deadline_energy_results_20261130.md).
All 112 targeted tests passed, including fifteen new metric/report tests.

The [own-context receiving/collection milestone](../docs/own_context_results_20261130.md)
now implements `own_context_artifacts.py` and `own_context_results.py`.
Export/receipt preserves original session/reference bytes and source/runtime
identity, with SHA256 inventories, bounded portable ZIP validation and fresh
destinations. The collector checks every available journal hash, complete
drain, client proofs, owner accounting, training/validation pairing and the
whole source/runtime/protocol/seed contract without loading tensors or running
episodes. Missing/partial chains produce progress only; a learned grid without
fixed references is explicitly awaiting them, with no claimed greedy gap.

```text
python -m experiments.own_context_artifacts export --directory PATH_TO_CHAIN --archive PATH_TO_NEW_SESSION_ZIP
python -m experiments.own_context_artifacts receive --archive PATH_TO_ZIP --directory PATH_TO_FRESH_RECEIVED_DIRECTORY --expected-archive-sha256 EXPORTED_ARCHIVE_SHA256 --expected-source-sha256 PRODUCER_SOURCE_SHA256
python -m experiments.own_context_results --study-dir PATH_TO_OWN_CONTEXT_STUDY --output reports/NEW-own-context-summary.json --expected-source-sha256 PRODUCER_SOURCE_SHA256
```

Final reporting retains all arms, algorithms, seeds and profiles. It includes
per-model cost risks, paired own-minus-zero episode/seed differences, unchanged
primary mean-cost/tail controls, shared fixed-policy results, and supplementary
full vehicle energy per on-time result beside deadline compliance and MEC
workload. Null energy denominators stay visible. No seed/profile tails are
pooled and no automatic adoption, early stopping or superiority decision is
made. Twenty-one new tests cover the small complete grid and exact artifact
round trips; the final full suite completed 692 tests with 691 passes and one
existing Windows symbolic-link skip. The 7360-episode research study has not run; the fresh Colab bundle
and user-run development check are the next milestone. Main training stays
unstarted and must be announced to Amir before execution.

The [fresh own-context Colab handoff](../docs/own_context_colab_handoff_20261130.md)
is prepared in `notebooks/colab_own_context.ipynb`, with separately hashed
`notebooks/own_context_colab.py`, a local archive builder and Persian guide.
It pins producer commit `bc5c7ff`, source
`4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd`.
All action flags are off; ZIP and helper checksums precede imports, metadata
preflight/planning and any explicitly mounted Drive action.

The separate one-model runtime check has four fresh training episodes and
one frozen validation case per profile (eight physical episodes), with one
training episode per invocation by default. Its output/protocol/model stay
separate from the study. Study/reference gates verify its complete recorded
proof and positive updates. No small-check checkpoint or replay initializes
the study. Full study controls, references, exports and collection use the
existing producer APIs; main training and held-out access remain closed.

```text
python -m notebooks.prepare_own_context_colab --output-dir reports/NEW-own-context-handoff
```

The builder reads an immutable local commit and fills transfer digests in its
notebook copy. It neither trains nor publishes. Fourteen new tests and all 77
targeted checks passed, including fresh-process bootstrap and negative transfer
gates. Producer Python, protocol JSON and earlier notebooks are unchanged.
Next: receive Amir's Colab preflight/plan, then review the small run and archive
before launching the development grid. See the
[Persian guide](../notebooks/own_context_colab_guide_fa.md).

The [received own-context Colab runtime check](../docs/own_context_colab_smoke_verification_20261201.md)
has now passed archive/receipt, journal, scientific-contract and all-five-
checkpoint checks. Its separate four-episode training sequence preserved the
first saved prefix and completed with 839 training slots, 75 transitions and
44 updates; all four final validation profiles completed with frozen progress.
The existing energy-per-on-time-result, deadline and MEC metrics are available
in every validation record. Receipt copies, checkpoint audits and hashes are
retained under ignored `reports/colab-own-context-smoke-bc5c7ff-20261201/`.

This was one small runtime check, with no greedy comparison, convergence or
paper-superiority claim. No new episode or optimizer update was run locally;
producer identities, scientific Python and protocol JSON are unchanged. The
12-chain study/400 shared references remain unstarted, with fresh study
models planned after recording this milestone. Exact source/runtime resume
guards remain in force; Windows inspection is not Linux training resume.
Provide Amir precise new-cell placement for subsequent Colab controls.

The first [own-context development chain](../docs/own_context_chain_1_20261201.md),
`own_issued_context / qr_dqn_cvar / seed 11`, is now received and verified at
500 training episodes and 80 final validation cases. Its 51 checkpoints and
52 journal generations match the source/runtime/protocol, fresh initialization
and reported 10/100/final progress. It recorded 104023 slots, 8930 transitions,
8899 updates and 177 target refreshes. All four 20-case validation cohorts are
complete and frozen; energy/deadline/MEC fields are retained for final reporting.

Evidence remains under ignored
`reports/colab-own-context-chain-1-bc5c7ff-20261201/`. The whole-grid collector
reports one complete chain and eleven missing, with no model/seed/primary
comparison tables and no shared references. No new episode or update was run
locally and no scientific source/protocol changed. Keep all remaining chains
and 400 new references in scope; do not infer a greedy win or select/extend
this chain from its outcomes. Main training and held-out evaluation stay closed.

The [second own-context development chain](../docs/own_context_chain_2_20261201.md),
`zero_context / qr_dqn_cvar / seed 11`, also passed receipt/journal and all-51-
checkpoint checks at 500 training/80 validation episodes. It recorded 103812
slots, 8930 transitions, 8899 updates and 177 target refreshes. Source/runtime,
shared controls, equal initial learner states and all 500 training plus 80
validation scene/seed pairs match chain 1. Its schema-5 context coordinates
are zero throughout retained replay, with equal 98-coordinate input width.

Evidence remains under ignored
`reports/colab-own-context-chain-2-bc5c7ff-20261201/`. A read-only hard-linked
collection view verifies two complete chains and ten missing, with no partial
performance/seed/primary table or references. Both payloads' bytes remain
unchanged; never train into or mutate that view. In total 102 checkpoints are
verified. No new episode or optimizer update was run locally and no scientific
Python/protocol changed. Keep the remaining ten chains and 400 new references
in scope before complete-grid comparison; main training/test access stay closed.

The [third own-context development chain](../docs/own_context_chain_3_20261201.md),
`zero_context / qr_dqn / seed 11`, passed receipt/journal and all-51-checkpoint
checks at 500 training/80 validation episodes: 104141 slots, 8930 transitions,
8899 updates and 177 target refreshes. The QR control's effective risk weight
is zero while the stored shared weight remains .5. Compared with chain 2,
only the declared algorithm/configuration field changes; input schema 5,
98-coordinate width, network, optimizer, seeds and all other controls match.
All three models' initial training states and 500 training/80 validation
scene/seed pairs match. Context coordinates remain zero throughout its replay.

Evidence remains under ignored
`reports/colab-own-context-chain-3-bc5c7ff-20261201/`. Its read-only collection
view reports three complete chains and nine missing, with no partial
performance/seed/primary table or references. In total 153 checkpoints are
verified. No new episode/update was run locally and no scientific source or
protocol changed. Keep all remaining chains and 400 shared references in scope;
main training and held-out access remain closed.

The [fourth own-context development chain](../docs/own_context_chain_4_20261201.md),
`own_issued_context / qr_dqn / seed 11`, passed receipt/journal and all-51-
checkpoint checks at 500 training/80 validation episodes: 104153 slots, 8930
transitions, 8899 updates and 177 target refreshes. It completes the two-mode/
two-algorithm seed-11 block. All four initial training states and all 500
training/80 validation scene/seed pairs match; only declared context/risk
factor fields differ. Neutral QR keeps effective risk weight zero and the
stored common weight .5, with unchanged cost/reward/primary controls.

Evidence remains under ignored
`reports/colab-own-context-chain-4-bc5c7ff-20261201/`. Its read-only collection
view reports four complete chains and eight missing, with no partial
performance/seed/primary table or references. In total 204 unique checkpoints
are verified. No new episode/update was run locally and no scientific source
or protocol changed. Keep seeds 29/47 and all 400 shared references in scope;
main training and held-out access remain closed.


The [fifth own-context development chain](../docs/own_context_chain_5_20261201.md),
`own_issued_context / qr_dqn_cvar / seed 29`, passed receipt, journal and all
51 checkpoint checks at 500 training / 80 final validation episodes. Its
8930 transitions, 8899 updates and 177 target refreshes match the journal.
Fresh seed-29 weights and RNG differ from seed 11, while all 500 training
and 80 validation exogenous inputs pair with each preceding chain. A local
Windows initialization reconstruction differed in first-layer weights/biases;
that additional assertion is explicitly not counted as passed, and no
cross-platform reproduction or resume guarantee is claimed. Original producer
data and exact source/runtime guards remain unchanged. The five-chain
collection reports incomplete (seven missing, plus 400 references), with
255 unique checkpoints verified and no partial performance/primary table.
Supplementary energy per on-time result, deadline compliance and MEC workload
remain retained alongside unchanged primary cost/risk controls. Next receive
the matched zero-context QR-CVaR seed-29 control using the same fixed package.
Main training and test evaluation remain unstarted.


The [sixth own-context development chain](../docs/own_context_chain_6_20261201.md),
`zero_context / qr_dqn_cvar / seed 29`, passed receipt, semantic journal and
all 51 checkpoint checks at 500 training / 80 final validation episodes.
All 8930 transitions, 8899 updates and 177 target refreshes match its journal.
Its complete initial mutable training state and exploration seed match chain 5;
only the declared representation fields differ between their contracts.
All retained current/next observation context coordinates are exactly zero
in all 51 checkpoints. Shared exogenous inputs pair with all five preceding
chains (500 training and 80 validation cases each). The collector reports
six complete chains and six missing, plus 400 references; 306 unique
checkpoints are verified. No partial performance/primary comparison is
published. Supplementary energy per on-time result, deadline compliance and
MEC workload remain available for every profile; primary cost/risk controls
and immutable source are unchanged. Next receive the zero-context neutral
QR seed-29 control. Main training and test evaluation remain unstarted.


The [seventh own-context development chain](../docs/own_context_chain_7_20261206.md),
`zero_context / qr_dqn / seed 29`, passed receipt, semantic journal and all
51 checkpoint checks at 500 training / 80 frozen final validation episodes.
Its 8930 transitions, 8899 updates and 177 target refreshes match the journal.
Effective risk weight is zero for this neutral QR control; stored common .5,
alpha .9 and all remaining learning/physical controls are unchanged. Against
chain 6, only algorithm differs inside the agent configuration. Initial
mutable training states and exploration seeds match both seed-29 counterparts;
all 500 training and 80 validation exogenous inputs pair with all six earlier
chains. Every retained current/next observation has zero appended context
coordinates. Seven chains and 357 unique checkpoints are verified; five chains
and 400 shared references remain. No partial performance/primary comparison
is published. Supplementary energy per on-time result, deadline compliance
and MEC workload remain available for all profiles with unchanged primary
cost/risk criteria and source. Next receive own-context neutral QR / seed 29.
Main training and test evaluation remain unstarted.


The [eighth own-context development chain](../docs/own_context_chain_8_20261206.md),
`own_issued_context / qr_dqn / seed 29`, passed receipt, semantic journal and
all 51 checkpoint checks at 500 training / 80 frozen final validation episodes.
Its 8930 transitions, 8899 updates and 177 target refreshes match the journal.
Effective risk weight remains zero for this neutral QR control; stored .5,
alpha .9 and remaining controls are unchanged. Initial mutable training states
and exploration seeds match all three seed-29 counterparts. Only the declared
representation/algorithm fields differ between their contracts. All 500
training and 80 validation exogenous inputs pair with all seven preceding
chains. The seed-11 and seed-29 factor blocks are complete: eight chains and
408 unique checkpoints verified, with four seed-47 chains and 400 references
still required. No partial performance/primary comparison is published.
Supplementary energy per on-time result, deadline compliance and MEC workload
remain available for all four profiles; primary cost/risk criteria and source
are unchanged. Next receive own-context QR-CVaR / seed 47 using the same package.
Main training and test evaluation remain unstarted.


The [ninth own-context development chain](../docs/own_context_chain_9_20261206.md),
`own_issued_context / qr_dqn_cvar / seed 47`, passed receipt, semantic journal
and all 51 checkpoint checks at 500 training / 80 frozen final validation
episodes. Its 8930 transitions, 8899 updates and 177 target refreshes match
the journal. Initial online/target weights agree, replay and optimizer are
empty, counters are zero, and initial weights/replay RNG/exploration seed
differ from all eight seed-11/29 counterparts. Contract differences are
confined to seed and declared factors; all 500 training and 80 validation
exogenous inputs pair with each preceding chain. Effective/stored risk
weight .5 and alpha .9 are unchanged. Nine chains and 459 unique checkpoints
are verified, with three seed-47 controls and 400 shared references remaining.
No partial performance/primary comparison is published. Supplementary energy
per on-time result, deadline compliance and MEC workload remain available
for all profiles with unchanged primary cost/risk criteria and source.
Next receive zero-context QR-CVaR / seed 47 using the same fixed package.
Main training and test evaluation remain unstarted.


The [tenth own-context development chain](../docs/own_context_chain_10_20261206.md),
`zero_context / qr_dqn_cvar / seed 47`, passed receipt, semantic journal and
all 51 checkpoint checks at 500 training / 80 frozen final validation episodes.
Its 8930 transitions, 8899 updates and 177 target refreshes match the journal.
Complete initial mutable training state and exploration seed match chain 9;
only declared encoder/representation fields differ between their contracts.
Every retained current and nonterminal next observation has zero appended
context coordinates. All 500 training and 80 validation exogenous inputs
pair with each of the nine preceding chains. Effective/stored risk weight .5
and alpha .9 are unchanged. Ten chains and 510 unique checkpoints are verified;
the two neutral QR seed-47 controls and 400 shared references remain. No
partial performance/primary comparison is published. Supplementary energy
per on-time result, deadline compliance and MEC workload remain available
for all profiles with unchanged primary cost/risk criteria and source.
Next receive zero-context neutral QR / seed 47 using the same fixed package.
Main training and test evaluation remain unstarted.


The [eleventh own-context development chain](../docs/own_context_chain_11_20261206.md),
`zero_context / qr_dqn / seed 47`, passed receipt, semantic journal and all
51 checkpoint checks at 500 training / 80 frozen final validation episodes.
Its 8930 transitions, 8899 updates and 177 target refreshes match the journal.
Effective risk weight is zero for this neutral QR control; stored .5 and
alpha .9 remain unchanged. Against chain 10, only algorithm differs inside
agent_configuration. Initial mutable training states and exploration seeds
match both seed-47 counterparts. Every retained current and nonterminal next
observation has zero appended context coordinates. All 500 training and 80
validation exogenous inputs pair with each of the ten preceding chains.
Eleven chains and 561 unique checkpoints are verified; the own-context
neutral QR seed-47 control and 400 shared references remain. No partial
performance/primary comparison is published. Supplementary energy per
on-time result, deadline compliance and MEC workload remain available for
all profiles with unchanged primary cost/risk criteria and source. Next
receive own-context neutral QR / seed 47 using the same fixed package.
Main training and test evaluation remain unstarted.


The [twelfth own-context development chain](../docs/own_context_chain_12_20261206.md),
`own_issued_context / qr_dqn / seed 47`, passed receipt, semantic journal and
all 51 checkpoint checks at 500 training / 80 frozen final validation episodes.
Its 8930 transitions, 8899 updates and 177 target refreshes match the journal.
Initial mutable training states and exploration seeds match all three seed-47
counterparts; only declared factor fields differ. Effective risk weight is
zero for this neutral QR control, with stored .5 and alpha .9 unchanged.
All 500 training and 80 validation exogenous inputs pair with each of the
eleven preceding chains. All twelve chains and 612 checkpoints are verified:
6000 training and 960 learned-validation episodes, all seeds/profiles retained.
The unchanged collector reports awaiting_references and computes all 48
model/profile rows, 24 paired differences and 16 seed groups, preserving the
primary mean-cost endpoint and model-CVaR guard. Fixed-policy results and
greedy comparisons remain absent pending 400 shared reference episodes.
Supplementary energy per on-time result, deadline compliance and MEC workload
remain available for all profiles with unchanged cost/reward and source.
Next execute the fixed references using the same immutable Colab package;
receive/verify them before reporting the complete development comparison.
Main training and test evaluation remain unstarted.


The [complete own-context development results](../docs/own_context_results_20261206.md)
verify the 400 newly received shared references and all twelve learned chains:
6000 training + 960 learned-validation + 400 fixed-policy episodes = 7360,
with all 612 previously inspected checkpoint payloads preserved. The unchanged
collector now reports complete: all 48 model/profile rows, 20 fixed/profile
rows, 24 paired context rows and 16 seed groups. Archive/receipt, public static
policy settings, manifests, complete-drain/cost accounting and cross-policy
scenario pairing passed; supplementary arithmetic and all greedy differences
were independently checked. No new episode, learner, tensor load, training,
model selection or test access occurred in this receipt/collection step.

For nominal QR-CVaR, own minus zero paired mean cost is -0.008785 (sample
SD .235596; -0.202% of zero mean); mean model CVaR difference is -0.589758
(SD .325918; -7.673%). The descriptive primary direction/tail guard is met,
but cost worsens in seed 47 and the mean effect is small relative to seed
variation. This is not significance or automatic representation adoption.
Against combined-cost greedy, own-context QR-CVaR mean energy/on-time result
is 3.61-11.84% lower across the four profiles, with only 7/12 individual
seed/profile energy wins. Mean cost is 17.33-25.81% higher, mean model CVaR
17.38-23.08% higher, compliance 2.13-3.54 percentage points lower, and MEC
workload share 3.89-16.33 points higher. There are no cost or CVaR wins in
any of the 48 learned seed/profile rows. This does not meet the overall
cost/risk/service/MEC-load goal; the vehicle-energy gain is a tradeoff.

All rows, seeds, scenarios and per-model tails remain retained, with the
original cost/reward/weights and metric roles unchanged. Fixed always-MEC
remains query-inclusive; paper best-response and query-free MEC baselines
are future work. Next review the energy/deadline/MEC tradeoff from existing
records and calibrate physical assumptions before freezing the paper protocol.
Main training remains for Colab with advance notice; test data remain closed.


The [existing-record tradeoff diagnostic](../docs/own_context_tradeoff_diagnostics_20261206.md)
reconciles all 68 completed model/fixed-policy cohort rows using fourteen
existing JSON inputs. Every validation manifest uses energy budget 0.1 J;
energy and per-task MEC terms can be recovered exactly, with normalized
latency cost an explicitly labeled residual under the producer contract.
Every episode sum and deadline-implied latency bound passes; cost and CVaR
match original summaries. Tail components use the same total-cost-ranked
episodes per model, not independently ranked component CVaRs. Direct-action
counts agree with saved actions; interruption and fallback counts reconcile.

For own-context QR-CVaR, increased latency/MEC cost outweighs energy savings
in all four profiles. Nominal mean cost gap is +.720371 = +.548110 latency
residual -.015239 energy +.187500 MEC. Extra final-MEC tasks predominantly
come from initial MEC selection, not additional fallback alone. Fast-server
fallback incidence is lower than greedy despite worse latency/deadlines.
All per-case query counts and recorded mean query RTTs match greedy across
all 68 rows. Query RTT is 30 ms; equal counts/RTT do not prove equal query
energy attribution. The archive lacks final per-task phase ledgers and
route/deadline associations, so a causal queue/channel explanation remains
unidentified. All seeds/modes and undefined conditional ratios are retained;
no new learner, tensor load, episode, test access or scientific source change
occurred. Next prepare the calibration and future telemetry specification,
keeping current assumptions explicit and avoiding outcome-driven retuning.
Main training remains for Colab with advance notice.

The [SV self-load evaluation](../docs/sv_load_frozen_evaluation_20261210.md)
uses a separate source and validation protocol, with all twelve historical
checkpoints pinned at 500 episodes. The four original physical profiles,
four SV stress profiles and two mean-matched controls each receive 40 new
paired cases. `high_load` raises per-user arrival intensity from 3 to 12
tasks/s and keeps MEC background at 10%. Separate SV load traces affect
service CPU without preloading the offload queues. The frozen evaluation
records task-level latency and vehicle-energy ledgers with route and
interruption evidence. See the protocol document for the runner, output
paths and comparisons. Main training and held-out testing are separate.

The [complete SV self-load results](../docs/sv_load_frozen_results_20261210.md)
retain all 170 model/reference rows from 400 paired cases and 6800 physical
rollouts. In the four new SV stress profiles, the own-context QR-CVaR seed
mean uses 1.79% to 4.76% less vehicle energy per on-time result than
combined-cost greedy. Mean cost and CVaR are higher, deadline compliance
lower and final MEC CPU-workload share greater in each profile. The gap
persists for paired tasks in the same slot with snapshots at most 20 ms old
and an unmasked V2V option in both decisions. The phase ledgers show added
compute, queue and MEC costs. The evaluation ran no training or held-out
test cases.

The [archived risk-score audit](../docs/own_context_risk_score_audit_20261210.md)
reconciles all 30,588 recorded destination decisions and 2,880 first-decision
individual returns from the earlier validation cohort. All twelve model
means underpredict under high user arrivals, which is distinct from the new
SV self-load profiles. Those newer case files hold the decisions and phase
ledgers but lack predicted quantiles.

The [frozen return replay](../docs/sv_load_return_calibration_20261210.md)
matches all 4,800 archived learned rollouts from those same 400 SV-load
cases. It records all 51 quantiles per valid destination and each
selected-action individual remaining return. Underestimation increases
from nominal to SV stress at the first decisions in all three proposed
model seeds. Across the full episode the sign varies by profile and seed.
The replay preserves all original endpoint results and uses a separate
source and output identity. It ran zero model training and opened zero
held-out test cases.

The [paired SV-load training plan](../docs/sv_load_training_mixture_plan_20261212.md)
fixes the next development comparison for own-context QR-DQN + CVaR.
Both arms use 500 episodes for each of seeds 11, 29 and 47. The mixture
includes 300 nominal episodes and 50 episodes of each SV stress profile,
paired with the nominal-only arm on exogenous inputs. The planning CLI
declares the full sequence and links the existing 400-case validation
cohort and archived fixed policies. It executes zero rollouts. A
resumable driver now uses the same episode-boundary journal for both arms.

The [SV-load Colab handoff](../docs/sv_load_colab_handoff_20261212.md)
packages a pinned source ZIP and a notebook with setup-only defaults.
It separates the four-episode runtime smoke from the six development
chains. The local smoke test verifies continuous and resumed checkpoint
state, paired initialization and frozen endpoint and quantile capture.
Colab starts with source, runtime and plan checks, followed by the
separate Drive checkpoint check.

The [paired SV-load study results](../docs/sv_load_training_mixture_results.md)
include six complete Colab summaries, 3,000 training episodes and 2,400
learned validation rollouts. Mixture training reduces mean vehicle energy
per on-time result under SV stress by about 25% relative to nominal-only
training. Mean cost, CVaR and MEC workload increase. The report retains
all 60 learned rows and the archived fixed-policy references. The Colab
receipt confirms verification of 312 journal steps and 306 checkpoint
files and exact reproduction of all six validation summaries.

The [routing and cost diagnostic](../docs/sv_load_training_routing_diagnostic.md)
reconciles all 2,400 validation rollouts from the six pinned reports.
The direct-MEC CPU-workload share rises while fallback workload falls.
Compute and queue wait dominate the latency reduction. The diagnostic
preserves all 30 paired seed/profile differences and runs zero episodes.

The [score diagnostic](../docs/sv_load_training_score_diagnostic.md) uses
the verified on-policy summaries to check the switch counts under
mean-only rescoring and deployed QR-CVaR. Most of the increase in
direct MEC on SV stress appears in net MEC switches under the tail
term, including at the first decisions and early with fresh snapshots.
All 60 model/profile rows are retained. The completed margin analyzer
distinguishes the best V2V under the deployed score from the destination
displaced in mean-only rescoring. In the mixed arm, 2537 of 2960 SV-stress
switches to MEC have a score margin below 0.01 against the former.

The [frozen risk-weight pilot](../docs/sv_load_risk_weight_pilot.md)
tests weight 0.25 against the archived 0.50 behavior on nominal and the
four SV stress profiles. The three checkpoints remain fixed. The
pilot records 600 paired validation rows and has a predefined mean
cost, tail, nominal cost and MEC-workload screen.
The [verified results](../docs/sv_load_risk_weight_pilot_results.md)
pass the four aggregate checks. Weight 0.25 lowers stress mean cost
by 0.047 and MEC workload by 10.05 percentage points versus 0.50.
Energy and deadline compliance move in the opposite direction against
that control. Combined-cost greedy retains lower mean cost and CVaR.

The [deadline-slack observation pilot](../docs/sv_load_deadline_slack_pilot_20261213.md)
adds a cached service-time projection as an opt-in feature. Both matched
arms finish 100 training episodes and 200 validation episodes at seed 11.
The candidate reduces stress MEC workload by 1.34 points, but fails the
mean-cost, CVaR and nominal-cost checks. The held-out split stays closed.

The [V2V blockage screen](../docs/v2v_blockage_pilot_20261215.md)
uses synthetic, exogenous attenuation, with a matched shuffle control
for blockage persistence. The 264 validation rollouts retain all three
seeds for both own-context learners and all five fixed references.
The frozen QR-CVaR averages do not dominate the references. Training
and held-out cases were outside the screen.

The [synchronized-arrival screen](../docs/bursty_arrival_pilot_20261215.md)
uses a uniform-timing control that preserves each user's task count and
task attributes. The 264 validation rollouts use the same frozen models
and references as the blockage screen. QR-DQN + CVaR uses less vehicle
energy per on-time result under bursts, and combined-cost greedy achieves
lower mean cost and CVaR. This screen uses development validation cases
and the existing checkpoints.

The [workload cost and selector screen](../docs/objective_selector_pilot_20261215.md)
uses six matched 200-episode QR-DQN + CVaR development chains and 672 new
validation rollouts on the 48 archived cases. It compares a one-time MEC
charge proportional to task CPU cycles and an inference-only monotone
quantile projection. Both changes use the same headline evaluation metrics
as the earlier screens. The joint promotion check fails under persistent
blockage, and the held-out split stays closed.

The [frozen deadline and ranking audit](../docs/deadline_diagnosis_20261215.md)
checks 400 archived cases and replays the 48 blockage and arrival cases
with the three nominal 500-episode own-context QR-CVaR models. It verifies
task accounting, traces hidden activations, and changes one destination
at a time in cloned simulator states. On 2,259 of 2,748 original decisions
the last hidden layer is entirely zero. Removing only the linear SNR
coordinates in a hidden-layer probe restores activity in 2,249 of these.
The separate order-averaging experiment reduces late executions from 63
to 38 while increasing mean MEC work from 21.63% to 32.34%. It remains
diagnostic. These results motivated a paired test of log-SNR with own-issued history.
The report includes commands, identities, limitations and all profiles.
No training, held-out access or default policy changes occurred.

The [own-history log-SNR development pilot](../docs/own_log_snr_pilot_20261216.md)
uses fresh, paired QR-CVaR models at 500 episodes for seeds 11, 29 and 47.
`run_own_log_snr_pilot.py` freezes the comparison of encoder schemas 6 and 9.
`analysis/evaluate_own_log_snr.py` runs the final checkpoints and a new
compute-load greedy policy on 400 validation cases plus 48 matched screens.
It preserves the five historical fixed policies as separate references.
The [per-seed results](../docs/own_log_snr_by_profile_20261216.csv) cover
all 14 profiles. Nominal mean cost and CVaR fell versus the linear arm.
The log arm beat compute-load greedy on cost in 9/10 grid profiles and
trailed combined-cost greedy in all ten. SV order sensitivity remains high.
These results motivated testing a shared SV scorer.

The [shared SV development pilot](../docs/shared_sv_pilot_20261216.md)
uses `run_shared_sv_pilot.py` to fit three schema 9 QR-CVaR models with a
shared SV embedding, a masked mean, a shared SV head and a separate MEC
head. The flat log-SNR checkpoints and six fixed references are preserved.
`analysis/evaluate_shared_sv.py` verifies the parent reports and joins
1,344 new rollouts to 4,032 archived outcomes on the same 400 validation
cases and 48 additional screens. The [full results](../docs/shared_sv_by_profile_20261216.csv)
retain each seed and reference. No reversal changed a valid quantile or
destination. Nominal mean cost and CVaR fell by 8.18% and 9.87% versus
flat log-SNR. On the ten-profile grid, energy per on-time result rose
5.26%. Shared scoring beat compute-load greedy on cost in all ten
profiles and combined-cost greedy in `high_load` only. Of 590 grid misses,
522 occurred on 150 ms tasks. These misses motivated the matched slack pilot.

The [shared deadline-slack pilot](../docs/shared_slack_pilot_20261217.md)
uses `run_shared_slack_pilot.py` for six 500-episode QR-CVaR development
chains with paired initial weights and seeds 11, 29 and 47. Schema 10 adds
zero inputs and schema 11 supplies per-destination cached slack. The
evaluation in `analysis/evaluate_shared_slack.py` joins 2,688 new rollouts
to 3,584 verified outcomes from the prior shared network and five fixed
policies. The [196 profile rows](../docs/shared_slack_by_profile_20261217.csv)
retain all seeds and references. The candidate passed the nominal check
and lowered grid mean cost by 15.45% versus Greedy Lowest Compute Load.
Against the prior shared model, its grid compliance rose from 97.78% to
98.59% and energy per on-time result fell 2.57%. Grid CVaR rose 8.77%
and MEC work rose 4.97 percentage points. This motivated the arrival mix.

The [arrival mixture pilot](../docs/shared_arrival_mix_pilot_20261217.md)
uses `run_shared_arrival_mix.py` for one seeded high-load episode per
five training episodes. Each mixed agent sees 14,427 transitions versus
8,930 in the archived nominal-only control. Both use 8,899 optimizer
steps. The optional update budget in `learning_runtime.py` spreads steps
across the whole trace and retains every transition for replay insertion.
`analysis/evaluate_shared_arrival_mix.py` verifies 1,344 new rollouts and
4,928 archived outcomes on all 448 validation cases. The
[per-seed results](../docs/shared_arrival_mix_by_profile_20261217.csv)
show lower high-load CVaR in all three mixed runs, with higher nominal cost
and CVaR in every seed. Mixed training reduced mean grid energy per on-time
result by 13.62%, driven by one seed with 93.14% MEC work. The nominal-only
model remains the development reference. No held-out cases or main paper
training were used.

The [cached MEC congestion study](../docs/mec_congestion_20261218.md)
uses `analysis/evaluate_mec_congestion.py` to reproduce 240 control runs
and compare two local prediction views on all 448 validation scenarios.
It reuses the three nominal-only checkpoints, five references and archived
control outcomes. The [238 rows](../docs/mec_congestion_by_profile_20261218.csv)
retain each seed. The joint view reduced high-load misses from 167 to 94
and reduced cost and CVaR, with higher energy and seven more 150 ms misses.
Both variants slightly increased nominal cost. This motivated a separate
follow-up using limits from the frozen replay buffers.

The [replay-limited follow-up](../docs/replay_congestion_20261218.md)
uses `analysis/evaluate_replay_congestion.py`. It authenticates the
preceding archive and extracts per-model limits on cached queue delay
and pending requests from retained training transitions. All 1,344
model-case outcomes are included, with 393 fresh rollouts and 951
verified identical trajectories. The [280 rows](../docs/replay_congestion_by_profile_20261218.csv)
retain each seed, all profiles, both previous variants and the five
fixed references. High-load cost and CVaR fell 8.28% and 32.52% against
the original frozen model while the nominal checks passed. The working
candidate is `mec_replay_limits`. The higher battery cost motivated separate
accounting for vehicle and infrastructure energy.

### Frozen MEC energy evaluation

The [energy study](../docs/mec_energy_20261218.md) uses
`analysis/replay_mec_energy.py` to meter the same 448 validation cases for
five fixed policies and five learned policy configurations at seeds 11, 29
and 47. The runner requires exact agreement with every archived terminal
metric. It observes served cycles at each CPU allocation, actual uplink
airtime, downlink power shares, traffic volumes and query processing.
The same seven hardware assumptions apply to every policy.

`analysis/summarize_mec_energy.py` checks the replay manifest and produces
[seed-level totals and ratios](../docs/mec_energy_by_profile_20261218.csv)
and [profile and group means](../docs/mec_energy_averages_20261218.csv).
The reference estimate for combined energy per timely delivery is 5.887
versus 6.765 mJ for Greedy at nominal demand and 6.086 versus 5.959 mJ in
high load. A common CPU clock reverses the high-load ranking. Measure
single-job and concurrent MEC power before choosing a hardware calibration.
The original mobile ledger, primary cost, CVaR and reward are unchanged.
No new training or held-out evaluation is involved.

### Frozen slot-aware deadline comparison

The [deadline study](../docs/slot_deadline_20261218.md) compares
`mec_replay_limits` and `slot_deadline` on all 448 validation scenarios
and seeds 11, 29 and 47. The local screen rounds upload and computation
up to the next slot boundaries and keeps fractional result airtime.
It preserves the original QR-CVaR choice when that choice looks timely
or no eligible alternative looks timely. The learned scores choose among
remaining destinations. The policy uses the existing snapshot and slack.

The [profile means](../docs/slot_deadline_means_20261218.csv) and
[paired deadline counts](../docs/slot_deadline_changes_20261218.csv)
retain all 14 profiles. In high load, short misses fell from 64 to 25,
all misses from 77 to 35 and cost from 17.393 to 17.262. Two new 600 ms
misses occurred at seed 29. Grid MEC work increased 1.16 percentage points.
All 24 development checks passed on reused validation. An offline
single-dispatch audit found at least one timely, lower-cost alternative
for 84 of the 95 remaining misses. These alternatives never enter policy
inputs. These runs supply the controls for the local contention study.

### Frozen local forecasts and training-seed sensitivity

The [local wait study](../docs/local_wait_20261218.md) replayed all 448
cases for each seed individually with and without the forecast, every
two-member subset with the forecast, and the trio with and without it.
All 4,928 trajectories used the same paired exogenous inputs per case.
The [forecast errors](../docs/local_wait_forecast_20261218.csv) compare
CPU estimates on the original routes. Only the CPU error calculation
excludes fallback. Deadline and energy endpoints retain every task.

With the same three single models, grid misses fell from 95 to 38,
including 74 to 25 at 150 ms. In high load mean waiting fell from
44.10 to 43.25 ms. The [member results](../docs/local_wait_by_team_20261218.csv)
and [dispersion](../docs/local_wait_spread_20261218.csv) show a narrower
high-load MEC work range across pairs (7.99 percentage points) than
singletons (14.66). Overlapping pairs cannot establish training stability.

Using all three models locally with the forecast passed all nine checks.
It yielded 12 misses in 9,345 grid tasks and zero in the extra screens.
High-load cost fell to 16.949, with 99.822% timely and 31.98% MEC work.
Mean wait rose to 45.28 ms and system energy was 0.84% above Greedy.
See [all references and variants](../docs/local_wait_means_20261218.csv)
and [integrity checks](../docs/local_wait_summary_20261218.json).
Both policies progressed to fresh development validation.

### Fresh validation and decision latency

The [study and commands](../docs/fresh_wait_20261218.md) cover 5,376
simulations across 448 fresh development cases with matched external
inputs. The [member results](../docs/fresh_wait_members_20261218.csv)
retain each frozen seed (11, 29 and 47), the trio and every fixed policy.
The [means](../docs/fresh_wait_means_20261218.csv) and [paired differences](../docs/fresh_wait_paired_cost_20261218.csv)
show nominal costs of 3.640 for `local_wait`, 3.591 for `trio_wait`
and 4.900 for Greedy. Each forecast policy met eight of nine checks.
Always V2V had lower CVaR on the uniform arrival screen.

The [CPU benchmark](../docs/fresh_wait_clock_20261218.csv) timed 48,420
uncached choices on matched earlier inputs. Keep its [fixed-path
sensitivity](../docs/fresh_wait_sensitivity_20261218.csv) separate from
the simulator results. With median delay alone, nominal costs were
3.669 for the single models and 3.676 for the trio. At high load, a
common assumed incremental power above 24.4 mW for the single comparison
or 3.56 mW for the trio comparison erased the respective energy lead
over Greedy. These [crossovers](../docs/fresh_wait_crossovers_20261218.csv)
depend on laptop timings. Cost v2 and reward remain unchanged.
No new training or held-out evaluation occurred.

### Single-model CPU optimization

The [fast inference study and commands](../docs/fast_wait_20261219.md)
cover the original and fresh cohorts, all 14 profiles and every frozen
seed. The [replay checks](../docs/fast_wait_parity_20261219.csv)
verified identical slots, destinations and outcomes for 62,484 decisions
in 2,688 rollouts. The opt-in snapshot requires only one online network
and fixed inference data. Earlier archives remain unchanged.

The [interleaved benchmark](../docs/fast_wait_clock_20261219.csv)
timed 44,385 decisions including the five fixed references. Mean time
fell from 1.195 to 0.572 ms and high-load P95 from 2.088 to 0.968 ms.
In the [fixed-path sensitivity](../docs/fast_wait_sensitivity_20261219.csv)
at 1 W with median delay, system energy per timely delivery favored
the fast model over Greedy in 13 profiles. High load still favored
Greedy. Its [power crossover](../docs/fast_wait_crossovers_20261219.csv)
rose from 23.7 to 50.1 mW in this benchmark. Use the [fingerprints](../docs/fast_wait_summary_20261219.json)
to audit the tables.
Training, reward, cost v2 and the held-out split were untouched.

### Single-model inference with prepared service estimates

The [implementation and reproduction guide](../docs/prepared_wait_20261219.md)
covers the second CPU optimization. The [trajectory inventory](../docs/prepared_wait_parity_20261219.csv)
matched the earlier digest for all 2,688 rollouts. No destination,
dispatch slot or eligible quantile changed. The [interleaved timings](../docs/prepared_wait_clock_20261219.csv)
separate observation encoding through QR-CVaR scores from full decisions.
Under high load, the [paired reductions](../docs/prepared_wait_speedups_20261219.csv)
relative to the first fast actor were 26.95% and 29.32% respectively.

Only full decision times enter the [fixed-path sensitivity](../docs/prepared_wait_sensitivity_20261219.csv).
At a common assumed 1 W and median delay, estimated high-load system
energy per timely result fell from 6.570 to 6.409 mJ. Greedy remained
lower at 6.056 mJ. See [power crossovers](../docs/prepared_wait_crossovers_20261219.csv)
and [audit hashes](../docs/prepared_wait_summary_20261219.json).
Keep the prepared path available for further CPU work. Target-device
measurements are deferred. No training or held-out evaluation occurred.

### Single-model sensitivity to training seeds

The [diagnosis and reproduction guide](../docs/seed_stability_20261219.md)
compares the final weights with the midpoint of the same run's final
online and last target weights. The [matched probe](../docs/seed_stability_margins_20261219.csv)
found diverging mean route scores over the last 49 updates. Keep the
midpoint optional. It can change destinations and uses one prepared
network per seed.

The two archived cohorts and 40 new indices at two arrival rates cover
976 paired development cases. The [seed ranges](../docs/seed_stability_dispersion_20261219.csv)
narrowed on all 30 profile and cohort pairs for MEC work, 20 for CVaR
and 17 for mean cost. Average high-load MEC work increased in all three
cohorts while remaining below Greedy. Across 73,431 task executions per
arm, [misses](../docs/seed_stability_changes_20261219.csv) fell from
110 to 84 and 150 ms misses from 56 to 40. The [method means](../docs/seed_stability_means_20261219.csv)
retain each earlier cost and tail advantage over fixed references.
One nominal cohort regressed against the original single model on both
metrics. The [paired intervals](../docs/seed_stability_paired_intervals_20261219.csv)
condition on the same three fitted seeds. No training or held-out access
occurred in that study.

### Replication on five independent training seeds

The [fixed protocol, results and commands](../docs/seed_replication_20261219.md)
cover five new nominal fits with 500 episodes each, followed by 9,760
learned rollouts across the original 976 validation cases. The
[paired seed intervals](../docs/seed_replication_paired_intervals_20261219.csv)
hold these cases fixed. Each [member](../docs/seed_replication_members_20261219.csv)
uses one prepared QR-CVaR network. Keep the final online policy.

The midpoint increased nominal cost and CVaR in all three cohorts.
High-load MEC work ranges rose from 28.92, 28.54 and 29.92 percentage
points to 33.40, 32.25 and 33.67 respectively. Across all profiles
[deadline misses](../docs/seed_replication_changes_20261219.csv)
fell from 220 to 218, while high-load misses rose from 163 to 165.
The [five reference comparisons](../docs/seed_replication_references_20261219.csv)
show one lost cost advantage and one lost CVaR advantage against uniform
random. Both versions beat Greedy on simulated system energy per timely
result in all 30 comparisons. Vehicle energy alone favored Greedy.
See the [acceptance checks](../docs/seed_replication_summary_20261219.json)
and [CPU timings](../docs/seed_replication_clock_20261219.json).

### Common replay across five initializations

The [controlled experiment and commands](../docs/common_replay_20261220.md)
use the first previously drawn seed, 883494, to regenerate 500 nominal
episodes. Each initialization learns from the same 8,930 insertions and
142,384 sampled positions. Each rollout uses one prepared QR-DQN + CVaR
model. The control reproduced all 976 archived cases. Compare all
4,880 new rollouts with their [online counterparts](../docs/common_replay_members_20261220.csv)
and the [five archived references](../docs/common_replay_references_20261220.csv).

Mean cost beat all five references in 30 of 30 cohort and profile pairs.
High-load MEC work [ranges](../docs/common_replay_dispersion_20261220.csv)
fell from 28.92, 28.54 and 29.92 percentage points to 7.48, 7.61 and
8.30. The [case intervals](../docs/common_replay_paired_intervals_20261220.csv)
condition on one shared history. High-load misses fell from 163 to 80,
with seed 517547 accounting for 68 of the 83 fewer misses. Across all
profiles, 150 ms misses remained at 97. Mean high-load MEC work rose
by 9.65 percentage points and two system energy advantages against
Always V2V were lost. Keep the original online policy.

### Paired replay sampling and a local queue screen

The [development study and reproduction commands](../docs/paired_sampling_20261220.md)
cover two separate changes. The five online agents sampled the same
ordered buffer positions while generating their own experience. Nominal
cost rose in every cohort and mean high-load MEC work rose from 41.57%
to 49.84%. The [sampling checks](../docs/paired_sampling_summary_20261220.json)
retain all 4,880 comparisons, including 976 verified control outcomes.

The [queue screen](analysis/evaluate_queue_screen.py) uses the original
independently trained single networks. With multiple outstanding tasks,
the vehicle checks whether a predicted CPU stall can be avoided while
still meeting the deadline. The same QR-CVaR scores rank eligible routes.
The [first 240 cases](../docs/queue_screen_means_20261220.csv) and
[736 remaining cases](../docs/queue_screen_other_means_20261220.csv)
give 4,880 new rollouts. Cost and CVaR fell for all 15 high-load seed
and cohort pairs. Overall misses fell from 220 to 124 and 150 ms misses
from 97 to 73. The [full checks](../docs/queue_screen_other_summary_20261220.json)
show a trade-off. High-load MEC work fell to 40.10% but system energy
rose from 5.905 to 6.029 mJ per timely result, above Greedy's 5.979.
The energy follow-up below keeps this screen opt-in.

### Single-model energy checks for queue redirects

The [experiment and reproduction commands](../docs/energy_guard_20261220.md)
use the original independent online checkpoints. The [standalone
estimate](analysis/evaluate_energy_guard.py) and [sharing-aware
estimate](analysis/overlap_guard.py) each ran on 120 high-load cases
with five seeds. Only the latter continued across the other 856 cases.
Its [4,880 rollouts](../docs/overlap_guard_full_summary_20261220.json)
include the initial 600. QR-DQN + CVaR still ranks eligible destinations.
No training, cost change or held-out access occurred.

The [five-reference comparison](../docs/overlap_guard_full_references_20261220.csv)
shows lower mean cost and lower simulated system energy per timely
result than all five in every group. Against Greedy, deadline compliance
improved in 23 groups, tied in five and fell in two severe SV burst
groups. Greedy used less vehicle energy in all 30. High-load system
energy averaged 5.909 mJ per timely result versus 5.979 for Greedy.
The [paired energy interval](../docs/guard_energy_intervals_20261220.json)
against online spans zero, but the point estimate exceeded online by
0.0040 mJ. The original non-increase check failed. The candidate
retains 210 total misses and 84 on 150 ms tasks, compared with 124
and 73 for the queue screen alone. Keep the original online default.

### Projected receipt time on energy-eligible redirects

[ReceiptGuard](analysis/receipt_guard.py) caps the forecast receipt
time of a queue redirect at the earlier of the original projection and
the deadline. The same single QR-DQN + CVaR model ranks eligible routes.
The [development evaluation and commands](../docs/receipt_guard_20261220.md)
cover all 4,880 model trajectories with 1,309 fresh executions and
3,571 verified unchanged zero-redirect traces. The [checks](../docs/receipt_guard_summary_20261220.json)
keep both the independent online and sharing-aware comparisons.

The [reference results](../docs/receipt_guard_references_20261220.csv)
retain all prior required fixed-policy wins. High-load system energy
fell to 5.886 mJ per timely result, but mean cost rose in 23 of 30
groups relative to the sharing-aware candidate. Overall late counts
fell from 210 to 207 while late 150 ms counts rose from 84 to 95.
The high-load MEC work dispersion tests also failed in two cohorts.
Keep this change opt-in. No training or held-out access occurred.

### Frozen sharing-aware candidate and independent Colab plan

[Protocol v1](colab_main/protocol_v1.json) locks the single prepared
QR-DQN + CVaR actor with the energy and queue checks from `48cb81d`.
The receipt ceiling is excluded. Read the [study design and checks](../docs/colab_candidate_protocol_20261221.md)
for the primary comparison, the unresolved energy regression, fixed
references and separate same-model control. The plan reserves 2,500
training and 8,400 evaluation executions. No research runs have started
under this plan.

The [bundle builder](../notebooks/prepare_main_colab.py) uses the pinned
Git tree plus a separate [rehearsal driver](colab_main/rehearsal.py).
The [local checks](../docs/colab_candidate_readiness_20261221.json)
verified the original 183 archived files, 70 matched validation
trajectories and an isolated 2+2 episode smoke run against an
uninterrupted run. The [handoff](../notebooks/main_candidate_fa.md)
starts with a plan-only check. The test split stays closed.

### Colab rehearsal evidence

The private Colab export has SHA-256
`c9be6334bc52bd2524c10409910fecf4c73529011b7e6caf5e5173e8acef536c`.
Seed 607094 ran on Linux CPU with Python 3.13.18, Torch 2.14.1+cpu
and NumPy 2.4.6. Drive recovery from episode two (21 updates) reached
episode four (50 updates). Colab verified agreement with uninterrupted
execution, including the replay buffer. The final model fingerprint is
`43a8f99da288194d1ff901af90df62bf796e3e53cd93c9b942e9af74136665a9`.
Local checks matched the archive, protocol, runner, checkpoint hashes,
linked records and trace prefix. The archive contains seven outcome
digests each for nominal and high_load. These probes receive zero study
credit. Notify Amir before launch.

### Six study outcomes

Use [verified_study_plan()](colab_main/reporting.py) for the prospective
study and `comparison(row)` for every comparison table. The
[reporting contract](colab_main/reporting_v2.json) fixes the order to
mean episode cost, episode cost CVaR(0.90), system J per timely result,
deadline compliance (%), MEC workload share (%) and fallback to MEC (%).
It replaces the base plan's supplemental list while retaining its
primary outcome, tail check, methods, model settings and input streams.
The [definitions](../docs/colab_candidate_protocol_20261221.md#six-comparison-outcomes)
also apply to the control and fixed policies. Keep technical checks and
raw observations separate.

The [210 comparison rows](../docs/overlap_guard_six_metrics/means.csv)
and [300 per-seed rows](../docs/overlap_guard_six_metrics/members.csv)
preserve the earlier development cohorts and their original case counts.
To reproduce both projections in a new directory without simulation,
run the following from the repository root.

```powershell
$env:PYTHONPATH = "src;tests"
.\.venv\Scripts\python.exe -B -m experiments.colab_main.reporting --output artifacts/six-outcomes
.\.venv\Scripts\python.exe -B -m unittest test_colab_reporting
```

### Main Colab handoff

The [builder](../notebooks/prepare_study.py) packages the fixed candidate
at `48cb81d`, the verified protocol and the separate study driver.
See the [execution contract](../docs/colab_candidate_protocol_20261221.md#main-execution)
and [Persian instructions](../notebooks/study_fa.md). Rebuild in a new
directory from a checkout containing the pinned Git object.

```powershell
$env:PYTHONPATH = "src;tests"
.\.venv\Scripts\python.exe -B -m notebooks.prepare_study --output artifacts/colab-main-rebuild
.\.venv\Scripts\python.exe -B -m unittest test_colab_study test_colab_reporting test_colab_main_candidate test_deadline_energy_metrics test_mec_energy test_risk_utilities
```

The tests use independent smoke streams and artificial tabulation rows.
Run code cells 1 and 2 first in Colab. The Drive stage and all study
actions default to disabled. Keep the same original ZIP and notebook
for every session. No study data or credentials are distributed.
