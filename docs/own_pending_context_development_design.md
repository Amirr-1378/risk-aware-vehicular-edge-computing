# Own outstanding-task context: matched development design

Status 2026-11-28: **fixed development design, research execution unstarted**.
The optional local tracker, matched encoders and data/agent-checkpoint guards
are now [implemented and tested](own_pending_context_implementation_20261128.md).
They have not been adopted as defaults or used for research training. The
candidate [protocol/session and reference integration](own_pending_context_sessions_20261128.md)
are now implemented and verified on tiny fixtures. A fresh Colab source
bundle, handoff and receiving/collection workflow remain next; the declared
research executions have not started.
This is the single next hypothesis from the
[causal observation review](causal_observation_review_20261128.md).
Every execution must bind the separately versioned, tested implementation
in a source/runtime-pinned Colab development handoff. Main training is later.

## Question and causal data contract

Hypothesis: retaining a summary of the user's own dispatched but unfinished
tasks helps the existing individual-return controller choose destinations.
Its present input summarizes unassigned tasks, while its interval return
also includes costs of already dispatched tasks. The latter's original work
can be known locally without knowing actual remote service progress.
The review establishes the information gap, not a causal performance effect.

For user u, define S_u immediately before the current decision as its
successfully admitted requests whose final results have not been received.
The current undecided task is excluded. Consider exactly this two-feature
bundle:

| Candidate input | Formula | Physical source/unit | Dimensionless scale |
| --- | --- | --- | --- |
| `user.issued_unfinished_count` | cardinality of S_u | Local admission/result history; tasks | `FeatureScales.task_count = 10` |
| `user.issued_unfinished_original_cycles` | sum of original requested cycles in S_u | Own original request specifications; CPU cycles | `FeatureScales.cpu_cycles = 1e9` |

These are **not remaining CPU cycles, current server queue workload or
predicted future tasks**. A partly computed request keeps its original work
in this summary until its result is received. No fitting, clipping, task
labels or deadline weights enter. The two features form one bundled factor;
this study cannot attribute an effect to either feature independently.

Admission here means **successful local dispatch of an offloading action**,
before its uplink progresses. It does not mean server reception or remote
compute-queue admission, which the client cannot assume it observes. No new
remote admission acknowledgement is required or supplied for this counter.

Implement a separate client-history component, not reads of
`environment.tasks`, resource queues, per-task ledgers or future manifests.
It consumes only the user's selected request from its received decision
input, successful action admission and an explicitly typed own-result
receipt. Do not expose a global simulator event stream to the actor.
Filtered completion notifications must correspond to result delivery, not
hidden server CPU completion. Positive result sizes in the fixed development
profile support this interpretation; zero-output requests would require an
explicitly modeled completion acknowledgement before use in another study.

Required lifecycle semantics:

- Start each episode with an empty client ledger. A known task identifier
  and immutable original requested work identify one entry internally;
  identifiers are excluded from neural values.
- Build the current observation before registering its selected action.
  Register only after the whole action batch is accepted; an invalid batch
  creates no history. Commit admissions before processing same-step result
  receipts, then update before the next decision input.
- Count each request once across V2V interruption, MEC fallback and retries
  of the same request. Automatic recovery does not create a second request
  or remove its outstanding entry.
- Remove exactly on the first own final-result receipt, including late
  results. Deadline miss and remote computation completion do not remove it.
  Duplicate/unknown/foreign receipts and duplicate admissions must be
  rejected by the interface, not silently alter counts.
- At full drain, both outstanding summaries must be zero. Guard failure
  must not clear them or fabricate completed requests. Episode-boundary
  checkpoints require the empty state; persist/verify the new context
  contract along with encoder signature and provenance.

This is local information use, not local task execution. Each User Vehicle
still chooses exactly one MEC/SV destination for an indivisible task.
MEC supplies snapshots only; no other user's decisions/private workload,
instantaneous link truth, remote progress or simulator horizon is revealed.

## One factor, equal-width controls

Use the current **linear v3 information/normalization** as the common base
for this candidate study. This preserves the approved default and isolates
the context bundle; adopting log-SNR at the same time would change another
factor. The existing scale imbalance remains a limitation of this test.
A null result would be conditional on this representation and fixed learner,
not a proof that causal history can never help. Log-SNR remains a separate
candidate; do not switch representations after inspecting this study.

Two opt-in encoder modes share identical feature order/dimension:

1. `zero_context`: legacy values followed by two literal zeros;
2. `own_issued_context`: same legacy values followed by the two summaries.

Both use 38+15*M values (98 at M=4), the same hidden widths and parameter
count. Record distinct context-mode signatures within a new candidate schema;
do not reuse a v3/v4 checkpoint signature or silently pad old learned weights.
The implemented family reserves explicit schema 5 for zero context and 6 for
own issued context, preventing mode mixing even when both vectors are zero.
For each seed/algorithm pair, initialization, target, optimizer, empty replay
and RNG states must match exactly across modes. The zero-context control
must also be trained afresh: widening the first layer changes initialization
relative to the old 96-input archives. Existing archived models are not its
matched controls. Both modes may maintain the same client ledger for
integrity; zero mode simply withholds these two neural inputs.

## Proposed fixed development execution plan

This plan becomes executable only after the client interface, candidate
schemas, checkpoint/session contracts and fixtures pass their checks.
Create a new protocol/source identity; never alter the completed budget-v1
study or resume its checkpoints. Use the same synthetic physical scenarios
and clearly disclose reuse of development traces, not unseen confirmation.

| Item | Fixed design |
| --- | --- |
| Factors | Two context modes x `qr_dqn`/`qr_dqn_cvar` x seeds 11/29/47 = 12 chains |
| Training | 500 episodes/chain, same predeclared nominal training trace sequence |
| Validation | Final checkpoint only; 20 cases each in nominal/high_load/fast_servers/harsh_channel |
| Selection | Final budget 500 only, no best checkpoint/seed selection or extension |
| Hidden widths/quantiles | 64/64, N=51 in both modes |
| Learning | Existing budget-v1 common agent: Adam lr .001, batch 16, replay 2048, starts 32 transitions, target refresh every 50 gradient updates, Huber 1, clip 10 |
| Discount/exploration | Physical-slot gamma=1; epsilon 1 -> .05 over 1000 training slots; same schedule rule, not necessarily equal realized clocks |
| Risk | QR effective lambda=0; QR-CVaR alpha=.9, lambda=.5 for behavior and bootstrap selection |
| Objective/queue | Cost v2 .60/.25/.15, plain EDF, no labels or miss surcharge |
| Fixed references | All five unchanged analytical policies on the same four profiles/cases |
| Physical execution budget | 6000 training + 960 learned validation + 400 fixed reference = 7360 episodes |

The inherited values are development controls, not calibrated or optimal
hyperparameters. Exact protocols are
[learning_budget_v1.json](../experiments/configs/learning_budget_v1.json) and
[development_budget_v1.json](../experiments/configs/development_budget_v1.json);
future candidate configs must bind their expanded values/fingerprints.
Checkpoint every ten training episodes for recovery, not outcome selection.
Intermediate validation at 20/100 is excluded from this new final-only
design. Mechanical smoke fixtures are separate from this physical budget.
Do not start any of these 7360 executions in this milestone. Prepare and
time the eventual development handoff separately; do not infer CPU runtime
or GPU acceleration from an episode count.

Both modes use the same exogenous seed sequence and models; their actions,
queues, drain lengths and realized exploration clocks may diverge naturally.
One update per newly closed transition and all existing optimizer/target
rules remain fixed. Do not force identical costs or policy trajectories.
Neither arm obtains other users' simultaneous action choices.

Keep the strong combined-cost greedy policy unchanged. The same causal
client-history interface must be available to all policies in the candidate
harness; fixed policies retain their declared rules and may ignore it.
Do not constrain baseline resources, worsen its snapshots, remove queries
only for the learned policy or reprice MEC. New reference runs should bind
the new harness/protocol; do not silently relabel the old 400 executions.

## Endpoints and decision rule fixed before execution

For each seed, algorithm and profile, retain every episode's full system
combined cost, its per-model mean and empirical upper CVaR .9, plus paired
per-case context-minus-zero differences. Costs include all tasks and query
prefixes. Completed task/workload fractions, SV workload share, MEC usage,
latency, mobile energy, deadline misses and fallback remain secondary
diagnostics. A vehicle's learning return is still individual cost; the
reported system episode objective is unchanged. Do not pool overlapping
decision returns into episode cost or pool seeds into a policy CVaR.

Primary development comparison: on the nominal profile, the three-seed
arithmetic mean of per-model **mean episode cost** for QR-CVaR, context
minus zero. Tail guard: the corresponding mean of per-model CVaRs must not
increase. A negative primary difference with a nonpositive tail difference
and complete task drain is a descriptive reason to investigate further,
not a significance or paper-readiness conclusion. Report every seed,
all four profiles and the neutral QR control, even if they disagree.
For 20 cases/model/profile, CVaR .9 is the mean of the largest two episode
costs; its small-sample uncertainty must be explicit. Three training seeds
are not sufficient evidence of a broadly superior method.

The 2026-11-30 [supplementary energy endpoint](deadline_energy_metric.md)
adds total modeled vehicle energy (including query, interrupted attempts,
late tasks and fallback) per result delivered by deadline. Report it with
deadline compliance and the existing MEC workload share for every seed and
profile. It is derived from saved terminal metrics and does not alter the
primary mean-cost comparison, tail guard, reward, weights or selection rule.
Keep zero-on-time denominators as explicit undefined rows; do not drop them.

Compare both arms separately with combined-cost greedy on mean and tail
cost; a context-versus-zero gain does not establish a greedy win. Never
claim simultaneous mean/tail dominance if only one endpoint improves.
Inspect SV workload rather than assuming lower energy means greater use
of SVs. Treat owner/system incentives and stale observations as remaining
limitations, not grounds to add a team reward or centralized assignment.

The controller remains the existing risk-distorted greedy QR algorithm;
adding inputs does not prove static episode-CVaR optimality. Distributional
return modeling follows [Dabney et al.](https://arxiv.org/abs/1710.10044);
that formulation does not make a chosen two-feature observation sufficient
or guarantee an empirical performance gain.

## Implementation gates and publication boundary

Before an executable protocol or Colab run:

1. Test history updates with hand-counted admissions, interleaved users,
   same-step results, late completions, duplicate/foreign events and fallback.
   Demonstrate that changes in hidden remote CPU progress/future arrivals
   cannot change the two summaries before an own visible event occurs.
2. Test that only the appended coordinates differ between modes, masks and
   slot/action resolution stay identical, and all initial states match.
   Version input/replay/checkpoint contracts and reject old/wrong-mode data.
3. Verify zero-context physical behavior against unchanged base inputs under
   fixed externally specified actions. The observation adapter must have no
   effect on service, RNG, queries, costs, fallback or completion.
4. Verify exact episode-boundary resume, full-drain empty history, budget
   arithmetic and preflight runtime/source checks. Prepare a fresh immutable
   source bundle and a separate Colab development handoff before execution.

No teacher, imitation loss, team return, reward shaping, new architecture,
manual criticality, partial/local offloading or altered radio/CPU assumptions
belongs in this study. Further feature or horizon experiments require a new
declared hypothesis, not an adaptive grid until a win appears. Held-out test
trajectories remain closed. Physical calibration, adapted paper best-response
and query-free MEC comparisons, an uncertainty-aware frozen paper protocol
and an explicitly announced **main Colab training** milestone remain later
work. No paper-superiority/Q1 acceptance claim follows from this design.

The [2026-11-30 collection implementation](own_context_results_20261130.md)
now verifies received candidate journals/references and enforces full-grid,
paired, final-only reporting of these unchanged endpoints. Its software
fixtures and artifact round trips do not execute the declared research study.
