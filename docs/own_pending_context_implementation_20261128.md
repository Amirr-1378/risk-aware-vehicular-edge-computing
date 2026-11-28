# Optional own issued-task context implementation 2026 11 28

Status: the local history, matched encoders, individual-return adapter and
data/checkpoint guards are implemented and tested. The primary default
encoder/controller is unchanged. The [matched study](own_pending_context_development_design.md)
is not yet executable: its versioned experiment/session protocol, full driver
resume integration, fixed-reference harness and Colab handoff remain next.
No candidate research training, validation or performance comparison ran.

## Client information and lifecycle

[OwnIssuedLedger](../src/risk_aware_v2x/agents/own_context.py) is owner-bound
and functional: `advance` validates a complete event batch and returns a new
ledger. Failure never partially modifies its source. It consumes only:

- `LocalDispatch`: own task identifier, original requested CPU cycles,
  positive output size in bits and local dispatch time in seconds;
- [OwnResultReceipt](../src/risk_aware_v2x/environment/receipts.py): own task
  identifier, received final-result size and delivery time in seconds.

Dispatch means local acceptance of the offloading action before upload,
not a remote queue admission acknowledgement. The vehicle already knows its
own request's original work. Count and original-work sum retain the request
through upload, queueing, partial computation, deadline miss, interruption
and automatic MEC recovery. Only receipt of the final result removes it.
Work is never decremented from a simulator CPU-progress counter. The current
undecided task is not included before its action is accepted.

Completed task identifiers remain in a per-episode duplicate guard until
reset; **outstanding** count/work must be zero at full drain. Duplicate,
unknown or foreign receipts/admissions, mismatched result sizes and
out-of-order events are rejected. Summation uses `math.fsum` and rejects
non-finite aggregate work. A fixed absolute 1e-12-second tolerance handles
rounding at physical slot boundaries; it does not alter costs or deadlines.

No RNG, task table, remote queue/progress, future trace, simulator horizon,
team reward or teacher label is read by the client ledger. A minimal received-
information-only test environment without those hidden attributes exercises
the complete adapter lifecycle successfully.

## Filtered result-delivery observation

`SlottedEnvironment.own_result_receipts(user_vehicle_id)` exports an immutable
tuple of that owner's results delivered in the last successful step. It is
cleared on the next successful step and on reset; an invalid action/guard
failure does not consume or replace it. The observer emits only when the
existing positive-size result download finishes, after physical completion.
It exposes no global simulator event stream to the actor.

This is an observation of an already modeled transmission, not a new packet
or a free remote CPU-completion signal. The old `StepResult` and raw-observation
dataclass/container formats stay unchanged. No service, radio, energy,
query, queue, mobility, cost or RNG calculation changed.

Zero-output requests do not produce this delivery observation because the
physical model has no positive result/explicit acknowledgement for them.
Both opt-in encoders reject such a decision before dispatch; the failed
fixture is not silently treated as a completed candidate episode. Legacy
zero-output behavior remains supported by the default path. The planned
development scenarios already have strictly positive outputs. Any future
zero-output candidate study must first model its acknowledgement explicitly.

## Matched inputs and adapter ordering

[OwnIssuedObservationEncoder](../src/risk_aware_v2x/agents/own_context.py)
uses the unchanged linear-v3 values and appends:

| Coordinate | Dimensionless value |
| --- | --- |
| `user.issued_unfinished_count` | Outstanding locally dispatched own requests / `FeatureScales.task_count` |
| `user.issued_unfinished_original_cycles` | Their original requested CPU cycles / `FeatureScales.cpu_cycles` |

Default fixed scales are 10 tasks and 1e9 cycles. No clipping or fitting is
performed; values above one are valid. `zero_context` appends two literal
zeros but maintains the same client ledger for integrity. Both modes have
38+15*M values (98 at M=4), equal network width and parameter count.

The candidate family uses explicit schema **5** for `zero_context` and **6**
for `own_issued_context`. This gives mode separation even when numerical
values coincide. Mode is read-only; representation contracts bind the linear
base, local-history/result semantics, feature order, normalization scales
and individual return scope. Legacy schemas 3/4 and their signatures remain
unchanged; no old learned weights are padded or migrated.

Call `encode_with_context(raw, own_summary)` explicitly. Ordinary `encode(raw)`
raises even in zero mode, and a foreign owner's summary is rejected.
Use [OwnIssuedDecisionAdapter](../src/risk_aware_v2x/agents/own_context_adapter.py)
for environment integration, not the default adapter with a context encoder:

```python
encoder = OwnIssuedObservationEncoder(
    max_server_vehicles=environment.config.max_server_vehicles,
    scales=FeatureScales(),
    mode="own_issued_context",  # or the matched "zero_context"
)
adapter = OwnIssuedDecisionAdapter(environment, encoder, gamma_per_slot=1.0)
observations = adapter.reset(seed=11)
```

The adapter preserves all existing decision-interval and prefix accounting.
Its narrow observation hooks run in this order:

1. Reset creates separate empty client ledgers using the user identity registry.
2. Current inputs use the ledger before the current action is dispatched.
3. The existing environment validates and accepts the entire action batch.
4. Build typed local dispatches from the **previous received raw inputs**.
5. Apply dispatches, then only each owner's filtered result receipts, to
   temporary next ledgers. Check delivery times against the finished slot.
   Replace the client-ledger mapping only after all owners pass validation.
6. Encode the next observations with the updated owner summaries, then close
   the same individual cost intervals using the existing adapter logic.
7. Require no outstanding requests at actual full drain; reset starts a new
   episode. Guard failures retain outstanding work and are not terminal.

The base `DecisionAdapter` observation hooks do nothing by default except
call its original encoder. User identities coordinate bookkeeping only;
each actor receives its own summary and still independently selects MEC/SV.
Analytical policies can continue using `raw_observations`; `own_summary(uid)`
provides the same causal client interface if a policy/harness needs it.
No new experiment runner or baseline decision rule was added here.

## Replay, scope and checkpoint boundaries

Replay accepts schemas 5/6 with their exact 38+15*M dimension. It validates
nonnegative, consistent appended coordinates and literal zeros in schema 5.
Mixed candidate modes, mixed legacy/candidate records and mixed current/next
schemas are rejected. Existing replay container schema 2 and transition keys
are unchanged. Ownership and original masks remain in each frozen sample.

The ordinary `NeuralCostAgent` uses its unchanged update mathematics. Its
existing encoder signature includes the candidate representation contract;
old/wrong-mode checkpoint loading is rejected, including empty replay.
Checkpoint container schema 2, cost/runtime guards and optimizer settings
remain unchanged. Team transitions/agents explicitly reject candidate
schemas; this experiment is individual-return only. Existing legacy/log-SNR
team paths remain supported and passed regression tests.

`adapter.episode_boundary_metadata()` raises until full drain, no pending
decision interval and empty outstanding client ledgers. Its result can be
included in `agent.save_checkpoint(..., run_metadata=...)`. Generic agent
checkpoints alone cannot certify environment completion: the future candidate
session driver must call and verify this boundary metadata and bind a fresh
source/protocol identity. There is no client/environment mid-episode resume.
Next optimizer/replay/exploration/target behavior after same-mode agent
checkpoint loading was verified exactly in tiny unit fixtures. This is not
a claim that the complete future twelve-chain session driver exists yet.

## Verification and evidence

Thirty new tests cover hand-counted/functional histories, same-step results,
interleaved users, floating boundary times, malformed/duplicate/foreign events,
deadline/fallback preservation, CPU-versus-result completion, cache-only
data, both modes, zero-output rejection, replay/signature/scope guards,
identical initial model/optimizer/replay/RNG states and next-update checkpoint
continuation. A prior encoder-version test now recognizes explicit 5/6 while
still rejecting unspecified versions and non-integer schema identifiers.

The full test suite completed **635 tests: 634 passed, one skipped**. The
skip is the existing symbolic-link artifact check because this Windows
account cannot create symbolic links; no learning test was skipped.
The suite includes small seeded environment/optimizer fixtures, not any
execution of the proposed 7360-episode research study.

```powershell
$env:PYTHONPATH = "src;.;tests"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Beyond current-code fixtures, twelve exact fixed-action comparisons used
the previous simulator from commit
`8c97afca0c84e710f6899bae9afd3c8a9e9a889a` as a read-only reference.
Two seeds, MEC/SV action rules, shadowing/fading and forced SV region exit
were exercised. Current default, zero-context and own-context adapters all
matched prior-source physical observations/transitions after removing only
the appended coordinates/schema tag. Slot costs, rewards, total metrics,
prefix/discounted accounting, task ledgers, events, entity states and every
named RNG state matched exactly. These are small regression witnesses,
not policy-performance evaluations or an exhaustive equivalence theorem.

The implementation Python-source SHA256 is
`ac55ee74ed8faaa12f008754ca69d6264a38a528b560b1f6ac0a9a134c853c27`.
This is a new implementation identity; archived producer source remains
`2abe684318cd33323bb2e94a5db41a2bef7e974028fc56355a607b8bde8a50a6`.
Do not relabel or resume old artifacts as this candidate. Old completed
study/diagnostic evidence remains preserved.

Ignored local evidence:

- `reports/own-context-unit-tests-20261128.log`: complete test output;
- `reports/own-context-implementation-20261128/prior_source_equivalence.json`:
  twelve prior-source comparisons, SHA256
  `7deabf1bdd24da92f99c0f4fb6ececdcbdff3211388c5a78602726c166934fff`;
- `reports/own-context-implementation-20261128/verification.json`: final
  source/document/test/config and evidence hashes.

Both READMEs are updated. Next is a separately versioned candidate protocol,
session driver and resume/baseline integration before a Colab development
handoff. The default linear encoder, independent decisions, information-only
MEC, individual costs, .60/.25/.15 weights, plain EDF, QR-CVaR .9/.5 and
physical assumptions remain the approved primary path. No candidate cost
gain, greedy win or Q1-readiness result is claimed. Main training and held-out
evaluation have not started. Commit/push with Amir's authorization before
moving to the next implementation milestone.
