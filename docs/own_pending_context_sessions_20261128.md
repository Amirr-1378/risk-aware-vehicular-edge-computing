# Own issued-task context protocol and resumable sessions 2026 11 28

Status: the [matched design](own_pending_context_development_design.md) now
has a separate executable development protocol, individual-chain session
driver and unchanged five-policy reference integration. Only planning and
tiny software fixtures have executed. **The twelve-chain research study,
its 400 reference episodes, main training and held-out evaluation have not
started.** A fresh source/runtime-pinned Colab bundle and receiving/collection
workflow remain the next milestone.

Update 2026-11-30: [artifact receipt and complete-grid collection](own_context_results_20261130.md)
are now implemented and tested separately, including the supplementary
deadline-energy endpoint. Fresh source/Colab preparation and user execution
remain pending; no research session/reference episode was added.

The [2026-11-30 supplementary metric](deadline_energy_metric.md) is computable
from the terminal metrics this driver already saves: all modeled vehicle
energy / on-time result count. Future collection must report it alongside
deadline compliance and MEC workload for all arms/seeds/profiles. No producer
report, session code, JSON protocol or primary criterion was changed to add it.

## Fixed protocol and experiment boundary

[OwnContextProtocol](../experiments/own_context_protocol.py) loads
[own_context_v1.json](../experiments/configs/own_context_v1.json) strictly.
It binds the unchanged
[development_budget_v1.json](../experiments/configs/development_budget_v1.json)
scenarios, individual returns, the current QR/QR-CVaR pair, gamma 1,
alpha .9 and lambda .5. The common learning record remains a linear-v3
hyperparameter/budget template; actual candidate encoder signatures are
explicit schema 5 (`zero_context`) and 6 (`own_issued_context`). It cannot
be passed to the legacy budget entry point and relabeled as its study.

| Item | Declared value |
| --- | --- |
| Modes x algorithms x seeds | 2 x 2 x 3 = 12 chains |
| Modes | zero_context / own_issued_context |
| Algorithms | qr_dqn / qr_dqn_cvar |
| Agent seeds | 11 / 29 / 47 |
| Training budget | 500 nominal episodes per chain |
| Validation | Final checkpoint only; 20 cases in each of four profiles |
| Checkpoint cadence | Ten complete training episodes, or an earlier invocation cap |
| Physical executions planned | 6000 training + 960 learned validation + 400 fixed reference = 7360 |
| Primary development comparison | Nominal QR-CVaR context-minus-zero mean episode cost, averaged over the three model seeds |
| Tail guard | The corresponding mean of per-model CVaRs must not increase |

The common 64/64 network, 51 quantiles, learning rate .001, batch 16,
replay 2048, warmup 32, target interval 50 updates, Huber 1, clip 10 and
physical-slot epsilon schedule 1 -> .05 over 1000 slots are retained.
There are no mandatory 20/100-episode validations in this final-only study.
All seed/profile/model results must be retained, without best-checkpoint,
seed or stopping selection. Development trace reuse is intentional and
does not create unseen confirmation data. The declared small-sample/tail
limits and pending physical calibration remain as stated in the design.

Planning is read-only and constructs no learner, scenario or output directory:

```powershell
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python.exe -m experiments.run_own_context_session --plan
```

The CLI requires exactly one explicit action: `--plan`, `--run-session` or
`--references`. No training starts simply from importing the module or
specifying a directory. Execution examples below describe the future
development workflow; they were not run against the checked-in study here.

## Per-chain journal and continuation

[run_own_context_session](../experiments/run_own_context_session.py) uses the
same immutable journal/checkpoint mechanics as budget-v1 through a private
shared engine. Public legacy APIs, purpose, protocol keys and serialized
legacy reports are preserved. Own-context sessions have purpose
`resumable-own-issued-context-session-v1` and explicit
`own_context_protocol` / `own_context_protocol_sha256` contract fields.
The legacy purpose/contract cannot be used as a candidate session.

Each contract binds source SHA256, exact runtime, expanded study/scenario
protocols, encoder/mode/feature order/scales, agent configuration/seed,
individual scope, the full train/validation seed sequence, standard learned
epsilon behavior, one update per new transition and fixed final selection.
No centralized controller, teacher behavior, shaping or team target is added.
Both modes initialize afresh with identical tensors/optimizer/replay/RNG
states for a paired seed/algorithm. The old 96-input trained models are
not matched controls for the new equal-width inputs.

The state machine is initialization -> complete training chunks -> one
complete final validation cohort. Each numbered journal step hashes its
artifacts and links to the previous commit. Training chunks cannot cross the
fixed final budget. A pause cap limits only the current invocation; it never
extends the declared total. Initialization and each training chunk save an
agent checkpoint; validation publishes a report without changing that agent.

Future explicit development invocations, in fresh directories:

```text
python -m experiments.run_own_context_session --run-session --variant own_issued_context --algorithm qr_dqn_cvar --agent-seed 11 --max-additional-episodes 10 --output-dir reports/NEW-STUDY/own_issued_context/qr_dqn_cvar/seed-11
python -m experiments.run_own_context_session --run-session --resume --variant own_issued_context --algorithm qr_dqn_cvar --agent-seed 11 --max-additional-episodes 10 --output-dir reports/NEW-STUDY/own_issued_context/qr_dqn_cvar/seed-11
```

As in the existing driver, one writer per directory is required. Partial
uncommitted chunks repeat their original seed prefix from the last committed
checkpoint. A failed final journal write is preserved; use the existing
`copy_verified_prefix(source, fresh_destination, contract)` recovery mechanism
instead of deleting, overwriting or appending to damaged evidence. Exact
resume requires the same source/runtime/mode/protocol, not merely the same
weights. Source or runtime changes during work are detected before publishing
the next completed step. Drive/FUSE is not a transactional database and
cross-platform bitwise continuation is not promised.

## Full-drain and client proof

Every candidate training and validation episode uses
`OwnIssuedDecisionAdapter` and the existing CPU episode loop. Its typed local
dispatch/result lifecycle is described in the
[implementation contract](own_pending_context_implementation_20261128.md).
After the episode, the driver obtains `episode_boundary_metadata()` from the
actual adapter. It requires true full drain, no pending decision interval
and zero outstanding own requests, bound to that exact context mode.
No task is discarded and no incomplete client is reset into a successful run.

Each saved episode report retains `own_context_boundary`. Training checkpoints
bind the final episode's same proof in their run metadata. Initialization
uses a distinct `initialization-before-any-episode` marker with empty client
state, rather than pretending an episode has completed. Resume validates
every persisted episode proof and the loaded checkpoint metadata against its
committed chunk before new episode work. Wrong mode, false/missing drain
proof, integer 1 substituted for Boolean true, corrupt hashes and changed
identity fail closed. Rehashing a semantically invalid report is insufficient.

Only agent/optimizer/replay/RNG state is restored. At an episode boundary
there are no outstanding client requests to persist; the next episode gets
fresh owner ledgers. Mid-episode environment/client resume is unsupported.
The loaded final checkpoint and all validation reports stay immutable on a
completed no-op resume.

Validation uses epsilon zero, no replay insertion/update and a fixed training
clock. The driver compares the whole learner/optimizer/replay/RNG state before
and after the cohort. A failed final validation retries only its due cohort;
it does not train more episodes or select another checkpoint.

## Shared fixed-policy references

`run_own_context_references` runs the same five policies once per declared
validation case/profile: AlwaysMEC, AlwaysV2V, MinimumEstimatedLatency,
UniformRandom and MinimumEstimatedCombinedCost. They use their unchanged
raw observations, masks, public assumptions and action rules. The same
owner-history adapter/interface is present and supplies actual own context;
the fixed rules may ignore those summaries. There is no teacher/learner and
no change in pricing, resources, queries, cost or service granted to a policy.

```text
python -m experiments.run_own_context_session --references --output-dir reports/NEW-STUDY/references
```

References are fresh-only and reject `--resume`. Their distinct purpose is
`own-issued-context-fixed-references-not-training`; they bind new study,
scenario, source/runtime identities and full-drain client proofs. There are
400 planned physical reference executions, not 400 for each model/mode.
Do not relabel the previous study's 400 records as these new executions.

The shared reference loop was extended through private adapter/report hooks;
the public original reference path and its output remain intact. No global
event stream, live resource state or future trace is sent to the actor.
Policy configuration, static manifests, seeds and every full-cost episode
are retained. JSON writing is exclusive and finite. Tests compare saved
bytes with the exact serializer output, correctly handling tuple-to-list
JSON normalization; no raw Python tuple/list comparison triggers a spurious
post-save failure. A failed reference run preserves its directory/evidence.

## Verification and remaining work

The new fixture tests cover final-only budget/primary controls, explicit
plan versus execution, mode signatures, exact all-mode/all-algorithm
one-shot-versus-split continuation, direct uninterrupted own-adapter training,
initial-state pairing, full-drain rejection, wrong/tampered checkpoint or
report proofs, source/runtime/protocol/mode guards, completed no-op resume,
failed-write recovery and final-validation failure/mutation. Reference
fixtures compare all five policies' physical results/configuration/manifests
with the original reference path and verify saved JSON bytes. Seed-access
guards keep candidate code on train/validation splits only.

Twenty-one new tests were added. The full repository suite completed
**656 tests: 655 passed, one skipped** in 153.5 seconds on the local CPU.
The skip is the existing symbolic-link artifact check, unavailable to this
Windows account; no learning test was skipped. These are small seeded
software/optimizer fixtures, not evidence of learned performance or execution
of the declared 7360-episode study. Original budget/session/reference
regression tests are included because their shared execution mechanics were
factored; no physical model or learner update formula changed.

Executed verification command:

```powershell
$env:PYTHONPATH = "src;.;tests"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The preparation Python-source SHA256 is
`91391e7fe2a28f74e6a7699a35ab84d18f5a3fa31cb1d94eea7aeb24708c8672`.
The parent implementation commit is
`eaedff60703502b830cba7e95adfec417e576b06`. This is a new source identity;
archived producer source
`2abe684318cd33323bb2e94a5db41a2bef7e974028fc56355a607b8bde8a50a6`
and its received reports/checkpoints remain unchanged.

The candidate protocol SHA256 is
`e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e`.
The scenario protocol remains
`0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22`.
Archived producer identities and results are preserved separately. A new
source bundle must bind this implementation; the old Colab source archive
is not this candidate's executable identity.

Ignored local evidence is retained in
`reports/own-context-session-preparation-20261128/`: planning-only output,
metadata preflight and a final verification manifest with source/config/
document/test hashes. The complete successful suite output is
`reports/own-context-session-full-tests-v2-20261128.log`. These are preparation
artifacts, not received Colab chain or fixed-reference research results.

Next: prepare the fresh immutable source export, Colab preflight/plan/Drive
handoff, bounded development invocation and received-result/collection
checks before launching these chains. Main training remains a later,
explicitly announced Colab milestone after calibration and a frozen paper
protocol. Greedy superiority, tail improvement, increased SV workload and
publication readiness remain unestablished. Both READMEs must reflect the
verified milestone, and commit/push requires Amir's explicit authorization.
