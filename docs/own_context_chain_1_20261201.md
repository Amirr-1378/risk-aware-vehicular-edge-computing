# Own context chain 1 received verification 2026 12 01

The first own-context development chain, `own_issued_context / qr_dqn_cvar /
seed 11`, completed 500 training episodes and all 80 final validation cases.
Its archive/receipt, complete journal, scientific contracts and all 51
checkpoints passed offline verification. Exactly **one of twelve** declared
chains is received/verified. Eleven chains and the 400 shared fixed-policy
executions remain outstanding; no complete-grid performance comparison is
published or inferred from this single model.

This is the fixed synthetic development study, separate from the earlier
[small runtime check](own_context_colab_smoke_verification_20261201.md).
Main paper training and held-out evaluation remain unstarted. Cost, reward,
weights, primary comparison, tail guard, all seeds/profiles and controls are
unchanged. No episode or optimizer update was run by this receipt audit.

## Artifact identity and preservation

The originals in Downloads remain unchanged. Exclusive byte copies and the
canonical received payload are retained under ignored
`reports/colab-own-context-chain-1-bc5c7ff-20261201/`. The payload path is
`received/own_issued_context/qr_dqn_cvar/seed-11/`. Source/runtime identities
are checked against the pinned handoff and recorded separately from the local
Windows auditor. Checkpoint inspection does not resume a Linux experiment.

| Identity | Value |
| --- | --- |
| Archive | `own-context-study-775f37d2178a43c080614a2139797dbe.zip` |
| Archive bytes | 57225721 |
| Archive SHA256 | `33decdc9e6963432c8a31dadf9b5fb763a12d61bd10d22cdb1518307b399fc17` |
| Payload files / total ZIP members | 156 / 157 |
| Producer commit | `bc5c7ff05e15efa61a15d0c9dc2d073f7825830a` |
| Producer Python source | `4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd` |
| Own-context protocol | `e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e` |
| Scenario protocol | `0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22` |
| Session contract SHA256 | `0419214344cb40f959109db2bb957f90538d32f1af2b45f950508dd4c233d2f6` |
| Final journal commit | `e20ef507cfa3c6747ae0dbf2e820ffe1af3a0aa551b1cef45f77625fc447c8ce` |
| Runtime identity SHA256 | `f42fedce041862a177f3cd7fb86fefbd53557342af970b898cfd86e95f5b8463` |

Producer runtime is Linux/x86_64, CPython 3.13.18 full build
`(main, Oct 26 2026, 15:28:15) [GCC 13.3.0]`, Torch `2.14.1+cpu`, NumPy
`2.4.6`, CPU/one Torch thread/deterministic algorithms. The receipt's
`training_executed=false` refers to its exporter, not the already completed
500 training episodes. Export did not extend or rerun that budget.

## Scientific controls and fresh initialization

The expanded contract matches the declared own-context protocol, including
schema-6 98-coordinate encoding, four SV action slots plus MEC, individual
returns, standard learned-epsilon behavior, QR-CVaR alpha .9/risk weight .5,
64/64 hidden widths, 51 quantiles, Adam .001, batch 16, learning starts 32,
replay 2048 and target refresh every 50 updates. Exact seed sequences,
representation contract and fixed-final selection are preserved. No teacher,
team return, centralized MEC control or changed physical model is introduced.

The initialization checkpoint has empty optimizer/replay state, zero counters
and identical initial online/target weights. Its online fingerprint is
`98558dec527cac29c8e97bbff5054296b151782d1be0393bb2f5ce66fbd79be1`.
This matches the same architecture/seed's untrained small-check initialization,
and differs from that small check's trained final state. The development
contract/root and full budget are separate; no trained small-model state or
replay was carried into this chain.

## Recorded progress and frozen final validation

The journal has 52 generations: initialization, fifty ten-episode training
chunks and one final validation report. Intermediate invocation caps did not
change the 500-episode budget or add validation at 10/100. The user's reported
weights at those pauses and at completion match the received checkpoints.

| Completed training episodes | Slots | Transitions | Updates | Checkpoint | Online-weight SHA256 |
| ---: | ---: | ---: | ---: | --- | --- |
| 10 | 2098 | 175 | 144 | `steps/000001/agent.pt` | `2e25adbb323db2c1b8d78c0161fa5cef7398c1b6f06245e79ae913809bd252f8` |
| 100 | 20703 | 1761 | 1730 | `steps/000010/agent.pt` | `ecd72c930613126212600bb483e32023ce27d82fcff0c4d1e56638105a07a1cd` |
| 500 | 104023 | 8930 | 8899 | `steps/000050/agent.pt` | `c8f7420f0d3be40ae6c7af3744435d74723bcdb465d598ea945a8c30246d2628` |

The update count is exactly `8930 - max(16, 32) + 1 = 8899`, with 177 target
refreshes. Final replay retains 2048 records with ring cursor 738. All sample
schemas, action masks, model/optimizer finite values and progress counters
pass the existing restricted checkpoint loader. All 51 checkpoint run-metadata
records agree exactly with their contract, journal generation and client proof.
Initialization proof is distinct from a completed-episode full-drain proof.

All 8930 offered training task instances completed. The final validation
cohort includes 20 cases in each profile, 80 physical episodes total:

| Profile | Validation episodes | Offered task instances | Completed task instances |
| --- | ---: | ---: | ---: |
| nominal | 20 | 360 | 360 |
| high_load | 20 | 1469 | 1469 |
| fast_servers | 20 | 360 | 360 |
| harsh_channel | 20 | 360 | 360 |

Final validation retains the last training checkpoint's counters/model and
records zero exploration, no updates and no training-clock advance. The
received records certify complete drain/empty client history with the correct
mode and reconcile individual prefix/transition costs to physical episode
costs. Complete service is distinct from meeting deadlines; both deadline
and fallback outcomes are retained, rather than filtering late tasks.

## Metric availability and whole-grid reporting boundary

The saved validation metrics support the unchanged primary episode cost and
per-model CVaR, plus all modeled vehicle energy per result delivered by
deadline, deadline compliance and final-MEC workload share. The
[supplementary energy definition](deadline_energy_metric.md) retains query,
interrupted-attempt, fallback and late-task energy in the numerator. The audit
derived these metrics for all four complete cohorts into ignored
`validation_metrics.json`, with every per-episode row preserved.

No per-model performance table, favorable-profile selection, seed aggregation,
context-versus-zero result or greedy comparison is published at this stage.
The unchanged collector returned `incomplete`: one complete chain, eleven
missing chains, missing shared references and null model/primary/seed tables.
It checked the declared grid without creating missing inputs or new episodes.
The previous SNR study's references are not relabeled as this study's 400 runs.
No training extension, checkpoint selection or objective change follows from
this received model's values.

## Verification evidence and next step

Ignored evidence includes `inputs/`, `received/`, `receipt_audit.json`,
`checkpoint_audit.json`, `history_audit.json`, `validation_metrics.json`,
`collection_progress.json`, the read-only audit script and `verification.json`
in the directory above. All 51 checkpoints were loaded with the existing
`weights_only=True` loader after archive/journal hashes passed. No source was
executed from the archive. Acting, observing, learning, checkpoint saving and
trajectory generation were blocked during the audit. Original/copy/payload
bytes, inspected learner states and Python/NumPy/Torch RNG/settings remained
unchanged. Windows inspection is not a new experiment or cross-platform
bitwise training reproduction. No resume guard was relaxed.

This data-only milestone executed the existing artifact, semantic, checkpoint
and progress checks on real received data; it did not rerun the previous
77-test preparation suite or change scientific Python/configuration files.
Record this verified milestone with authorized commit/push before guiding the
next fresh chain. Preserve the same immutable Colab package and all completed
artifacts, give exact control-cell placement, keep the fixed grid/budgets, and
announce the later main paper training milestone before starting it.
