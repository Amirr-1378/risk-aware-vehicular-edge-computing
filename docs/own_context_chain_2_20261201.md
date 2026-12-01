# Own context chain 2 received verification 2026 12 01

The matched control `zero_context / qr_dqn_cvar / seed 11` completed 500
training episodes and all 80 final validation cases. Archive/receipt, journal,
scientific contract and all 51 checkpoints passed read-only verification.
Together with [chain 1](own_context_chain_1_20261201.md), two of twelve chains
and 102 checkpoints are verified. Ten chains and all 400 shared references
remain outstanding. No partial-grid performance comparison is published.

This continues the fixed development study, with unchanged cost/reward,
weights, primary comparison/tail guard, seeds/profiles and independent actors.
Main paper training and held-out evaluation remain unstarted. No new episode,
policy action, replay insertion, optimizer update or checkpoint save was run
by the local receipt audit.

## Artifact identity and progress

The originals in Downloads are preserved. Exclusive byte copies and the
verified payload remain in ignored
`reports/colab-own-context-chain-2-bc5c7ff-20261201/`, with payload under
`received/zero_context/qr_dqn_cvar/seed-11/`.

| Identity | Value |
| --- | --- |
| Archive | `own-context-study-22362fc3ce1a4b30bd1df99fdb4ae2e2.zip` |
| Archive bytes | 56645175 |
| Archive SHA256 | `d028d9574039ca20a3ac66aa051f8e3e470e74a007e841b653c106c2e5e86934` |
| Payload files / total ZIP members | 156 / 157 |
| Producer commit | `bc5c7ff05e15efa61a15d0c9dc2d073f7825830a` |
| Producer Python source | `4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd` |
| Own-context protocol | `e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e` |
| Scenario protocol | `0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22` |
| Session contract SHA256 | `d542df15f29b4816e62b4d102b21f9a2b7918a99cbc9257729ea65ccdf49b6b3` |
| Final journal commit | `b904113f212bbb4f3d1305de507aae2445f42c006f05b83be9c242fbdabed28e` |
| Runtime identity SHA256 | `f42fedce041862a177f3cd7fb86fefbd53557342af970b898cfd86e95f5b8463` |

Recorded Linux/x86_64 CPython 3.13.18, Torch `2.14.1+cpu`, NumPy `2.4.6`
and CPU/one-thread/deterministic settings match chain 1 and the pinned handoff.
The export receipt's `training_executed=false` concerns the exporter; it does
not deny the already completed 500 training episodes. Windows inspection is
recorded separately and does not relax source/runtime resume guards.

| Completed training episodes | Slots | Transitions | Updates | Checkpoint | Online-weight SHA256 |
| ---: | ---: | ---: | ---: | --- | --- |
| 10 | 2098 | 175 | 144 | `steps/000001/agent.pt` | `4c34e7aed4a9bde26e913cfd211d6e0e030cc4117128bff3237855654b06f697` |
| 100 | 20687 | 1761 | 1730 | `steps/000010/agent.pt` | `0f073df743ab1f49e9911c18ccab5e0977382c03f98691efee10b3811590ffb4` |
| 500 | 103812 | 8930 | 8899 | `steps/000050/agent.pt` | `2c3058285b37b7ad5c311b0c90d75acf56e1cb455fc1fc713cb2fa01133460c0` |

The 52 journal generations are initialization, fifty ten-episode training
chunks and one frozen final validation cohort. User-reported 10/100/final
weights agree with saved records. All 8930 offered training tasks completed.
Update arithmetic gives 8899 updates and 177 target refreshes. Final replay
contains 2048 records with cursor 738. Each checkpoint's source/contract,
mode, counters, model fingerprint, finite model/optimizer state and client
boundary proof agrees with its journal. The restricted weights-only loader
was used without advancing the loaded state or RNGs.

All 80 final cases are retained, twenty in each profile. Offered/completed
task counts match chain 1: nominal 360/360, high_load 1469/1469, fast_servers
360/360 and harsh_channel 360/360. Final validation records zero exploration,
no updates and no training-clock/model progress change. Complete task drain
is distinct from meeting deadlines; late-task energy/outcomes remain recorded.

## Matched-factor integrity with chain 1

The audit compared both received contracts, initial states and scene identities:

- The only differing contract fields are `representation_variant`,
  `representation_contract` and `encoder`, as required by the two input modes.
  Source, full runtime, shared study/scenario records, optimizer/learning
  controls, seed sequences, action capacity, returns and final budget match.
- Initial online/target weights, optimizer state, replay RNG/state, exploration
  state and counters are equal, with both models freshly initialized. The
  shared initial online fingerprint is
  `98558dec527cac29c8e97bbff5054296b151782d1be0393bb2f5ce66fbd79be1`.
- Both vectors have 98 coordinates in the same feature order/scales. This
  control has schema 5; chain 1 has schema 6. Every retained control observation
  and nonterminal next observation has literal zero in its two context slots.
- All 500 training scene fingerprints and exogenous seed records match in
  order, as do all 80 validation IDs/fingerprints/seed records across profiles.
  This pairs inputs, not realized actions, queues, channel draws or outcomes;
  policy-dependent clocks may differ naturally. It does not create independent
  validation replications or guarantee equal exploration histories.

These are control-integrity checks, not a context-effect or superiority result.
Primary episode-cost/CVaR and supplementary vehicle energy per on-time result,
deadline compliance and MEC workload remain available for all four cohorts.
Their per-episode records are preserved in ignored `validation_metrics.json`.
No favorable case, seed, checkpoint or outcome is selected.

## Whole-grid progress, preservation and next step

A read-only canonical collection view uses 312 NTFS hard links to the two
verified payloads. Its only purpose is offline collection; never train into
that view or edit bytes/attributes through its aliases. Link counts changed,
while both original payloads' file bytes/hashes stayed unchanged. Uploaded
ZIPs and independent input copies remain separate from this view.

The unchanged collector reports `incomplete`: two complete chains, ten
missing chains, missing shared references and null model/primary/seed tables.
No context-minus-zero performance or greedy comparison is published before
the complete fixed grid. Old SNR-study reference runs are not relabeled here.

Evidence includes the receipt, checkpoint/history/metric/pairing audits,
`collection_progress.json`, original/copy/payload hashes, read-only audit
script and final `verification.json` in the evidence directory above. All 51
new checkpoints were inspected; cumulative verified checkpoints total 102.
The audit blocked acting, observing, learning, checkpoint saves and scenario
generation. Global RNG/settings and inspected learner states were unchanged.
No scientific code/configuration changed and no new training/evaluation/test
trajectory ran. This data-only milestone did not rerun preparation unit tests.

Record this verified milestone with authorized commit/push before the next
fresh chain, preserving the fixed grid/budgets and same immutable Colab package.
Give Amir exact control-cell placement. Main training remains a later explicitly
announced milestone after calibration and freezing the paper protocol.
