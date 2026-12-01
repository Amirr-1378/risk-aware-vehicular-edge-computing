# Own context chain 4 received verification 2026 12 01

The risk-neutral own-context control `own_issued_context / qr_dqn / seed 11`
completed 500 training episodes and all 80 final validation cases. The archive,
receipt, journal, scientific contract and all 51 checkpoints passed offline
verification. Together with [chain 1](own_context_chain_1_20261201.md),
[chain 2](own_context_chain_2_20261201.md) and
[chain 3](own_context_chain_3_20261201.md), all four mode/algorithm combinations
at seed 11 are received. **Four of twelve chains and 204 unique checkpoints**
are verified. Seeds 29/47 and all 400 shared references remain outstanding.
No partial-grid performance comparison is published.

Primary QR-DQN + CVaR, cost/reward/weights, the mean-cost criterion and model-
CVaR tail guard are unchanged. This neutral QR chain remains a declared
control, not an adopted replacement. Main paper training and held-out
evaluation remain unstarted. No new episode or optimizer update was run by
the receipt audit.

## Artifact identity and progress

Original ZIP and receipt in Downloads are preserved. Exclusive byte copies
and verified payload remain under ignored
`reports/colab-own-context-chain-4-bc5c7ff-20261201/`, with payload at
`received/own_issued_context/qr_dqn/seed-11/`.

| Identity | Value |
| --- | --- |
| Archive | `own-context-study-fd024b942eb748358cb350efbed0693c.zip` |
| Archive bytes | 56698132 |
| Archive SHA256 | `0dd912f489651621c31892372ebbfb0e829758fc37a820471757cd455260073c` |
| Payload files / total ZIP members | 156 / 157 |
| Producer commit | `bc5c7ff05e15efa61a15d0c9dc2d073f7825830a` |
| Producer Python source | `4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd` |
| Own-context protocol | `e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e` |
| Scenario protocol | `0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22` |
| Session contract SHA256 | `c2991ebd019a717305d4122bba19a4aa9ec3e7a646e1453818285545fb4871fb` |
| Final journal commit | `faf18938fe8ecac6d0ae72c7f3343dd5c0f2f819be1cfa33cb01b7984ff891d6` |
| Runtime identity SHA256 | `f42fedce041862a177f3cd7fb86fefbd53557342af970b898cfd86e95f5b8463` |

Recorded Linux/x86_64 CPython 3.13.18, Torch `2.14.1+cpu`, NumPy `2.4.6`
and CPU/one-thread/deterministic settings match the preceding chains and the
pinned handoff. Receipt `training_executed=false` concerns its exporter, not
the already completed training episodes. Windows inspection is recorded
separately and does not relax exact source/runtime training-resume guards.

| Completed training episodes | Slots | Transitions | Updates | Checkpoint | Online-weight SHA256 |
| ---: | ---: | ---: | ---: | --- | --- |
| 10 | 2091 | 175 | 144 | `steps/000001/agent.pt` | `b0f3dec43778d70e9b595e9ed6c7b094eff1376a158c870ab42d36f5ce6234c8` |
| 100 | 20869 | 1761 | 1730 | `steps/000010/agent.pt` | `318a497d7b7d4218054f3aa428dbbcfe7f32e1e4276536ae074ef4b83fcb52d5` |
| 500 | 104153 | 8930 | 8899 | `steps/000050/agent.pt` | `e8d354cc7e6c1a9675da13c86a33d2f5583c4dd2d2b8318cc6ede90ca1e1799e` |

The journal contains initialization, fifty ten-episode training chunks and
one frozen final validation generation: 52 generations and 51 checkpoints.
User-reported 10/100/final fingerprints match the received data. All 8930
offered training tasks completed. Update arithmetic gives 8899 updates, 177
target refreshes, replay size 2048 and cursor 738. Each checkpoint's identity,
counters, model fingerprint, finite model/optimizer state, replay schema and
client proof agrees with its journal. The existing restricted weights-only
loader was used without advancing the loaded state.

All twenty validation cases/profile are retained. Offered/completed task
instances are nominal 360/360, high_load 1469/1469, fast_servers 360/360 and
harsh_channel 360/360. Frozen validation records zero exploration, no updates
and no training-clock/model progress change. Complete task drain is distinct
from meeting deadlines; late-task costs/energy and all outcomes stay recorded.

## Completed seed-11 control block

The audit matched source/runtime, shared controls, fresh initialization and
scene inputs against all three preceding chains:

- Against chain 1, only `algorithm` and `agent_configuration` differ in the
  outer contract; only `algorithm` differs inside that configuration. The
  same schema-6 own-context inputs, network and all other controls are retained.
- Against chain 3, only the declared mode/representation/encoder fields
  differ. Both neutral QR controls keep the same optimizer/configuration,
  98-coordinate width, feature order/scales and effective risk weight zero.
- Against chain 2, only both declared factors' fields differ: mode/encoder
  fields and algorithm/configuration. No additional learning or physical
  control changes. Stored common risk weight .5/alpha .9 remain; effective
  risk weight is zero for neutral QR and .5 for QR-CVaR.
- All four initial online/target weights, optimizer states, replay RNG/state,
  exploration states and counters match, with empty fresh replay/optimizer.
  The shared initial online fingerprint is
  `98558dec527cac29c8e97bbff5054296b151782d1be0393bb2f5ce66fbd79be1`.
- All 500 training fingerprints/seed records and 80 validation IDs/fingerprints/
  seed records match each counterpart in order. This pairs exogenous inputs,
  not realized actions, queues, channel draws, outcomes or training clocks.

This verifies the intended two-mode/two-algorithm block for one training seed.
It is not a mean/CVaR/context/risk effect estimate or evidence of superiority.
The two remaining seeds and unchanged references are still required.

## Collection, metric retention and next step

Primary cost records and supplementary all-vehicle energy per on-time result,
deadline compliance and final-MEC workload fields remain available for all
four complete cohorts. Every per-episode supplementary record is preserved
in ignored `validation_metrics.json`, with zero-denominator handling and no
omitted episode. No partial per-model/seed/profile comparison is published.

A read-only collection view uses 624 NTFS hard links to the four payloads.
Never train into the view or edit bytes/attributes through its aliases. Link
counts changed, while all original payload bytes/hashes stayed unchanged;
uploaded ZIPs and input copies remain independent. The unchanged collector
reports `incomplete`: four complete chains, eight missing, missing references
and null model/primary/seed tables.

Evidence includes receipt, checkpoint/history/metric/pairing audits,
`collection_progress.json`, original/copy/payload hashes, read-only audit
script and `verification.json` in the evidence directory above. All 51 new
checkpoints were inspected; cumulative verified unique checkpoints total 204.
Acting, observing, learning, checkpoint saving and scenario generation were
blocked. Global RNG/settings and inspected learner states were unchanged;
no new training/evaluation/test trajectory ran and no scientific code or
configuration changed. This data-only milestone did not rerun preparation tests.

Record this verified milestone with authorized commit/push before fresh
seed-29 chains. Preserve the fixed grid/budgets and same immutable Colab
package; do not extend/select this seed's models from their outcomes. Give
Amir exact control-cell placement. Main training remains a later explicitly
announced milestone after calibration and freezing the paper protocol.
