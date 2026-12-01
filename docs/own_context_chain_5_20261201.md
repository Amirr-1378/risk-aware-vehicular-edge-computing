# Own context chain 5 received verification 2026 12 01

The first seed-29 replication, `own_issued_context / qr_dqn_cvar / seed 29`,
completed 500 training episodes and 80 frozen final validation cases.
The receipt, semantic journal and all 51 checkpoints passed offline inspection.
Five of twelve chains and 255 unique checkpoints are verified. Seven chains
and all 400 shared fixed-policy references remain outstanding. No partial-grid
performance comparison or claim against greedy is published.

## Identity and progress

Original uploaded ZIP and receipt are preserved. Independent input copies,
received payload and audit evidence are retained in ignored
`reports/colab-own-context-chain-5-bc5c7ff-20261201/`.
The received session is `received/own_issued_context/qr_dqn_cvar/seed-29/`.

| Identity | Value |
| --- | --- |
| Archive | `own-context-study-2e833ba9520c4624b106336647432166.zip` |
| Archive bytes | 57226325 |
| Archive SHA256 | `0505a0f15053576735cdda3e19b7639180f41589ebb4a478246d4028c2fa6569` |
| Payload files / ZIP members | 156 / 157 |
| Producer commit | `bc5c7ff05e15efa61a15d0c9dc2d073f7825830a` |
| Producer Python source | `4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd` |
| Own-context protocol | `e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e` |
| Scenario protocol | `0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22` |
| Session contract | `6089b54f84f70b9c36aaae4478513bc86c9d115e11a422896d5e2476402554df` |
| Final journal commit | `f1b2c49149ee6c05486ed2eaa428a09aae01ca18c97b740667ecf04de1604e14` |
| Producer runtime | `f42fedce041862a177f3cd7fb86fefbd53557342af970b898cfd86e95f5b8463` |

The producer remains Linux/x86_64 CPython 3.13.18, Torch 2.14.1+cpu,
NumPy 2.4.6, deterministic CPU with one thread. The exporter flag
`training_executed=false` does not negate the recorded completed training.

| Training episodes | Slots | Transitions | Updates | Online-model SHA256 |
| ---: | ---: | ---: | ---: | --- |
| 10 | 2120 | 175 | 144 | `f24072a54056759a78155fe61b4c765de51f276183fdf80a4ae26d87e41ae465` |
| 100 | 20804 | 1761 | 1730 | `77690ead3a3e29115e9a839f2bd1804be896f06002f473c8b56c14b00f7dffe7` |
| 500 | 103858 | 8930 | 8899 | `9fa9b415344ca48c89d3cafe8ad3a67c112f7338d4a4eb23d351a9d0daa3ba5c` |

All three user-reported boundaries match. The journal contains initialization,
fifty ten-episode training chunks and one final validation generation:
52 generations and 51 checkpoints. Restricted weights-only loading checked
finite model/optimizer state, model fingerprints, metadata, counters, replay
and client-boundary proofs. Final replay size is 2048, cursor 738, with 177
target refreshes. All 8930 training tasks completed.

All 20 cases in each validation profile remain: nominal 360 tasks,
high_load 1469, fast_servers 360 and harsh_channel 360 (2549 total).
Every offered task eventually completed; this does not assert every deadline
was met. Validation is frozen, with no exploration or optimizer updates.

## Seed replication and inspection limits

Against all four verified seed-11 counterparts, source/runtime and shared
controls match. Contract differences are confined to agent seed and the
predeclared representation/algorithm factors. Width 98, feature order and
scales match. All 500 training scene fingerprints/seed records and 80
validation identifiers/fingerprints/seed records pair in order. This pairs
exogenous inputs, not actions, queues, outcomes or training clocks.

The received seed-29 initialization has empty replay and optimizer state,
zero training counters and identical online/target weights. Its initial
weights, replay RNG and exploration seed differ from the seed-11 block.
This supports a fresh declared seed, rather than reuse of the smoke model
or a preceding trained checkpoint. Same-seed mode/algorithm pairing still
requires the remaining seed-29 counterparts.

An additional local Windows reconstruction of the untrained seed-29 agent
did not exactly match the producer's first-layer online/target weights and
biases; remaining inspected initialization fields matched. The initial
whole-state reconstruction assertion therefore failed and is not reported
as a passed check. The continuation audit records that result separately
and completes source/journal/checkpoint integrity checks without requiring
cross-platform initialization equivalence. No resume guard was relaxed,
checkpoint altered, training resumed or scientific source changed.
Cross-platform bitwise reproduction is not established by this receipt audit.

## Metrics, collection and next step

All-vehicle energy per on-time delivered result, deadline compliance and
final-MEC CPU-workload share remain available for all four full cohorts.
Query energy, interrupted attempts, fallback and late-task energy remain in
the numerator; zero on-time denominators remain undefined with counts.
Primary cost/reward/weights, QR-DQN + CVaR and the declared mean-cost criterion
and model-CVaR tail guard are unchanged. No seed/profile is omitted or chosen
from its observed outcome.

A collection view contains 780 NTFS hard links to the five verified payloads.
Never train into it or alter bytes/attributes through its aliases. Link counts
change, but all source payload bytes remain unchanged; uploaded ZIPs and input
copies are independent. The collector reports five complete chains, seven
missing, missing references and null performance/primary/seed tables.

Evidence includes receipt, checkpoint/history/pairing/metric audits,
`collection_progress.json`, preserved audit attempts and `verification.json`.
No new physical episode or update ran during verification. Acting, observing,
learning, checkpoint saving and scenario generation were blocked in the main
audit; global RNG/settings and loaded states remained unchanged. This data-only
milestone did not rerun preparation tests.

Commit/push this verified milestone after user authorization, then receive
`zero_context / qr_dqn_cvar / seed 29` using the same immutable Colab package.
Preserve all seeds, profiles and budgets. Main paper training and held-out
test evaluation remain unstarted; announce main training before it begins.
