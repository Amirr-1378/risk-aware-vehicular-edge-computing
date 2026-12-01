# Own context chain 6 received verification 2026 12 01

The matched control `zero_context / qr_dqn_cvar / seed 29` completed
500 training episodes and 80 frozen final validation cases. The archive,
receipt, semantic journal and all 51 checkpoints passed offline inspection.
Six of twelve chains and 306 unique checkpoints are verified. Six chains
and all 400 shared fixed-policy references remain outstanding. No partial-grid
performance comparison or superiority claim against greedy is published.

## Identity and progress

The original uploaded ZIP and receipt are preserved. Independent input copies,
received payload and audit evidence remain under ignored
`reports/colab-own-context-chain-6-bc5c7ff-20261201/`, with payload at
`received/zero_context/qr_dqn_cvar/seed-29/`.

| Identity | Value |
| --- | --- |
| Archive | `own-context-study-1c55e1eb69064b6a8eec9f5e12ad62fc.zip` |
| Archive bytes | 56370115 |
| Archive SHA256 | `f1d4b024064b4b3ce8c82e006dd059ea6a5befebe08235992314c76f63812b01` |
| Payload files / ZIP members | 156 / 157 |
| Producer commit | `bc5c7ff05e15efa61a15d0c9dc2d073f7825830a` |
| Producer Python source | `4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd` |
| Own-context protocol | `e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e` |
| Scenario protocol | `0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22` |
| Session contract | `b3964443b8a08f1d30ca8bcb08ba86e6192373ece89736bad6d93293fff04163` |
| Final journal commit | `a093e8eaf0b4e735ccff42eef64d62df2a3d59597e8b04f376bc6ad4f32f6542` |
| Producer runtime | `f42fedce041862a177f3cd7fb86fefbd53557342af970b898cfd86e95f5b8463` |

Producer settings remain Linux/x86_64 CPython 3.13.18, Torch 2.14.1+cpu,
NumPy 2.4.6, one deterministic CPU thread. Receipt `training_executed=false`
refers to the exporter, not the already recorded training.

| Training episodes | Slots | Transitions | Updates | Online-model SHA256 |
| ---: | ---: | ---: | ---: | --- |
| 10 | 2120 | 175 | 144 | `6e6119e9c05565cefe2a417cf142a217502321f68ad74437fdd201b5b778a021` |
| 100 | 20816 | 1761 | 1730 | `b1c98c2593e26758fef2711de5a10f556b6f4915851fc432b76c68c57a79cdc0` |
| 500 | 103931 | 8930 | 8899 | `c903f60a92e861efb559c5a4428c83312357d2d4a8bd60d632d848786d21ebf6` |

All user-reported boundaries match. The journal contains initialization,
fifty ten-episode training chunks and one frozen final validation generation:
52 generations and 51 checkpoints. Restricted weights-only loading checked
model fingerprints, finite model/optimizer state, replay, counters, metadata
and client-boundary proofs without advancing the loaded agent. Final replay
size is 2048, cursor 738, with 177 target refreshes. All 8930 training tasks
completed. All retained current and nonterminal next observations in every
checkpoint have schema 5 and exactly zero appended context coordinates.

Validation retains 20 cases per profile: nominal 360 tasks, high_load 1469,
fast_servers 360 and harsh_channel 360 (2549 total). All offered tasks
completed after full drain; this is distinct from meeting every deadline.
Validation records no exploration, updates or training/model progress change.

## Matched seed-29 representation control

Against [chain 5](own_context_chain_5_20261201.md), the only outer contract
changes are encoder, representation variant and representation contract.
Agent configuration, source/runtime, architecture, width 98, feature order
and scales match. The complete initial mutable training states match:
online/target weights, empty optimizer/replay, replay RNG, exploration state,
counters and model modes. Exploration seeds also match. This establishes
the intended same-seed initial-state pairing directly between Colab outputs.

Against the four seed-11 chains, contract differences are confined to the
agent seed and predeclared representation/algorithm fields. Initial weights,
replay RNG and exploration seed differ across seeds, with empty initial
optimizer/replay. All 500 training scene fingerprints/seed records and 80
validation identifiers/fingerprints/seed records match each of the five
counterparts in order. Exogenous inputs are paired; realized actions, queues,
channel draws, outcomes and training clocks need not match.

No local Windows reconstruction of producer initialization is required or
claimed. The cross-platform reconstruction limitation documented for chain 5
remains; direct same-runtime artifact pairing does not establish a general
cross-platform resume guarantee. Exact source/runtime guards remain intact.

## Metric retention, collection and next step

All-vehicle energy per result delivered by deadline, deadline compliance and
final-MEC CPU-workload share remain available for all four full cohorts.
Query energy, interrupted attempts, fallback and late-task energy remain
included; zero on-time denominators stay undefined with counts retained.
No seed, scenario, checkpoint or primary metric is selected from its outcome.
Primary cost/reward/weights, QR-DQN + CVaR, fixed budgets, mean-cost criterion
and mean-of-model-CVaRs tail guard remain unchanged.

A read-only collection view contains 936 NTFS hard links to the six verified
payloads. Never train into it or alter bytes/attributes through its aliases.
Link counts change, while all original payload bytes remain unchanged;
uploaded ZIPs and input copies remain independent. The collector reports
six complete chains, six missing and missing references, with null
performance/primary/seed tables.

Evidence includes receipt, checkpoint/history/pairing/metric audits,
`zero_coordinates_audit.json`, `collection_progress.json` and
`verification.json`. All previous evidence inventories remain unchanged.
No new physical episode or optimizer update ran during verification.
The main audit blocked acting, observing, learning, checkpoint saving and
scenario generation, and preserved global RNG/settings and loaded states.
No scientific code or configuration changed; this data-only milestone did
not rerun preparation tests.

Record this milestone with user-authorized commit/push before starting
`zero_context / qr_dqn / seed 29` using the same immutable Colab package.
Main paper training and held-out test evaluation remain unstarted; announce
main training before it begins.
