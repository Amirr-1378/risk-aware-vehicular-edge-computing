# Own context chain 7 received verification 2026 12 06

The matched control `zero_context / qr_dqn / seed 29` completed
500 training episodes and 80 frozen final validation cases. The archive,
receipt, semantic journal and all 51 checkpoints passed offline inspection.
Seven of twelve chains and 357 unique checkpoints are verified. Five chains
and all 400 shared fixed-policy references remain outstanding. No partial-grid
performance comparison or superiority claim against greedy is published.

## Identity and progress

The original uploaded ZIP and receipt are preserved. Independent input copies,
received payload and audit evidence remain under ignored
`reports/colab-own-context-chain-7-bc5c7ff-20261206/`, with payload at
`received/zero_context/qr_dqn/seed-29/`.

| Identity | Value |
| --- | --- |
| Archive | `own-context-study-da20baf7606e4335b669c75027d5f939.zip` |
| Archive bytes | 56867224 |
| Archive SHA256 | `3433cc83059ea84ecca9441b0e657d75cf9d9e613a5f0039d5cd4bc0b255becb` |
| Payload files / ZIP members | 156 / 157 |
| Producer commit | `bc5c7ff05e15efa61a15d0c9dc2d073f7825830a` |
| Producer Python source | `4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd` |
| Own-context protocol | `e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e` |
| Scenario protocol | `0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22` |
| Session contract | `dcb7f82ebe1b8773c2f081dd9b60c573b49ca04b350f4b6dff67584404c3fe4a` |
| Final journal commit | `e0ef6e315b3f7cab72f755305429b8f89d22d3c3bbdcdeb03f4d780aa1ebd849` |
| Producer runtime | `f42fedce041862a177f3cd7fb86fefbd53557342af970b898cfd86e95f5b8463` |

Producer settings remain Linux/x86_64 CPython 3.13.18, Torch 2.14.1+cpu,
NumPy 2.4.6, one deterministic CPU thread. Receipt `training_executed=false`
refers to the exporter, not the already recorded training.

| Training episodes | Slots | Transitions | Updates | Online-model SHA256 |
| ---: | ---: | ---: | ---: | --- |
| 10 | 2099 | 175 | 144 | `643e6472c28e365c8889dd36ac2816dbf8022be7cac8f10ca9a329761e305b39` |
| 100 | 20826 | 1761 | 1730 | `e2c85147a5423900267afaeec5e98a4ea2732fcf8fe22a614d99be636cec29db` |
| 500 | 104011 | 8930 | 8899 | `5d3012311a9b402ed3789a8e7e748b5646d1a867e196d4f4fa9b02b035ff49c5` |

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

## Matched seed-29 risk-neutral control

Against [chain 6](own_context_chain_6_20261201.md), only algorithm and
agent_configuration differ in the outer contract; only algorithm differs
inside that configuration. Schema-5 inputs and all other controls match.
The neutral QR control has effective risk weight zero, while stored common
risk weight .5 and alpha .9 remain unchanged. QR-DQN + CVaR remains the
primary proposed algorithm; this chain is a predeclared control.

Against [chain 5](own_context_chain_5_20261201.md), differences additionally
include the declared representation/encoder fields. Width 98, feature order,
scales, architecture and remaining controls match. Complete initial mutable
training states match both seed-29 counterparts: online/target weights, empty
optimizer/replay, replay RNG, exploration state, counters and model modes.
Exploration seeds match as well. This establishes same-seed initial-state
pairing directly between Colab outputs, independent of local reconstruction.

Against the four seed-11 chains, contract differences are confined to agent
seed and declared representation/algorithm fields. Initial weights, replay
RNG and exploration seed differ across seeds. All 500 training scene
fingerprints/seed records and 80 validation identifiers/fingerprints/seed
records match each of the six counterparts in order. Exogenous inputs are
paired; realized actions, queues, channel draws, outcomes and training clocks
need not match.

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

A read-only collection view contains 1092 NTFS hard links to the seven verified
payloads. Never train into it or alter bytes/attributes through its aliases.
Link counts change, while all original payload bytes remain unchanged;
uploaded ZIPs and input copies remain independent. The collector reports
seven complete chains, five missing and missing references, with null
performance/primary/seed tables.

Evidence includes receipt, checkpoint/history/pairing/metric audits,
`collection_progress.json` and
`verification.json`. All previous evidence inventories remain unchanged.
No new physical episode or optimizer update ran during verification.
The main audit blocked acting, observing, learning, checkpoint saving and
scenario generation, and preserved global RNG/settings and loaded states.
No scientific code or configuration changed; this data-only milestone did
not rerun preparation tests.

Record this milestone with user-authorized commit/push before starting
`own_issued_context / qr_dqn / seed 29` using the same immutable Colab package.
Main paper training and held-out test evaluation remain unstarted; announce
main training before it begins.
