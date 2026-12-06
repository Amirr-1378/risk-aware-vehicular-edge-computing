# Own context chain 9 received verification 2026 12 06

The first seed-47 replication `own_issued_context / qr_dqn_cvar / seed 47` completed
500 training episodes and 80 frozen final validation cases. The archive,
receipt, semantic journal and all 51 checkpoints passed offline inspection.
Nine of twelve chains and 459 unique checkpoints are verified. Three chains
and all 400 shared fixed-policy references remain outstanding. No partial-grid
performance comparison or superiority claim against greedy is published.

## Identity and progress

The original uploaded ZIP and receipt are preserved. Independent input copies,
received payload and audit evidence remain under ignored
`reports/colab-own-context-chain-9-bc5c7ff-20261206/`, with payload at
`received/own_issued_context/qr_dqn_cvar/seed-47/`.

| Identity | Value |
| --- | --- |
| Archive | `own-context-study-b272f4ef61254e6b9cd49689d049aff3.zip` |
| Archive bytes | 56200318 |
| Archive SHA256 | `35e0737c2ef85055d08226b63dde6f0020684dde98b8e334e5ce88017d3ce8cf` |
| Payload files / ZIP members | 156 / 157 |
| Producer commit | `bc5c7ff05e15efa61a15d0c9dc2d073f7825830a` |
| Producer Python source | `4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd` |
| Own-context protocol | `e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e` |
| Scenario protocol | `0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22` |
| Session contract | `0cb9cd0fd131f6558fc074fbb13d78f84bd7db3f44cd481c48ac0c34c7678a03` |
| Final journal commit | `808bf994117a9f6199187336dda9bb8e97b155544c00b4c825f9e3454474bc7d` |
| Producer runtime | `f42fedce041862a177f3cd7fb86fefbd53557342af970b898cfd86e95f5b8463` |

Producer settings remain Linux/x86_64 CPython 3.13.18, Torch 2.14.1+cpu,
NumPy 2.4.6, one deterministic CPU thread. Receipt `training_executed=false`
refers to the exporter, not the already recorded training.

| Training episodes | Slots | Transitions | Updates | Online-model SHA256 |
| ---: | ---: | ---: | ---: | --- |
| 10 | 2146 | 175 | 144 | `63cdd52b6f0da3f279cc56dcffc0756442e34799184f5efcff5ff4ee4c479329` |
| 100 | 20739 | 1761 | 1730 | `9b9df14d290ade3f9e22758c17be5ad6de430ba801e8f5ef4df86b01336b2eba` |
| 500 | 103927 | 8930 | 8899 | `5176689caf8fcb317eec20aade0bfb9be30484e2a2ee18670942f41ebf85ae64` |

All user-reported boundaries match. The journal contains initialization,
fifty ten-episode training chunks and one frozen final validation generation:
52 generations and 51 checkpoints. Restricted weights-only loading checked
model fingerprints, finite model/optimizer state, replay, counters, metadata
and client-boundary proofs without advancing the loaded agent. Final replay
size is 2048, cursor 738, with 177 target refreshes. All 8930 training tasks
completed. All retained current observations in every checkpoint have schema 6,
consistent with the declared own-issued-context encoder.

Validation retains 20 cases per profile: nominal 360 tasks, high_load 1469,
fast_servers 360 and harsh_channel 360 (2549 total). All offered tasks
completed after full drain; this is distinct from meeting every deadline.
Validation records no exploration, updates or training/model progress change.

## Fresh seed-47 replication

Against all eight received seed-11/29 counterparts, contract differences
are confined to agent seed and predeclared representation/algorithm fields.
For same-mode QR-CVaR counterparts (chains 1 and 5), only agent seed differs.
Only algorithm differs inside agent_configuration when comparing to neutral
QR. Source/runtime, architecture, width 98, feature order/scales and all
remaining learning and physical controls match.

The seed-47 initial checkpoint has zero training counters, empty replay and
optimizer state, and identical online/target weights. Its initial weights,
replay RNG and exploration seed differ from every seed-11/29 counterpart.
This supports fresh declared initialization rather than reuse of the smoke
model or a preceding trained checkpoint. Same-seed mode/algorithm pairing
requires the three remaining seed-47 controls and is not yet claimed.

All 500 training scene fingerprints/seed records and 80 validation
identifiers/fingerprints/seed records match each of the eight counterparts
in order. Exogenous inputs are paired; realized actions, queues, channel
draws, outcomes and training clocks need not match. Effective risk weight .5,
stored common risk weight .5 and alpha .9 remain unchanged for QR-CVaR.
This integrity milestone does not estimate context/risk effects or establish
superiority. No partial comparison of seed outcomes is published.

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

A read-only collection view contains 1404 NTFS hard links to the nine verified
payloads. Never train into it or alter bytes/attributes through its aliases.
Link counts change, while all original payload bytes remain unchanged;
uploaded ZIPs and input copies remain independent. The collector reports
nine complete chains, three missing and missing references, with null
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
`zero_context / qr_dqn_cvar / seed 47` using the same immutable Colab package.
Main paper training and held-out test evaluation remain unstarted; announce
main training before it begins.
