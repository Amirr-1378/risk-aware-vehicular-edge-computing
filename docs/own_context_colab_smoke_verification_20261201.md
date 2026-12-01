# Received own context Colab runtime check 2026 12 01

Amir's separate eight-episode Colab runtime check passed offline archive,
journal, full-drain, scientific-contract and all-five-checkpoint verification.
It completed four training episodes and four frozen validation episodes for
`own_issued_context / qr_dqn_cvar / seed 11`. This establishes successful
execution, saved-prefix continuation and receipt of this small check, without
a claim of convergence, superiority over greedy or paper readiness.

**The 12-chain own-context development study, its 400 shared references,
main training and held-out evaluation remain unstarted.** The small model,
checkpoint/replay and results do not initialize or contribute data to that study.
Primary cost/CVaR controls and the supplementary energy endpoint are unchanged.

## Received artifacts and identities

The original files remain untouched in Downloads. Exclusive byte copies and
the verified extracted payload are retained under ignored
`reports/colab-own-context-smoke-bc5c7ff-20261201/`. The archive contains 18
payload files plus its manifest: one contract, five checkpoint/report/commit
sets and one final report/commit pair. No member was executed as code.

| Identity | Value |
| --- | --- |
| Archive | `own-context-smoke-8073bd7cc62545c5943985809c78febe.zip` |
| Archive bytes | 1745135 |
| Archive SHA256 | `82b60acbd036e711878ea52378e9c65e3e567ad4525437e51e5ac66cad1fd2ab` |
| Producer commit | `bc5c7ff05e15efa61a15d0c9dc2d073f7825830a` |
| Producer Python source | `4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd` |
| Separate smoke protocol | `ee91053826da8a8b829657850444879f77f4bb6100b6005b8dd67aac5d47263c` |
| Scenario protocol | `0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22` |
| Contract SHA256 | `0d0a93d310dedaf544b165f35736aa99458260d7d7cc5f577efa87140671bac0` |
| Final journal commit | `95a87bb248e289f2ec6cae6869decce87782a161ad8f7faa8d73c0dad35c7e54` |
| Runtime identity SHA256 | `f42fedce041862a177f3cd7fb86fefbd53557342af970b898cfd86e95f5b8463` |

The recorded producer is Linux/x86_64, CPython 3.13.18 full build
`(main, Oct 26 2026, 15:28:15) [GCC 13.3.0]`, Torch `2.14.1+cpu`, NumPy
`2.4.6`, CPU/one Torch thread/deterministic algorithms. The ZIP/receipt and
current package agree on source identity; archived preflight and receipt
agree on runtime. The export receipt's `training_executed=false` describes
the exporter, not the already completed four training episodes.

## Progress and saved-prefix continuation

Amir reported the first one-episode invocation, then explicitly resumed for
the remaining three episodes. The received journal preserves that first
checkpoint, whose online-weight fingerprint matches the earlier chat output.
Its six committed generations are initialization, four training chunks and
one complete final validation cohort. No trace/episode was added locally.

| Training episodes complete | Training slots | Transitions seen / replay retained | Gradient updates |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 / 0 | 0 |
| 1 | 200 | 20 / 20 | 0 |
| 2 | 421 | 35 / 35 | 4 |
| 3 | 626 | 57 / 57 | 26 |
| 4 | 839 | 75 / 75 | 44 |

The update count is exactly `75 - max(16, 32) + 1 = 44`; no update occurs at
20 transitions. The target-refresh interval is 50 updates, so zero periodic
target refreshes in this small check is expected. Those long-run mechanics
remain covered by the earlier software tests, not newly exercised here.

Initial/first-checkpoint online weights:
`98558dec527cac29c8e97bbff5054296b151782d1be0393bb2f5ce66fbd79be1`.
Final online weights:
`5464ecc73ad7c88f7d4d2b563167e5c6d8d4989632b70f1edf246b5453766e4d`.
Four training episodes offered and completed 75 task instances. Final
validation offered and completed 119 task instances across all four profiles.
Five of those validation tasks arrived late; eventual completion remains
distinct from meeting a deadline.

The final validation generation retains the final training checkpoint's
progress/model identity and records no updates, exploration or clock advance.
Saved client proofs certify full drain, empty outstanding history and correct
mode. All five checkpoint metadata/progress/encoder/configuration/replay
records agree with their journal reports. Encoder schema 6 has 98 coordinates;
all retained samples have that schema. Network/optimizer/replay primitives
were loaded with the existing restricted `weights_only=True` loader, checking
finite parameters, optimizer settings, individual return scope and counters.

This verifies the received recorded continuation; it is not a new independent
one-shot-versus-resume numerical reproduction. No actual producer checkpoint
was advanced to compare its next update. Windows read-only inspection is
recorded separately from the Linux producer and does not relax exact source/
runtime resume guards or promise cross-platform bitwise training agreement.

## Supplementary metric availability

All four frozen validation records contain the existing complete-drain energy,
completion/miss counts and workload fields needed for
[energy per result received by deadline](deadline_energy_metric.md). The
numerator retains all modeled vehicle energy, including query, interrupted
attempts, late tasks and fallback. These rows document availability and
arithmetic only; there is one episode/profile and no greedy reference run.

| Profile | On-time / offered results | Vehicle mJ/on-time result | Deadline compliance % | Final-MEC workload % |
| --- | ---: | ---: | ---: | ---: |
| nominal | 18 / 19 | 6.553654 | 94.736842 | 31.199182 |
| high_load | 61 / 62 | 6.641193 | 98.387097 | 31.996654 |
| fast_servers | 18 / 19 | 5.651660 | 94.736842 | 18.305230 |
| harsh_channel | 17 / 19 | 7.120077 | 89.473684 | 24.370693 |

MEC workload is the existing final-executor CPU-workload share, not absolute
load, utilization or energy. No profiles/seeds are pooled into policy risk,
no baseline is relabeled/reused, and these tiny samples do not establish an
energy, mean-cost or CVaR improvement. Full study metrics retain every arm,
seed and profile with the original primary criterion.

## Verification evidence and next step

The existing receipt/journal/semantic validators were run on the received
bytes. The read-only audit additionally checks all checkpoint identities,
training warmup/update arithmetic, saved client proofs, complete cohort,
energy metric availability and unchanged input hashes. Acting, observing,
learning, checkpoint saving and new scenario/episode calls were blocked
during the audit. Learner snapshots, Python/NumPy/Torch RNGs and execution
settings were unchanged; no new training/evaluation/test trajectory ran.
No scientific implementation or configuration was edited. This data-only
milestone did not rerun the previous 77-test preparation suite.

Ignored evidence files include `inputs/`, `received/`, `receipt_audit.json`,
`checkpoint_audit.json`, `history_audit.json`, `supplementary_metrics.json`,
the read-only audit script and final `verification.json` in the evidence
directory above. They retain hashes separately from tracked documentation.

Next: commit/push this verified receipt milestone with Amir's authorization,
then guide the first fresh 500-episode development chain in the same pinned
Colab source/runtime. Give exact new-cell positions relative to existing
notebook cells. Start with one bounded invocation, not the whole grid at once.
Keep smoke and study roots separate; never warm-start from this small model.
Announce the later main-training milestone before it begins.
