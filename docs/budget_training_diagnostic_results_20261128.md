# Budget training diagnostic results 2026 11 28

The fixed training-only diagnostic completed for all twelve archived budget chains. Each initial and final model was inspected on the same 339 training task keys from episodes 480 through 499, using each arm's own observations and historical transitions. No actor `act()` invocation, replay sample, backward pass, optimizer update, simulator step, new scenario or validation/test analytics occurred during the real audit. Models, targets, optimizer/replay/exploration state, counters, gradients, global RNGs and execution settings remained unchanged.

## Main findings

1. **Linear SNR remains extremely dominant in input magnitude, but final predictions are not exploding on this cohort.** SNR columns account for approximately 99.99999989% of squared input mass and 99.875–99.904% of the first-layer absolute input/weight terms. Initial valid-action atoms reach 164145–188265 in absolute magnitude; final maxima are 2.347–2.651, with bootstrap-target maxima 3.249–3.491. Raw geometry is still imbalanced, but large initial predictions are not evidence of a continuing final-checkpoint overflow.
2. **Log-SNR controls initial numerical magnitude.** Its SNR squared-input shares are 2.614–2.696% and first-layer term shares 6.123–6.664%. Initial maximum atom magnitude is 1.602–3.066 and final maximum 2.043–2.774. This agrees with the intended numerical transform, but does not explain the entire remaining gap to greedy.
3. **Risk-sensitive ranking changes are seed-dependent.** For QR-CVaR on the linear representation, switching mean to half-mean/half-CVaR changes 191/339, 3/337 and 5/337 choice states for seeds 11, 29 and 47. For log-SNR QR-CVaR, the corresponding counts are 53/337, 29/339 and 37/339. The effective risk control is active, rather than uniformly ignored, but its influence is not consistent across seeds. For neutral QR, configured risk-versus-mean differences are exactly zero as required; the half-risk calculation is only a counterfactual diagnostic.
4. **Quantile crossing is not a sufficient explanation of performance.** Adjacent crossing fractions are 0.348–1.679% for linear and 15.210–19.688% for log-SNR, yet the completed study's descriptive cost comparison favored log-SNR on average. Neither crossing counts nor finite predictions establish empirical return calibration or a superior policy.
5. **Target updates and clipping are happening.** All chains retain 8899 recorded optimizer updates and 177 target refresh flags. Pre-clipping norm exceeds the configured limit in 20.823–32.093% of linear updates and 39.016–55.085% of log-SNR updates. This records clipping demand, not failure of the clipping operation. The earlier tiny-run explanation that no target refresh had yet occurred no longer applies.

The completed [performance study](learning_budget_results_20261128.md) still shows no mean-cost or CVaR win over cached combined-cost greedy. This numerical audit does not reverse that result or justify automatic adoption, a new training budget or a change to the objective.

## Fixed cohort and interpretation

The [diagnostic specification](budget_training_diagnostics.md) fixed the last twenty complete training episodes before numerical forward passes. Replay ring chronology was reconstructed from total seen count, cursor and per-episode transition counts, then observations were ordered by episode/user/task. All declared tasks were present; no cohort was shrunk or resampled. Every final replay retains 2048 of 8930 total transitions, but only the declared 339 complete-task transitions enter numerical analytics. This is a fixed late-training cohort, not all historical training experience.

The common task/cohort fingerprint is:

`4aed54b18ef631861008a7a34f0edf7d745dbc8bc75ae4228ecd3785b5c06738`

Task keys, exogenous seeds and scenario fingerprints match across all arms. Observations, actions and interval costs differ with each arm's trajectory, so these are not identical input tensors or independent replications. Initial and final networks use the same samples within each arm, while each uses its own frozen target network. Retrospective losses therefore do not share an independently fixed supervised target distribution.

Journal validation artifacts are read and hashed for integrity only. The diagnostic reads only training-chunk records for analytics; changing validation outcomes in a correctly rehashed unit fixture leaves all training diagnostics unchanged. No shared reference report is used.

## Input and output scale for every chain

Atom and target magnitudes are absolute maxima over valid actions or target atoms. Loss is the batch-weighted QR Huber diagnostic, which sums 51 predicted-quantile terms; it is not an episode objective or a historical minibatch loss. Initial/final values are retrospective self-bootstrap measurements, not convergence evidence.

| Representation | Algorithm | Seed | SNR squared mass % | SNR first-layer terms % | Initial atom max | Final atom max | Final target max | Initial fixed loss | Final fixed loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| linear_v3 | qr_dqn | 11 | 99.999999890 | 99.9037 | 188264.9219 | 2.5679 | 3.2487 | 59438.3635 | 2.7716 |
| linear_v3 | qr_dqn | 29 | 99.999999890 | 99.8753 | 169889.6094 | 2.4658 | 3.3474 | 53266.4444 | 2.8994 |
| linear_v3 | qr_dqn | 47 | 99.999999889 | 99.8899 | 164144.5781 | 2.5396 | 3.3501 | 64899.1663 | 2.9229 |
| linear_v3 | qr_dqn_cvar | 11 | 99.999999889 | 99.8880 | 188264.9219 | 2.3882 | 3.2687 | 60732.2137 | 3.1356 |
| linear_v3 | qr_dqn_cvar | 29 | 99.999999889 | 99.8766 | 169889.5938 | 2.3468 | 3.4726 | 53013.6876 | 2.6833 |
| linear_v3 | qr_dqn_cvar | 47 | 99.999999888 | 99.8883 | 164144.5781 | 2.6506 | 3.4909 | 64065.2034 | 2.7068 |
| log_snr_v4 | qr_dqn | 11 | 2.641625345 | 6.5917 | 3.0663 | 2.4332 | 2.9604 | 3.3789 | 1.7889 |
| log_snr_v4 | qr_dqn | 29 | 2.695883984 | 6.6642 | 1.6017 | 2.7395 | 3.0686 | 2.2340 | 1.8852 |
| log_snr_v4 | qr_dqn | 47 | 2.613585987 | 6.4062 | 1.8587 | 2.3054 | 2.7869 | 2.2525 | 1.4534 |
| log_snr_v4 | qr_dqn_cvar | 11 | 2.638856575 | 6.5638 | 3.0663 | 2.7744 | 3.1055 | 2.9979 | 1.8750 |
| log_snr_v4 | qr_dqn_cvar | 29 | 2.674603967 | 6.1229 | 1.6017 | 2.7136 | 2.7461 | 2.0919 | 1.8015 |
| log_snr_v4 | qr_dqn_cvar | 47 | 2.657595423 | 6.2998 | 1.8587 | 2.0430 | 2.2715 | 2.1591 | 1.0956 |

The recorded discounted interval-cost maxima on these arm-specific cohorts range from 0.955 to 1.522. An interval cost is not an upper bound on a future multi-decision return. Comparing network atoms to that scalar alone would be an invalid calibration test. All terminal/zero-discount bootstrap targets equal the corresponding recorded discounted interval cost in float32, as expected.

## Ranking and distribution diagnostics

Crossing uses adjacent unsorted quantile-index pairs for valid actions. Negative atoms are approximations to nonnegative costs and were counted without clipping. Risk changes are divided by states with at least two valid destinations; forced MEC states do not enter that denominator. The final residual is the recorded-action online atom mean minus its bootstrap-target mean, not error against an independent future return. Historical replay actions can differ from current rankings because of exploration and earlier weights.

| Representation | Algorithm | Seed | Crossing % | Negative atom % | Half-risk changes / choice states | Configured changes | Recorded updates above clip % | Mean bootstrap residual |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| linear_v3 | qr_dqn | 11 | 1.1970 | 0.033406 | 120/336 | 0 | 32.0935 | -0.027901 |
| linear_v3 | qr_dqn | 29 | 0.3483 | 0.110405 | 20/337 | 0 | 26.5198 | -0.039681 |
| linear_v3 | qr_dqn | 47 | 1.6792 | 0.001423 | 83/338 | 0 | 25.3624 | -0.035908 |
| linear_v3 | qr_dqn_cvar | 11 | 0.9823 | 0.086889 | 191/339 | 191 | 24.5646 | -0.041559 |
| linear_v3 | qr_dqn_cvar | 29 | 1.4985 | 0.033555 | 3/337 | 3 | 23.9128 | -0.028719 |
| linear_v3 | qr_dqn_cvar | 47 | 0.9250 | 0.007074 | 5/337 | 5 | 20.8226 | -0.033679 |
| log_snr_v4 | qr_dqn | 11 | 19.3290 | 0.083287 | 41/338 | 0 | 49.2752 | -0.156467 |
| log_snr_v4 | qr_dqn | 29 | 15.2104 | 0.019921 | 49/337 | 0 | 47.5671 | -0.004257 |
| log_snr_v4 | qr_dqn | 47 | 19.6884 | 0.019706 | 30/339 | 0 | 39.0269 | -0.019592 |
| log_snr_v4 | qr_dqn_cvar | 11 | 18.2660 | 0.040443 | 53/337 | 53 | 55.0848 | -0.134751 |
| log_snr_v4 | qr_dqn_cvar | 29 | 15.4422 | 0.007084 | 29/339 | 29 | 48.6010 | -0.050941 |
| log_snr_v4 | qr_dqn_cvar | 47 | 19.4440 | 0.032562 | 37/339 | 37 | 39.0156 | -0.027626 |

Mean signed bootstrap residuals range from -0.1565 to -0.0043, but a small residual against a self-generated target is not proof of correct future-return prediction. Target-network age, function approximation, historical behavior and task/state distribution can affect these descriptions. The source of the greedy performance gap is not established by this audit alone.

## Next bounded diagnostic

Keep the completed budget study and all current controls fixed. The next useful check is a separately declared **training-trajectory return diagnostic**: reconstruct logged per-user future costs on complete training episodes and compare those historical behavior-continuation returns with predicted mean/quantile values and action rankings. Explicitly distinguish those logged returns from current-policy values, counterfactual action values and held-out calibration. This can examine whether finite self-bootstrap estimates track recorded future costs without adding a teacher or retraining. It has not been run as part of the present audit.

Independent User Vehicle decisions, information-only MEC, individual returns, QR-DQN + CVaR, alpha .9, risk weight .5, weights .60/.25/.15, plain EDF, channel/mobility/queue/energy models and the strong greedy baseline remain unchanged. No teacher, team return, centralized MEC assignment, new actor feature or reward shaping was introduced. Main training remains a later, explicitly announced Colab milestone after calibration and a frozen paper protocol.

## Provenance, preservation and tests

The diagnostic is a new experiment-side reader, not a modification of the archived learner or simulator. Archived producer source and runtime are bound separately from the new auditor source. Exact Torch, encoder, cost/scope and checkpoint-metadata guards were retained; no experiment was resumed. Read-only Windows inspection is not a claim of bitwise Linux training reproduction.

| Evidence | SHA256 |
| --- | --- |
| Archived producer Python source | `2abe684318cd33323bb2e94a5db41a2bef7e974028fc56355a607b8bde8a50a6` |
| Auditor Python source | `acc7e2eb7ef68efa33511063bbe4ac65c4ff13e4c0c7385215776cbc09b03ae2` |
| Pre-forward declaration | `937ed17e61e295ab27994735fc07924df514067842fec363577ee59e5a65f55b` |
| Specification at declaration | `a20c3129aa78ea3110d84485452adf22ab5531e6003f4aef5222758a62187f9f` |
| Diagnostic manifest | `f04abddc7476bb79faa05040691209fe6ad488ea963f3ddf0a2dd51a720d7868` |
| Execution controls | `19e7e7c01a2e8ee07873bfb84a9501c08026dfb1a64594eb65354ae8008afa0c` |
| Summary | `9713e9082a8407a3cfd8155edaba738c3381393a3ac6c0e6d2a80e9e270f837a` |

| Representation | Algorithm | Seed | Full diagnostic JSON SHA256 |
| --- | --- | ---: | --- |
| linear_v3 | qr_dqn | 11 | `db077831cc019c78232b96b73b8f802191d9acb32b2159c9ee53b157d77df3ea` |
| linear_v3 | qr_dqn | 29 | `22f5eed6ea25b73cf0eec2e610291c392df903253c6b69350f28aec7dd5c67b2` |
| linear_v3 | qr_dqn | 47 | `a87744010e6d11a430f37dbd775e070c64527f8a861dec6dbedfff017ea72b84` |
| linear_v3 | qr_dqn_cvar | 11 | `082c5242c1880fb4228730ddbfd9a7a286c633e4c3816454b3d998a6331dd123` |
| linear_v3 | qr_dqn_cvar | 29 | `5d3d626edf64ca194185d8daae05735fcfa08d38eab8ca37a7cbb468b30c55ba` |
| linear_v3 | qr_dqn_cvar | 47 | `54deb753664ccbb108eb2e60223c0362854686a47e11bb6708a8998b87b9cd7e` |
| log_snr_v4 | qr_dqn | 11 | `3c13d0865a2599ee294707a78640985a67a6e573ccbda5870ea11c4cd4d16a88` |
| log_snr_v4 | qr_dqn | 29 | `cc8c1348bec33c7c63da66b6a04bdaa1e60642d72b6ae52d258893d3d212866b` |
| log_snr_v4 | qr_dqn | 47 | `dcb154e11f0fc49c04b012a3f072399dc1b9719c5cfb211801dabeaf3a890565` |
| log_snr_v4 | qr_dqn_cvar | 11 | `5cc0489202b79c5e2bb4a5459e71a2c8749ac06cf32eb404126c5221b7aa1637` |
| log_snr_v4 | qr_dqn_cvar | 29 | `e072ef27c1b27794ff4ec68a5ab7fd554f155a745cc14a17ed962e1226a3a623` |
| log_snr_v4 | qr_dqn_cvar | 47 | `d1dabd00905fc29462c4a1b7713115d5aeca14e0e3702017ddc90ceeba9c9d4d` |

Local evidence is ignored under `reports/budget-training-diagnostics-v1-20261128/`; the declaration is `reports/budget-training-diagnostic-plan-20261128.json`. Source journals were reverified after numerical inspection, and the process guard forbade actor decisions, replay sampling, backward/optimizer operations, simulation and scenario generation throughout the real diagnostic.

Executed targeted checks:

```powershell
$env:PYTHONPATH = "src;.;tests"
.\.venv\Scripts\python.exe -m unittest test_budget_training_input_audit test_training_input_audit -v
```

All 25 tests passed: ten new checks plus fifteen existing training-input checks. They cover wrapped/partial replay chronology with repeated task IDs and empty episode boundaries, complete-cohort failure, by-hand crossing/risk-choice/terminal-residual formulas, masked-atom exclusion, neutral-risk preservation, all-arm cohort matching, read-only/global-RNG invariants, output exclusivity, corruption/metadata guards, rejection of team/teacher/centralized contracts and incomplete budgets, and validation-value isolation. Tiny synthetic learner/environment fixtures were created for unit tests only; the real twelve-chain audit performed no training or physical evaluation. The full earlier test suite was not rerun for this isolated new reader.

Both READMEs reflect this milestone. Commit and push the new reader, tests, specification and results with Amir's authorization before implementing the next declared diagnostic.
