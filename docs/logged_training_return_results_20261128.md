# Logged training-return diagnostic results 2026 11 28

All twelve archived chains passed the [declared diagnostic](logged_training_return_diagnostics.md).
The same 339 task keys from complete training episodes 480–499 were retained
in every arm. Each arm contains 60 complete owner chains, 60 terminal and
279 nonterminal transitions. Returns reconcile with the original per-user
ordinary and discounted cost ledgers, including separately preserved
pre-decision prefix costs. No new training, physical evaluation, simulation,
replay sampling or validation/test analytics ran during the actual audit.

## Findings and limits

1. **Final predictions agree more closely with recorded returns than the
   initial predictions in every arm.** Mean pinball falls from 670.15–862.79
   to .17575–.19259 for linear inputs and from .41004–.44598 to
   .15255–.17474 for log-SNR. These are retrospective scores on training
   observations, not learning curves or evidence of policy improvement.
2. **Substantial discrepancies remain despite the small self-bootstrap
   residuals reported previously.** Final mean absolute mean-versus-return
   differences are .48597–.52697 for linear and .39403–.46371 for log-SNR.
   Mean logged returns across arms are .82227–.93355. The difference in
   these fixed-cohort scores does not by itself select an encoder or prove
   calibration on unseen data.
3. **The sign depends on the representation and retrospective stratum.**
   Linear mean predictions exceed logged returns on average by
   .16045–.17761. Log-SNR signed differences range from -.09487 to +.05809.
   All arms overpredict the terminal stratum on average (.39288–.82695).
   Nonterminal signed differences are +.02334–.04925 for linear and
   -.19976–-.05771 for log-SNR. This does not establish a terminal-bootstrap
   bug: termination is selected retrospectively by the absence of a later
   user decision, and the actor cannot observe realized future arrivals.
   The existing encoder excludes absolute episode time/remaining arrival
   horizon; it already represents a partially observed problem. No clock,
   horizon feature or future-workload information was added.
4. **Marginal quantile agreement is imperfect on these logged trajectories.**
   The largest distance of a nominal tau outside its strict/inclusive
   coverage interval is .17708–.27772 across arms. This is a descriptive
   fraction, not a significance test or a conditional/current-policy
   calibration finding. Quantile indices are retained without sorting;
   strict/inclusive fractions and exact ties are stored for all 51 indices.
5. **Historical actions and present choices are different objects.** Final
   configured masked choices match 170–289 of the 339 historical actions.
   All selected historical decisions used epsilon .05, and learner weights
   changed during collection. Every score below uses predictions for the
   action actually taken, even where today's choice differs. A matching
   present choice does not make its entire historical continuation follow
   the present policy. Unchosen-action outcomes remain unidentified.

The completed [learning-budget result](learning_budget_results_20261128.md)
is unchanged: no declared learned row beats combined-cost greedy on mean
cost or CVaR. These diagnostics narrow the prediction question; they do not
identify a single causal explanation of that performance gap or justify
extending losing runs until they win.

## Every arm: logged return and prediction discrepancy

G denotes accumulated dimensionless individual cost from the decision to
termination under its own historical continuation. Q denotes the mean of
the recorded action's 51 predicted atoms. MAE is mean absolute Q-minus-G.
Rows use the same task keys but different observations/actions/returns
across arms. They are neither independent state samples nor paired
counterfactual outcomes. No returns are pooled into a policy-CVaR estimate.

| Representation | Algorithm | Seed | Mean G | Final mean Q-G | Final MAE | Initial pinball | Final pinball |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| linear_v3 | qr_dqn | 11 | .900575 | .175807 | .507993 | 799.412087 | .185024 |
| linear_v3 | qr_dqn | 29 | .905095 | .177610 | .506719 | 670.154703 | .185245 |
| linear_v3 | qr_dqn | 47 | .926191 | .160455 | .525028 | 857.335651 | .191095 |
| linear_v3 | qr_dqn_cvar | 11 | .933550 | .177612 | .526970 | 825.373152 | .192587 |
| linear_v3 | qr_dqn_cvar | 29 | .891746 | .169526 | .496152 | 698.608493 | .181977 |
| linear_v3 | qr_dqn_cvar | 47 | .892078 | .171453 | .485972 | 862.787100 | .175752 |
| log_snr_v4 | qr_dqn | 11 | .843815 | -.094870 | .400818 | .431664 | .152553 |
| log_snr_v4 | qr_dqn | 29 | .870974 | .058094 | .463712 | .445985 | .174742 |
| log_snr_v4 | qr_dqn | 47 | .853362 | -.024197 | .425640 | .424536 | .161725 |
| log_snr_v4 | qr_dqn_cvar | 11 | .834259 | -.042666 | .412230 | .421683 | .157274 |
| log_snr_v4 | qr_dqn_cvar | 29 | .830817 | .033748 | .409401 | .427232 | .153406 |
| log_snr_v4 | qr_dqn_cvar | 47 | .822273 | -.082410 | .394034 | .410044 | .152769 |

Pinball is averaged over samples and quantiles with tau=(i+.5)/51. It is
not the learner's Huber loss or the physical episode objective. Initial
and final networks use exactly the same G labels within an arm. These
labels are reconstructed for diagnosis only; none enter replay or training.

| Representation | Algorithm | Seed | Terminal mean Q-G | Nonterminal mean Q-G | Current choice matches / 339 | Maximum marginal coverage gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| linear_v3 | qr_dqn | 11 | .764297 | .049250 | 289 | .270953 |
| linear_v3 | qr_dqn | 29 | .797407 | .044321 | 272 | .271820 |
| linear_v3 | qr_dqn | 47 | .798038 | .023340 | 228 | .277720 |
| linear_v3 | qr_dqn_cvar | 11 | .826954 | .037968 | 264 | .259327 |
| linear_v3 | qr_dqn_cvar | 29 | .788439 | .036426 | 214 | .275985 |
| linear_v3 | qr_dqn_cvar | 47 | .777304 | .041163 | 278 | .266268 |
| log_snr_v4 | qr_dqn | 11 | .392878 | -.199763 | 183 | .177078 |
| log_snr_v4 | qr_dqn | 29 | .596598 | -.057713 | 180 | .252039 |
| log_snr_v4 | qr_dqn | 47 | .489052 | -.134573 | 172 | .226531 |
| log_snr_v4 | qr_dqn_cvar | 11 | .443068 | -.147125 | 203 | .179334 |
| log_snr_v4 | qr_dqn_cvar | 29 | .523025 | -.071473 | 170 | .198074 |
| log_snr_v4 | qr_dqn_cvar | 47 | .431282 | -.192881 | 174 | .194951 |

## Preservation, provenance and verification

The experiment-side reader reconstructs `G_i = c_i + b_i*G_next`, where c_i
is the relative-start discounted interval cost and b_i is zero at termination
or gamma raised to the actual decision-gap duration. The archived gamma is
one. Exact observation/timestamp continuity, complete task/action coverage,
historical epsilon clocks, terminal boundaries and ledger conservation all
passed. Prefix costs are retained in episode totals and excluded from the
first decision's future return. Each interval includes all of that owner's
costs, not just those of the task named in its observation.

All initial/final online/target weights, optimizer/replay/exploration state,
counters, gradients, global RNG/settings and source journals stayed intact.
Acting, observation/learning, replay sampling, backward/optimizer operations,
simulator steps and scenario generation were blocked during the real run.
The independent report verification recomputed returns, mean discrepancies,
pinball, strict/inclusive coverage and ties, and verified all report hashes.
There are no new physical episodes or gradient updates.

Producer source/runtime remain distinct from the auditor's; no exact-resume
guard was relaxed and no archived experiment was resumed. Numerical reading
on Windows is not a claim of Linux training reproduction. The pre-forward
declaration bound the fixed cohort and specification before the real run.
Its specification remains unchanged after execution.

| Evidence | SHA256 |
| --- | --- |
| Archived producer Python source | `2abe684318cd33323bb2e94a5db41a2bef7e974028fc56355a607b8bde8a50a6` |
| New auditor Python source | `08a93be48ac7ebc383b6913d45fee8c1b5cbad70d623f18e720965b144450b9a` |
| Pre-forward declaration | `f78b78f4ffd2a23e93b6d9d6bf053d4f14d0286806fa7f176700c24a97b9be58` |
| Specification at declaration | `1c1298931cb2db51cb0f611d0af2dea5310f055e80addac26b993d957db7cce9` |
| Common episode/user/task cohort | `4aed54b18ef631861008a7a34f0edf7d745dbc8bc75ae4228ecd3785b5c06738` |
| Manifest | `fa78b546d9c4841fe6f5cdcdaf3ead45b14af22348e7a646795657383b60388a` |
| Execution controls | `97ebaadfebc12131ef49ebffc99c6fffd87aa9b007b9a912a80c35214174dbd0` |
| Summary | `ded84c3ba81dbc619df8b9c3de75400e79e30c4eb9333b972616e53fe2b8fe46` |

| Representation | Algorithm | Seed | Diagnostic JSON SHA256 |
| --- | --- | ---: | --- |
| linear_v3 | qr_dqn | 11 | `c74ffc3447169f04ce54fa70487c84d03b8390e55c12d70aefcc09f4c585671b` |
| linear_v3 | qr_dqn | 29 | `7c1192b63f5239f04731938f2d9a2d394fb68fe7f858395a797d860081fe3082` |
| linear_v3 | qr_dqn | 47 | `4c91ac7cc8f10e3608798086b63164635cb32e4e25c6c9df291fbb03f542e9c3` |
| linear_v3 | qr_dqn_cvar | 11 | `7e525af67e733a53f09c0356acee6135d4f80d1b980fbbdbd9fb3e6fe3581748` |
| linear_v3 | qr_dqn_cvar | 29 | `cef0d3e36281651b4b330853807926201ffb270849c9ef894e30c1918a2b8291` |
| linear_v3 | qr_dqn_cvar | 47 | `40c405e5e4ffc8df313efe966c7e216ee94bd961b54892d85c284df03477c792` |
| log_snr_v4 | qr_dqn | 11 | `8a019e83988dfb4d3e9db3ea175f644b948efcf6b65a7273ca357116e599854f` |
| log_snr_v4 | qr_dqn | 29 | `21fa11adce1f08b6f9d8ecc08ad4c896a1548e9f8cfc928ef268a66598452dcf` |
| log_snr_v4 | qr_dqn | 47 | `c2eb347f3ce2e38388ca0afa4685cd02588327319792c978aa4d2384b1b34db1` |
| log_snr_v4 | qr_dqn_cvar | 11 | `ea2126e9ab9043551a5495bb70ebc360fd50b8a6b24d64d46c9cda29b6611b67` |
| log_snr_v4 | qr_dqn_cvar | 29 | `18a96e98980b42eee9424586e3debc378224e4ed73dc4ece65540c991085298d` |
| log_snr_v4 | qr_dqn_cvar | 47 | `3cb455911c9352940fb596112d192eb0d0c58f7251d2baf527fde0d139cfbefd` |

Local evidence is ignored under
`reports/logged-training-return-diagnostics-v1-20261128/` (full quantiles,
strata, owner chains, manifest, controls, summary and final verification).
The declaration is `reports/logged-training-return-plan-20261128.json`.

Fourteen new targeted tests passed, together with the prior twenty-five
training-input tests. Hand examples cover owner isolation, prefix exclusion,
irregular/zero discounts, empty owner chains, continuity/termination guards,
pinball, unsorted quantile indices, exact ties and recorded-action gathering
when the present choice differs. Tiny four-arm training fixtures verify
unchanged source/model/RNG state, complete cohort identity, exclusive output,
corruption/metadata guards and isolation from validation outcomes. Those
fixtures are unit tests; the real twelve-arm audit performed no training.
The full earlier repository suite was not rerun for this isolated reader.

```powershell
$env:PYTHONPATH = "src;.;tests"
.\.venv\Scripts\python.exe -m unittest test_logged_training_return_audit -v
.\.venv\Scripts\python.exe -m unittest test_budget_training_input_audit test_training_input_audit -v
```

## Next step and method boundary

Before another training plan, review which aspects of remaining workload,
episode horizon, stale observations and other users' behavior the independent
actor can causally observe. Treat the terminal/nonterminal contrast as a
question about prediction and observability, not a reason to inject future
arrivals or a hidden-state teacher. Use that review to predeclare one matched
development hypothesis and its controls; do not silently add training,
change the encoder or choose a best seed/checkpoint from this study.
Physical calibration with source provenance and the adapted paper/query-free
MEC comparisons still precede a frozen paper protocol and held-out testing.

Independent User Vehicle decisions, information-only MEC, individual returns,
cost v2 (.60/.25/.15), plain EDF, QR-DQN + CVaR (.9/.5), default linear
encoder, physical models and strong greedy control remain unchanged. Main
training has not started and must be announced before running in Colab.
Both READMEs are updated. Commit/push this verified milestone with Amir's
explicit authorization before moving on.
