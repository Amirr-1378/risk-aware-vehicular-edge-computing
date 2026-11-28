# Budget-chain training-only diagnostics

This fixed diagnostic follows the completed
[development learning-budget study](learning_budget_results_20261128.md).
It investigates numerical scale, action rankings and bootstrap consistency;
it does not train, evaluate a policy, change the method or extend the completed
training budget. It is separate from the small-session audit because the
500-episode journals have different chunk and validation boundaries.

## Declared cohort and checkpoints

Before inspecting numerical outputs, fix the following rule for all twelve
representation/algorithm/seed arms:

- Load the archived initialization and final-500-training-episode checkpoints.
- Use every task from training episode indices 480 through 499, the final
  twenty complete training episodes, without filtering or replay sampling.
- Reconstruct retained replay chronology from its ring cursor and total seen
  count. Map global insertion ordinals to training episodes using the complete
  recorded per-episode transition counts. Task IDs alone are insufficient:
  they repeat across episodes.
- Require all selected episode/user/task keys to be retained, and sort them
  by episode index, user ID and task ID. Fail rather than shrink the cohort,
  replace tasks or choose different episodes.
- Require the same keys, scenario fingerprints and exogenous seeds across all
  twelve arms. Observations, historical actions and costs remain those of
  each arm's own trajectory; matched task keys do not imply equal states.
- Evaluate initial and final networks on that arm's same fixed cohort.

The final replay retains only 2048 of 8930 training transitions; this audit
does not claim to reconstruct all historical training observations. The fixed
last-twenty rule is chosen for a complete retained training window at the
declared final checkpoint, not from validation performance. In tiny tests
the same rule uses the explicitly supplied smaller episode count.

## Numerical definitions

Reuse the tested `audit_agent_inputs` helper for named current/active-next
feature statistics, SNR squared-input and first-layer absolute-term shares,
valid-action quantiles and scores, interval costs, bootstrap targets, and
fixed-cohort quantile Huber loss. See
[the existing formula definitions](training_input_diagnostics.md).
No scales are fitted, clipped or changed. Present-but-masked server features
remain inputs; masked actions are excluded from prediction statistics.

Additional diagnostics are:

1. **Adjacent quantile crossing fraction:** number of valid-action adjacent
   output-index pairs with `q[i] > q[i+1]`, divided by their count. Indices are
   the original quantile fractions; predictions are not sorted for this check.
   This is a description, not proof that QR learning is invalid.
2. **Negative valid-atom fraction:** negative atoms divided by all valid-action
   atoms. Actual physical costs are nonnegative, but predictions are
   approximations; a negative estimate is not silently clipped or corrected.
3. **Mean-versus-half-risk rank changes:** compare the mask-valid argmin of
   mean atoms with the argmin of `.5*mean + .5*upper_CVaR_.9`. This is a
   counterfactual ranking diagnostic, including for neutral QR; it does not
   modify its effective risk weight. Also report changes under each model's
   actual configured risk weight, zero for QR and .5 for QR-CVaR.
   The disagreement fraction uses observations with at least two valid
   actions; when none have a choice that fraction is undefined, not zero.
4. **Signed mean bootstrap residual:** recorded-action online atom mean minus
   the existing frozen bootstrap-target atom mean. Positive means larger
   online predictions relative to that target. This is not error against an
   independently observed future return or a convergence/calibration test.
5. **Terminal atom residual:** recorded-action atoms minus the recorded
   discounted interval cost for zero-bootstrap-discount transitions. Assert
   their target atoms equal that cost exactly in the existing float32 dtype.

Historical replay actions may include exploration and earlier network states;
disagreement with a current deterministic ranking is not an error by itself.
Recorded losses, pre-clipping gradient norms, fraction above the fixed clipping
limit and target-refresh counts are separate from retrospective cohort losses.
Large pre-clipping norms do not establish a clipping failure. The tool does
not claim empirical quantile calibration against independent realized returns.

## Execution and preservation

```text
python -m experiments.run_budget_training_input_audit --study-dir reports/learning-budget-analysis-5d8845b-20261128/read-only-collection-layout --output-dir reports/NEW-budget-training-diagnostics --cohort-episodes 20 --expected-archive-source-sha256 2abe684318cd33323bb2e94a5db41a2bef7e974028fc56355a607b8bde8a50a6
```

The canonical study directory may be the read-only local collection layout.
It must never be used as a training destination. Output must be fresh and
outside it; partial diagnostic output is preserved on errors. The wrapper
keeps every declared arm and requires a common archived source/runtime and
cohort identity. It does not read the shared fixed-reference report.

Journal integrity scans hash all committed artifacts and parse JSON, including
validation files. Only training-chunk reports, selected training replay and
initial/final model states enter analytics. Changing validation metrics in a
correctly rehashed fixture must not change numerical diagnostic results.
No actor `act`/`observe`/`learn`, replay sampling, backward pass, optimizer step,
simulator step or new scenario generation is used during an audit.

Restricted weights-only checkpoint loading retains existing encoder, cost,
scope and exact Torch-version checks. Archived source/runtime and new auditor
provenance are recorded separately; adding this diagnostic changes the auditor
Python-source fingerprint without relabeling old producer checkpoints.
Read-only Windows loading is not exact Linux training continuation. Models,
targets, optimizer/replay/exploration state, counters, modes, gradients, global
RNGs and execution settings are checked unchanged, and journals are reverified.

Independent User Vehicle decisions, information-only MEC, individual returns,
QR-DQN + CVaR, alpha .9, risk weight .5, objective weights .60/.25/.15, plain
EDF, physical models and the strong greedy baseline remain unchanged. No
teacher, imitation, team return or central assignment is introduced. Outcomes
will motivate a separately declared next hypothesis, not retrospective
parameter selection or extension of the completed study. Main training remains
a separately announced Colab milestone; held-out test trajectories stay closed.
