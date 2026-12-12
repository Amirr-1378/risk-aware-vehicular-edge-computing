# Colab handoff for the paired SV-load study

The session driver uses the paired plan with its pinned seed schedule and
the episode-boundary journal used by earlier development studies. It
binds the session to its arm, seed, source, CPU runtime and protocol.
Study and smoke sessions use distinct directories and seed namespaces.
[Paired training plan](sv_load_training_mixture_plan_20261212.md)

The study advances one requested arm and seed at a time. Training
checkpoints contain the online and target networks, optimizer, replay and
random streams. Final validation evaluates only the model saved after
episode 500 on the 400 pinned cases. It records the five endpoints,
per-action quantiles, realized same-owner returns, and calibration
statistics. It verifies full drain and leaves the learner state unchanged.
The historical fixed-policy archive supplies the case-matched references
for analysis after the six chains are collected.

The journal retains each committed chunk. A terminated process can resume
from the last complete chunk using the same source, runtime and output
directory. Final validation is committed as one report. If interrupted
before publication, evaluation restarts from the final checkpoint.
An incomplete artifact write requires copying the verified prefix into
a new destination. Keep the failed directory for inspection and use one
writer per chain.
[Existing verified-prefix recovery workflow](colab_development.md#explicit-recovery-and-storage-limits)

## Package and first runtime check

The builder creates `source.zip`, `colab_sv_load_mixture.ipynb`,
`START_HERE_FA.md` and `manifest.json` in a fresh folder. It archives the
exact supplied Git commit and binds the notebook to the archive and
scientific-source hashes. The setup cell verifies the archive before
extraction, then checks the CPU runtime and expected plan. Mounting Drive,
smoke checkpointing and study execution are explicit, disabled by default.
[Bundle builder](../notebooks/prepare_sv_load_colab.py) ·
[Persian cell-by-cell guide](../notebooks/sv_load_colab_guide_fa.md)

Run the builder from the repository root with the approved full Git SHA.

```powershell
$env:PYTHONPATH = 'src;.'
.\.venv\Scripts\python.exe -m notebooks.prepare_sv_load_colab --commit <full-commit-sha> --output-dir reports/NEW-sv-load-colab
```

The independent test compares four toy-scope smoke training episodes
with a two-plus-two resume and checks identical model, optimizer,
replay, random state and validation output. It verifies a matched
initialization across arms and the published quantile and endpoint
fields. The study inputs match the sealed validation cohort in all ten
profiles. The 37 selected session, resume, protocol and calibration
tests passed. The smoke fixtures live in temporary test journals. The
500-episode study chains and held-out test remain unopened. Amir's
Colab Drive smoke check is the next execution milestone.
[Session driver](../experiments/run_sv_load_training_session.py)
