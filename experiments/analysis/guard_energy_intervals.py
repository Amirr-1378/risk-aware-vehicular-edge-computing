"""Secondary high-load energy intervals conditional on the five frozen policies."""

import argparse
from pathlib import Path

import numpy as np

from experiments.analysis import summarize_overlap_guard as overlap
from experiments.analysis.replay_mec_energy import MATCHED
from experiments.analysis.summarize_overlap_guard import queue_report, solo, stats
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import digest
from risk_aware_v2x.models.mec_energy import MECActivity, infrastructure_j

NAMES = (stats.ONLINE, queue_report.SCREEN, solo.study.GUARDED, overlap.study.NAME)


def pair_totals(row, hz):
    """Return all simulated active joules and the policy's own timely count."""
    metrics = row["metrics"]
    mec = infrastructure_j(MECActivity(**row["activity"]), MATCHED, hz)
    return (metrics["mobile_energy_j"] + sum(mec.values()),
            metrics["completed_tasks"] - metrics["deadline_misses"])


def ratios(data, weights):
    """[case, policy, seed, (J, timely)] to [sample, policy] in mJ per timely result."""
    if (data.ndim != 4 or data.shape[-1] != 2 or weights.ndim != 2
            or weights.shape[1] != len(data) or not np.isfinite(data).all()
            or np.any(data < 0) or not np.isfinite(weights).all() or np.any(weights < 0)):
        raise ValueError("invalid case totals or weights")
    totals = np.tensordot(weights, data, axes=(1, 0))
    if (totals[..., 1] <= 0).any():
        raise ValueError("undefined energy per timely result")
    return (1000 * totals[..., 0] / totals[..., 1]).mean(axis=2)


def case_array(sets):
    ids = [r["episode_id"] for r in sets[0]]
    if len(ids) != 40 or any([r["episode_id"] for r in group] != ids for group in sets) or len(set(ids)) != 40:
        raise ValueError("nonmatching high-load cases")
    rows = []
    for group in zip(*sets, strict=True):
        hz = group[0]["service_hz"]
        if any(r["service_hz"] != hz for r in group):
            raise ValueError("different hardware")
        arms = [(group[0], stats.ONLINE)] + [(r, stats.COMMON) for r in group]
        rows.append([[pair_totals(r["rows"][s][a], hz) for s in stats.MEMBERS] for r, a in arms])
    return np.asarray(rows)


def describe(estimates):
    """First row gives observed means. Remaining rows are paired case resamples."""
    result = {}
    for i, method in enumerate(NAMES[:-1]):
        diff = estimates[:, -1] - estimates[:, i]
        low, high = np.quantile(diff[1:], [.025, .975])
        result[method] = dict(delta_mj=float(diff[0]), lower_mj=float(low), upper_mj=float(high))
    return dict(means_mj=dict(zip(NAMES, estimates[0].tolist(), strict=True)), overlap_minus=result)


def run(archive_root, screen, standalone, shared, output):
    a, _, _, m = queue_report.collect(archive_root, screen, queue_report.study)
    b, _, p = solo.collect(archive_root, standalone, False)
    c, _, q = overlap.collect(archive_root, shared, False)
    rng = np.random.default_rng(stats.MASTER)
    samples = {}
    for cohort in stats.COHORTS:
        data = case_array([arm[cohort, "high_load"] for arm in (a, b, c)])
        n = len(data)
        indices = rng.integers(n, size=(stats.REPS, n))
        weights = np.vstack([np.ones(n), *[np.bincount(v, minlength=n) for v in indices]])
        samples[cohort] = ratios(data, weights)
    out = dict(script=_sha(Path(__file__)), version=1, purpose="secondary matched active energy, validation only",
               seed=stats.MASTER, draws=stats.REPS, fixed_members=stats.MEMBERS,
               inputs={queue_report.SCREEN: digest(m), solo.study.GUARDED: p["manifest"],
                       overlap.study.NAME: q["manifest"]},
               cohorts={k: describe(v) for k, v in samples.items()},
               equal_cohorts=describe(np.mean(list(samples.values()), axis=0)),
               training_started=False, test_split_accessed=False)
    if output.exists():
        raise FileExistsError(output)
    _publish(output, out)
    print(out["equal_cohorts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    for name in ("screen", "standalone", "shared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
