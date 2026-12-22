"""Six prespecified outcomes. Resample model fits and paired cases independently."""

import csv
from io import StringIO
from itertools import islice
import math

import numpy as np

from experiments.analysis.summarize_slot_deadline import per_model
from experiments.colab_main import protocol as p
from experiments.colab_main.reporting import comparison, METRICS
from risk_aware_v2x.models.mec_energy import MECActivity, infrastructure_j

COLUMNS = tuple(column for _, column in METRICS)
COST, TAIL, ENERGY, DEADLINE, WORK, FALLBACK = COLUMNS


def contributions(case, seed, method):
    """Additive quantities per episode, except for the nonempty episode workload share."""
    row = case["rows"][seed][method]
    m = row["metrics"]
    arrived = m["arrived_tasks"]
    joules = infrastructure_j(MECActivity(**row["activity"]), p.MATCHED, case["service_hz"])
    return (m["total_cost"], math.fsum([m["mobile_energy_j"], *joules.values()]),
            arrived - m["deadline_misses"], arrived, m["mec_completed_workload_fraction"] or 0.,
            int(arrived > 0), round(arrived * (m["fallback_task_fraction"] or 0.)))


def ratios(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def resample(values, seeds, cases):
    """Rows are paired draws. Compute per-fit statistics before equally weighting the sampled fits."""
    n = cases.shape[1]
    if n % 10 or not n:
        raise ValueError("the fixed upper 10% tail requires a multiple of ten cases")
    # Fixed policies have one row. They are never resampled as independent fitted models.
    if len(values) == 1:
        seeds = np.zeros((len(cases), 1), dtype=int)

    def sample(index):
        return values[seeds[:, :, None], cases[:, None, :], index]

    cost = sample(0)
    tail = np.partition(cost, n - n // 10, axis=-1)[..., -(n // 10):]
    energy, timely, arrived, share, nonempty, fallback = (sample(i).sum(axis=-1) for i in range(1, 7))
    return np.stack((cost.mean(axis=-1), tail.mean(axis=-1), ratios(energy, timely),
                     100 * ratios(timely, arrived), 100 * ratios(share, nonempty),
                     100 * ratios(fallback, arrived)), axis=-1).mean(axis=1)


def average(rows):
    return {k: None if any(row[k] is None for row in rows) else
            math.fsum(row[k] for row in rows) / len(rows) for k in COLUMNS}


def contrast(profile, method, estimates, draws):
    delta = draws[p.CANDIDATE] - draws[method]
    for i, key in enumerate(COLUMNS):
        a, b = estimates[p.CANDIDATE][key], estimates[method][key]
        # Never silently drop a draw or a fit with an undefined denominator.
        bounds = np.quantile(delta[:, i], [.025, .975]) if np.isfinite(delta[:, i]).all() else (None, None)
        yield dict(profile=profile, reference=method, metric=key,
                   candidate_minus_reference=None if None in (a, b) else a - b,
                   lower_95=bounds[0], upper_95=bounds[1])


def decisions(means, intervals, plan):
    """Keep the primary inference separate from all descriptive preservation checks."""
    profile, greedy = plan["primary_profile"], plan["primary_reference"]
    upper = next(r["upper_95"] for r in intervals if r["profile"] == profile
                 and r["reference"] == greedy and r["metric"] == COST)
    checks = []

    def compare(group, other, key, *, strict=False):
        a, b = (means[group][m][key] for m in (p.CANDIDATE, other))
        if None in (a, b):
            return None
        return bool(a >= b if key == DEADLINE else a < b if strict else a <= b)

    tail = compare(profile, greedy, TAIL)
    for group, metrics in ((profile, (COST, TAIL)), ("high_load", (COST, TAIL, WORK, ENERGY, DEADLINE))):
        for key in metrics:
            strict = group == "high_load" and key in (COST, TAIL)
            checks.append(dict(profile=group, reference=p.CONTROL, metric=key,
                               passed=compare(group, p.CONTROL, key, strict=strict)))
    checks.append(dict(profile="high_load", reference=greedy, metric=ENERGY,
                       passed=compare("high_load", greedy, ENERGY, strict=True)))
    lost = []
    for group, table in means.items():
        for ref in p.REFERENCES:
            for key in (COST, TAIL, ENERGY, WORK, DEADLINE) if ref == greedy else (COST, TAIL, ENERGY):
                control, fixed, candidate = (table[m][key] for m in (p.CONTROL, ref, p.CANDIDATE))
                sign = -1 if key == DEADLINE else 1
                if None in (control, fixed) or (sign * control < sign * fixed and
                                               (candidate is None or sign * candidate >= sign * fixed)):
                    lost.append(dict(profile=group, reference=ref, metric=key,
                                     undefined=None in (control, fixed, candidate)))
    return dict(nominal_cost_advantage=bool(upper is not None and upper < 0 and tail),
                nominal_tail_guard=tail, preservation=checks, lost_or_undefined_control_wins=lost)


def tables(rows, plan):
    """Consume only a complete ordered grid. Reuse indices across profiles within each family."""
    n, seeds = plan["cases_per_profile"], list(map(str, plan["agent_seeds"]))
    cfg = plan["bootstrap"]
    if cfg["confidence"] != .95:
        raise ValueError("unexpected confidence level")
    rng = np.random.default_rng(cfg["seed"])
    seed_draws = rng.integers(len(seeds), size=(cfg["draws"], len(seeds)))
    members, means, intervals = [], {}, []
    stream = iter(rows)
    for family, profiles in plan["families"].items():
        case_draws = rng.integers(n, size=(cfg["draws"], n))
        for profile in profiles:
            group = list(islice(stream, n))
            if [(r["family"], r["profile"], r["index"]) for r in group] != [(family, profile, i) for i in range(n)]:
                raise ValueError("incomplete or mispaired profile")
            estimates, draws = {}, {}
            for method in (p.CANDIDATE, p.CONTROL, *p.REFERENCES):
                ids = ["fixed"] if method in p.REFERENCES else seeds
                points = [comparison(per_model(group, seed, method)) for seed in ids]
                if method not in p.REFERENCES:
                    members.extend(dict(profile=profile, method=method, seed=s, **r)
                                   for s, r in zip(ids, points, strict=True))
                estimates[method] = average(points)
                values = np.asarray([[contributions(c, s, method) for c in group] for s in ids], dtype=float)
                center = resample(values, np.arange(len(ids))[None, :], np.arange(n)[None, :])[0]
                expected = np.asarray(list(estimates[method].values()), dtype=float)
                if not np.allclose(center, expected, rtol=1e-12, atol=1e-12, equal_nan=True):
                    raise ValueError("resampling disagrees with the frozen point estimates")
                draws[method] = resample(values, seed_draws, case_draws)
            means[profile] = estimates
            for method in (p.CONTROL, *p.REFERENCES):
                intervals.extend(contrast(profile, method, estimates, draws))
    if next(stream, None) is not None:
        raise ValueError("unexpected extra case")
    overall = [dict(profile=g, method=m, **v) for g, methods in means.items() for m, v in methods.items()]
    return {"means.csv": overall, "members.csv": members, "paired.csv": intervals}, decisions(means, intervals, plan)


def csv_bytes(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")
