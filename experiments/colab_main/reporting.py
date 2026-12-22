"""Six study outcomes and a read-only projection of the archived development results."""

import argparse
import csv
import json
import math
from pathlib import Path

from experiments.colab_main import protocol as p

LOCK = Path(__file__).with_name("reporting_v2.json")
REPORT_SHA = "2d7b1a8c359aec9458e4db274b4e2df3b95890c236db5779bc89fb4f335a81f1"
ARCHIVE = p.ROOT / "docs"


def reporting_contract():
    report = json.loads(LOCK.read_bytes())
    if p.digest(report) != REPORT_SHA:
        raise ValueError("study reporting contract changed")
    return report


METRICS = tuple((item["key"], item["column"]) for item in reporting_contract()["metrics"])


def verified_study_plan():
    """Preserve the rehearsal's RNG namespace, learner, cases and comparison design."""
    base = p.verified_plan()
    report = reporting_contract()
    if p.digest(base) != report["parent_protocol_sha256"]:
        raise ValueError("unexpected parent protocol")
    keys = [item["key"] for item in report["metrics"]]
    return {**base, **report, "seed_namespace": base["revision"], "supplemental": keys[2:]}


def comparison(row):
    """Project one model or reference summary. Convert fractions to percentages once."""
    result = {}
    for key, column in METRICS:
        value = row[key]
        if value is None or value == "":
            if key in ("mean_episode_total_cost", "cvar_episode_total_cost"):
                raise ValueError("missing episode cost")
            result[column] = None
            continue
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}")
        if column.endswith("_pct"):
            if value > 1:
                raise ValueError(f"invalid fraction for {key}")
            value *= 100
        result[column] = value
    return result


def export_development(output):
    """Retain every archived row in its original cohort, profile and seed order."""
    verified_study_plan()
    summary = json.loads((ARCHIVE / "overlap_guard_full_summary_20261220.json").read_bytes())
    tables = {}
    for name in ("means", "members"):
        path = ARCHIVE / f"overlap_guard_full_{name}_20261220.csv"
        if p.text_hash(path) != summary[name + "_sha256"]:
            raise ValueError(f"changed development archive {name}")
        identity = ("cohort", "profile", "method") + (("seed",) if name == "members" else ())
        with path.open(encoding="utf-8", newline="") as stream:
            tables[name] = [{**{k: row[k] for k in identity}, **comparison(row)}
                            for row in csv.DictReader(stream)]
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for both CSVs")
    export_development(parser.parse_args().output)
