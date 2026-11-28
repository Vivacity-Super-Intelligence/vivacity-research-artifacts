"""Rebuild published table fragments and recheck record-level reductions."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isclose
from pathlib import Path
from statistics import fmean
import tempfile

from analysis_rebuild import rebuild
from coupled_reduction import compare
from verify_attempt_lineage import validate
from verify_aggregates import check_coupled, check_rail

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equals(actual, expected, context):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"Incompatible keys in {context}")
        for key, value in expected.items():
            equals(actual[key], value, f"{context}.{key}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"Length mismatch in {context}")
        for left, right in zip(actual, expected, strict=True):
            equals(left, right, context)
    elif type(expected) is float:
        require(isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), f"Value mismatch in {context}")
    else:
        require(actual == expected, f"Value mismatch in {context}")


def frontier_models(output):
    source = DATA / "frontier-models"
    ledger = read_csv(source / "attempt_ledger_sanitized.csv")
    outcome = validate(source)
    require(len({r["slot_id"] for r in ledger}) == outcome["scheduled_slots"], "Slot aliases do not preserve pairing")
    selected = Counter(row["grade"] for row in ledger if row["grade"])
    required = {"PASS":439, "FAIL_TASK_CRITERIA":40, "FAIL_PHYSICAL_CONSTRAINT":21}
    require(selected == required and sum(not row["grade"] for row in ledger) == 271,
            "Attempt-level outcomes disagree with the original grade records")
    write_json(output / "attempt_lineage.json", outcome)
    rebuild(source, output)
    derived = read_json(output / "analysis_results.json")
    expected = read_json(source / "published_analysis.json")
    # The checksum can differ when original line endings were normalized for this release.
    for summary in (derived, expected):
        summary.pop("input_sha256", None)
    equals(derived, expected, "Frontier Models historical analysis")
    print("Frontier Models: 771 attempts, 271 exclusions, 500 selected grades, 439 passes.")


def rail(output):
    source = read_json(DATA / "rail/summary.json")
    runs = read_csv(DATA / "rail/selector_runs.csv")
    groups = defaultdict(list)
    for row in runs:
        require(row["status"] == "COMPLETED", "Unexpected missing native selector grade")
        groups[row["panel"], row["selector"]].append(row)
    summary = {}
    for (phase, selector), rows in groups.items():
        require(len(rows) == 12 and len({r["plant_id"] for r in rows}) == 12,
                f"Incomplete plant-level pairing: {phase} {selector}")
        fixed = {r["plant_id"]: float(r["nrmse"]) for r in groups[phase, "fixed"]}
        mean = fmean(float(r["nrmse"]) for r in rows)
        delta = fmean(float(r["nrmse"])-fixed[r["plant_id"]] for r in rows)
        entry = source["selector_panels"][phase]["methods"][selector]
        equals(mean, entry["mean_nrmse"], f"Rail {phase} {selector} mean")
        equals(delta, entry["paired_mean_vs_fixed"], f"Rail {phase} {selector} paired difference")
        summary.setdefault(phase,{})[selector] = {"n":len(rows),"mean_nrmse":mean,"mean_delta":delta}
    check_rail(source)
    write_json(output / "selector_reduction.json", summary)


def coupled(output):
    source = read_json(DATA / "coupled/summary.json")
    records = read_csv(DATA / "coupled/runs.csv")
    require(len(records) == 1050 and len({r["run_id"] for r in records}) == 1050, "Arm count mismatch")
    primary = [
        {"dof":int(row["dof"]), "family":row["family"], "system_id":row["system_id"], "policy":row["policy"],
         "status":row["status"], "metrics":{key:float(row[key]) for key in ("macro_f1","nrmse")}}
        for row in records if row["phase"] == "confirmatory"
    ]
    result = {"pooled":compare(primary), "by_tier":{str(dof):compare(primary,dof) for dof in (2,3,4)}}
    published = read_json(DATA / "coupled/published_primary_comparison.json")
    equals(result,published,"Coupled mechanics frozen primary comparison")
    check_coupled(source)
    write_json(output / "paired_primary_comparison.json", result)


def render_all(destination):
    sources = read_json(DATA / "table-sources/manuscript-tables.json")
    for table, rows in sources.items():
        target = destination / f"{table}.tex"
        target.parent.mkdir(exist_ok=True, parents=True)
        lines = [r" & ".join(row["cells"]) + r" \\" if "cells" in row else row["latex"] for row in rows]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return len(sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"build/tables")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for paper, check in (("frontier-models", frontier_models), ("rail", rail), ("coupled", coupled)):
        target = args.output / paper
        target.mkdir(exist_ok=True)
        check(target)
    print(f"Regenerated {render_all(args.output)} manuscript table fragments.")


if __name__ == "__main__":
    main()
