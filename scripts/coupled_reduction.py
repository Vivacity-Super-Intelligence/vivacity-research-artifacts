"""Reduce arm records, preserving the system as the independent unit."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Callable

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results"
ENDPOINTS = ("macro_f1", "nrmse")
FIXED = "fixed-orthogonal"
ADAPTIVE = "adaptive-bayes"
EFFECTS = np.array([0.075, 0.025])
PHASES = ("pilot", "confirmatory", "scaling")


def read(phase: str) -> tuple[dict, list[dict]]:
    base = ROOT / "runs" / phase
    plan = json.loads((base / "plan.json").read_bytes())
    rows = []
    for planned in plan["plan"]["schedule"]:
        source = base / "cells" / f"{planned['cell_id']}.json"
        if not source.exists():
            rows.append(planned | {"status": "NOT_RUN", "metrics": None})
            continue
        row = json.loads(source.read_bytes())
        if (
            any(row[k] != v for k, v in planned.items())
            or row["configuration_sha256"] != plan["plan_sha256"]
        ):
            raise ValueError(
                f"Receipt does not match {phase} planned cell {row['cell_id']}"
            )
        rows.append(row)
    return plan, rows


def pairs(rows: list[dict], endpoint: str) -> dict[tuple, np.ndarray]:
    grouped: dict[tuple, dict] = defaultdict(dict)
    for row in rows:
        if row["policy"] in (ADAPTIVE, FIXED):
            grouped[(row["dof"], row["family"], row["system_id"])][row["policy"]] = row
    strata: dict[tuple, list] = defaultdict(list)
    for (dof, family, _), members in grouped.items():
        if all(
            policy in members and members[policy]["status"] == "COMPLETED"
            for policy in (ADAPTIVE, FIXED)
        ):
            fixed, model = (members[p]["metrics"][endpoint] for p in (FIXED, ADAPTIVE))
            strata[(dof, family)].append(
                model - fixed if endpoint == "macro_f1" else fixed - model
            )
    return {k: np.asarray(v) for k, v in strata.items()}


def bootstrap(
    groups: list[np.ndarray], draws: int = 5000, seed: int = 4617
) -> list[float] | None:
    if not groups or min(map(len, groups)) < 2:
        return None
    rng = np.random.default_rng(seed)
    averages = [
        rng.choice(x, size=(draws, len(x)), replace=True).mean(axis=1) for x in groups
    ]
    return np.quantile(np.mean(averages, axis=0), [0.025, 0.975]).tolist()


def stratified_t(
    groups: list[np.ndarray],
) -> tuple[float | None, float | None, float | None]:
    if not groups or min(map(len, groups)) < 2:
        return None, None, None
    location = float(np.mean([np.mean(g) for g in groups]))
    variance = np.array([g.var(ddof=1) / len(g) for g in groups])
    standard = float(np.sqrt(variance.sum()) / len(groups))
    if standard == 0:
        return location, None, None
    df = float(
        variance.sum() ** 2
        / np.sum(variance**2 / np.array([len(g) - 1 for g in groups]))
    )
    return location, float(2 * t.sf(abs(location) / standard, df)), df


def holm(probabilities: list[float]) -> list[float]:
    order = np.argsort(probabilities)
    adjusted = np.empty(len(order))
    running = 0.0
    for index, key in enumerate(order):
        running = max(running, (len(order) - index) * probabilities[key])
        adjusted[key] = min(1, running)
    return adjusted.tolist()


def compare(rows: list[dict], dof: int | None = None) -> dict:
    cells = [
        r
        for r in rows
        if r["policy"] in (FIXED, ADAPTIVE) and (dof is None or r["dof"] == dof)
    ]
    planned = {r["system_id"] for r in cells}
    result = {
        "planned_systems": len(planned),
        "failed_or_missing_arms": sum(r["status"] != "COMPLETED" for r in cells),
        "condition": "common estimator; positive favors adaptive",
        "endpoints": {},
    }
    for endpoint in ENDPOINTS:
        strata = pairs(cells, endpoint)
        groups = list(strata.values())
        location, p, df = stratified_t(groups)
        nonzero = np.concatenate(groups) if groups else np.array([])
        result["endpoints"][endpoint] = {
            "paired_effect": location,
            "ci95": bootstrap(groups),
            "unadjusted_p": p,
            "df": df,
            "pairs": len(nonzero),
            "group_sizes": {f"{k[0]}-{k[1]}": len(y) for k, y in strata.items()},
            "better_tied_worse": [
                int(np.sum(nonzero > 1e-12)),
                int(np.sum(abs(nonzero) <= 1e-12)),
                int(np.sum(nonzero < -1e-12)),
            ],
            "median_pair": float(np.median(nonzero)) if len(nonzero) else None,
        }
    ps = [result["endpoints"][key]["unadjusted_p"] for key in ENDPOINTS]
    if not result["failed_or_missing_arms"] and all(p is not None for p in ps):
        for key, value in zip(ENDPOINTS, holm(ps), strict=True):
            result["endpoints"][key]["holm_p"] = value
    return result


def summarize_cells(rows: list[dict], keys: Callable[[dict], tuple]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[keys(row)].append(row)
    output = []
    for name, all_rows in sorted(groups.items()):
        valid = [r for r in all_rows if r["status"] == "COMPLETED"]
        result: dict = {
            "group": list(name),
            "n": len(valid),
            "failed": len(all_rows) - len(valid),
            "mean_energy": fmean(r["energy_used"] for r in valid) if valid else None,
            "mean_runtime_seconds": fmean(r["runtime_seconds"] for r in valid)
            if valid
            else None,
            "mean_acquisitions": fmean(len(r["probe_order"]) for r in valid)
            if valid
            else None,
        }
        for endpoint in (
            *ENDPOINTS,
            "cross_nrmse",
            "simultaneous_nrmse",
            "exact_graph",
        ):
            groups_by_family = defaultdict(list)
            for row in valid:
                value = row["metrics"][endpoint]
                if value is not None:
                    groups_by_family[row["family"]].append(value)
            samples = [np.asarray(g, dtype=float) for g in groups_by_family.values()]
            result[endpoint] = (
                float(np.mean(np.concatenate(samples))) if samples else None
            )
            result[f"{endpoint}_ci95"] = bootstrap(samples)
        output.append(result)
    return output


def terminal_table(summary: dict, path: Path) -> None:
    columns = [
        "scope",
        "dof",
        "policy",
        "n",
        "failed",
        "macro_f1",
        "f1_low",
        "f1_high",
        "nrmse",
        "nrmse_low",
        "nrmse_high",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for phase, ds in summary.items():
            for row in ds["by_tier"]:
                n, sensor, budget, policy = row["group"]
                if sensor != "primary" or (
                    phase == "pilot" and "confirmatory" in summary
                ):
                    continue
                f1 = row["macro_f1_ci95"] or (None, None)
                error = row["nrmse_ci95"] or (None, None)
                scope = (
                    phase
                    if phase != "scaling"
                    else (
                        phase if budget == "fixed-total" else "scaling-per-coordinate"
                    )
                )
                writer.writerow(
                    {
                        "scope": scope,
                        "dof": n,
                        "policy": policy,
                        "n": row["n"],
                        "failed": row["failed"],
                        "macro_f1": row["macro_f1"],
                        "nrmse": row["nrmse"],
                        "f1_low": f1[0],
                        "f1_high": f1[1],
                        "nrmse_low": error[0],
                        "nrmse_high": error[1],
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", nargs="+", choices=PHASES, default=list(PHASES))
    args = parser.parse_args()
    output = OUTPUT / "tables"
    output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for phase in args.phase:
        plan, rows = read(phase)
        conditions = sorted({(r["instrument"], r["budget_mode"]) for r in rows})
        by_conditions = {}
        for instrument, budget in conditions:
            subset = [
                r
                for r in rows
                if r["instrument"] == instrument and r["budget_mode"] == budget
            ]
            by_conditions[f"{instrument}-{budget}"] = {
                "pooled": compare(subset),
                "by_tier": {
                    str(n): compare(subset, n)
                    for n in sorted({r["dof"] for r in subset})
                },
            }
        summaries[phase] = {
            "run_id": plan["run_id"],
            "unique_systems": len({r["system_id"] for r in rows}),
            "arms": len(rows),
            "completed_arms": sum(r["status"] == "COMPLETED" for r in rows),
            "failures_including_missing": [
                {
                    k: r.get(k)
                    for k in (
                        "cell_id",
                        "system_id",
                        "policy",
                        "status",
                        "failure_reason",
                    )
                }
                for r in rows
                if r["status"] != "COMPLETED"
            ],
            "effects": by_conditions,
            "by_tier": summarize_cells(
                rows,
                lambda r: (r["dof"], r["instrument"], r["budget_mode"], r["policy"]),
            ),
            "by_family": summarize_cells(
                rows,
                lambda r: (
                    r["dof"],
                    r["instrument"],
                    r["budget_mode"],
                    r["policy"],
                    r["family"],
                ),
            ),
        }
    (output / "SUMMARY.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    terminal_table(summaries, output / "leaderboard.csv")
    for phase, row in summaries.items():
        print(phase, row["unique_systems"], row["completed_arms"], "/", row["arms"])


if __name__ == "__main__":
    main()
