"""Offline, scenario-matched Frontier Five remediation statistics."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics as stat
from collections import Counter
from decimal import Decimal
from pathlib import Path

TASKS = {
    "system_identification": "System identification",
    "precision_reaching": "Precision reaching",
    "robust_pick_and_place": "Pick and place",
    "contact_alignment": "Contact alignment",
    "fault_detection_and_recovery": "Fault detection and recovery",
}
MODELS = ("gpt-6.2-astra", "gpt-6-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
OUTCOME = ("graded_success", "criteria_failure", "constraint_violation", "ungraded")
EXCLUSION = {
    "PROVIDER_ERROR": "provider_http_429",
    "API_REQUEST_FAILURE": "transport",
    "FINANCIAL_HARD_STOP": "financial_preflight",
    "WALL_CLOCK_TIMEOUT": "provider_deadline",
    "INTERRUPTED": "interrupted_capture",
}
HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe(values):
    x = sorted(values)
    if not x:
        return {"n": 0}
    return {
        "n": len(x),
        "mean": stat.mean(x),
        "median": stat.median(x),
        "p25": quantile(x, 0.25),
        "p75": quantile(x, 0.75),
        "min": x[0],
        "max": x[-1],
    }


def quantile(values, p):
    position = p * (len(values) - 1)
    i = math.floor(position)
    j = math.ceil(position)
    return values[i] + (position - i) * (values[j] - values[i])


def convolve(left, right):
    counter = Counter()
    for a, a_count in left.items():
        for b, b_count in right.items():
            counter[a + b] += a_count * b_count
    return counter


def cluster_dist(groups):
    """Exact distribution for stratified resampling of each task's four blocks."""
    dist = Counter({0: 1})
    for vals in groups:
        assert len(vals) == 4
        population = Counter(vals)
        for _ in vals:
            dist = convolve(dist, population)
    return dist


def interval(dist, denom):
    target = sum(dist.values())
    endpoints = []
    for p in (0.025, 0.975):
        running = 0
        for value, count in sorted(dist.items()):
            running += count
            if running >= p * target:
                endpoints.append(value / denom)
                break
    return endpoints


def strata_values(rows, key):
    per_block = Counter()
    denominators = Counter()
    for r in rows:
        block = r["task"], r["scenario_block"]
        per_block[block] += key(r)
        denominators[block] += 1
    groups = [
        [per_block[task, b] for b in ("B1", "B2", "B3", "B4")]
        for task in TASKS
        if (task, "B1") in denominators
    ]
    assert len(set(denominators.values())) == 1
    return groups


def score(rows, key):
    success = sum(key(r) for r in rows)
    n = len(rows)
    groups = strata_values(rows, key)
    return {
        "wins": success,
        "slots": n,
        "rate": success / n,
        "blocks": 4 * len(groups),
        "interval": interval(cluster_dist(groups), n),
    }


def sign_flip(differences):
    dist = Counter({0: 1})
    for value in differences:
        if value:
            dist = convolve(dist, Counter((-value, value)))
    return sum(
        count for x, count in dist.items() if abs(x) >= abs(sum(differences))
    ) / sum(dist.values())


def outcome(row, axis):
    return int(row[axis] == "graded_success")


def contrast(rows, factor, left, right, axis="selected_outcome"):
    matching = [
        x for x in ("task", "scenario_block", "endpoint", "effort") if x != factor
    ]
    left_map = {tuple(r[x] for x in matching): r for r in rows if r[factor] == left}
    pairs = []
    for r in rows:
        if r[factor] == right:
            lhs = left_map[tuple(r[x] for x in matching)]
            pairs.append({**r, "difference": outcome(r, axis) - outcome(lhs, axis)})
    grouped = strata_values(pairs, lambda row: row["difference"])
    block_deltas = list(itertools.chain.from_iterable(grouped))
    delta = sum(block_deltas)
    per_block = len(pairs) // len(block_deltas)
    loo_block = [(delta - x) / (len(pairs) - per_block) for x in block_deltas]
    loo_task = (
        [(delta - sum(x)) / (len(pairs) - 4 * per_block) for x in grouped]
        if len(grouped) > 1
        else []
    )
    return {
        "factor": factor,
        "left": left,
        "right": right,
        "outcome": axis,
        "pairs": len(pairs),
        "blocks": len(block_deltas),
        "nonzero_blocks": sum(bool(x) for x in block_deltas),
        "rate_difference": delta / len(pairs),
        "pointwise_low": interval(cluster_dist(grouped), len(pairs))[0],
        "pointwise_high": interval(cluster_dist(grouped), len(pairs))[1],
        "sign_flip_p": sign_flip(block_deltas),
        "loo_block_min": min(loo_block),
        "loo_block_max": max(loo_block),
        "loo_task_min": min(loo_task) if loo_task else None,
        "loo_task_max": max(loo_task) if loo_task else None,
    }


def holm(rows):
    running = 0
    for i, row in enumerate(sorted(rows, key=lambda r: r["sign_flip_p"])):
        running = max(running, min(1.0, (len(rows) - i) * row["sign_flip_p"]))
        row["holm_p"] = running


def historical_holm(contrasts):
    """Previously documented separate endpoint and five-effort families."""
    endpoints = [dict(r) for r in contrasts if r["factor"] == "endpoint"]
    effort_comparisons = set(zip(EFFORTS, EFFORTS[1:])) | {("low", "max")}
    efforts = [
        dict(r)
        for r in contrasts
        if r["factor"] == "effort" and (r["left"], r["right"]) in effort_comparisons
    ]
    for family in (endpoints, efforts):
        holm(family)
    old = {(r["left"], r["right"]): r["holm_p"] for r in endpoints + efforts}
    for r in contrasts:
        r["historical_separate_holm_p"] = old.get((r["left"], r["right"]))
    return old


def wilson(success, n):
    z = 1.959963984540054
    p = success / n
    denom = 1 + z * z / n
    center = p + z * z / (2 * n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (center - radius) / denom, (center + radius) / denom


def rate_row(rows, label, field):
    selected = score(rows, lambda r: outcome(r, "selected_outcome"))
    first = score(rows, lambda r: outcome(r, "first_outcome"))
    first_grades = sum(r["first_outcome"] != "ungraded" for r in rows)
    attempts = sum(int(r["attempt_count"]) for r in rows)
    wilson_low, wilson_high = wilson(selected["wins"], selected["slots"])
    return {
        "dimension": field,
        "label": label,
        "selected_success": selected["wins"],
        "selected_grades": selected["slots"],
        "selected_rate": selected["rate"],
        "selected_low": selected["interval"][0],
        "selected_high": selected["interval"][1],
        "descriptive_selected_wilson_low": wilson_low,
        "descriptive_selected_wilson_high": wilson_high,
        "blocks": selected["blocks"],
        "first_success": first["wins"],
        "first_grades": first_grades,
        "first_slots": first["slots"],
        "first_rate": first["rate"],
        "first_low": first["interval"][0],
        "first_high": first["interval"][1],
        "first_conditional_rate": first["wins"] / first_grades
        if first_grades
        else None,
        "all_attempts": attempts,
        "excluded_attempts": attempts - selected["slots"],
        "all_attempt_delivery": selected["wins"] / attempts,
    }


def rebuild(inputs, output):
    rows = read_csv(inputs / "analysis_slots.csv")
    assert len(rows) == 500
    keys = {(r["task"], r["scenario_block"], r["endpoint"], r["effort"]) for r in rows}
    assert keys == set(
        itertools.product(TASKS, ("B1", "B2", "B3", "B4"), MODELS, EFFORTS)
    )
    assert set(r["selected_outcome"] for r in rows) == set(OUTCOME[:3])
    grouped = [rate_row(rows, "all", "overall")]
    for dim, levels in (("endpoint", MODELS), ("effort", EFFORTS), ("task", TASKS)):
        grouped.extend(
            rate_row([r for r in rows if r[dim] == v], v, dim) for v in levels
        )
    write_csv(output / "analysis_rates.csv", grouped)
    cells = []
    for task, endpoint, effort in itertools.product(TASKS, MODELS, EFFORTS):
        sample = [
            r
            for r in rows
            if (r["task"], r["endpoint"], r["effort"]) == (task, endpoint, effort)
        ]
        cells.append(
            {
                "task": task,
                "endpoint": endpoint,
                "effort": effort,
                "blocks": len(sample),
                "selected_wins": sum(outcome(r, "selected_outcome") for r in sample),
                "first_wins": sum(outcome(r, "first_outcome") for r in sample),
                "first_grades": sum(r["first_outcome"] != "ungraded" for r in sample),
            }
        )
    write_csv(output / "analysis_cells.csv", cells)
    contrasts = [
        contrast(rows, factor, left, right)
        for factor, values in (("endpoint", MODELS), ("effort", EFFORTS))
        for left, right in itertools.combinations(values, 2)
    ]
    holm(contrasts)
    historical_holm(contrasts)
    operational = contrast(rows, "effort", "low", "max", "first_outcome")
    write_csv(output / "analysis_contrasts.csv", contrasts)
    task_contrasts = []
    for task in TASKS:
        sample = [r for r in rows if r["task"] == task]
        for axis in ("selected_outcome", "first_outcome"):
            effect = contrast(sample, "effort", "low", "max", axis)
            effect.pop("sign_flip_p")
            task_contrasts.append({"task": task, **effect})
    write_csv(output / "analysis_task_sensitivity.csv", task_contrasts)
    low = {
        (r["task"], r["scenario_block"], r["endpoint"]): r
        for r in rows
        if r["effort"] == "low"
    }
    both_graded = [
        (low[r["task"], r["scenario_block"], r["endpoint"]], r)
        for r in rows
        if r["effort"] == "max"
    ]
    both_graded = [
        (a, b)
        for a, b in both_graded
        if all(x["first_outcome"] != "ungraded" for x in (a, b))
    ]
    low_row, max_row = [
        next(r for r in grouped if r["dimension"] == "effort" and r["label"] == x)
        for x in ("low", "max")
    ]

    def due(key):
        return str(sum(Decimal(r[key]) for r in rows))

    def resource(key):
        convert = float if key == "latency_ms" else int
        values = [convert(r[key]) for r in rows]
        return dict(describe(values), total=sum(values))

    total_estimate = due("all_attempt_estimate_usd")
    total_exposure = due("all_attempt_exposure_usd")

    result = {
        "input_sha256": sha(inputs / "analysis_slots.csv"),
        "overall": grouped[0],
        "endpoint_rates": [r for r in grouped if r["dimension"] == "endpoint"],
        "effort_rates": [r for r in grouped if r["dimension"] == "effort"],
        "task_rates": [r for r in grouped if r["dimension"] == "task"],
        "task_blocks": {
            task: strata_values(
                [r for r in rows if r["task"] == task],
                lambda r: outcome(r, "selected_outcome"),
            )[0]
            for task in TASKS
        },
        "contrast_family": "20 retrospective contrasts (all 10 endpoint pairs and all 10 effort pairs), joint Holm",
        "contrasts": contrasts,
        "task_sensitivity": task_contrasts,
        "operational_max_minus_low": {
            k: v for k, v in operational.items() if k != "sign_flip_p"
        },
        "max_minus_low_first_unknown_grade_bounds": [
            (
                max_row["first_success"]
                - low_row["first_success"]
                - (100 - low_row["first_grades"])
            )
            / 100,
            (
                max_row["first_success"]
                + (100 - max_row["first_grades"])
                - low_row["first_success"]
            )
            / 100,
        ],
        "max_minus_low_both_first_graded": {
            "pairs": len(both_graded),
            "blocks": len({(a["task"], a["scenario_block"]) for a, b in both_graded}),
            "low_success": sum(outcome(a, "first_outcome") for a, _ in both_graded),
            "max_success": sum(outcome(b, "first_outcome") for _, b in both_graded),
        },
        "selected_outcomes": dict(Counter(r["selected_outcome"] for r in rows)),
        "any_selected_constraint_flag": sum(
            int(r["any_constraint_flag"]) for r in rows
        ),
        "first_outcomes": dict(Counter(r["first_outcome"] for r in rows)),
        "first_wave_counts": dict(Counter(r["first_wave"] for r in rows)),
        "attempt_exclusions": {
            x: sum(int(r[x]) for r in rows) for x in EXCLUSION.values()
        },
        "cost_estimates_usd": {
            "selected_only_usage_estimate": due("cost_usd"),
            "all_attempt_usage_estimate": total_estimate,
            "all_attempt_conservative_exposure": total_exposure,
            "unresolved_reservation": str(
                Decimal(total_exposure) - Decimal(total_estimate)
            ),
            "provider_invoices_available": False,
        },
        "resources": {
            key: resource(key)
            for key in (
                "input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "cached_tokens",
                "latency_ms",
                "api_requests",
                "tool_calls",
                "experiments_used",
            )
        },
    }
    assert (
        sum(result["attempt_exclusions"].values())
        == grouped[0]["excluded_attempts"]
        == 271
    )
    write_json(output / "analysis_results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE.parent / "data" / "frontier-models")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rebuild(args.inputs, args.output)


if __name__ == "__main__":
    main()
