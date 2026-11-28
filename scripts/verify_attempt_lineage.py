"""Validate the allowlisted attempt ledger against the reduced slot projection."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

KEY_FIELDS = ("task", "scenario_block", "endpoint", "effort")
GRADE_CATEGORY = {
    "verified_success": "graded_success",
    "grader_failed": "criteria_failure",
    "physical_constraint_violation": "constraint_violation",
}
EXCLUSION_COLUMN = {
    "http_429": "provider_http_429",
    "transport": "transport",
    "financial_preflight": "financial_preflight",
    "provider_deadline": "provider_deadline",
    "interrupted_capture": "interrupted_capture",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def slot_key(record):
    return tuple(record[name] for name in KEY_FIELDS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_chain(group):
    successors = {row["parent_attempt_alias"]: row for row in group}
    require(len(successors) == len(group), "Attempt lineage forks.")
    require("" in successors, "Attempt lineage lacks a root.")
    chain = [successors[""]]
    for _ in range(len(group) - 1):
        parent = chain[-1]["attempt_alias"]
        require(parent in successors, "Attempt lineage is disconnected.")
        chain.append(successors[parent])
    visited = {row["attempt_alias"] for row in chain}
    require(len(visited) == len(group), "Attempt lineage repeats an attempt.")
    require(chain[-1]["disposition"] == "graded", "Final attempt lacks a grade.")
    require(chain[-1]["category"] in GRADE_CATEGORY, "Unknown grade category.")
    return chain


def validate(data):
    slots = read_csv(data / "analysis_slots.csv")
    attempts = read_csv(data / "attempt_ledger_sanitized.csv")
    expected = {slot_key(row): row for row in slots}
    groups = defaultdict(list)
    for row in attempts:
        groups[slot_key(row)].append(row)
    require(len(expected) == len(slots) == 500, "Expected 500 unique slots.")
    require(set(groups) == set(expected), "Attempt and slot keys disagree.")
    require(
        len({row["attempt_alias"] for row in attempts}) == len(attempts) == 771,
        "Expected 771 unique attempts.",
    )
    phase_totals = defaultdict(Counter)
    first_outcomes = Counter()
    first_waves = Counter()
    selected_outcomes = Counter()
    exclusions = Counter()
    slots_with_recovery = 0
    for key, rows in groups.items():
        slot = expected[key]
        chain = checked_chain(rows)
        initial, selected = chain[0], chain[-1]
        require(len(chain) == int(slot["attempt_count"]), "Attempt count mismatch.")
        require(initial["phase"] == slot["first_wave"], "Root phase mismatch.")
        require(
            all(row["phase"] == "recovery" for row in chain[1:]),
            "A replacement is outside recovery.",
        )
        final_grade = GRADE_CATEGORY[selected["category"]]
        first_grade = final_grade if len(chain) == 1 else "ungraded"
        require(final_grade == slot["selected_outcome"], "Selected grade mismatch.")
        require(first_grade == slot["first_outcome"], "First outcome mismatch.")
        observed = Counter()
        for row in chain[:-1]:
            require(row["disposition"] == "ungraded", "Unexpected early grade.")
            require(row["category"] in EXCLUSION_COLUMN, "Unknown exclusion reason.")
            observed[EXCLUSION_COLUMN[row["category"]]] += 1
        for field in EXCLUSION_COLUMN.values():
            require(observed[field] == int(slot[field]), "Exclusion count mismatch.")
        for row in chain:
            phase_totals[row["phase"]][row["disposition"]] += 1
        first_outcomes[first_grade] += 1
        first_waves[initial["phase"]] += 1
        selected_outcomes[final_grade] += 1
        exclusions.update(observed)
        slots_with_recovery += len(chain) > 1
    require(sum(exclusions.values()) == 271, "Expected 271 excluded attempts.")
    return {
        "scheduled_slots": len(slots),
        "recorded_attempts": len(attempts),
        "slots_with_replacements": slots_with_recovery,
        "phases": {phase: dict(counts) for phase, counts in phase_totals.items()},
        "first_wave": dict(first_waves),
        "first_outcomes": dict(first_outcomes),
        "selected_outcomes": dict(selected_outcomes),
        "excluded_attempts_by_reason": dict(exclusions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "frontier-models"
    )
    args = parser.parse_args()
    print(json.dumps(validate(args.data), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
