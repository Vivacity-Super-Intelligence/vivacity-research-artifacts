"""Check the released aggregates without access to evaluator data."""

import argparse
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right, label):
    require(isclose(left, right, rel_tol=1e-10, abs_tol=1e-12), f"{label}: {left} differs from {right}")


def check_rail(data):
    for phase, panel in sorted(data["selector_panels"].items()):
        methods = panel["methods"]
        fixed = methods["fixed"]["mean_nrmse"]
        fitted = panel["plant_only_sensitivity"]
        n = panel["plants_per_family"]
        require(panel["paired_plants"] == 3 * n, f"{phase}: family allocation")
        require(panel["command_grades"] == 4 * len(methods) * panel["paired_plants"],
                f"{phase}: command denominator")
        for method, row in methods.items():
            require(row["matched_plants"] == panel["paired_plants"], f"{phase}: incomplete {method}")
            close(fmean(row["family_mean_nrmse"].values()), row["mean_nrmse"], f"{phase}: {method} family average")
            close(row["mean_nrmse"] - fixed, row["paired_mean_vs_fixed"], f"{phase}: {method} contrast")
        selected = methods[fitted["selector"]]
        close(selected["paired_mean_vs_fixed"], fitted["mean"], f"{phase}: sensitivity target")
        terms = [sd**2 / n for sd in fitted["family_sd_nrmse"].values()]
        close(sqrt(sum(terms)) / 3, fitted["standard_error"], f"{phase}: plant-only standard error")
        close(sum(terms)**2 / sum(term**2 / (n - 1) for term in terms),
              fitted["welch_satterthwaite_df"], f"{phase}: degrees of freedom")
        minimum = min(row["mean_nrmse"] for row in methods.values())
        winners = ", ".join(method for method, row in methods.items()
                            if isclose(row["mean_nrmse"], minimum, abs_tol=1e-12))
        print(f"Rail {phase}: {panel['paired_plants']} paired plants. Lowest observed mean: {winners}.")
        print(f"  {fitted['selector']} minus fixed {fitted['mean']:+.8f}. "
              f"80% power sensitivity {fitted['mde_at_80_percent_power']:.8f}.")


def check_coupled(data):
    confirmatory = data["confirmatory"]
    by_tier = {(row["degrees_of_freedom"], row["policy"]): row for row in confirmatory["policy_means"]}
    effects = confirmatory["effects_adaptive_gain"]
    n = confirmatory["unique_systems"]
    require(confirmatory["graded_arms"] == 2 * n, "Coupled confirmatory arm denominator")
    require(sum(row["graded_arms"] for row in by_tier.values()) == 2 * n, "Coupled tier denominator")
    for endpoint, effect in effects.items():
        paired_tier_means = []
        for dof in range(2, 5):
            adaptive = by_tier[dof, "adaptive-bayes"]
            fixed = by_tier[dof, "fixed-orthogonal"]
            require(adaptive["graded_arms"] == fixed["graded_arms"], "Unequal matched tier")
            gain = adaptive[f"mean_{endpoint}"] - fixed[f"mean_{endpoint}"]
            paired_tier_means.append(gain if endpoint == "macro_f1" else -gain)
        close(fmean(paired_tier_means), effect["paired_effect"], f"Coupled pooled {endpoint} gain")
        require(sum(effect["better_tied_worse"]) == n, f"Coupled {endpoint} comparison counts")
    ordered = sorted(effects.values(), key=lambda row: row["unadjusted_p"])
    first_adjusted = min(1.0, 2 * ordered[0]["unadjusted_p"])
    close(first_adjusted, ordered[0]["holm_p"], "First Holm-adjusted p-value")
    close(max(first_adjusted, ordered[1]["unadjusted_p"]), ordered[1]["holm_p"],
          "Second Holm-adjusted p-value")
    frozen_threshold = next(row for row in data["threshold_sensitivity"]["rows"]
                            if row["threshold_fraction"] == 0.6)
    fixed_exact = by_tier[4, "fixed-orthogonal"]["exact_recovery"]
    adaptive_exact = by_tier[4, "adaptive-bayes"]["exact_recovery"]
    require(frozen_threshold["four_dof_exact_fixed"] == fixed_exact, "Fixed exact graph counts")
    require(frozen_threshold["four_dof_exact_adaptive"] == adaptive_exact, "Adaptive exact graph counts")
    close(frozen_threshold["pooled_macro_f1_gain"], effects["macro_f1"]["paired_effect"],
          "Frozen threshold pooled graph gain")
    print(f"Coupled mechanics: {n} matched systems. Pooled NRMSE gain "
          f"{effects['nrmse']['paired_effect']:.5f}. Exact graph counts at 4 DoF {fixed_exact} to {adaptive_exact}.")
    scaling = data["scaling"]
    require(sum(row["failed_arms"] for row in scaling["policy_means"]) == scaling["failed_arms"],
            "Scaling failure count")
    require(sum(row["graded_arms"] for row in scaling["policy_means"]) == scaling["graded_arms"],
            "Scaling completed arm count")
    require(all(row["failed_arms"] == 0 for row in scaling["policy_means"]
                if row["policy"] == "fixed-orthogonal"), "Fixed-policy failure count")
    effects = scaling["fixed_total_nrmse_gain_by_dof"]
    print("Fixed-total scaling: " + ", ".join(
        f"{dof} DoF {effect['paired_effect']:+.5f} ({effect['pairs']} paired systems)"
        for dof, effect in sorted(effects.items())
    ) + f". {scaling['failed_arms']} failed arms.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    check_rail(json.loads((args.data / "paper-b-rail-discovery.json").read_bytes()))
    check_coupled(json.loads((args.data / "paper-c-coupled-mechanics.json").read_bytes()))
    print("Aggregate consistency checks passed.")


if __name__ == "__main__":
    main()
