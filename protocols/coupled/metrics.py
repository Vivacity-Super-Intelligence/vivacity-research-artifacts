"""Independent, operator-side graph and rollout metrics."""

import numpy as np

from .estimation import KINDS, layout
from .physics import BOUNDS, Plant

NORMALIZER_FLOOR_M = 0.02
HORIZONS = (0.5, 1.0, 2.0, 3.0)


def normalized_error(reference: np.ndarray, prediction: np.ndarray) -> float:
    rmse = float(np.sqrt(np.mean((reference - prediction) ** 2)))
    reference_rms = float(np.sqrt(np.mean(reference**2)))
    return rmse / max(reference_rms, NORMALIZER_FLOOR_M)


def graph_metrics(truth: Plant, inferred: Plant) -> dict:
    pairs = layout(len(truth.mass))
    by_type = {}
    exact = True
    for kind in KINDS:
        expected = np.array([getattr(truth, kind)[i, j] for i, j in pairs])
        estimated = np.array([getattr(inferred, kind)[i, j] for i, j in pairs])
        active = expected > 0
        predicted = estimated >= BOUNDS[kind][0] * 0.6
        tp, fp, fn = (
            int(np.sum(v))
            for v in (active & predicted, ~active & predicted, active & ~predicted)
        )
        tn = len(pairs) - tp - fp - fn
        exact &= not fp and not fn
        by_type[kind] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "f1": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 1.0,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "false_negative_rate": fn / (tp + fn) if tp + fn else None,
            "normalized_mae_on_true_edges": float(
                np.mean(np.abs(expected[active] - estimated[active])) / BOUNDS[kind][1]
            )
            if active.any()
            else None,
        }
    return {
        "macro_f1": float(np.mean([row["f1"] for row in by_type.values()])),
        "exact_graph": exact,
        "graph_edit_distance": sum(row["fp"] + row["fn"] for row in by_type.values()),
        "typed": by_type,
        "grounded_span_mae": {
            kind: float(
                np.mean(np.abs(getattr(truth, kind) - getattr(inferred, kind)))
                / (BOUNDS[kind][1] - BOUNDS[kind][0])
            )
            for kind in ("mass", "k0", "c0")
        },
    }


def trajectory_metrics(
    truth: dict[str, np.ndarray],
    estimated: dict[str, np.ndarray],
    force: dict[str, np.ndarray],
    dt: float,
) -> dict:
    keys = list(truth)
    a, b = (np.stack([source[k] for k in keys]) for source in (truth, estimated))
    cross = [
        normalized_error(truth[k][:, passive], estimated[k][:, passive])
        for k in keys
        if (passive := np.all(np.abs(force[k]) < 1e-12, axis=0)).any()
    ]
    simultaneous = [
        normalized_error(truth[k], estimated[k])
        for k in keys
        if np.count_nonzero(np.any(np.abs(force[k]) >= 1e-12, axis=0)) > 1
    ]
    return {
        "nrmse": normalized_error(a, b),
        "rmse_m": float(np.sqrt(np.mean((a - b) ** 2))),
        "cross_nrmse": float(np.mean(cross)) if cross else None,
        "simultaneous_nrmse": float(np.mean(simultaneous)) if simultaneous else None,
        "per_axis_nrmse": [
            normalized_error(a[..., i], b[..., i]) for i in range(a.shape[-1])
        ],
        "per_command_nrmse": {
            k: normalized_error(truth[k], estimated[k]) for k in keys
        },
        "horizon_nrmse": {
            str(h): normalized_error(
                a[:, : round(h / dt) + 1], b[:, : round(h / dt) + 1]
            )
            for h in HORIZONS
        },
        "one_sample_after_reset_nrmse": normalized_error(a[:, 1], b[:, 1]),
    }
