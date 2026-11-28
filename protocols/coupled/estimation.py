"""Bounded weak-form identification for a registered mechanical library."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from .physics import BOUNDS, Plant

FloatArray = NDArray[np.float64]
KINDS = ("stiffness", "damping", "nonlinear")
ESTIMATORS = (
    "independent",
    "dense-linear",
    "structured-linear",
    "structured-nonlinear",
)


@dataclass(frozen=True, slots=True)
class Observation:
    """Public measurement with the exact commanded waveform."""

    probe: str
    time_s: FloatArray
    position: FloatArray
    force: FloatArray


@dataclass(frozen=True, slots=True)
class Fit:
    plant: Plant
    coefficient: FloatArray
    covariance: FloatArray
    loss: float


@lru_cache(maxsize=8)
def layout(n: int) -> tuple[tuple[int, int], ...]:
    return tuple(combinations(range(n), 2))


@lru_cache(maxsize=8)
def scale(n: int) -> FloatArray:
    return np.repeat(
        [BOUNDS[k][1] for k in ("mass", "k0", "c0", *KINDS)],
        [n, n, n, *([len(layout(n))] * 3)],
    )


@lru_cache(maxsize=16)
def weak_windows(length: int, dt: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    width = round(0.62 / dt)
    if width < 7 or width >= length:
        raise ValueError(
            "Weak identification requires at least one well-resolved window"
        )
    s = np.linspace(0, 1, width + 1)
    h = width * dt
    phi = s**3 * (1 - s) ** 3
    first = 3 * s**2 - 12 * s**3 + 15 * s**4 - 6 * s**5
    second = 6 * s - 36 * s**2 + 60 * s**3 - 30 * s**4
    normalized = phi.sum()
    starts = range(0, length - width, max(1, width // 5))
    weights = [np.zeros((len(starts), length)) for _ in range(3)]
    for row, begin in enumerate(starts):
        for output, values in zip(
            weights, (phi, -first / h, second / h**2), strict=True
        ):
            output[row, begin : begin + width + 1] = values / normalized
    return tuple(weights)


def design(record: Observation) -> tuple[FloatArray, FloatArray]:
    """Rows encode integral(M q'' + C q' + ∇V) = integral(u) after integration by parts."""
    q = record.position
    n = q.shape[1]
    dt = round(float(record.time_s[1] - record.time_s[0]), 9)
    wt, wv, wa = weak_windows(len(q), dt)
    p, v, a = wt @ q, wv @ q, wa @ q
    columns = layout(n)
    edges = len(columns)
    x = np.zeros((len(wt), n, 3 * n + 3 * edges))
    axes = np.arange(n)
    for block, data in enumerate((a, p, v)):
        x[:, axes, n * block + axes] = data
    for edge, (i, j) in enumerate(columns):
        potentials = (
            p[:, i] - p[:, j],
            v[:, i] - v[:, j],
            wt @ ((q[:, i] - q[:, j]) ** 3),
        )
        for kind, response in enumerate(potentials):
            col = 3 * n + kind * edges + edge
            x[:, i, col] = response
            x[:, j, col] = -response
    return x.reshape(-1, x.shape[2]) * scale(n), (wt @ record.force).ravel()


def matrix(history: list[Observation]) -> tuple[FloatArray, FloatArray]:
    if not history:
        raise ValueError("At least one actual measurement is needed")
    rows, targets = zip(*(design(record) for record in history), strict=True)
    return np.concatenate(rows), np.concatenate(targets)


def coefficient_bounds(n: int, kind: str) -> tuple[FloatArray, FloatArray]:
    if kind not in ESTIMATORS:
        raise ValueError(f"Unknown estimator {kind}")
    edges = len(layout(n))
    lower = np.zeros(3 * n + 3 * edges)
    for index, name in enumerate(("mass", "k0", "c0")):
        lower[index * n : (index + 1) * n] = BOUNDS[name][0] / BOUNDS[name][1]
    upper = np.ones_like(lower)
    if kind == "independent":
        upper[3 * n :] = 0
    elif kind.endswith("linear") and kind != "structured-nonlinear":
        upper[-edges:] = 0
    return lower, upper


def unpack(n: int, coefficient: FloatArray) -> Plant:
    values = coefficient * scale(n)
    pairs = layout(n)
    graphs = []
    for t in range(3):
        edge_weights = np.zeros((n, n))
        for j, (a, b) in enumerate(pairs):
            edge_weights[a, b] = edge_weights[b, a] = values[3 * n + t * len(pairs) + j]
        graphs.append(edge_weights)
    return Plant(
        mass=values[:n],
        k0=values[n : 2 * n],
        c0=values[2 * n : 3 * n],
        stiffness=graphs[0],
        damping=graphs[1],
        nonlinear=graphs[2],
    )


def fit(history: list[Observation], kind: str = "structured-nonlinear") -> Fit:
    n = history[0].position.shape[1]
    x, y = matrix(history)
    low, high = coefficient_bounds(n, kind)
    active = high > 0
    x = x[:, active]
    ridge = np.full(len(low), 2e-5)[active]
    mid = ((low + high) / 2)[active]
    active_positions = np.flatnonzero(active)
    mid[active_positions >= 3 * n] = 0
    sparsity = (active_positions >= 3 * n) * (
        1e-5 if kind.startswith("structured") else 0
    )
    gram = x.T @ x / len(y) + np.diag(ridge)
    linear = -(x.T @ y / len(y)) - ridge * mid + sparsity

    def objective(z: FloatArray) -> tuple[float, FloatArray]:
        product = gram @ z
        return float(z @ (product / 2 + linear)), product + linear

    fitted = minimize(
        objective,
        mid,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(low[active], high[active], strict=True)),
        options={"maxiter": 450, "ftol": 1e-13, "gtol": 1e-8},
    )
    if not np.isfinite(fitted.x).all() or not fitted.success:
        raise ValueError(f"Identification did not converge: {fitted.message}")
    z = np.zeros_like(low)
    z[active] = fitted.x
    loss = float(np.mean((x @ fitted.x - y) ** 2))
    cov = np.zeros((len(z), len(z)))
    cov[np.ix_(active, active)] = np.linalg.inv(gram) * max(loss, 1e-8) / len(y)
    return Fit(unpack(n, z), z, cov, loss)
