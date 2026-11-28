"""Deterministic generalized-coordinate plant and independent reference integration."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.linalg import expm

FAMILIES = ("independent", "stiffness", "damping", "mixed", "nonlinear")
SPLITS = ("train", "development")
BOUNDS = MappingProxyType(
    {
        "mass": (0.8, 1.4),
        "k0": (2.0, 5.0),
        "c0": (0.22, 0.5),
        "stiffness": (0.55, 1.75),
        "damping": (0.16, 0.60),
        "nonlinear": (3.5, 11.0),
    }
)
FloatArray = NDArray[np.float64]


def laplacian(edges: FloatArray) -> FloatArray:
    """Convert symmetric nonnegative edge weights to a graph Laplacian."""
    return np.diag(edges.sum(axis=1)) - edges


@dataclass(frozen=True, eq=False)
class Plant:
    mass: FloatArray
    k0: FloatArray
    c0: FloatArray
    stiffness: FloatArray
    damping: FloatArray
    nonlinear: FloatArray
    motif: str = "custom"

    def __post_init__(self) -> None:
        fields = tuple(BOUNDS)
        arrays = [
            np.array(getattr(self, name), dtype=np.float64, copy=True)
            for name in fields
        ]
        n = arrays[0].size
        for i, (name, array) in enumerate(zip(fields, arrays, strict=True)):
            expected = (n,) if i < 3 else (n, n)
            if (
                not 1 <= n <= 6
                or array.shape != expected
                or not np.isfinite(array).all()
            ):
                raise ValueError(f"{name} must have finite values and shape {expected}")
            if np.any(array < 0) or (i < 2 and np.any(array == 0)):
                raise ValueError(f"Invalid physical coefficient in {name}")
            if i >= 3 and (
                not np.array_equal(array, array.T) or np.any(array.diagonal())
            ):
                raise ValueError(f"{name} must be symmetric with a zero diagonal")
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def dof(self) -> int:
        return self.mass.size

    @property
    def family(self) -> str:
        if self.nonlinear.any():
            return "nonlinear"
        if self.stiffness.any() and self.damping.any():
            return "mixed"
        if self.stiffness.any():
            return "stiffness"
        if self.damping.any():
            return "damping"
        return "independent"

    @property
    def topology_id(self) -> str:
        return topology_id(self)


@lru_cache(maxsize=6)
def _permuted_edges(n: int):
    ordering = np.asarray(list(permutations(range(n))), dtype=int)
    i, j = np.triu_indices(n, k=1)
    return ordering[:, i], ordering[:, j]


def topology_id(plant: Plant) -> str:
    """Label-invariant identifier for the exact typed graph, excluding strengths."""
    typed = (
        (plant.stiffness > 0).astype(np.uint8)
        + 2 * (plant.damping > 0).astype(np.uint8)
        + 4 * (plant.nonlinear > 0).astype(np.uint8)
    )
    canonical = min(row.tobytes() for row in typed[_permuted_edges(plant.dof)])
    return sha256(bytes([plant.dof]) + canonical).hexdigest()[:16]


def topology_options(dof: int, split: str) -> tuple[str, ...]:
    """Disjoint untyped motifs for coupled families, except at two coordinates."""
    if dof not in range(2, 7) or split not in SPLITS:
        raise ValueError("Expected two to six coordinates and train/development")
    if dof == 2:
        return ("single-edge",)
    if dof == 3:
        return {
            "train": ("single-edge",),
            "development": ("chain",),
        }[split]
    return {
        "train": ("single-edge", "chain", "short-chain"),
        "development": ("star", "matching"),
    }[split]


def _edges(n: int, motif: str) -> list[tuple[int, int]]:
    if motif == "single-edge":
        return [(0, 1)]
    if motif == "chain":
        return [(i, i + 1) for i in range(n - 1)]
    if motif == "short-chain":
        return [(i, i + 1) for i in range(n - 2)]
    if motif == "star":
        return [(0, i) for i in range(1, n)]
    if motif == "matching":
        return [(i, i + 1) for i in range(0, n - 1, 2)]
    if motif == "ring":
        return [(i, i + 1) for i in range(n - 1)] + [(0, n - 1)]
    if motif == "clique":
        return list(combinations(range(n), 2))
    if motif == "triangle-island":
        return [(0, 1), (0, 2), (1, 2)] + [(i, i + 1) for i in range(3, n - 1, 2)]
    raise ValueError(f"Unknown motif: {motif}")


def _weighted(n: int, edges, name: str, rng: np.random.Generator) -> FloatArray:
    adjacency = np.zeros((n, n))
    for i, j in edges:
        adjacency[i, j] = adjacency[j, i] = rng.uniform(*BOUNDS[name])
    return adjacency


def generate(dof: int, family: str, seed: int, split: str = "development") -> Plant:
    """Generate one hidden draw using independent split and family namespaces."""
    motifs = topology_options(dof, split)
    if family not in FAMILIES:
        raise ValueError(f"Unknown physical family: {family}")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [int(seed), dof, FAMILIES.index(family), SPLITS.index(split)]
        )
    )
    motif = str(rng.choice(motifs)) if family != "independent" else "empty"
    order = rng.permutation(dof)
    edges = [
        tuple(sorted((int(order[i]), int(order[j]))))
        for i, j in (_edges(dof, motif) if motif != "empty" else ())
    ]
    damping_edges = edges if family == "damping" else []
    if family == "mixed":
        other = sorted(set(combinations(range(dof), 2)) - set(edges))
        candidates = other or sorted(edges)
        indices = rng.permutation(len(candidates))[: max(1, dof // 2)]
        damping_edges = [candidates[index] for index in indices]
    return Plant(
        mass=rng.uniform(*BOUNDS["mass"], dof),
        k0=rng.uniform(*BOUNDS["k0"], dof),
        c0=rng.uniform(*BOUNDS["c0"], dof),
        stiffness=_weighted(
            dof, edges if family in ("stiffness", "mixed") else [], "stiffness", rng
        ),
        damping=_weighted(dof, damping_edges, "damping", rng),
        nonlinear=_weighted(
            dof, edges if family == "nonlinear" else [], "nonlinear", rng
        ),
        motif=motif,
    )


@lru_cache(maxsize=128)
def _operators(plant: Plant) -> tuple[FloatArray, FloatArray, FloatArray]:
    return (
        np.diag(plant.k0) + laplacian(plant.stiffness),
        np.diag(plant.c0) + laplacian(plant.damping),
        1.0 / plant.mass,
    )


def acceleration(plant: Plant, q: ArrayLike, v: ArrayLike, u: ArrayLike) -> FloatArray:
    q, v, u = (np.asarray(value, dtype=float) for value in (q, v, u))
    stiffness, damping, inverse_mass = _operators(plant)
    force = u - stiffness @ q - damping @ v
    if plant.nonlinear.any():
        difference = q[:, None] - q[None, :]
        force -= (plant.nonlinear * difference**3).sum(axis=1)
    return force * inverse_mass


def energy(plant: Plant, q: ArrayLike, v: ArrayLike) -> FloatArray:
    """Mechanical energy in joules, accepting single states or whole trajectories."""
    position, velocity = np.asarray(q), np.asarray(v)
    stiffness, _, _ = _operators(plant)
    quadratic = np.einsum("...i,ij,...j->...", position, stiffness, position)
    differences = position[..., :, None] - position[..., None, :]
    nonlinear = (plant.nonlinear * differences**4).sum(axis=(-2, -1))
    return 0.5 * ((plant.mass * velocity**2).sum(axis=-1) + quadratic) + nonlinear / 8


def natural_frequency_bound(plant: Plant, state_energy: float = 0.0) -> float:
    """Bound the local conservative frequencies in hertz at the given energy."""
    stiffness, _, inverse_mass = _operators(plant)
    tangent = stiffness + laplacian(6 * np.sqrt(plant.nonlinear * state_energy))
    root = np.sqrt(inverse_mass)
    squared = np.linalg.eigvalsh(root[:, None] * tangent * root).max()
    return float(np.sqrt(squared) / (2 * np.pi))


def _inputs(plant: Plant, force: ArrayLike, dt: float, initial: ArrayLike | None):
    data = np.asarray(force, dtype=np.float64)
    n = plant.dof
    if (
        data.ndim != 2
        or data.shape[1] != n
        or len(data) < 2
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"Force must be a finite [T,{n}] array with T >= 2")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Time step must be positive and finite")
    if initial is None:
        start = np.zeros(2 * n)
    else:
        start = np.asarray(initial, dtype=np.float64)
        if start.shape not in ((2 * n,), (2, n)) or not np.isfinite(start).all():
            raise ValueError(
                "Initial condition must give finite positions and velocities"
            )
        start = start.reshape(-1)
    return data, start


@lru_cache(maxsize=192)
def _linear_step(plant: Plant, dt: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    stiffness, damping, inverse_mass = _operators(plant)
    n = plant.dof
    augmented = np.zeros((4 * n, 4 * n))
    augmented[:n, n : 2 * n] = np.eye(n)
    augmented[n : 2 * n, :n] = -inverse_mass[:, None] * stiffness
    augmented[n : 2 * n, n : 2 * n] = -inverse_mass[:, None] * damping
    augmented[n : 2 * n, 2 * n : 3 * n] = np.diag(inverse_mass)
    augmented[2 * n : 3 * n, 3 * n :] = np.eye(n)
    transition = expm(dt * augmented)[: 2 * n]
    return (
        transition[:, : 2 * n],
        transition[:, 2 * n : 3 * n],
        transition[:, 3 * n :] / dt,
    )


def solve(
    plant: Plant,
    force: ArrayLike,
    dt: float,
    initial: ArrayLike | None = None,
    *,
    method: str = "auto",
    substeps: int = 1,
) -> tuple[FloatArray, FloatArray]:
    """Return positions and velocities at force samples using linear input interpolation."""
    data, state = _inputs(plant, force, dt, initial)
    if method not in ("auto", "rk4") or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("Unknown integration method or invalid substep count")
    n = plant.dof
    output = np.empty((len(data), 2 * n))
    output[0] = state

    if method == "auto" and not plant.nonlinear.any():
        transition, input_map, slope_map = _linear_step(plant, dt)
        drive = data[:-1] @ input_map.T + np.diff(data, axis=0) @ slope_map.T
        for i, change in enumerate(drive, 1):
            state = transition @ state + change
            output[i] = state
    else:
        stiffness, damping, inverse_mass = _operators(plant)
        nonlinear = plant.nonlinear
        timestep = dt / substeps

        def derivative(y, applied):
            q, v = y[:n], y[n:]
            diff = q[:, None] - q[None, :]
            gradient = stiffness @ q + (nonlinear * diff**3).sum(axis=1)
            out = np.empty_like(y)
            out[:n] = v
            out[n:] = (applied - gradient - damping @ v) * inverse_mass
            return out

        for i, (u0, u1) in enumerate(zip(data[:-1], data[1:], strict=True), 1):
            change = (u1 - u0) / substeps
            for j in range(substeps):
                u = u0 + j * change
                midpoint = u + 0.5 * change
                k1 = derivative(state, u)
                k2 = derivative(state + 0.5 * timestep * k1, midpoint)
                k3 = derivative(state + 0.5 * timestep * k2, midpoint)
                k4 = derivative(state + timestep * k3, u + change)
                state = state + (timestep / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            output[i] = state

    if not np.isfinite(output).all():
        raise FloatingPointError("Simulation diverged")
    return output[:, :n].copy(), output[:, n:].copy()


def simulate(
    plant: Plant,
    force: ArrayLike,
    dt: float,
    initial: ArrayLike | None = None,
    *,
    method: str = "auto",
    substeps: int = 1,
) -> FloatArray:
    """Compute position samples on the registered force grid."""
    return solve(plant, force, dt, initial, method=method, substeps=substeps)[0]


def reference(
    plant: Plant, force: ArrayLike, dt: float, initial: ArrayLike | None = None
) -> tuple[FloatArray, FloatArray]:
    """High-accuracy DOP853 with independently assembled pair forces."""
    data, start = _inputs(plant, force, dt, initial)
    n = plant.dof
    t = np.arange(len(data), dtype=float) * dt
    edges = [
        (i, j, plant.stiffness[i, j], plant.damping[i, j], plant.nonlinear[i, j])
        for i, j in combinations(range(n), 2)
        if plant.stiffness[i, j] or plant.damping[i, j] or plant.nonlinear[i, j]
    ]

    def derivative(time, y):
        q, v = y[:n], y[n:]
        imposed = np.array([np.interp(time, t, channel) for channel in data.T])
        net = imposed - plant.k0 * q - plant.c0 * v
        for i, j, k, c, b in edges:
            dq = q[i] - q[j]
            transfer = k * dq + c * (v[i] - v[j]) + b * dq**3
            net[i] -= transfer
            net[j] += transfer
        return np.concatenate((v, net / plant.mass))

    result = solve_ivp(
        derivative,
        (0.0, t[-1]),
        start,
        method="DOP853",
        t_eval=t,
        rtol=4e-10,
        atol=1e-12,
        max_step=dt,
    )
    if not result.success or not np.isfinite(result.y).all():
        raise FloatingPointError("Reference solver failed")
    return result.y[:n].T.copy(), result.y[n:].T.copy()
