"""Acquisition selectors that consume only public commands and measured packets."""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .estimation import Observation, coefficient_bounds, design, fit, unpack
from .experiment import DT, library
from .physics import simulate

POLICIES = (
    "fixed-axis",
    "fixed-orthogonal",
    "random",
    "d-optimal",
    "adaptive-bayes",
    "structured",
)


@lru_cache(maxsize=12)
def public_information(n: int) -> dict[str, np.ndarray]:
    lower, upper = coefficient_bounds(n, "structured-nonlinear")
    nominal = (lower + upper) / 2
    nominal[3 * n :] *= 0.14
    plant = unpack(n, nominal)
    output = {}
    for name, force in library(n, DT).items():
        time = DT * np.arange(len(force))
        x, _ = design(Observation(name, time, simulate(plant, force, DT), force))
        output[name] = x.T @ x / len(x)
    return output


@dataclass(slots=True)
class Selector:
    policy: str
    n: int
    seed: int
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"Unknown policy {self.policy}")
        self.rng = np.random.default_rng(self.seed)

    def choose(self, legal: tuple[str, ...], history: list[Observation]) -> str:
        if not legal:
            raise ValueError("No legal remaining experiment")
        if self.policy == "random":
            return str(self.rng.choice(legal))
        if self.policy in ("fixed-axis", "fixed-orthogonal"):
            prefixes = (
                ("axis-", "pulse-", "chirp-")
                if self.policy == "fixed-axis"
                else (
                    "orthogonal-",
                    "multisine-",
                    "phase-",
                    "coded-",
                )
            )
            return next(
                (
                    key
                    for prefix in prefixes
                    for key in sorted(legal)
                    if key.startswith(prefix)
                ),
                sorted(legal)[0],
            )

        candidates = public_information(self.n)
        p = len(coefficient_bounds(self.n, "structured-nonlinear")[0])
        precision = np.eye(p) * 0.0025
        for record in history:
            if self.policy == "d-optimal":
                precision += candidates[record.probe]
            else:
                rows, _ = design(record)
                precision += rows.T @ rows / len(rows)
        importance = np.ones(p)
        if self.policy == "structured":
            importance[: 3 * self.n] = 0.4
            if history:
                model = fit(history)
                location = model.coefficient[3 * self.n :]
                # Put extra exploration weight near the registered activity threshold.
                importance[3 * self.n :] = 0.8 + 1.7 * np.exp(
                    -(((location - 0.2) / 0.16) ** 2)
                )

        # Expected Gaussian information, with a fixed public forecast for candidate designs.
        covariance = np.linalg.inv(precision)
        projector = np.linalg.cholesky(covariance)
        weight = importance[:, None] * importance[None, :]
        identity = np.eye(p)
        return max(
            sorted(legal),
            key=lambda name: np.linalg.slogdet(
                identity + projector.T @ (candidates[name] * weight) @ projector
            )[1],
        )
