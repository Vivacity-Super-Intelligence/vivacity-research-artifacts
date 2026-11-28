"""Constrained force catalogue and position-only measurement boundary."""

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike

from .physics import FloatArray, Plant, simulate

DT = 0.02
DURATION = 3.0
MAX_AMPLITUDE = 1.0
MAX_SLEW = 12.0


@dataclass(frozen=True)
class Instrument:
    name: str
    stride: int
    quantum_m: float
    noise_sd_m: float


INSTRUMENTS = MappingProxyType(
    {
        "clean": Instrument("clean", 1, 0.0, 0.0),
        "primary": Instrument("primary", 1, 0.001, 0.0015),
        "stress": Instrument("stress", 2, 0.002, 0.004),
    }
)


@dataclass(frozen=True)
class Observation:
    probe: str
    time_s: FloatArray
    position_m: FloatArray
    input_energy: float

    @property
    def observation_count(self) -> int:
        return self.position_m.size

    def public_record(self) -> dict:
        return {
            "probe": self.probe,
            "time_s": self.time_s.tolist(),
            "position_m": self.position_m.tolist(),
            "input_energy": self.input_energy,
            "observation_count": self.observation_count,
        }


def _grid(dt: float) -> FloatArray:
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Experiment time step must be positive and finite")
    count = int(round(DURATION / dt))
    if count < 2 or not np.isclose(count * dt, DURATION, rtol=0, atol=1e-12):
        raise ValueError("Experiment time step must divide 3.0 s")
    return np.arange(count + 1) * dt


def input_energy(force: ArrayLike, dt: float = DT) -> float:
    """Integrate squared force in N² s using linear interpolation between rows."""
    values = np.asarray(force, dtype=float)
    left, right = values[:-1], values[1:]
    return float(dt / 3 * np.sum(left**2 + left * right + right**2))


def validate_force(force: ArrayLike, dof: int, dt: float = DT) -> FloatArray:
    values = np.asarray(force, dtype=float)
    expected = (len(_grid(dt)), dof)
    if values.shape != expected or not np.isfinite(values).all():
        raise ValueError(f"Expected finite force with shape {expected}")
    if np.max(np.abs(values)) > MAX_AMPLITUDE + 1e-12:
        raise ValueError("Force exceeds amplitude limit")
    if np.max(np.abs(np.diff(values, axis=0))) > MAX_SLEW * dt + 1e-12:
        raise ValueError("Force exceeds slew limit")
    if np.max(np.abs(values[[0, -1]])) > 1e-12:
        raise ValueError("Force must start and end at zero")
    return values


def _bounded(force: FloatArray, dt: float) -> FloatArray:
    force[[0, -1]] = 0
    amplitude = float(np.max(np.abs(force)))
    slew = float(np.max(np.abs(np.diff(force, axis=0)))) / dt
    scale = min(
        1.0,
        0.98 * MAX_AMPLITUDE / max(amplitude, 1e-12),
        0.98 * MAX_SLEW / max(slew, 1e-12),
    )
    return force * scale


def _window(t: FloatArray) -> FloatArray:
    ramp = np.minimum(np.minimum(t, DURATION - t) / 0.25, 1.0)
    return np.sin(np.pi / 2 * ramp) ** 2


def library(dof: int, dt: float = DT) -> dict[str, FloatArray]:
    """Public, legal acquisition programs with known actuator ordering."""
    if dof not in range(2, 7):
        raise ValueError("Expected two to six coordinates")
    t = _grid(dt)
    envelope = _window(t)
    output = {}
    phase = np.arange(dof) * (2 * np.pi / dof)
    for i in range(dof):
        index = np.arange(dof) == i
        axis = 0.9 * np.sin(2 * np.pi * (0.53 * t + 0.15)) * envelope
        pulse = (
            0.9
            * (
                np.exp(-(((t - 0.68) / 0.27) ** 2))
                - np.exp(-(((t - 1.58) / 0.38) ** 2))
            )
            * envelope
        )
        chirp = 0.85 * np.sin(2 * np.pi * (0.23 * t + 0.19 * t**2)) * envelope
        output[f"axis-{i}"] = axis[:, None] * index
        output[f"pulse-{i}"] = pulse[:, None] * index
        output[f"chirp-{i}"] = chirp[:, None] * index
        harmonics = (np.arange(dof) + i) % dof + 1
        signs = (-1.0) ** ((np.arange(dof) * i) % 2)
        output[f"orthogonal-{i}"] = (
            0.86 * np.sin(2 * np.pi * t[:, None] * harmonics / DURATION) * signs
        )
        output[f"phase-{i}"] = (
            0.8
            * np.sin(2 * np.pi * (0.46 + 0.12 * (i % 4)) * t[:, None] + phase)
            * envelope[:, None]
        )
        output[f"multisine-{i}"] = envelope[:, None] * (
            0.46 * np.sin(2 * np.pi * 0.41 * t[:, None] + np.roll(phase, i))
            + 0.33 * np.sin(2 * np.pi * 0.93 * t[:, None] + phase[::-1])
        )
        offsets = (np.arange(dof) + i) % dof
        fraction = (t[:, None] * dof / DURATION) - offsets
        output[f"sequential-{i}"] = 0.88 * np.sin(np.pi * np.clip(fraction, 0, 1))
        rng = np.random.default_rng(np.random.SeedSequence([647155, dof, i]))
        knots = np.linspace(0, DURATION, 13)
        targets = np.vstack(
            (np.zeros(dof), rng.choice([-0.72, 0.0, 0.72], (11, dof)), np.zeros(dof))
        )
        output[f"coded-{i}"] = np.column_stack(
            [np.interp(t, knots, channel) for channel in targets.T]
        )
    same = 0.77 * np.sin(2 * np.pi * 0.51 * t) * envelope
    output["simultaneous"] = np.repeat(same[:, None], dof, axis=1)
    return {key: _bounded(force, dt) for key, force in output.items()}




def observe(
    plant: Plant,
    force: ArrayLike,
    dt: float = DT,
    instrument: str = "primary",
    seed: int = 0,
    *,
    probe: str = "public",
) -> Observation:
    """Simulate from rest and return quantized, position-only samples."""
    settings = INSTRUMENTS[instrument]
    legal = validate_force(force, plant.dof, dt)
    positions = simulate(plant, legal, dt)[:: settings.stride].copy()
    if settings.noise_sd_m:
        positions += np.random.default_rng(seed).normal(
            scale=settings.noise_sd_m, size=positions.shape
        )
    if settings.quantum_m:
        positions = np.rint(positions / settings.quantum_m) * settings.quantum_m
    time = _grid(dt)[:: settings.stride].copy()
    for values in (time, positions):
        values.setflags(write=False)
    return Observation(probe, time, positions, input_energy(legal, dt))


class Session:
    """Operator-only state. Provide policies with public_task and acquired packets."""

    def __init__(
        self,
        plant: Plant,
        *,
        instrument: str = "primary",
        seed: int = 0,
        credits: int = 6,
        energy_limit: float | None = None,
        observation_limit: int | None = None,
        dt: float = DT,
        catalogue: Mapping[str, FloatArray] | None = None,
    ):
        if not isinstance(credits, int) or credits < 1:
            raise ValueError("Credits must be a positive integer")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("Observation seed must be a nonnegative integer")
        settings = INSTRUMENTS[instrument]
        self._plant = plant
        self._dt = dt
        self._instrument = settings
        self._seed = seed
        self._credit_limit = credits
        self._energy_limit = (
            credits * plant.dof * 0.5 if energy_limit is None else float(energy_limit)
        )
        if not np.isfinite(self._energy_limit) or self._energy_limit < 0:
            raise ValueError("Expected a finite nonnegative energy limit")
        self._points_per_experiment = len(_grid(dt)[:: settings.stride]) * plant.dof
        self._observation_limit = (
            self._points_per_experiment * credits
            if observation_limit is None
            else observation_limit
        )
        if not isinstance(self._observation_limit, int) or self._observation_limit < 0:
            raise ValueError("Observation limit must be a nonnegative integer")
        source = library(plant.dof, dt) if catalogue is None else catalogue
        if not source or not all(isinstance(name, str) and name for name in source):
            raise ValueError("Expected a nonempty named catalogue")
        self._forces = {
            name: validate_force(force, plant.dof, dt).copy()
            for name, force in source.items()
        }
        self._costs = {
            name: input_energy(force, dt) for name, force in self._forces.items()
        }
        self._used: dict[str, float] = {}

    @property
    def remaining(self) -> int:
        return self._credit_limit - len(self._used)

    @property
    def energy_used(self) -> float:
        return sum(self._used.values())

    @property
    def remaining_energy(self) -> float:
        return max(0.0, self._energy_limit - self.energy_used)

    @property
    def observations_used(self) -> int:
        return self._points_per_experiment * len(self._used)

    @property
    def remaining_observations(self) -> int:
        return self._observation_limit - self.observations_used

    @property
    def available(self) -> tuple[str, ...]:
        if (
            not self.remaining
            or self.remaining_observations < self._points_per_experiment
        ):
            return ()
        return tuple(
            name
            for name, cost in self._costs.items()
            if name not in self._used and cost <= self.remaining_energy + 1e-12
        )

    def public_task(self) -> dict:
        return {
            "task": "Recover supported interactions and forecast unseen coordinates.",
            "degrees_of_freedom": self._plant.dof,
            "actuator_channels": list(range(self._plant.dof)),
            "instrument": {
                "name": self._instrument.name,
                "observation": "position_m",
                "sample_hz": 1 / (self._dt * self._instrument.stride),
                "quantum_m": self._instrument.quantum_m,
                "noise_sd_m": self._instrument.noise_sd_m,
            },
            "limits": {
                "duration_s": DURATION,
                "max_amplitude_n": MAX_AMPLITUDE,
                "max_slew_n_s": MAX_SLEW,
                "remaining_experiments": self.remaining,
                "remaining_input_energy": self.remaining_energy,
                "remaining_scalar_observations": self.remaining_observations,
            },
            "available": [
                {"id": name, "input_energy": self._costs[name]}
                for name in self.available
            ],
        }

    def acquire(self, probe: str) -> Observation:
        if not isinstance(probe, str) or probe not in self.available:
            raise ValueError("Unknown, already used or unaffordable experiment")
        self._used[probe] = self._costs[probe]
        content = f"{self._seed}:{self._instrument.name}:{probe}".encode("utf-8")
        noise_seed = int.from_bytes(sha256(content).digest()[:16], "little")
        return observe(
            self._plant,
            self._forces[probe],
            self._dt,
            self._instrument.name,
            noise_seed,
            probe=probe,
        )
