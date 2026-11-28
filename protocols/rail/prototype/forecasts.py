"""Immutable model and sampled trajectory contracts. No executable submissions."""

from dataclasses import asdict, dataclass

import numpy as np

from .config import CONFIG, DT, PREDICTOR_VERSION, STRIDE, UNITS, digest

STATE = ("position_m", "velocity_m_s", "latent_actuator_force_n")
DOMAIN = (CONFIG["command_limit_n"], 2 * CONFIG["duration_s"])
PARAMETER_UNITS = (
    ("damping", "N*s/m"),
    ("coulomb", "N"),
    ("tau", "s"),
    ("quadratic", "N*s^2/m^2"),
    ("delay_steps", "step"),
)
FAMILIES = ("viscous", "quadratic", "delayed", "mass_spring_surrogate")


@dataclass(frozen=True, slots=True)
class Parameters:
    damping: float
    coulomb: float
    tau: float
    quadratic: float
    delay_steps: int


@dataclass(frozen=True, slots=True)
class Model:
    identifier: str
    hypothesis: str
    parameters: Parameters
    version: str = PREDICTOR_VERSION
    state: tuple = STATE
    domain: tuple = DOMAIN
    parameter_units: tuple = PARAMETER_UNITS
    units: tuple = UNITS
    input_spec: str = (
        "bounded ideal force, zero-order hold, 2 ms physics grid, reset from rest"
    )
    limitations: str = (
        "Single contact-free rail. Occupancy checked only in the declared domain."
    )
    uncertainty: None = None

    def validate(self):
        if (
            type(self.identifier) is not str
            or not self.identifier.strip()
            or self.hypothesis not in FAMILIES
            or self.version != PREDICTOR_VERSION
            or self.state != STATE
            or self.domain != DOMAIN
            or self.parameter_units != PARAMETER_UNITS
            or self.units != UNITS
            or self.input_spec != Model.__dataclass_fields__["input_spec"].default
            or type(self.limitations) is not str
            or not self.limitations.strip()
            or self.uncertainty is not None
            or type(self.parameters) is not Parameters
        ):
            raise ValueError("Unsupported physical hypothesis or model contract")
        p = self.parameters
        if (
            any(
                type(x) not in (int, float) or not np.isfinite(x)
                for x in (p.damping, p.coulomb, p.tau, p.quadratic)
            )
            or not (0.10 <= p.damping <= 1.50 and 0 <= p.coulomb <= 0.22)
            or not (0.004 <= p.tau <= 0.12 and 0 <= p.quadratic <= 12)
            or type(p.delay_steps) is not int
            or not 0 <= p.delay_steps <= 55
            or (p.delay_steps > 0) != (self.hypothesis == "delayed")
            or (p.quadratic > 0) != (self.hypothesis == "quadratic")
            or (
                self.hypothesis == "mass_spring_surrogate"
                and (p.coulomb or p.tau != 0.004)
            )
        ):
            raise ValueError(
                "Parameters are inconsistent with declared structure or domain"
            )

    @property
    def fingerprint(self):
        return digest(asdict(self))


@dataclass(frozen=True, slots=True)
class Forecast:
    model: Model
    input_name: str
    input_hash: str
    time_s: tuple[float, ...]
    predictions: tuple[tuple[float, float, float], ...]
    units: tuple = UNITS

    def validate(self, command, *, prediction_domain=True):
        if type(self.model) is not Model:
            raise ValueError("Expected a typed physical model")
        self.model.validate()
        if (
            self.input_name != command.name
            or self.input_hash != command.identity
            or self.units != UNITS
            or type(self.time_s) is not tuple
            or any(type(t) is not float for t in self.time_s)
            or self.time_s != command.grid_s
            or type(self.predictions) is not tuple
            or len(self.predictions) != len(self.time_s)
            or any(
                type(row) is not tuple
                or len(row) != 3
                or any(
                    type(value) not in (int, float) or not np.isfinite(value)
                    for value in row
                )
                for row in self.predictions
            )
        ):
            raise ValueError(
                "Invalid channel, units, force input or trajectory time grid"
            )
        if prediction_domain and any(
            abs(x) > CONFIG["position_limit_m"] or abs(v) > CONFIG["velocity_limit_m_s"]
            for x, v, _ in self.predictions
        ):
            raise ValueError("Forecast exceeds the declared rail domain")

    @property
    def fingerprint(self):
        return digest(asdict(self))


def predict_batch(command, parameters, springs=None):
    """Bounded semi-implicit recurrence. Independent of the MuJoCo worker."""
    damping, coulomb, tau, quadratic, delay = np.asarray(parameters, dtype=float).T
    decay = np.exp(-DT / tau)
    forces = np.asarray(command.force_n)
    mass_dt = DT / (0.8 + DT * damping)
    springs = np.zeros_like(tau) if springs is None else np.asarray(springs)
    delay = delay.astype(int)
    x, v, actuator = (np.zeros_like(tau) for _ in range(3))
    samples = np.zeros((len(tau), len(command.grid_s), 3))
    for i in range(len(forces)):
        j = i - delay
        force = np.where(j >= 0, forces[j.clip(0)], 0.0)
        actuator = decay * actuator + (1 - decay) * force
        a = (
            actuator
            - damping * v
            - coulomb * np.tanh(v / 0.018)
            - quadratic * abs(v) * v
        )
        next_v = v + (a - springs * x) * mass_dt
        x += DT * next_v
        if (i + 1) % STRIDE == 0:
            samples[:, (i + 1) // STRIDE, :] = np.column_stack(
                (x, next_v, (next_v - v) / DT)
            )
        v = next_v
    return samples


def forecast(command, model):
    model.validate()
    spring = 0.9 if model.hypothesis == "mass_spring_surrogate" else 0.0
    rows = predict_batch(command, [list(asdict(model.parameters).values())], [spring])[
        0
    ]
    return Forecast(
        model,
        command.name,
        command.identity,
        command.grid_s,
        tuple(tuple(map(float, row)) for row in rows),
    )
