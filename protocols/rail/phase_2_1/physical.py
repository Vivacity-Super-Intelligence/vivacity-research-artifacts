"""Phase 2 native physics with matched-effort probes and virtual instrumentation."""

import json
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ..prototype.commands import from_array
from ..prototype.config import DT, STEPS, digest
from ..prototype.simulator import FAMILIES, Rail, paired_scenarios

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "config" / "experiment.json"
CONFIG = MappingProxyType(json.loads(SPEC.read_text(encoding="utf-8")))
CREDITS = CONFIG["credits"]
RAW_FRAME_S = DT * 10
FORCES = {"H": 0.72, "L": 0.24, "h": -0.72, "l": -0.24, "0": 0.0}

# Each waveform has six blocks of each high-force sign, four of each low-force sign,
# and ten zero blocks. A block is 40 ms, with the inherited 2 ms command clock.
PATTERNS = {
    "step_decay": (
        "HHHHHHLLLL0000000000llllhhhhhh",
        "sustained response then passive decay",
    ),
    "spaced_pulses": ("LL00HHH00ll00hhh00LLHHH00llhhh", "short pulse transients"),
    "reversal": (
        "HHHHHHhhhhhh00000LLLLllll00000",
        "signed reversal and lower-force response",
    ),
    "coast": ("HHHHHH00000000hhhhhhLLLLllll00", "early high-speed coast-down"),
    "staircase": ("LLHHHLlhhhl000LHHH000llhhh0000", "multiple force levels and coast"),
    "fast_alternation": (
        "HhHhHhHhHhHhLlLlLlLl0000000000",
        "rapid reversals and actuator phase",
    ),
    "mixed_timescale": (
        "Hh00Hh00HhLLllHHHhhhLLll000000",
        "alternating and sustained excitation",
    ),
}


@cache
def catalogue():
    canonical = sorted("H" * 6 + "h" * 6 + "L" * 4 + "l" * 4 + "0" * 10)
    result = {}
    for probe, (pattern, _) in PATTERNS.items():
        if sorted(pattern) != canonical:
            raise ValueError(f"Unbalanced physical effort in {probe}")
        force = np.repeat([FORCES[code] for code in pattern], STEPS // len(pattern))
        result[probe] = from_array(probe, force)
    ids = {cmd.identity for cmd in result.values()}
    if len(ids) != len(result):
        raise ValueError("Duplicate probes")
    return MappingProxyType(result)


def effort(command):
    force = np.asarray(command.force_n)
    return {
        "seconds": len(force) * DT,
        "absolute_impulse_n_s": float(np.sum(np.abs(force)) * DT),
        "squared_input_n2_s": float(np.sum(np.square(force)) * DT),
        "maximum_force_n": float(np.max(np.abs(force))),
        "actuation_energy_j": None,
    }


def describe(profile):
    return [
        {
            "probe_id": name,
            "probe_version": "equal-histogram-v1",
            "description": PATTERNS[name][1],
            "input_sequence": command.force_n,
            "input_units": "N",
            "duration_s": command.grid_s[-1],
            "sampling_schedule_s": tuple(command.grid_s[:: profile.sample_every]),
            "cost": 1,
            "applicable_plant_families": FAMILIES,
            "expected_information_target": PATTERNS[name][1],
            "physical_constraints": {
                "force_n": 0.9,
                "position_m": 0.28,
                "velocity_m_s": 1.25,
            },
            "validation_status": "requires_native_validation_receipt",
            "command_sha256": command.identity,
            **effort(command),
        }
        for name, command in catalogue().items()
    ]


@dataclass(frozen=True, slots=True)
class Sensor:
    id: str
    sample_every: int
    position_quantum_m: float
    velocity: bool

    @property
    def channels(self):
        return ("position_m", "velocity_m_s") if self.velocity else ("position_m",)

    @property
    def scales(self):
        # This likelihood scale encodes finite library mismatch, not injected noise.
        return (
            (0.0004, 0.003)
            if self.velocity
            else (max(self.position_quantum_m, 0.0004),)
        )

    def sample(self, trajectory):
        width = len(self.channels)
        values = np.asarray(trajectory, dtype=float)[
            ..., :: self.sample_every, :width
        ].copy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite virtual measurement")
        if self.position_quantum_m:
            values[..., 0] = (
                np.round(values[..., 0] / self.position_quantum_m)
                * self.position_quantum_m
            )
        return values

    def observe(self, command, raw):
        if np.shape(raw) != (len(command.grid_s), 3):
            raise ValueError("Missing or misaligned native data")
        return Reading(
            command.name,
            command.grid_s[:: self.sample_every],
            self.channels,
            tuple(tuple(map(float, row)) for row in self.sample(raw)),
        )


@dataclass(frozen=True, slots=True)
class Reading:
    probe: str
    time_s: tuple
    channels: tuple
    values: tuple

    @property
    def sha256(self):
        return digest(asdict(self))


def profiles():
    return tuple(Sensor(**item) for item in CONFIG["virtual_instruments"])




class World:
    """Private trusted worker. Same plant/probe pair shares one native receipt across policies."""

    def __init__(self, truth):
        self.rail = Rail(truth)
        self.native = {}
        self.commands = {}

    def execute(self, command):
        if (
            command.name in self.commands
            and self.commands[command.name].identity != command.identity
        ):
            raise ValueError("A command ID was reused for different forces")
        if command.name not in self.native:
            self.native[command.name] = self.rail.run(command)
            self.commands[command.name] = command
        return self.native[command.name]


def plants(seed, count):
    return paired_scenarios(seed, count)
