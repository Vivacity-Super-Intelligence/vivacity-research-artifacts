from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

import numpy as np

from .config import CONFIG, DT, STEPS, STRIDE, digest


@dataclass(frozen=True, slots=True)
class Command:
    name: str
    force_n: tuple[float, ...]

    def __post_init__(self):
        if (
            type(self.name) is not str
            or not self.name
            or type(self.force_n) is not tuple
        ):
            raise ValueError("Expected a named, immutable force series")
        size = len(self.force_n)
        if size < STRIDE or size % STRIDE or size > 2 * STEPS:
            raise ValueError("Command duration is outside the declared grid")
        if any(
            type(force) not in (int, float)
            or not np.isfinite(force)
            or abs(force) > CONFIG["command_limit_n"]
            for force in self.force_n
        ):
            raise ValueError("Force exceeds the bounded input domain")

    @property
    def grid_s(self):
        return tuple(i * DT for i in range(0, len(self.force_n) + 1, STRIDE))

    @property
    def identity(self):
        return digest((DT, self.force_n))


def from_array(name, values):
    return Command(name, tuple(map(float, values)))


@cache
def menu():
    t = np.arange(STEPS) * DT
    return MappingProxyType(
        {
            command.name: command
            for command in (
                from_array("gentle", 0.20 * np.sin(2 * np.pi * t / 0.8) * (t < 0.8)),
                from_array("reversal", np.select([t < 0.3, t < 0.6], [0.72, -0.72])),
                from_array("oscillate", 0.86 * np.sin(2 * np.pi * 6 * t) * (t < 1.0)),
                from_array(
                    "ramp",
                    np.interp(t, [0, 0.38, 0.68, 0.9, 1.2], [0, 0.66, -0.66, 0, 0]),
                ),
                from_array("coast", np.select([t < 0.22, t < 0.40], [-0.80, 0.30])),
                from_array("hold", np.select([t < 0.58, t < 1.0], [0.39, -0.55])),
            )
        }
    )
