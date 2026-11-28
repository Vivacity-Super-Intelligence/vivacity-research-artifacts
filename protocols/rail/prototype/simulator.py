"""Operator-only native plant. Policies receive observation tuples, never this module's state."""

import math
from dataclasses import dataclass
from functools import cache
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from pathlib import Path

from .config import CONFIG, DT, STRIDE, digest

FAMILIES = ("viscous", "quadratic", "delayed")


@dataclass(frozen=True, slots=True)
class Plant:
    family: str
    damping: float
    coulomb: float
    tau: float
    quadratic: float
    delay_steps: int


@cache
def rail_xml():
    carriage = ET.parse(Path(__file__).with_name("carriage.xml")).getroot()
    root = ET.Element("mujoco", model="vivacity-v2-x-carriage")
    ET.SubElement(
        root, "option", timestep=str(DT), integrator="Euler", gravity="0 0 -9.81"
    )
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="x_carriage")
    for tag in ("joint", "inertial", "geom"):
        body.append(carriage.find(tag))
    body.find("joint").set("limited", "true")
    motor = ET.SubElement(root, "actuator")
    ET.SubElement(
        motor,
        "general",
        name="force",
        joint="x",
        dyntype="filterexact",
        dynprm="0.04",
        actearly="true",
        gaintype="fixed",
        gainprm="1",
        biastype="none",
        ctrllimited="true",
        ctrlrange="-0.9 0.9",
        forcelimited="true",
        forcerange="-0.9 0.9",
    )
    return ET.tostring(root, encoding="unicode")


class Rail:
    def __init__(self, truth):
        self.truth = truth
        self.model = mujoco.MjModel.from_xml_string(rail_xml())
        self.model.dof_damping[0] = truth.damping
        self.model.actuator_dynprm[0, 0] = truth.tau
        self.data = mujoco.MjData(self.model)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def run(self, command):
        self.reset()
        truth = self.truth
        samples = [(0.0, 0.0, 0.0)]
        for i, _ in enumerate(command.force_n):
            j = i - truth.delay_steps
            self.data.ctrl[0] = command.force_n[j] if j >= 0 else 0.0
            v = self.data.qvel[0]
            self.data.qfrc_applied[0] = (
                -truth.coulomb * np.tanh(v / 0.018) - truth.quadratic * abs(v) * v
            )
            mujoco.mj_step(self.model, self.data)
            x, next_v = float(self.data.qpos[0]), float(self.data.qvel[0])
            if (
                not math.isfinite(x + next_v)
                or abs(x) > CONFIG["position_limit_m"]
                or abs(next_v) > CONFIG["velocity_limit_m_s"]
            ):
                raise RuntimeError(
                    "Native physics left the calibrated operating domain"
                )
            if (i + 1) % STRIDE == 0:
                samples.append((x, next_v, (next_v - v) / DT))
        if not math.isclose(
            self.data.time, len(command.force_n) * DT, abs_tol=1e-10, rel_tol=0
        ):
            raise RuntimeError("Native physics did not finish on the commanded grid")
        return tuple(samples)


def paired_scenarios(secret, count):
    for family_index, family in enumerate(FAMILIES):
        for slot in range(count):
            rng = np.random.default_rng(
                np.random.SeedSequence([secret, family_index, slot])
            )
            truth = Plant(
                family,
                float(rng.uniform(0.22, 0.95)),
                float(rng.uniform(0.035, 0.16)),
                float(rng.uniform(0.021, 0.084)),
                float(rng.uniform(2.5, 9.0)) if family == "quadratic" else 0.0,
                int(rng.integers(13, 46)) if family == "delayed" else 0,
            )
            alias = digest(("scenario-v1", secret, family_index, slot))[:20]
            yield alias, truth
