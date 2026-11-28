"""Run a fresh public development system through selection, fit, lock and scoring."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from .coupled.estimation import Observation, fit as coupled_fit
from .coupled.experiment import DT, Session, library
from .coupled.metrics import graph_metrics, trajectory_metrics
from .coupled.physics import generate, simulate
from .coupled.policies import Selector
from .rail.grading import trajectory_errors
from .rail.phase_2_1.physical import catalogue, plants
from .rail.prototype.commands import from_array
from .rail.prototype.config import DT as RAIL_DT, STEPS
from .rail.prototype.forecasts import forecast
from .rail.prototype.simulator import Rail
from .rail.selectors import CREDITS, REFERENCE, choose, fit as rail_fit


def run_rail(seed):
    suites = []
    for (_, truth) in plants(seed, 1):
        native = Rail(truth)
        for policy in ("fixed", "receding-information"):
            readings = []
            for _ in range(CREDITS):
                probe = catalogue()[choose(policy, readings)]
                readings.append(REFERENCE.observe(probe, native.run(probe)))
            predictor = rail_fit(readings)
            lock = sha256(json.dumps(asdict(predictor), sort_keys=True).encode()).hexdigest()
            scores = []
            for i in range(4):
                length = STEPS * (1 if i < 2 else 2)
                t = np.arange(length) * RAIL_DT
                force = .37 * np.sin(np.pi * t / (length * RAIL_DT)) * np.sin(2*np.pi*(.63+.43*i)*t)
                challenge = from_array(f"public-demo-{i+1}", force)
                estimate = forecast(challenge, predictor)
                estimate.validate(challenge)
                scores.append(trajectory_errors(estimate.predictions, native.run(challenge))["nrmse"])
            suites.append({"family":truth.family, "policy":policy, "acquisition_order":[r.probe for r in readings],
                           "locked_model_sha256":lock, "demo_nrmse":float(np.mean(scores))})
    return suites


def run_coupled(seed):
    dof = 3
    truth = generate(dof, "mixed", seed)
    probes = library(dof)
    results = []
    for policy in ("fixed-orthogonal", "adaptive-bayes"):
        session = Session(truth, credits=6, energy_limit=6.0, seed=seed)
        selector = Selector(policy, dof, seed)
        readings = []
        while session.available:
            selected = selector.choose(session.available, readings)
            reading = session.acquire(selected)
            sampled_force = probes[selected][np.rint(reading.time_s / DT).astype(int)]
            readings.append(Observation(selected, reading.time_s, reading.position_m, sampled_force))
        model = coupled_fit(readings)
        lock = sha256(model.coefficient.astype("<f8").tobytes()).hexdigest()
        span = np.arange(round(3 / DT) + 1) * DT
        force = .42 * np.sin(np.pi * span[:, None] / 3)**2 * np.sin(
            2*np.pi*.57*span[:, None]+np.arange(dof)*.61
        )
        commands = {"public-demo":force}
        reference = {key:simulate(truth, command, DT) for key,command in commands.items()}
        predicted = {key:simulate(model.plant, command, DT) for key,command in commands.items()}
        results.append({"policy":policy, "acquisition_order":[r.probe for r in readings],
                        "locked_model_sha256":lock,
                        "demo_nrmse":trajectory_metrics(reference,predicted,commands,DT)["nrmse"],
                        "demo_typed_f1":graph_metrics(truth,model.plant)["macro_f1"]})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=("rail", "coupled"))
    parser.add_argument("--seed", type=int, default=2026112901, help="Public development fixture seed")
    args = parser.parse_args()
    result = (run_rail if args.protocol == "rail" else run_coupled)(args.seed)
    print(json.dumps({"scope":"public development smoke", "protocol":args.protocol, "runs":result},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
