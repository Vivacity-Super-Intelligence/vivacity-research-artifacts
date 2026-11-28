"""Scripted policies use a shared numerical hypothesis library and public observations."""

from dataclasses import astuple
from functools import cache
from itertools import product

import numpy as np

from .commands import menu
from .config import SCALES
from .forecasts import Forecast, Model, Parameters, predict_batch

VISCOUS = "viscous"
QUADRATIC = "quadratic"
DELAYED = "delayed"
WRONG = "mass_spring_surrogate"


class HypothesisBank:
    def __init__(self):
        damping = np.linspace(0.20, 0.97, 8)
        coulomb = np.linspace(0.03, 0.165, 7)
        tau = np.linspace(0.020, 0.085, 7)
        models = []
        for family, extra_values in (
            (VISCOUS, (0,)),
            (QUADRATIC, np.linspace(2.4, 9.2, 7)),
            (DELAYED, range(12, 47, 4)),
        ):
            for b, c, t, z in product(damping, coulomb, tau, extra_values):
                p = Parameters(
                    float(b),
                    float(c),
                    float(t),
                    float(z) if family == QUADRATIC else 0.0,
                    int(z) if family == DELAYED else 0,
                )
                models.append(Model(f"library-{len(models)}", family, p))
        for b in np.linspace(0.10, 1.5, 65):
            models.append(
                Model(
                    f"library-{len(models)}",
                    WRONG,
                    Parameters(float(b), 0.0, 0.004, 0.0, 0),
                )
            )
        self.models = tuple(models)
        self.params = np.asarray([astuple(model.parameters) for model in models])
        self.families = np.asarray([model.hypothesis for model in models])
        springs = 0.9 * (self.families == WRONG)
        self.trajectories = {
            name: predict_batch(command, self.params, springs)
            for name, command in menu().items()
        }
        self.groups = {}
        for name, samples in self.trajectories.items():
            # Four velocity coordinates summarize the pulse, coast and reversal transients.
            features = samples[:, [7, 17, 31, 50], 1]
            bins = np.floor(features / 0.012).astype(int)
            _, self.groups[name] = np.unique(bins, axis=0, return_inverse=True)

    def prior(self, family=None):
        if family:
            return (self.families == family).astype(float)
        weights = np.zeros(len(self.models))
        for label in (VISCOUS, QUADRATIC, DELAYED):
            applicable = self.families == label
            weights[applicable] = 1 / (3 * np.count_nonzero(applicable))
        return weights

    def loss(self, observation):
        command = menu()[observation.command_id]
        observation.validate(command)
        measured = np.column_stack((observation.position_m, observation.velocity_m_s))
        return np.mean(
            np.square((self.trajectories[command.name][:, :, :2] - measured) / SCALES),
            axis=(1, 2),
        )

    def weights(self, loss, family=None):
        prior = self.prior(family)
        allowed = prior > 0
        exponent = -(loss[allowed] - loss[allowed].min()) / (2 * 0.025**2)
        prior[allowed] *= np.exp(exponent)
        return prior / prior.sum()

    def fit(self, loss, family=None):
        present = self.prior(family) > 0
        return int(np.argmin(np.where(present, loss, np.inf)))

    def choose(self, observations, eligible, family=None):
        total = sum(
            (self.loss(obs) for obs in observations), np.zeros(len(self.models))
        )
        return self.choose_from_loss(total, eligible, family)

    def choose_from_loss(self, loss, eligible, family=None):
        weights = self.weights(loss, family)

        def gain(name):
            probs = np.bincount(self.groups[name], weights=weights)
            probs = probs[probs > 0]
            return float(-np.dot(probs, np.log(probs)))

        return max(eligible, key=gain)

    def make_forecast(self, name, index):
        cmd = menu()[name]
        return Forecast(
            self.models[index],
            name,
            cmd.identity,
            cmd.grid_s,
            tuple(tuple(map(float, row)) for row in self.trajectories[name][index]),
        )


@cache
def bank():
    return HypothesisBank()
