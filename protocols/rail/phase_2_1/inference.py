"""Shared finite-grid fitter and observation-only adaptive design."""

from dataclasses import asdict
from functools import cache

import numpy as np

from ..prototype.forecasts import Model, Parameters, predict_batch
from ..prototype.policies import WRONG, bank
from .physical import FAMILIES, catalogue


def entropy(probability):
    p = np.asarray(probability)
    p = p[p > 0]
    return float(-p @ np.log(p))


@cache
def public_response_library():
    library = bank()
    springs = 0.9 * (library.families == WRONG)
    return {
        n: predict_batch(c, library.params, springs) for n, c in catalogue().items()
    }


class Observer:
    def __init__(self, instrument):
        self.instrument = instrument
        self.library = bank()
        self.classes = tuple(self.library.families == label for label in FAMILIES)
        self.response = public_response_library()
        self.projection = {
            name: arrays[:, :: instrument.sample_every, : len(instrument.channels)]
            for name, arrays in self.response.items()
        }
        self.groups = {}
        for name, samples in self.response.items():
            visible = instrument.sample(samples)
            frames = np.linspace(1, visible.shape[1] - 1, 5, dtype=int)
            feature = np.rint(visible[:, frames, :] / np.asarray(instrument.scales))
            _, self.groups[name] = np.unique(
                feature.reshape(len(feature), -1), axis=0, return_inverse=True
            )

    def distance(self, reading):
        command = catalogue().get(reading.probe)
        if (
            command is None
            or reading.channels != self.instrument.channels
            or reading.time_s != command.grid_s[:: self.instrument.sample_every]
            or np.shape(reading.values) != self.projection[reading.probe].shape[1:]
            or not np.isfinite(reading.values).all()
        ):
            raise ValueError("Unapproved, missing, or malformed instrument reading")
        residual = self.projection[reading.probe] - np.asarray(reading.values)
        # Compare the continuous prediction to a quantization interval when the
        # device reports a discrete bin. A small residual within the bin keeps
        # ties smooth while avoiding a hard posterior.
        if self.instrument.position_quantum_m:
            position = residual[..., 0]
            beyond = np.sign(position) * np.maximum(
                np.abs(position) - self.instrument.position_quantum_m / 2, 0
            )
            residual[..., 0] = 0.2 * position + 0.8 * beyond
        return np.square(residual / self.instrument.scales).mean(axis=(1, 2))

    def posterior(self, loss):
        weight = self.library.prior()
        allowed = weight > 0
        weight[allowed] *= np.exp(-2 * (loss[allowed] - loss[allowed].min()))
        return weight / weight.sum()

    def belief(self, weights):
        return {
            name: float(weights[mask].sum())
            for name, mask in zip(FAMILIES, self.classes, strict=True)
        }

    def decide(self, loss, eligible):
        posterior = self.posterior(loss)
        class_mass = self.belief(posterior)
        scores = {}
        for name in eligible:
            groups = self.groups[name]
            marginal = entropy(np.bincount(groups, weights=posterior))
            conditional = 0.0
            for label, mask in zip(FAMILIES, self.classes, strict=True):
                mass = class_mass[label]
                if mass > 0:
                    conditional += mass * entropy(
                        np.bincount(groups[mask], weights=posterior[mask] / mass)
                    )
            scores[name] = (max(0.0, marginal - conditional), marginal)
        selected = max(scores, key=scores.get)
        return selected, {
            "family_belief": class_mass,
            "belief_entropy": entropy(tuple(class_mass.values())),
            "candidate_scores": scores,
            "rationale": "family mutual information, then packet entropy",
        }

    def fit(self, loss, label=None):
        return self.library.models[self.library.fit(loss, label)]

    def forecast(self, name, model):
        index = int(model.identifier.removeprefix("library-"))
        return self.response[name][index]

    def loss(self, readings):
        total = np.zeros(len(self.library.models))
        for reading in readings:
            total += self.distance(reading)
        return total


@cache
def observer(instrument):
    return Observer(instrument)


PRIOR = Model("prior-nominal", "viscous", Parameters(0.585, 0.0975, 0.0525, 0.0, 0))
PRIOR_VERSION = "phase2-family-balanced-grid-v1"


def lock_payload(model, readings, event_index, class_belief):
    model.validate()
    return {
        "model": asdict(model),
        "training_observation_sha256": tuple(r.sha256 for r in readings),
        "heldout_uncertainty": "point_forecast",
        "family_belief": class_belief,
        "lock_event_index": event_index,
        "version": "phase2.1-predictor-lock-v1",
    }
