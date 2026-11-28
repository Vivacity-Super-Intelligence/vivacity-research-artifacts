"""Public fixed and receding-information rail selectors and the common fitter."""

from itertools import combinations

import numpy as np

from .phase_2_1.inference import entropy, observer
from .phase_2_1.physical import catalogue, profiles

CREDITS = 4
FIXED = ("reversal", "staircase", "fast_alternation", "mixed_timescale")
REFERENCE = next(profile for profile in profiles() if profile.id == "position-10hz-1mm")


def choose(policy, readings):
    """Choose one unused probe from the public history and registered catalogue."""
    used = {record.probe for record in readings}
    if len(readings) >= CREDITS or len(used) != len(readings) or used - catalogue().keys():
        raise ValueError("Invalid acquisition history or four credits already used")
    if policy == "fixed":
        return next(probe for probe in FIXED if probe not in used)
    if policy != "receding-information":
        raise ValueError(f"Unknown selector: {policy}")

    fitter = observer(REFERENCE)
    active = fitter.library.prior() > 0
    weight = fitter.posterior(fitter.loss(readings))[active]
    legal = tuple(name for name in catalogue() if name not in used)
    groups = {name: fitter.groups[name][active] for name in legal}
    marginal = {name: entropy(np.bincount(g, weights=weight)) for name, g in groups.items()}
    if len(readings) == CREDITS - 1:
        return max(legal, key=marginal.get)

    def pair_score(pair):
        first, second = (groups[name] for name in pair)
        _, joint = np.unique(first * (int(second.max()) + 1) + second, return_inverse=True)
        return entropy(np.bincount(joint, weights=weight)), max(marginal[name] for name in pair)

    pair = max(combinations(legal, 2), key=pair_score)
    return max(pair, key=marginal.get)


def fit(readings):
    """Lock a common registered-grid fit after four unique public readings."""
    by_probe = {reading.probe: reading for reading in readings}
    if len(readings) != CREDITS or len(by_probe) != CREDITS or by_probe.keys() - catalogue().keys():
        raise ValueError("Fit requires four unique registered probes")
    fitter = observer(REFERENCE)
    model = fitter.fit(fitter.loss([by_probe[key] for key in catalogue() if key in by_probe]))
    model.validate()
    return model
