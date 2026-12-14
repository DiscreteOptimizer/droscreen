"""Instances and sample streams of the facility test bed.

Every random quantity derives from ``seed``: ``numpy.random.SeedSequence``
with the keys ``[ROOT_SEED, study id, template, size, arm, path, purpose]``.
A path of a template and size has two independent streams:

* ``instance``: site and customer locations, cost coefficients, mean demands
  (the constructor seed of ``FacilityInstance``);
* ``sample``: the observations; one stream of scenario indices per path, and
  every sample size N uses its first N entries (nested samples).

The values below reproduce the instances of the paper exactly.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .instance import FacilityInstance

ROOT_SEED = 20261015
STUDY_ID = {"s1f": 1}
PURPOSE_ID = {"instance": 1, "sample": 2}
TEMPLATE_ID = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
SIZE_ID = {"medium": 1, "large": 2, "small": 3}
ARM_ID = {"varying": 0, "fixed": 1}
FIXED_INSTANCE_PATH = 0

# Market-level laws: mixtures of normal laws (weight, mean, standard
# deviation) on the market level theta, and the range of theta.
UNIMODAL = ((1.0, 1.0, 0.18),)
PEAK_MODERATE = ((0.85, 1.0, 0.1), (0.15, 1.3, 0.03))
PEAK_MODERATE_RANGE = (0.7, 1.3)

# Capacity cost, capacity set, market-level law and penalty per template
# (classes 1 to 4 of the paper). "mixed" is the three-piece cost.
TEMPLATES = {
    "T1": dict(cost="linear", capacity="continuous", density="unimodal"),
    "T2": dict(cost="mixed", capacity="continuous", density="peaked"),
    "T3": dict(cost="linear", capacity="modules", density="peaked"),
    "T4": dict(cost="mixed", capacity="modules", density="unimodal"),
}
DENSITIES = {
    "unimodal": dict(law=UNIMODAL, theta_range=(0.5, 1.5), penalty=8.0),
    "peaked": dict(law=PEAK_MODERATE, theta_range=PEAK_MODERATE_RANGE,
                   penalty=20.0),
}
CAPACITY_MAX = 100.0
MODULE = 25.0


def seed(study: str, *keys: int, purpose: str) -> np.random.SeedSequence:
    """``SeedSequence([ROOT_SEED, STUDY_ID[study], *keys, PURPOSE_ID[purpose]])``."""
    return np.random.SeedSequence(
        [ROOT_SEED, STUDY_ID[study], *(int(k) for k in keys),
         PURPOSE_ID[purpose]])


def size_key(size) -> int:
    """Seed key of a size: a name of ``SIZE_ID`` or a plain integer."""
    if isinstance(size, str):
        return SIZE_ID[size]
    return int(size)


def path_seed(study, template, size, path, stream, *,
              arm="varying") -> np.random.SeedSequence:
    """Seed sequence of one stream ("instance" or "sample") of a path."""
    keys = [TEMPLATE_ID[template], size_key(size), ARM_ID[arm], int(path)]
    if stream == "instance" and arm == "fixed":
        keys[3] = FIXED_INSTANCE_PATH
    return seed(study, *keys, purpose=stream)


def integer_seed(sequence) -> int:
    """Deterministic 64-bit integer drawn from a seed sequence."""
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def build_instance(template: str, sites: int, customers: int, scenarios: int,
                   instance_seed: int, *,
                   penalty_multiplier: float = 1.0) -> FacilityInstance:
    """Instance of a template with the given dimensions and integer seed."""
    spec = TEMPLATES[template]
    density = DENSITIES[spec["density"]]
    name = (f"{template}-{sites}x{customers}x{scenarios}-"
            f"{instance_seed & 0xFFFFFFFF:08x}")
    return FacilityInstance(
        sites=int(sites), customers=int(customers), scenarios=int(scenarios),
        capacity=spec["capacity"], cost=spec["cost"],
        penalty=density["penalty"] * penalty_multiplier,
        law=density["law"], theta_range=density["theta_range"],
        seed=int(instance_seed), capacity_max=CAPACITY_MAX, module=MODULE,
        name=name)


def finite_instance(template: str, dims: Sequence[int], size, path: int, *,
                    arm: str = "varying", penalty_multiplier: float = 1.0,
                    study: str = "s1f") -> FacilityInstance:
    """Instance of path ``path``, ``dims`` = (sites, customers, scenarios)."""
    sites, customers, scenarios = dims
    sequence = path_seed(study, template, size, path, "instance", arm=arm)
    return build_instance(template, sites, customers, scenarios,
                          integer_seed(sequence),
                          penalty_multiplier=penalty_multiplier)


def finite_stream(instance: FacilityInstance, study: str, template: str,
                  size, path: int, length: int, *,
                  arm: str = "varying") -> np.ndarray:
    """Scenario indices of the sample stream of a path; a sample of size N
    is ``stream[:N]``."""
    sequence = path_seed(study, template, size, path, "sample", arm=arm)
    return np.random.default_rng(sequence).choice(
        instance.scenarios, size=int(length), p=instance.true_p)


def empirical(stream: np.ndarray, sample_size: int,
              scenarios: int) -> np.ndarray:
    """Empirical law of the first ``sample_size`` entries of ``stream``."""
    return np.bincount(stream[:sample_size],
                       minlength=scenarios) / sample_size
