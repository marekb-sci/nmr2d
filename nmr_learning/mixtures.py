"""Combine calibrated and legacy examples within each optimization batch."""

import hashlib
from dataclasses import fields, replace
from pathlib import Path


def settings(fraction, size, simulation, amplitude):
    """Describe the training intervention independently of validation and testing."""
    if simulation != "calibrated" or amplitude == "intrinsic":
        raise ValueError(
            "Mixed training needs calibrated simulation and a shared amplitude model"
        )
    if not 0 < fraction < 1:
        raise ValueError("Use a legacy fraction strictly between zero and one")
    count = round(size * fraction)
    if not 0 < count < size:
        raise ValueError("Each training batch needs examples from both generators")
    return dict(
        legacy_fraction=fraction,
        legacy_count=count,
        calibrated_count=size - count,
        selection="calibrated",
        implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def concatenate(calibrated, legacy):
    """Normalize metadata and pad only the variable-length dimension of peak lists."""
    import torch

    def join(left, right):
        return torch.cat((left, right))

    def stack_records(first, second):
        values = {}
        for f in fields(first):
            left, right = getattr(first, f.name), getattr(second, f.name)
            if f.name == "h_step" and right is None:
                # The older workers used a single proton step for scoring.
                right = left.new_full((len(second.observed),), 0.00782)
            values[f.name] = join(left, right)
        return replace(first, **values)

    if not hasattr(calibrated, "scan"):
        return stack_records(calibrated, legacy)

    slots = max(calibrated.labels.shape[1], legacy.labels.shape[1])

    def pad(tensor):
        missing = slots - tensor.shape[1]
        if not missing:
            return tensor
        empty = tensor.new_zeros((len(tensor), missing, *tensor.shape[2:]))
        return torch.cat((tensor, empty), dim=1)

    return replace(
        calibrated,
        signal=join(calibrated.signal, legacy.signal),
        scan=stack_records(calibrated.scan, legacy.scan),
        profile=join(calibrated.profile, legacy.profile),
        true_fraction=join(calibrated.true_fraction, legacy.true_fraction),
        labels=join(pad(calibrated.labels), pad(legacy.labels)),
        path=join(pad(calibrated.path), pad(legacy.path)),
        envelope=join(pad(calibrated.envelope), pad(legacy.envelope)),
    )


class Mixture:
    """Draw from two private generators at the same acquisition length."""

    def __init__(self, calibrated, seed, policy):
        self.calibrated = calibrated
        self.legacy = type(calibrated)(
            calibrated.device,
            seed,
            simulation="legacy",
            trajectory=calibrated.trajectory,
            amplitude=calibrated.amplitude,
        )
        self.count = policy["legacy_count"]

    def sample(self, size, n):
        if not 0 < self.count < size:
            raise ValueError("Expected a mixed batch at the configured size")
        calibrated = self.calibrated.sample(size - self.count, n)
        legacy = self.legacy.sample(self.count, n)
        return concatenate(calibrated, legacy)
