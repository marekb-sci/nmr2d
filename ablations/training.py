"""Matched Colab jobs for component changes that require training."""

import json
import shlex
from dataclasses import dataclass

import train
from nmr_tracks.artifacts import digest, output_directory, write_csv


@dataclass(frozen=True)
class Job:
    network: str
    width: int
    seed: int
    features: str | None = None

    @property
    def name(self):
        suffix = f"-{self.features}" if self.features else ""
        return f"{self.network}{suffix}-w{self.width}-s{self.seed}"

    @property
    def settings(self):
        detector = self.network == "detector"
        expected = dict(
            network=self.network,
            trajectory="linear" if detector else "curved",
            amplitude="variable",
            simulation="calibrated",
            width=self.width,
            train_seed=self.seed,
            validation_seed=self.seed + 1,
            test_seed=self.seed + 2,
            steps=8000,
            batch_size=32 if detector else 96,
        )
        if detector:
            expected["features"] = self.features
        return expected

    def arguments(self, root):
        args = ["--network", self.network, "--out", str(root / self.name)]
        for key in (
            "trajectory",
            "amplitude",
            "simulation",
            "width",
            "batch_size",
            "steps",
        ):
            args.extend(["--" + key.replace("_", "-"), str(self.settings[key])])
        args.extend(["--seed", str(self.seed)])
        if self.features:
            args.extend(["--features", self.features])
        return args

    def checkpoint(self, root):
        folder = root / self.name
        report = json.loads((folder / "metrics.json").read_text())
        for field, value in self.settings.items():
            if report.get(field) != value:
                raise ValueError(f"{self.name} has unexpected {field}")
        name = "detector.npz" if self.network == "detector" else "trajectory.npz"
        path = folder / name
        checksums = (folder / "SHA256SUMS").read_text().splitlines()
        for file in (path, folder / "metrics.json", folder / "source.zip"):
            if f"{digest(file)}  {file.name}" not in checksums:
                raise ValueError(f"Unverified training artifact {file}")
        return path


def jobs(fit, replicate):
    """Leave a gap between replicates for the validation and test seeds."""
    if not fit.retrained:
        return {}
    if replicate < 0:
        raise ValueError("Replicate must be nonnegative")
    offset = 100 * replicate
    result = {}
    if fit.detector == "neural":
        result["--weights"] = Job(
            "detector", fit.detector_width, 15021 + offset, fit.features
        )
    if fit.temporal:
        result["--trajectory-weights"] = Job(
            "temporal", fit.temporal_width, 29451 + offset
        )
    return result


def prepare(models, root, replicate):
    """Write source packages and launch commands only. No Colab session is opened."""
    unique = dict.fromkeys(
        job for fit in models.values() for job in jobs(fit, replicate).values()
    )
    if not unique:
        raise ValueError("Select a study requiring training, such as features or size")
    output_directory(root)
    rows = []
    for job in unique:
        args = job.arguments(root)
        train.main([*args, "--prepare-only"])
        command = shlex.join(["uv", "run", "--locked", "python", "train.py", *args])
        rows.append(dict(job=job.name, command=command))
    write_csv(root / "launches.csv", rows)
