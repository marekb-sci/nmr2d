"""Experimental metadata and mappings to the supplied stable reference lists."""

import csv
from dataclasses import dataclass
from hashlib import file_digest
from importlib.resources import files
from pathlib import Path

# All eleven GB1 procpar files specify the same transmitter frequencies.
# Use the labels in the six full-width stable spectra and their peak lists.
GB1_CARRIERS = (4.773, 117.897)
GB1_ROOT = Path("data/GB1/GB1_2026Aug29")


def is_calibrated_gb1(path):
    """Limit the common carrier labels to exact copies of the audited GB1 data."""
    manifest = files("nmr_tracks").joinpath("gb1.sha256").read_text(encoding="ascii")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return any(line.startswith(digest + "  ") for line in manifest.splitlines())


@dataclass(frozen=True)
class Experiment:
    protein: str
    path: Path
    profile: str
    start: float
    hot: float

    @classmethod
    def from_metadata(cls, meta):
        """Recover the catalog location without reopening the measured signal."""
        return cls(
            meta["protein"],
            Path(meta["source"]).parent,
            meta["profile"],
            meta["start_c"],
            meta["hot_c"],
        )

    @property
    def name(self):
        # A catalog still identifies the experiment when raw files are absent.
        directory = self.path.parent if self.path.is_file() else self.path
        return f"{self.protein}/{directory.name}"

    @property
    def control(self):
        return self.start == self.hot

    def temperature(self, fraction):
        return self.start + (self.hot - self.start) * fraction

    @property
    def carriers(self):
        return GB1_CARRIERS if self.protein == "GB1" else None

    @property
    def first_point(self):
        # This control alone specifies SP -c 0.7 on the indirect axis.
        if self.protein == "GB1" and self.control and self.start == 30:
            return 0.7
        return 0.5


def read_catalog(catalog="experiments.csv", root=None):
    def location(protein):
        if protein == "GB1":
            directory = Path(root) if root is not None else GB1_ROOT
            nested = directory / GB1_ROOT.name
            return nested if nested.is_dir() else directory
        return Path(root or "data/ETH") / (protein + "_VT")

    with open(catalog, newline="") as stream:
        return [
            Experiment(
                row["protein"],
                location(row["protein"]) / row["directory"],
                row["profile"],
                float(row["start_c"]),
                float(row["hot_c"]),
            )
            for row in csv.DictReader(stream)
        ]


TEMPERATURES = {
    "GB1": range(25, 51, 5),
    "GB3": (25, 30, 35, 37.7, 40, 45),
    "PDZ": (25, 30, 35, 37.7),
}


def stable_path(experiment, temperature):
    """Resolve just one list. Pairing never needs to look for other temperatures."""
    root = experiment.path.parent
    if experiment.protein == "GB1":
        return root / "listy_pikow" / f"{temperature:g}.list"
    if experiment.protein == "GB3":
        return root / "listy" / f"{temperature:g}_stable_assigned.list"
    if experiment.protein == "PDZ":
        lists = root / "listy" / "PDZ_VT_vsav_ref_listy"
        return lists / f"PDZ2_vsav_ref_{temperature:g}stable2.list"
    raise ValueError(
        f"No list convention for {experiment.protein}. Supply a list explicitly"
    )


def stable_paths(experiment):
    """Locate assigned lists in the same frequency frame as the analysis."""
    lists = {}
    for temp in TEMPERATURES.get(experiment.protein, ()):
        if experiment.start <= temp <= experiment.hot:
            path = stable_path(experiment, temp)
            if path.is_file():
                lists[temp] = path
    return lists


def stable_lists(experiment):
    from .pairing import read_list

    return {temp: read_list(path) for temp, path in stable_paths(experiment).items()}
