"""Portable, versioned data exchanged between the four analysis steps."""

import csv
import json
from dataclasses import dataclass, field
from hashlib import file_digest
from itertools import groupby
from pathlib import Path

import numpy as np

FORMAT = "nmr-tracks/1"
TRACK = ["track", "neural_score", "bend_rms_hz", "flags"]
SAMPLE = [
    "increment",
    "measured",
    "t1_s",
    "fraction",
    "h_ppm",
    "n_ppm",
    "height_noise_units",
]
ANNOTATION = [
    "assignment",
    "h_ppm",
    "n_ppm",
    "status",
    "track",
    "distance",
    "ambiguous",
]
SHIFT = """
assignment track ambiguous hot_increment delta_h_ppm delta_n_ppm
delta_h_hz delta_n_hz shift_hz max_shift_hz max_increment
""".split()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields or list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path, fields=None):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if fields is not None and reader.fieldnames != fields:
            raise ValueError(f"Unexpected columns in {path}")
        return list(reader)


def locations(root):
    """The same downstream commands accept a single scan or a catalog batch."""
    if (root / "metadata.json").is_file():
        return [Path(".")]
    rows = read_csv(root / "scans.csv")
    paths = [Path(row.get("experiment", "")) for row in rows]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError(f"Expected distinct acquisitions in {root}/scans.csv")
    for path in paths:
        if path.is_absolute() or ".." in path.parts or len(path.parts) != 2:
            raise ValueError(f"Invalid acquisition directory {path}")
    return paths


def output_directory(folder, source=None):
    """Never overwrite the evidence for an earlier stage."""
    if source and folder.resolve() == source.resolve():
        raise ValueError("Choose an output directory separate from the input")
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(
            f"Output directory is not empty. Choose a new --out for {folder}"
        )
    folder.mkdir(parents=True, exist_ok=True)


def trajectory_fields(stage):
    return TRACK + (["assignment"] if stage == "paired" else []) + SAMPLE


def assignment_counts(annotations):
    """Count in-window starting labels independently of any later references."""
    return dict(
        listed=sum(a["status"] != "outside_window" for a in annotations),
        named=sum(a["status"] == "paired" for a in annotations),
        ambiguous=sum(a["ambiguous"] in (True, "True") for a in annotations),
    )


def write_assignments(folder, tracks, annotations, hot, h_mhz, n_mhz):
    """Keep the complete list audit and rank only named tracks by fitted motion."""
    write_csv(folder / "assignments.csv", annotations, ANNOTATION)
    by_name = {r["assignment"]: r for r in annotations}
    shifts = []
    for track in tracks:
        name = track["assignment"]
        if not name:
            continue
        h = np.subtract(track["h"], track["h"][0])
        n = np.subtract(track["n"], track["n"][0])
        distance = np.hypot(h * h_mhz, n * n_mhz)
        peak = int(distance.argmax())
        shifts.append(
            dict(
                assignment=name,
                track=track["track"],
                ambiguous=by_name[name]["ambiguous"],
                hot_increment=hot,
                delta_h_ppm=h[hot],
                delta_n_ppm=n[hot],
                delta_h_hz=h[hot] * h_mhz,
                delta_n_hz=n[hot] * n_mhz,
                shift_hz=distance[hot],
                max_shift_hz=distance[peak],
                max_increment=peak,
            )
        )
    shifts.sort(key=lambda r: (-r["shift_hz"], r["assignment"]))
    write_csv(folder / "shifts.csv", shifts, SHIFT)


@dataclass
class Scan:
    meta: dict
    tracks: list[dict]
    annotations: list[dict] = field(default_factory=list)

    @property
    def fields(self):
        return trajectory_fields(self.meta["stage"])

    def contains(self, point):
        h, n = point
        m = self.meta
        return m["h_right"] <= h <= m["h_left"] and m["n_min"] < n < m["n_max"]

    def positions(self, increment):
        if not 0 <= increment < self.meta["pairs"]:
            raise ValueError(f"Increment {increment} is outside the acquisition")
        points = [(p["h"][increment], p["n"][increment]) for p in self.tracks]
        return np.asarray(points, dtype=float).reshape(-1, 2)

    def at_fraction(self, fraction):
        """Interpolate on the first heating leg. The hot point can precede cooling."""
        if not 0 <= fraction <= 1:
            raise ValueError("Fraction must be in [0, 1]")
        g = np.asarray(self.meta["fraction"])
        if fraction <= g[0]:
            return self.positions(0)
        if fraction >= g.max():
            return self.positions(self.meta["hot_increment"])
        j = int(np.argmax(g >= fraction))
        w = (fraction - g[j - 1]) / (g[j] - g[j - 1])
        return (1 - w) * self.positions(j - 1) + w * self.positions(j)

    def rows(self):
        for track in self.tracks:
            key = {name: track[name] for name in TRACK}
            if self.meta["stage"] == "paired":
                key["assignment"] = track["assignment"]
            for j, g in enumerate(self.meta["fraction"]):
                yield dict(
                    **key,
                    increment=j,
                    measured=self.meta["measured"][j],
                    t1_s=self.meta["t1_s"][j],
                    fraction=g,
                    h_ppm=track["h"][j],
                    n_ppm=track["n"][j],
                    height_noise_units=track["height"][j],
                )

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        if self.meta["stage"] == "paired":
            write_assignments(
                folder,
                self.tracks,
                self.annotations,
                self.meta["hot_increment"],
                self.meta["h_mhz"],
                self.meta["n_mhz"],
            )
        write_csv(folder / "trajectories.csv", self.rows(), self.fields)
        metadata = json.dumps(self.meta, indent=2, allow_nan=False)
        (folder / "metadata.json").write_text(metadata + "\n", encoding="utf-8")

    def index_row(self):
        row = {
            key: self.meta[key]
            for key in (
                "experiment",
                "protein",
                "profile",
                "control",
                "start_c",
                "hot_c",
                "method",
                "amplitude",
                "pairs",
                "hot_increment",
                "tracks",
                "stage",
            )
        }
        if self.meta["stage"] == "paired":
            row.update(assignment_counts(self.annotations))
        return row


def _track(rows, meta):
    first = rows[0]
    number = int(first["track"])
    if number < 1 or len(rows) != meta["pairs"]:
        raise ValueError(f"Incomplete track {number}")
    fields = TRACK + (["assignment"] if meta["stage"] == "paired" else [])
    for j, row in enumerate(rows):
        if (
            int(row["increment"]) != j
            or row["measured"] != str(meta["measured"][j])
            or float(row["t1_s"]) != meta["t1_s"][j]
            or float(row["fraction"]) != meta["fraction"][j]
            or any(row[k] != first[k] for k in fields)
        ):
            raise ValueError(f"Inconsistent track {number} at increment {j}")
    values = np.array(
        [[row["h_ppm"], row["n_ppm"], row["height_noise_units"]] for row in rows],
        dtype=float,
    )
    score = float(first["neural_score"]) if first["neural_score"] else None
    bend = float(first["bend_rms_hz"])
    if (
        not np.isfinite(values).all()
        or np.any(values[:, 2] < 0)
        or not 0 <= bend < float("inf")
        or (score is not None and not 0 <= score <= 1)
    ):
        raise ValueError(f"Invalid track parameters or samples in track {number}")
    h, n, height = values.T.tolist()
    return dict(
        track=number,
        assignment=first.get("assignment", ""),
        neural_score=score,
        bend_rms_hz=bend,
        flags=first["flags"],
        h=h,
        n=n,
        height=height,
    )


def read_scan(folder, stage=None):
    try:
        return _read_scan(folder, stage)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Malformed prediction in {folder} ({exc})") from exc


def _read_scan(folder, stage):
    """Check identity, ordering and complete acquisition grids on every reload."""
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT or meta.get("stage") not in {"raw", "paired"}:
        raise ValueError(f"Unsupported scan format in {folder}")
    if stage and meta["stage"] != stage:
        raise ValueError(f"Expected {stage} predictions in {folder}")
    n = meta["pairs"]
    if (
        n < 2
        or any(len(meta[key]) != n for key in ("measured", "fraction", "t1_s"))
        or not all(isinstance(v, bool) for v in meta["measured"])
        or not all(0 <= g <= 1 for g in meta["fraction"])
        or not np.isfinite(meta["t1_s"]).all()
        or np.any(np.diff(meta["t1_s"]) <= 0)
        or not 0 <= meta["hot_increment"] < n
        or meta["fraction"][meta["hot_increment"]] != max(meta["fraction"])
    ):
        raise ValueError(f"Invalid acquisition grid in {folder}")
    rows = read_csv(folder / "trajectories.csv", trajectory_fields(meta["stage"]))
    tracks = [
        _track(list(group), meta) for _, group in groupby(rows, lambda r: r["track"])
    ]
    if len(tracks) != meta["tracks"] or len({p["track"] for p in tracks}) != len(
        tracks
    ):
        raise ValueError(f"Missing or duplicate tracks in {folder}")
    annotations = []
    if meta["stage"] == "paired":
        annotations = read_csv(folder / "assignments.csv", ANNOTATION)
        for r in annotations:
            if (
                not r["assignment"]
                or not np.isfinite([float(r["h_ppm"]), float(r["n_ppm"])]).all()
                or r["status"] not in ("paired", "unmatched", "outside_window")
                or (r["status"] == "paired") != bool(r["track"])
                or (r["track"] and r["ambiguous"] not in ("True", "False"))
            ):
                raise ValueError(f"Invalid starting annotation in {folder}")
        pairs = [(r["assignment"], int(r["track"])) for r in annotations if r["track"]]
        named = [(p["assignment"], p["track"]) for p in tracks if p["assignment"]]
        if (
            sorted(pairs) != sorted(named)
            or len(pairs) != meta["named"]
            or len({r["assignment"] for r in annotations}) != len(annotations)
        ):
            raise ValueError(f"Inconsistent assignments in {folder}")
    return Scan(meta, tracks, annotations)
