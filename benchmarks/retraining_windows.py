"""Compare temporal proposals on the same candidates from actual first fits."""

from collections import defaultdict
from statistics import median

import numpy as np

from benchmarks import generate
from benchmarks.endpoints import TOLERANCE
from benchmarks.snapshot import fingerprint
from nmr_tracks.artifacts import digest, read_csv, write_csv

COUNTS = ("peaks", "candidates", "assigned", "ambiguous", "rejected", "kept")
ERRORS = ("h_rms_ppm", "n_rms_ppm", "n_first_ppm", "n_last_ppm", "relative_height_rms")


def errors(target, prediction, scales):
    """Apply the inference conversion from normalized proposal to physical units."""
    h, n = (
        (prediction[:, :2] - target[:, :2]) * np.asarray(scales)[None, :, None]
    ).transpose(1, 0, 2)
    height = np.exp(target[:, 2])
    estimated = np.exp(np.clip(prediction[:, 2], -5, 5))
    amplitude = (estimated - height) / height.mean(axis=1, keepdims=True)
    good = ((np.abs(h) <= TOLERANCE[0]) & (np.abs(n) <= TOLERANCE[1])).all(axis=1)
    q = h.shape[1] // 4
    rms = [np.sqrt((x**2).mean(axis=1)) for x in (h, n, n[:, :q], n[:, -q:], amplitude)]
    return dict(
        complete=int(good.sum()),
        joint=int((good & (rms[-1] <= 0.1)).sum()),
        **{key: float(np.median(v)) for key, v in zip(ERRORS, rms, strict=True)},
    )


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["detector"], row["temporal"]].append(row)
    for (detector, temporal), scans in groups.items():
        counts = {
            k: sum(int(s[k]) for s in scans) for k in (*COUNTS, "complete", "joint")
        }
        yield dict(
            detector=detector,
            temporal=temporal,
            scans=len(scans),
            **counts,
            complete_rate=counts["complete"] / counts["kept"],
            joint_rate=counts["joint"] / counts["kept"],
            **{k: median(float(s[k]) for s in scans) for k in ERRORS},
        )


def evaluate(root, records, calibration, previous, trained, out):
    """Reuse the window audit. Match before correction and never rematch."""
    import torch

    from nmr_learning.sequence import N_SCALE, X_SCALE, load

    torch.set_num_threads(1)
    networks = {
        "previous": load(previous / "temporal/trajectory.npz"),
        "calibrated": load(trained / "temporal/trajectory.npz"),
    }
    cases = [
        (exp, p, 591300 + 10000 * i + j)
        for i, (exp, p) in enumerate(generate.catalog(calibration))
        for j in range(4)
    ]
    rows = []
    for detector in networks:
        folder = root / detector
        if (folder / "detector.sha256").read_text().strip() != records[detector][
            "detector"
        ]["checkpoint"] or digest(folder / "calibration.toml") != calibration.sha256:
            raise ValueError(f"Different detector or calibration in {folder}")
        matching = read_csv(folder / "matching.csv")
        for (exp, p, seed), row in zip(cases, matching, strict=True):
            counts = {k: int(row[k]) for k in COUNTS}
            kept = counts["kept"]
            if (
                row["experiment"] != exp.name
                or int(row["seed"]) != seed
                or counts["peaks"] != p.group.count
                or kept != counts["assigned"] - counts["ambiguous"] - counts["rejected"]
                or kept <= 0
            ):
                raise ValueError(
                    f"Invalid candidate accounting for {exp.name} at {seed}"
                )
            with np.load(folder / f"windows/synthetic-{seed}.npz") as cache:
                inputs = cache["inputs"]
                targets = cache["targets"].astype(float)
                peaks = cache["peak"]
                if (
                    inputs.shape != (kept, 39, p.pairs)
                    or targets.shape != (kept, 3, p.pairs)
                    or len(np.unique(peaks)) != kept
                    or cache["h_step"] != p.h_step
                ):
                    raise ValueError(f"Inconsistent windows for {exp.name} at {seed}")
            key = dict(
                detector=detector,
                experiment=exp.name,
                seed=seed,
                **counts,
                inputs=fingerprint(inputs, targets, peaks),
            )
            scales = (-p.h_step * X_SCALE, N_SCALE)
            for name in ("coarse", *networks):
                if name == "coarse":
                    proposal = np.zeros_like(targets)
                else:
                    with torch.inference_mode():
                        proposal = (
                            networks[name](torch.from_numpy(inputs))
                            .numpy()
                            .astype(float)
                        )
                rows.append(
                    dict(**key, temporal=name, **errors(targets, proposal, scales))
                )
    write_csv(out / "proposal-scans.csv", rows)
    write_csv(out / "proposals.csv", list(summarize(rows)))
