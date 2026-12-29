"""Fingerprint seeded simulator outputs before and after calibration changes."""

import argparse
import hashlib
import json
import platform
from dataclasses import fields, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy

from benchmarks.generate import catalog, generate, simulate
from nmr_learning.acquisition import draw, protocol
from nmr_learning.processing import background, instrument
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import digest, output_directory, write_csv


def fingerprint(*items):
    """Include array shapes, types and data. Avoid pickles and zip timestamps."""
    result = hashlib.sha256()

    def update(value):
        if is_dataclass(value):
            for field in fields(value):
                update(getattr(value, field.name))
        elif isinstance(value, np.ndarray):
            update([value.shape, value.dtype.str])
            result.update(value.tobytes())
        elif hasattr(value, "numpy"):
            update(value.numpy())
        else:
            result.update(json.dumps(value, sort_keys=True).encode())

    for item in items:
        update(item)
    return result.hexdigest()


def acquisition(name, p, seed, folder, **references):
    example = generate(folder, p, seed, **references)
    signal = example.spectrum.signal
    loaded = read_ft1(folder, "auto", h_range=(-8, 18))
    assert loaded.mode == p.mode
    np.testing.assert_allclose(signal, loaded.signal, rtol=2e-7, atol=3e-5)
    meta = json.loads((folder / "simulation.json").read_text())
    # Compare only the fields recorded by the original writer.
    old_fields = (
        "protocol",
        "seed",
        "trajectory",
        "amplitude",
        "missing",
        "hot_increment",
        "achieved_start_c",
        "achieved_hot_c",
        "peaks",
        "named",
        "noise",
        "ratio",
        "phase_rad",
        "reference",
    )
    masked = simulate(p, seed, missing=True, **references)
    rng = np.random.default_rng(seed)
    draw(p, rng)
    instrument(p, rng)
    background(p, rng)
    return dict(
        experiment=name,
        seed=seed,
        metadata=fingerprint({key: meta[key] for key in old_fields}),
        truth=digest(folder / "truth.csv"),
        lists=fingerprint(digest(folder / "start.list"), digest(folder / "hot.list")),
        ft1=digest(folder / "test.ft1"),
        ft2=digest(folder / "test.ft2"),
        normalized=fingerprint(signal, example.clean),
        gaps=fingerprint(
            np.any(masked.spectrum.signal, axis=1), masked.spectrum.signal
        ),
        rng=fingerprint(rng.bit_generator.state),
    )


def scans(root):
    for i, (exp, p) in enumerate(catalog()):
        with TemporaryDirectory(dir=root) as work:
            yield acquisition(exp.name, p, 12752 + i, Path(work))
    with TemporaryDirectory(dir=root) as work:
        ref = Path(work) / "control"
        generate(ref, protocol("GB3", "control"), 334)
        p = protocol("GB3", "cycle", 128)
        options = dict(reference_list=ref / "start.list")
        for key in ("list", "spectrum"):
            if key == "spectrum":
                options["reference_ft1"] = ref / "test.ft1"
            yield acquisition(key, p, 347, Path(work) / key, **options)


def batches():
    from nmr_learning.sequence_data import SeriesSimulator
    from nmr_learning.synthetic import Simulator

    for simulator, seed, size in [(Simulator, 15021, 17), (SeriesSimulator, 29451, 49)]:
        for gaps in (0, 1):
            stream = simulator("cpu", seed, gap_probability=gaps)
            for n in (64, 128):
                batch = stream.sample(size, n)
                yield dict(
                    stream=simulator.__name__,
                    seed=seed,
                    gaps=gaps,
                    pairs=n,
                    batch=fingerprint(batch),
                    rng=fingerprint(stream.rng.bit_generator.state),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--training", action="store_true", help="also check CPU batches"
    )
    args = parser.parse_args()
    output_directory(args.out)
    versions = dict(
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__
    )
    write_csv(args.out / "acquisitions.csv", list(scans(args.out)))
    if args.training:
        import torch

        torch.set_num_threads(1)
        versions["torch"] = str(torch.__version__)
        write_csv(args.out / "batches.csv", list(batches()))
    (args.out / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")


if __name__ == "__main__":
    main()
