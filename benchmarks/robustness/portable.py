"""Replay a packaged predictor from the FT1 alone and check every exported track."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from benchmarks.robustness import run, score
from nmr_tracks.artifacts import digest, output_directory, read_csv, write_csv


def check_package(app, settings, *, standard_fit=False):
    """Match both checkpoints and the effective overrides to a measured run."""
    options = dict(settings)
    with ZipFile(app) as archive:
        for key, name in (("detector", "detector"), ("temporal", "trajectory")):
            contents = archive.read(f"nmr_learning/{name}.npz")
            if hashlib.sha256(contents).hexdigest() != options.pop(key):
                raise ValueError(f"Different {key} checkpoint in {app}")
        fit = "nmr_viewer/fit.json"
        embedded = json.loads(archive.read(fit)) if fit in archive.namelist() else {}
    if standard_fit:
        embedded = {}
    confidence = embedded.pop("confidence", 0.5)
    options["score_threshold"] = options.pop("threshold")
    if embedded != {k: v for k, v in options.items() if v is not None}:
        raise ValueError(f"Different fit defaults in {app}")
    return confidence


def compare(reference, rows, confidence):
    """Match by track ID and increment before measuring any numerical noise."""
    tracks = [t for t in reference["tracks"] if t["neural_score"] > confidence]
    actual = [(int(r["track"]), int(r["increment"])) for r in rows]
    expected = [(t["track"], j) for t in tracks for j in range(len(t["h"]))]
    if not expected or actual != expected:
        raise ValueError("Unexpected track IDs or increments")
    result = dict(tracks=len(tracks), positions=len(rows))
    for key, field, tolerance in (
        ("h", "h_ppm", 2e-6),
        ("n", "n_ppm", 2e-6),
        ("height", "height_noise_units", 1e-4),
    ):
        data = np.array([float(r[field]) for r in rows])
        target = np.array([t[key] for t in tracks]).ravel()
        error = float(np.max(np.abs(data - target)))
        if not error <= tolerance:
            raise ValueError(f"Excessive difference for {field} ({error})")
        result["max_abs_" + field] = error
    return result


def replay(app, out, case, folder, confidence, *, standard_fit=False):
    record = json.loads((folder / f"{case.name}.json").read_text())
    target = record["meta"]
    with TemporaryDirectory(dir=out) as temp:
        dest = Path(temp)
        command = [sys.executable, "-I", app, case.path / "test.ft1", "--out", dest]
        if standard_fit:
            command.append("--standard-fit")

        def predict(extra):
            subprocess.run(command + extra, check=True, stdout=subprocess.DEVNULL)
            html = (dest / "index.html").read_text()
            data = html.split('type="application/json">', 1)[1].split("</script>", 1)[0]
            return json.loads(data)[0]["meta"]

        meta = predict([])
        automatic = meta["profile"]
        if automatic != target["profile"]:
            meta = predict(["--profile", target["profile"]])
        for key in ("profile", "mode", "carriers", "pairs", "hot_increment"):
            if meta[key] != target[key]:
                raise ValueError(f"Inconsistent {key} for {case.name}")
        if meta["confidence"] != confidence or meta["lists"]:
            raise ValueError(f"Unexpected retention or lists for {case.name}")
        values = compare(record, read_csv(dest / "trajectories.csv"), confidence)
        return dict(
            experiment=case.name,
            profile=target["profile"],
            automatic=automatic,
            mode=meta["mode"],
            **values,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.DEFAULT)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=(*run.SPLITS, "both"), default="development")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--standard-fit",
        action="store_true",
        help="Replay without embedded fit defaults",
    )
    args = parser.parse_args()
    output_directory(args.out)
    splits = run.SPLITS if args.split == "both" else (args.split,)
    rows = []
    package = digest(args.app)
    for split in splits:
        folder = args.root / split / args.name / "observed"
        cases = run.experiments(split)
        plan = score.read_plan(folder, "observed", split, cases)
        confidence = check_package(
            args.app, plan["settings"], standard_fit=args.standard_fit
        )
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [
                pool.submit(
                    replay,
                    args.app,
                    args.out,
                    e,
                    folder,
                    confidence,
                    standard_fit=args.standard_fit,
                )
                for e in cases
            ]
            for job in jobs:
                result = job.result()
                rows.append(dict(split=split, **result))
                print(
                    f"{result['experiment']} · {result['positions']} positions",
                    flush=True,
                )
    if digest(args.app) != package:
        raise ValueError("The package changed during evaluation")
    write_csv(args.out / "portable.csv", rows)
    print(f"Verified {len(rows)} scans with {package}")


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    main()
