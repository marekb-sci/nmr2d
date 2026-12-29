"""Recover exact inference recipes from verified experiments and local checkpoints."""

import argparse
import json
import shlex
from collections import defaultdict
from pathlib import Path

from ablations.run import verify
from benchmarks.robustness import fits, run
from nmr_tracks.artifacts import digest, output_directory, write_csv
from nmr_tracks.estimator import CURVE_THRESHOLD

FILES = {"detector": "detector.npz", "temporal": "trajectory.npz"}


def checkpoints(root):
    """Match measured and synthetic designs by content, including stacked models."""
    models = {}
    blends = []

    def add(network, path):
        key = network, digest(path)
        if key in models and models[key] != path:
            raise ValueError(f"Duplicated weights at {path} and {models[key]}")
        models[key] = path

    add("detector", Path("learning/detector.npz"))
    add("temporal", Path("learning/temporal/trajectory.npz"))
    for network, file in FILES.items():
        add(network, Path("runs/training/hsqc-v1") / network / file)
        for path in sorted((root / "training").glob(f"*/{network}/{file}")):
            add(network, path)

    for info in sorted((root / "blends").glob("*/*/blend.json")):
        record = json.loads(info.read_text())
        network = record["network"]
        path = info.parent / FILES[network]
        if digest(path) != record["output"] or network != info.parent.name:
            raise ValueError(f"Invalid average at {info}")
        add(network, path)
        paths = [models[network, key] for key in record["inputs"]]
        shares = record["shares"]
        if len(paths) != len(shares) or min(shares) <= 0 or abs(sum(shares) - 1) > 1e-8:
            raise ValueError(f"Invalid shares at {info}")
        args = [
            network,
            *map(str, paths),
            "--shares",
            *map(str, shares),
            "--out",
            str(path.parent),
        ]
        blends.append(
            dict(path=path, sha256=record["output"], arguments=shlex.join(args))
        )
    return models, blends


def arguments(settings, models):
    """Round-trip the options through the same parser as the original jobs."""
    args = []
    for key in FILES:
        args.extend(["--" + key, str(models[key, settings[key]])])
    for key, value in settings.items():
        if key in FILES or value is None:
            continue
        args.append("--" + key.replace("_", "-"))
        if value is not True:
            args.extend(map(str, value if isinstance(value, list) else [value]))
    parser = argparse.ArgumentParser()
    fits.parameters(parser)
    if fits.chosen(parser.parse_args(args)).settings() != settings:
        raise ValueError("Cannot reproduce settings with the current options")
    return shlex.join(args)


def runs(root):
    for split in run.SPLITS:
        for folder in sorted((root / split).glob("*/*/completed.json")):
            path = folder.parent
            yield path.parent.name, f"{split}/{path.name}", path
        for folder in sorted((root / "raw" / split).glob("*/*/completed.json")):
            path = folder.parent
            yield path.parent.name, f"raw/{split}/{path.name}", path
    for folder in sorted((root / "simulation").glob("*/*/completed.json")):
        path = folder.parent
        yield path.parent.name, path.name, path


def inventory(root, models):
    settings = {}
    jobs = defaultdict(list)
    for name, task, folder in runs(root):
        verify(folder)
        plan = json.loads((folder / "design.json").read_text())
        current = plan["settings"]
        if settings.setdefault(name, current) != current:
            raise ValueError(f"Different settings under the name {name}")
        jobs[name].append(task)
    for name, options in sorted(settings.items()):
        first = options["threshold"]
        yield dict(
            name=name,
            initial=first or CURVE_THRESHOLD,
            residual=options.get("residual_threshold") or first or 0.15,
            arguments=arguments(options, models),
            tasks=" ".join(jobs[name]),
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.DEFAULT)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    models, blends = checkpoints(args.root)
    methods = list(inventory(args.root, models))
    output_directory(args.out)
    write_csv(args.out / "methods.csv", methods)
    write_csv(args.out / "averages.csv", blends)
    print(f"Verified {len(methods)} methods and {len(blends)} prediction averages")


if __name__ == "__main__":
    main()
