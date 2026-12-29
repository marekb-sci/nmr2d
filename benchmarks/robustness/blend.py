"""Package a weighted mean of detector or temporal predictions for CPU inference."""

import argparse
import json
from pathlib import Path

from nmr_tracks.artifacts import digest


def combine(models, shares):
    """Run residual blocks independently, averaging only their final linear outputs.

    Both networks operate on identical inputs. Stack the stem filters, allocate a
    separate block of hidden channels to each model and average in the output head.
    This produces an ordinary, wider checkpoint compatible with the original reader.
    """
    import torch

    from nmr_learning.network import Detector
    from nmr_learning.sequence import TrajectoryNet

    if len(models) < 2 or len(shares) != len(models):
        raise ValueError("Supply at least two models with one share per model")
    if any(not (0 < w <= 1) for w in shares) or abs(sum(shares) - 1) > 1e-8:
        raise ValueError("Use positive shares summing to one")
    width = sum(m.width for m in models)
    if all(isinstance(m, Detector) for m in models):
        features = models[0].feature_set
        if any(m.feature_set != features for m in models):
            raise ValueError("Detectors must share the same features")
        result = Detector(width, features)
    elif all(isinstance(m, TrajectoryNet) for m in models):
        result = TrajectoryNet(width)
    else:
        raise ValueError("Use all detectors or all temporal networks")

    last = f"layers.{len(result.layers) - 1}."
    weights = [m.state_dict() for m in models]
    merged = result.state_dict()
    for name, array in merged.items():
        parts = [d[name] for d in weights]
        if name.startswith(last):
            scaled = [w * p for w, p in zip(shares, parts, strict=True)]
            merged[name] = sum(scaled) if array.ndim == 1 else torch.cat(scaled, dim=1)
        elif array.ndim == 0:
            # Batch counters do not participate in inference.
            merged[name] = max(parts)
        elif array.ndim == 1 or name.startswith("layers.0."):
            merged[name] = torch.cat(parts, dim=0)
        else:
            array.zero_()
            start = 0
            for part in parts:
                end = start + len(part)
                array[start:end, start:end] = part
                start = end
    result.load_state_dict(merged)
    return result.eval()


def export(network, paths, shares, out):
    from nmr_learning import network as detection
    from nmr_learning import sequence

    if network == "detector":
        loaded = [detection.load_detector(path) for path in paths]
        models = [m for m, _ in loaded]
    else:
        models = [sequence.load(path) for path in paths]
    model = combine(models, shares)
    out.mkdir(parents=True, exist_ok=False)
    if network == "detector":
        threshold = sum(w * t for w, (_, t) in zip(shares, loaded, strict=True))
        path = out / "detector.npz"
        detection.save_detector(path, model, threshold)
    else:
        path = out / "trajectory.npz"
        sequence.save(path, model)
    record = dict(
        network=network,
        width=model.width,
        shares=shares,
        inputs=[digest(p) for p in paths],
        output=digest(path),
    )
    (out / "blend.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Saved {path}  {record['output']}")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("network", choices=("detector", "temporal"))
    cli.add_argument("weights", type=Path, nargs="+")
    cli.add_argument("--shares", type=float, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    shares = args.shares or [1 / len(args.weights)] * len(args.weights)
    export(args.network, args.weights, shares, args.out)


if __name__ == "__main__":
    main()
