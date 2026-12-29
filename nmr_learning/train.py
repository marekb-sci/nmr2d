"""Colab training entry point. The simulator is the only source of training data."""

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import torch

from . import FEATURE_SETS
from .calibration import default_calibration, load_calibration
from .features import project
from .metrics import Example, choose_threshold, score
from .network import (
    Detector,
    decode,
    load_detector,
    objective,
    save_detector,
    targets,
)
from .synthetic import MARGIN, PROFILES, ROWS, WIDTH, Simulator


def inputs(batch):
    features = project(batch.signal, batch.scan, ROWS, MARGIN)
    return features.contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def evaluate(model, seed, batches, size, device, **scenario):
    model.eval()
    simulator = Simulator(device, seed, **scenario)
    samples = []
    for step in range(batches):
        n = 64 if step % 2 == 0 else 128
        batch = simulator.sample(size, n)
        predictions = decode(model(inputs(batch)), batch.scan, threshold=0.12)
        h_step = batch.scan.h_step
        for truth, peaks, profile, n_step, step_h in zip(
            batch.labels.cpu().numpy(),
            predictions,
            batch.profile.tolist(),
            batch.scan.n_step.tolist(),
            h_step.tolist() if h_step is not None else [0.00782] * size,
            strict=True,
        ):
            samples.append(
                Example(
                    truth[truth[:, 4] > 0],
                    peaks.cpu().numpy(),
                    PROFILES[profile],
                    n,
                    n_step,
                    step_h,
                )
            )
    return samples


def learning_rate(step, total):
    warmup = min(300, max(1, total // 10))
    if step <= warmup:
        return 0.0015 * step / warmup
    fraction = (step - warmup) / (total - warmup)
    return 0.00005 + 0.000725 * (1 + math.cos(math.pi * fraction))


def scenario_settings(network, trajectory, amplitude, simulation, calibration):
    """Pass the same snapshot to all three splits and log the resolved settings."""
    options = dict(trajectory=trajectory, amplitude=amplitude, simulation=simulation)
    report = dict(options, python=platform.python_version(), scipy=scipy.__version__)
    if simulation == "calibrated":
        snapshot = calibration or default_calibration()
        options["calibration"] = snapshot
        report.update(snapshot.metadata(network))
    elif calibration is not None:
        raise ValueError("Legacy simulations do not accept a calibration")
    return options, report


def training_stream(simulator, seed, size, legacy_fraction, report):
    """Keep the original validation and test simulators for mixed training."""
    if legacy_fraction is None:
        return simulator
    from .mixtures import Mixture, settings

    policy = settings(legacy_fraction, size, simulator.simulation, simulator.amplitude)
    report["augmentation"] = policy
    return Mixture(simulator, seed, policy)


def train(
    steps,
    size,
    seed,
    out,
    device,
    *,
    trajectory="linear",
    amplitude="variable",
    simulation="calibrated",
    calibration=None,
    legacy_fraction=None,
    width=64,
    features="full",
):
    scenario, settings = scenario_settings(
        "detector", trajectory, amplitude, simulation, calibration
    )
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    simulator = Simulator(device, seed, **scenario)
    simulator = training_stream(simulator, seed, size, legacy_fraction, settings)
    model = Detector(width, features).to(
        device=device, memory_format=torch.channels_last
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.002)
    mixed = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    interval = min(500, max(1, steps // 5))
    checkpoint = out / "detector.npz"
    run = {
        **settings,
        "network": "detector",
        "width": model.width,
        "features": model.feature_set,
        "steps": steps,
        "batch_size": size,
        "train_seed": seed,
        "validation_seed": seed + 1,
        "test_seed": seed + 2,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": torch.cuda.get_device_name() if mixed else "Colab CPU",
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    print(json.dumps(run), flush=True)
    start = time.monotonic()
    best = None
    history = []
    total_loss = torch.zeros((), device=device)
    last = 0
    for step in range(1, steps + 1):
        model.train()
        batch = simulator.sample(size, 64 if step % 2 else 128)
        projected = inputs(batch)
        labels = targets(batch.labels, batch.scan, ROWS, WIDTH)
        lr = learning_rate(step, steps)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, enabled=mixed):
            prediction = model(projected)
        loss = objective(prediction, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach()
        if step == 1 or step % 100 == 0:
            print(f"Step {step}/{steps}   loss {loss.item():.4f}", flush=True)
        if step % interval and step != steps:
            continue
        mean_loss = total_loss.item() / (step - last)
        if not math.isfinite(mean_loss):
            raise ValueError(f"Nonfinite loss at step {step}")
        total_loss.zero_()
        last = step
        validation = evaluate(model, seed + 1, 8, 32, device, **scenario)
        metrics = choose_threshold(validation)
        elapsed = time.monotonic() - start
        row = dict(step=step, loss=mean_loss, lr=lr, seconds=elapsed)
        for key in ("precision", "recall", "f1", "threshold"):
            row[key] = metrics[key]
        history.append(row)
        print(
            f"Validation at {step}   F1 {metrics['f1']:.4f}   "
            f"threshold {metrics['threshold']:.2f}   elapsed {elapsed:.0f}s",
            flush=True,
        )
        if best is None or metrics["f1"] > best["f1"]:
            best = dict(metrics, step=step)
            save_detector(checkpoint, model, metrics["threshold"])

    model, threshold = load_detector(checkpoint)
    test = evaluate(model.to(device), seed + 2, 32, 32, device, **scenario)
    run["validation"] = best
    run["test"] = score(test, threshold)
    run["test_by_profile"] = {
        name: score([s for s in test if s.profile == name], threshold)
        for name in PROFILES
    }
    run["test_by_length"] = {
        n: score([s for s in test if s.increments == n], threshold) for n in (64, 128)
    }
    run["seconds"] = time.monotonic() - start
    (out / "metrics.json").write_text(json.dumps(run, indent=2) + "\n")
    with (out / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print("Held-out synthetic test", json.dumps(run["test"]), flush=True)


def worker(trainer, description, default_trajectory, *, detector=False):
    """Common worker arguments for the two uploaded Colab jobs."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--trajectory", choices=("linear", "curved"), default=default_trajectory
    )
    parser.add_argument(
        "--amplitude", choices=("constant", "intrinsic", "variable"), default="variable"
    )
    parser.add_argument(
        "--simulation", choices=("calibrated", "legacy"), default="calibrated"
    )
    parser.add_argument("--width", type=int, default=64)
    if detector:
        parser.add_argument("--features", choices=FEATURE_SETS, default="full")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", dest="size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--legacy-fraction", type=float)
    args = parser.parse_args()
    if args.calibration is not None:
        if args.simulation == "legacy":
            parser.error("--calibration requires --simulation calibrated")
        args.calibration = load_calibration(args.calibration)
    folder = Path("output")
    folder.mkdir(exist_ok=True)
    trainer(out=folder, **vars(args))


if __name__ == "__main__":
    worker(train, __doc__, "linear", detector=True)
