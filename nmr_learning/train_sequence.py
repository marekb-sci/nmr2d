"""Train a temporal network on synthetic curves around approximate peak locations."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .sequence import N_SCALE, X_SCALE, TrajectoryNet, load, objective, save
from .sequence_data import ENVELOPES, SeriesSimulator
from .synthetic import PROFILES
from .train import learning_rate


@torch.inference_mode()
def evaluate(model, device, seed, batches, size):
    """Report errors for proposed peaks, independently of peak detection recall."""
    model.eval()
    simulator = SeriesSimulator(device, seed)
    rows = []
    for i in range(batches):
        example = simulator.sample(size, 64 if i % 2 else 128)
        prediction = model(example.inputs)
        x, n, amp = prediction.unbind(1)
        tx, tn, ta = example.targets.unbind(1)
        h_error = (x - tx) * X_SCALE * 0.00782
        n_error = (n - tn) * N_SCALE
        height_error = (amp.clamp(-6, 4).exp() - ta.exp()) / ta.exp().mean(
            1, keepdim=True
        )
        good = (abs(h_error) <= 0.020) & (abs(n_error) <= 0.150)
        errors = [
            torch.sqrt(err.square().mean(1)) for err in (h_error, n_error, height_error)
        ]
        rows.append(
            torch.stack(
                [*errors, good.all(1), example.profile, example.envelope], dim=1
            )
        )
    return torch.cat(rows).cpu().numpy()


def summary(rows):
    x, n, height, hit = rows.T[:4]
    # Scale the three terms to comparable errors for checkpoint selection.
    return dict(
        tracks=len(rows),
        median_rms_h_ppm=float(np.median(x)),
        median_rms_n_ppm=float(np.median(n)),
        median_relative_height_rms=float(np.median(height)),
        complete_rate=float(hit.mean()),
        loss=float(np.mean(x / 0.020 + n / 0.150 + height / 0.50)),
    )


def train(steps, size, seed, out, device):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    simulator = SeriesSimulator(device, seed)
    model = TrajectoryNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.002)
    mixed = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    interval = min(500, max(1, steps // 5))
    checkpoint = out / "trajectory.npz"
    report = dict(
        steps=steps,
        batch_size=size,
        train_seed=seed,
        validation_seed=seed + 1,
        test_seed=seed + 2,
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=torch.cuda.get_device_name() if mixed else "Colab CPU",
        parameters=sum(p.numel() for p in model.parameters()),
    )
    print(json.dumps(report), flush=True)
    best = None
    start = time.monotonic()
    history = []
    total = torch.zeros((), device=device)
    last = 0
    for step in range(1, steps + 1):
        model.train()
        batch = simulator.sample(size, 64 if step % 2 else 128)
        lr = learning_rate(step, steps)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, enabled=mixed):
            prediction = model(batch.inputs)
        loss = objective(prediction, batch.targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        scaler.step(optimizer)
        scaler.update()
        total += loss.detach()
        if step == 1 or step % 100 == 0:
            print(f"Step {step}/{steps}   loss {loss.item():.4f}", flush=True)
        if step % interval and step != steps:
            continue
        training_loss = total.item() / (step - last)
        last = step
        total.zero_()
        metrics = summary(evaluate(model, device, seed + 1, 8, 64))
        if not math.isfinite(training_loss + metrics["loss"]):
            raise ValueError("Nonfinite loss in temporal training")
        row = dict(
            step=step,
            training_loss=training_loss,
            lr=lr,
            seconds=time.monotonic() - start,
            **metrics,
        )
        print("Validation", json.dumps(row), flush=True)
        history.append(row)
        if best is None or row["loss"] < best["loss"]:
            best = row
            save(checkpoint, model)
    test = evaluate(load(checkpoint).to(device), device, seed + 2, 32, 128)
    report["validation"] = best
    report["test"] = summary(test)
    for name, names, column in (("profile", PROFILES, 4), ("height", ENVELOPES, 5)):
        report["test_by_" + name] = {
            label: summary(test[test[:, column] == i]) for i, label in enumerate(names)
        }
    report["seconds"] = time.monotonic() - start
    (out / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (out / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    print("Held-out synthetic test", json.dumps(report["test"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    output = Path("output")
    output.mkdir(exist_ok=True)
    train(args.steps, args.batch_size, args.seed, output, args.device)
