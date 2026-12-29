"""Fit two equal-parameter direct line models to isolated stable FT1 windows."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from benchmarks.fidelity import CHECKS, catalog
from nmr_learning.acquisition import COLUMNS
from nmr_learning.processing import window
from nmr_tracks import read_ft1
from nmr_tracks.artifacts import output_directory, write_csv
from nmr_tracks.experiments import stable_lists
from nmr_tracks.fit import line_shape


def isolated(s, points):
    """Same isolation and rank screens as the original simulation audit."""
    x = (s.h_left - points[:, 0]) / s.h_step
    for i, center in enumerate(x):
        if not 5.9 < points[i, 0] < 11.4:
            continue
        if np.any(abs(np.delete(x, i) - center) < 8):
            continue
        columns = round(center) + np.arange(-6, 7)
        if columns.min() < 0 or columns.max() >= s.signal.shape[1]:
            continue
        u, values, v = np.linalg.svd(s.signal[:, columns], full_matrices=False)
        rank = values[0] ** 2 / np.sum(values**2)
        if rank < 0.9:
            continue
        # Remove the arbitrary SVD phase, retaining the sign of the wings.
        phase = np.angle(v[0, abs(v[0]).argmax()])
        line = (v[0] * np.exp(-1j * phase)).real
        yield i, columns - center, line / line.max(), abs(u[:, 0]), rank


def line_models(p, d):
    """The same offset, scale and dispersion freedoms for both models."""
    t = np.arange(p.direct_points) / p.h_sw
    phase = 2 * np.pi * t * p.h_sw / COLUMNS
    basis = np.exp(1j * d[:, None] * phase)
    weights = window(len(t), p.first_point)

    def processed(q):
        center, height, skew, rate, coupling = q
        fid = weights * np.exp(-rate * t) * np.cos(np.pi * coupling * t)
        z = basis @ (fid * np.exp(-1j * center * phase)) / fid.sum()
        return height * (z.real + skew * z.imag)

    def mixture(q):
        center, height, skew, width, fraction = q
        return height * line_shape((d - center) / width, fraction, skew).values

    return {
        "mixture": (mixture, [2, 0.5], [0.25, 0], [6, 1]),
        "processed": (processed, [30, 7], [1, 0], [160, 14]),
    }


def compare(p, d, line):
    """Score each column once, using the other two thirds to estimate parameters."""
    result = {}
    for name, (predict, initial, lower, upper) in line_models(p, d).items():
        bounds = ([-2, 0.25, -0.5, *lower], [2, 2, 0.5, *upper])

        def fit(used):
            def residual(q):
                return (predict(q) - line)[used]

            return least_squares(residual, [0, 1, 0, *initial], bounds=bounds).x

        prediction = np.empty_like(line)
        for held in range(3):
            test = np.arange(len(line)) % 3 == held
            prediction[test] = predict(fit(~test))[test]
        result[name + "_error"] = np.linalg.norm(prediction - line) / np.linalg.norm(
            line
        )
        q = fit(slice(None))
        if name == "mixture":
            result.update(half_width=q[3], fraction=q[4])
        else:
            result.update(rate_h=q[3], coupling=q[4])
    return result


def study():
    for exp, p in catalog():
        if not exp.control:
            continue
        s = read_ft1(exp.path, p.mode, (-8, 18), carriers=exp.carriers)
        points = np.array(list(stable_lists(exp)[exp.start].values()))
        for i, d, line, amplitude, rank in isolated(s, points):
            q = p.pairs // 4
            ratio = np.median(amplitude[-q:]) / np.median(amplitude[:q])
            yield dict(
                experiment=exp.name,
                protein=p.protein,
                index=i,
                split="check" if exp.name in CHECKS else "development",
                rank_fraction=rank,
                late_early=ratio,
                **compare(p, d, line),
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    output_directory(args.out)
    rows = list(study())
    write_csv(args.out / "lines.csv", rows)
    for protein in ("GB3", "PDZ", "GB1"):
        subset = [r for r in rows if r["protein"] == protein]
        a = np.array([r["mixture_error"] for r in subset])
        b = np.array([r["processed_error"] for r in subset])
        print(
            f"{protein}   held-column relative L2   "
            f"mixture {np.median(a):.3f}   processed {np.median(b):.3f}   "
            f"improved {sum(b < a)}/{len(a)}"
        )


if __name__ == "__main__":
    main()
