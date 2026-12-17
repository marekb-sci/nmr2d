"""Build auditable trajectory, assignment and evaluation tables."""

import csv
import gzip
import io
from dataclasses import dataclass

import numpy as np

from .estimator import COMPANION_THRESHOLD
from .references import assign, compare, endpoint_support, in_window

# Provide the same headers for unlabelled runs and spectra with no detections.
PEAK_COLUMNS = """
experiment track assignment h_start n_start h_hot n_hot delta_h delta_n
h_ppm_per_c n_ppm_per_c h_start_corrected h_hot_corrected delta_h_corrected h_corrected_ppm_per_c
stable_start stable_hot strength relative_noise start_distance fold_recovery
fold_rms_h_start fold_rms_n_start fold_rms_h_hot fold_rms_n_hot fold_rms_delta_h fold_rms_delta_n flags
""".split()

VALIDATION_COLUMNS = """
experiment target_c assignment track status ref_h_start ref_n_start ref_h ref_n
predicted_h predicted_n err_start_h err_start_n err_h err_n err_change_h err_change_n ambiguous
""".split()

CURVE_COLUMNS = """
h_end n_end height_start height_hot height_end height_min height_max
departure_rms_h departure_rms_n
""".split()


@dataclass
class Tables:
    summary: dict
    peaks: list[dict]
    increments: list[dict]
    comparisons: list[dict]
    amplitudes: list[np.ndarray]
    trajectory_rms: np.ndarray | None
    paths: np.ndarray
    height_rms: np.ndarray | None
    network: np.ndarray | None

    def trajectories(self):
        drift = 0.001 * self.summary["h_drift_ppb"]
        for i, peak in enumerate(self.peaks):
            for j, row in enumerate(self.increments):
                h, n = self.paths[i, j]
                rms_h = rms_n = rms_a = None
                if self.trajectory_rms is not None:
                    rms_h, rms_n = self.trajectory_rms[i, j]
                    rms_a = self.height_rms[i, j]
                sample = dict(
                    experiment=peak["experiment"],
                    track=peak["track"],
                    assignment=peak["assignment"],
                    increment=row["increment"],
                    t1_s=row["t1_s"],
                    nominal_c=row["nominal_c"],
                    h_ppm=h,
                    n_ppm=n,
                    h_corrected_ppm=h - drift * (row["nominal_c"] - 25),
                    fold_rms_h_ppm=rms_h,
                    fold_rms_n_ppm=rms_n,
                    height_noise_units=self.amplitudes[i][j],
                )
                if self.summary.get("flexible"):
                    sample.update(measured=row["measured"], fold_rms_height=rms_a)
                if self.network is not None:
                    nh, nn, na = self.network[i, j]
                    sample.update(network_h_ppm=nh, network_n_ppm=nn, network_height=na)
                yield sample


def track_flags(peak, bins, match=None, recovery=None):
    flags = []
    if match and match.ambiguous:
        flags.append("ambiguous_assignment")
    if recovery is not None and recovery < 0.8:
        flags.append("inconsistent_folds")
    if peak.relative_noise > 0.8:
        flags.append("weak_signal")
    if np.any(peak.params[4:6] <= 0.71) or np.any(peak.params[4:6] >= 4.49):
        flags.append("width_limit")
    f = peak.trace.f if peak.trace is not None else np.array([peak.f0, peak.f1])
    if np.max(abs(f)) >= bins / 2:
        flags.append("possible_n_alias")
    return "|".join(flags)


def _track_rows(exp, result, matches, validation, stable, drift_ppb):
    def support(temp, points):
        if temp not in stable:
            return [None] * len(points)
        return endpoint_support(points, stable[temp])

    points = result.endpoints()
    cold_support = support(exp.start, points[:, :2])
    hot_support = support(exp.hot, points[:, 2:])
    identified = {m.index: (name, m) for name, m in matches.items()}
    for i, (peak, point) in enumerate(zip(result.peaks, points, strict=True)):
        name, match = identified.get(i, ("", None))
        h0, n0, h1, n1 = point
        span = exp.hot - exp.start
        h0_corrected = h0 - 0.001 * drift_ppb * (exp.start - 25)
        h1_corrected = h1 - 0.001 * drift_ppb * (exp.hot - 25)
        recovery = validation.recovery[i] if validation else None
        deviations = validation.deviations[i] if validation else [None] * 6
        row = dict(
            experiment=exp.name,
            track=i + 1,
            assignment=name,
            h_start=h0,
            n_start=n0,
            h_hot=h1,
            n_hot=n1,
            delta_h=h1 - h0,
            delta_n=n1 - n0,
            h_ppm_per_c=(h1 - h0) / span if span else None,
            n_ppm_per_c=(n1 - n0) / span if span else None,
            h_start_corrected=h0_corrected,
            h_hot_corrected=h1_corrected,
            delta_h_corrected=h1_corrected - h0_corrected,
            h_corrected_ppm_per_c=(h1_corrected - h0_corrected) / span
            if span
            else None,
            stable_start=cold_support[i],
            stable_hot=hot_support[i],
            strength=peak.strength,
            relative_noise=peak.relative_noise,
            start_distance=match.distance if match else None,
            fold_recovery=recovery,
            fold_rms_h_start=deviations[0],
            fold_rms_n_start=deviations[1],
            fold_rms_h_hot=deviations[2],
            fold_rms_n_hot=deviations[3],
            fold_rms_delta_h=deviations[4],
            fold_rms_delta_n=deviations[5],
            flags=track_flags(peak, len(result.spectrum.signal), match, recovery),
        )
        if peak.neural_score is not None:
            row["neural_score"] = peak.neural_score
        if result.paths is not None:
            path = result.paths[i]
            amp = result.amplitudes[i]
            g = result.schedule.fraction
            chord = point[:2] + g[:, None] * (point[2:] - point[:2])
            departure = np.sqrt(np.mean((path - chord) ** 2, axis=0))
            row.update(
                h_end=path[-1, 0],
                n_end=path[-1, 1],
                height_start=amp[0],
                height_hot=amp[result.hot_index],
                height_end=amp[-1],
                height_min=amp.min(),
                height_max=amp.max(),
                departure_rms_h=departure[0],
                departure_rms_n=departure[1],
            )
        if result.residual_threshold is not None:
            x0, x1, f0, f1 = peak.origin[:4]
            row.update(
                detection_pass=peak.detection_pass,
                cnn_h_start=result.spectrum.proton(x0),
                cnn_n_start=result.spectrum.nitrogen(f0),
                cnn_h_hot=result.spectrum.proton(x1),
                cnn_n_hot=result.spectrum.nitrogen(f1),
            )
        yield row


def _compare_lists(exp, result, references, matches):
    starts = references.get(exp.start, {})
    for temp, targets in sorted(references.items()):
        if temp == exp.start and not exp.control:
            continue
        fraction = 1.0 if exp.control else (temp - exp.start) / (exp.hot - exp.start)
        for pair in compare(result, starts, targets, matches, fraction):
            yield dict(experiment=exp.name, target_c=float(temp), **pair)


def metrics(rows):
    eligible = [
        r for r in rows if r["status"] in ("within", "outside_tolerance", "unmatched")
    ]
    matched = [r for r in eligible if r["status"] != "unmatched"]

    def median(key):
        return np.median([abs(r[key]) for r in matched]) if matched else None

    return dict(
        eligible=len(eligible),
        assigned=len(matched),
        within=sum(r["status"] == "within" for r in matched),
        median_abs_h_start=median("err_start_h"),
        median_abs_n_start=median("err_start_n"),
        median_abs_h_hot=median("err_h"),
        median_abs_n_hot=median("err_n"),
        median_abs_delta_h=median("err_change_h"),
        median_abs_delta_n=median("err_change_n"),
    )


def summarize(exp, result, references, validation=None, stable=None, drift_ppb=0.0):
    """Keep naming and comparison strictly downstream of the fit."""
    s = result.spectrum
    profile = result.schedule
    starts = references.get(exp.start, {})
    matches = assign(
        result.endpoints(), {k: v for k, v in starts.items() if in_window(v, s)}
    )
    peaks = list(_track_rows(exp, result, matches, validation, stable or {}, drift_ppb))
    comparisons = list(_compare_lists(exp, result, references, matches))
    measured = np.any(s.signal, axis=1)
    increments = [
        dict(
            experiment=exp.name,
            increment=i,
            measured=measured[i],
            t1_s=t,
            fraction=g,
            nominal_c=exp.temperature(g),
            fold_rms_nominal_c=(exp.hot - exp.start) * validation.fraction_rms[i]
            if validation
            else None,
            envelope_shift_h=-s.h_step * shift,
        )
        for i, (t, g, shift) in enumerate(
            zip(s.t1, profile.fraction, profile.envelope, strict=True)
        )
    ]
    error = np.sum(abs(s.signal[measured] - result.prediction[measured]) ** 2)
    summary = dict(
        experiment=exp.name,
        protein=exp.protein,
        profile=profile.kind,
        control=exp.control,
        start_c=exp.start,
        hot_c=exp.hot,
        h_drift_ppb=drift_ppb,
        pairs=len(s.signal),
        tracks=len(peaks),
        named=len(matches),
        noise=s.noise,
        unnamed_both=sum(
            1
            for r in peaks
            if not r["assignment"] and r["stable_start"] and r["stable_hot"]
        )
        if stable and exp.start in stable and exp.hot in stable
        else None,
        balance_ratio=result.calibration.ratio,
        phase_rad=result.calibration.phase,
        envelope_rms_h=profile.residual * s.h_step,
        fitted_score=1 - error / np.sum(abs(s.signal) ** 2),
        folds=validation.folds if validation else 0,
        moving_score=validation.moving_score if validation else None,
        stationary_score=validation.stationary_score if validation else None,
        h_only_score=validation.h_only_score if validation else None,
        **metrics([r for r in comparisons if r["target_c"] == exp.hot]),
    )
    if result.score_threshold is not None:
        summary.update(method=result.method, score_threshold=result.score_threshold)
    if result.residual_threshold is not None:
        summary["residual_threshold"] = result.residual_threshold
    if result.paths is not None:
        summary.update(
            method=result.method, flexible=True, hot_increment=result.hot_index
        )
        if result.residual_threshold is not None:
            summary["companion_threshold"] = max(
                COMPANION_THRESHOLD, result.score_threshold
            )
    return Tables(
        summary,
        peaks,
        increments,
        comparisons,
        result.amplitudes,
        validation.trajectory_rms if validation else None,
        result.coordinates(),
        validation.height_rms if validation else None,
        result.network_traces() if result.method == "temporal_refined" else None,
    )


def _number(value):
    if isinstance(value, float):
        return round(value, 8) if np.isfinite(value) else ""
    return value


def _write_rows(stream, fields, rows):
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _number(v) for k, v in row.items()})


def write_tables(folder, tables):
    folder.mkdir(exist_ok=True, parents=True)
    datasets = {
        "summary": [t.summary for t in tables],
        "peaks": [r for t in tables for r in t.peaks],
        "increments": [r for t in tables for r in t.increments],
        "validation": [r for t in tables for r in t.comparisons],
    }
    peak_fields = PEAK_COLUMNS.copy()
    if any("score_threshold" in t.summary for t in tables):
        peak_fields.append("neural_score")
    if any("residual_threshold" in t.summary for t in tables):
        peak_fields.extend(
            ["detection_pass", "cnn_h_start", "cnn_n_start", "cnn_h_hot", "cnn_n_hot"]
        )
    flexible = any(t.summary.get("flexible") for t in tables)
    if flexible:
        peak_fields.extend(CURVE_COLUMNS)
    columns = {"peaks": peak_fields, "validation": VALIDATION_COLUMNS}
    for name, rows in datasets.items():
        fields = columns[name] if name in columns else list(rows[0])
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            _write_rows(stream, fields, rows)
    fields = [
        "experiment",
        "track",
        "assignment",
        "increment",
        "t1_s",
        "nominal_c",
        "h_ppm",
        "n_ppm",
        "h_corrected_ppm",
        "fold_rms_h_ppm",
        "fold_rms_n_ppm",
        "height_noise_units",
    ]
    if flexible:
        fields.extend(["measured", "fold_rms_height"])
    if any(t.network is not None for t in tables):
        fields.extend(["network_h_ppm", "network_n_ppm", "network_height"])
    with gzip.GzipFile(
        folder / "trajectories.csv.gz", mode="wb", mtime=0
    ) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
            _write_rows(stream, fields, (r for t in tables for r in t.trajectories()))
