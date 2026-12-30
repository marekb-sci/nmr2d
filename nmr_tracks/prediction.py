"""Fit complete trajectories without labels, then optionally attach initial names."""

from pathlib import Path

import numpy as np

from . import estimate, read_ft1
from .artifacts import FORMAT, Scan, digest
from .estimator import track_flags
from .experiments import GB1_CARRIERS, is_calibrated_gb1


def bend_rms(paths, mhz):
    """Orthogonal RMS departure from a line, independent of speed along it."""
    centered = (paths - paths.mean(axis=1, keepdims=True)) * mhz
    widths = np.linalg.svd(centered, compute_uv=False)
    return widths[:, 1] / np.sqrt(paths.shape[1])


def retained_indices(result, confidence=0.5):
    """Apply the same strict post-fit score cutoff in prediction and evaluation."""
    return [
        i
        for i, p in enumerate(result.peaks)
        if p.neural_score is None or p.neural_score > confidence
    ]


def select_tracks(result, confidence=0.5, min_bend=0.0):
    """Filter after the joint fit and preserve the original, possibly sparse IDs."""
    s = result.spectrum
    paths = result.coordinates()
    bends = bend_rms(paths, [s.h_obs, s.n_obs])
    tracks = []
    for i in retained_indices(result, confidence):
        peak = result.peaks[i]
        if bends[i] < min_bend:
            continue
        h, n = paths[i].T
        tracks.append(
            dict(
                track=i + 1,
                assignment="",
                neural_score=peak.neural_score,
                bend_rms_hz=float(bends[i]),
                flags=track_flags(peak, len(h)),
                h=h.tolist(),
                n=n.tolist(),
                height=result.amplitudes[i].tolist(),
            )
        )
    return tracks


def refinement_arguments(parser):
    parser.add_argument(
        "--line-correction",
        type=float,
        help="regularized direct line-shape correction as a fraction of peak height",
    )
    parser.add_argument(
        "--adaptive-departure",
        action="store_true",
        help="relax the departure penalty when the initial residual shows coherent motion",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        help="override initial and residual detection cutoffs before fitting",
    )
    parser.add_argument(
        "--residual-threshold",
        type=float,
        help="set a separate detection cutoff for the final search on the residual",
    )
    parser.add_argument(
        "--departure-ppm",
        nargs=2,
        type=float,
        metavar=("H", "N"),
        help="scales in ppm for deviations from linear shifts in temperature, zero disables an axis",
    )


def refinement_settings(args):
    """Only add requested overrides so earlier workflows retain their settings."""
    settings = {}
    if args.line_correction is not None:
        if not 0 < args.line_correction < float("inf"):
            raise ValueError("--line-correction must be finite and positive")
        settings["line_correction"] = args.line_correction
    if args.adaptive_departure:
        if args.departure_ppm is None:
            raise ValueError("--adaptive-departure requires --departure-ppm")
        settings["adaptive_departure"] = True
    if args.score_threshold is not None:
        if not 0 < args.score_threshold < 1:
            raise ValueError("--score-threshold must be strictly between zero and one")
        settings["score_threshold"] = args.score_threshold
    if args.residual_threshold is not None:
        if not 0 < args.residual_threshold < 1:
            raise ValueError(
                "--residual-threshold must be strictly between zero and one"
            )
        settings["residual_threshold"] = args.residual_threshold
    if args.departure_ppm is not None:
        if not all(0 <= value < float("inf") for value in args.departure_ppm):
            raise ValueError("--departure-ppm requires finite nonnegative scales")
        settings["departure_ppm"] = tuple(args.departure_ppm)
    return settings


def estimator_options(args):
    """Translate prediction switches once for measured and simulated acquisitions."""
    curved = args.trajectory == "curved"
    detector = None if args.physics else (args.weights or Path("learning/detector.npz"))
    temporal = None
    if curved and detector and not args.no_temporal:
        temporal = args.trajectory_weights or Path("learning/temporal/trajectory.npz")
    return dict(
        weights=detector,
        trajectory_weights=temporal,
        flexible=curved and not args.neural_only,
        neural_only=args.neural_only,
        fixed_candidates=args.fixed_candidates,
        position_points=args.position_points,
        min_height=args.min_height,
        constant_amplitude=args.amplitude == "constant",
        **refinement_settings(args),
    )


def checkpoint_hashes(options):
    detector = options["weights"]
    temporal = options["trajectory_weights"]
    checkpoints = {}
    for model, weights in (("detector", detector), ("temporal", temporal)):
        if weights:
            if not weights.is_file():
                raise ValueError(f"Missing {weights}. Supply weights or use --physics")
            checkpoints[model] = digest(weights)
    return checkpoints


def predict_scan(path, folder, args, experiment=None, *, start_list=None):
    """Fit one FT1 and retain the acquisition grid even when no peaks survive."""
    ft1 = path / "test.ft1" if path.is_dir() else path
    carriers = args.carriers
    if not carriers and not args.header_carriers and is_calibrated_gb1(ft1):
        carriers = GB1_CARRIERS
    profile = args.profile or (experiment.profile if experiment else "auto")
    s = read_ft1(ft1, args.mode, args.h_range, carriers=carriers)
    fraction = None
    if args.temperatures:
        readings = np.loadtxt(args.temperatures)
        fraction = (readings - args.start) / (args.hot - args.start)
    options = estimator_options(args)
    checkpoints = checkpoint_hashes(options)
    result = estimate(s, profile, fraction=fraction, **options)
    scan = scan_from_result(
        result,
        ft1,
        experiment=experiment,
        carriers=carriers,
        checkpoints=checkpoints,
        confidence=args.confidence,
        min_bend_hz=args.min_bend_hz,
    )
    if args.temperatures:
        scan.meta.update(
            start_c=args.start,
            hot_c=args.hot,
            temperatures_sha256=digest(args.temperatures),
        )
    if start_list is not None:
        from .pairing import pair

        scan = pair(scan, start_list)
    scan.save(folder)
    np.save(folder / "magnitude.npy", abs(result.spectrum.signal).astype("float32"))
    row = scan.index_row()
    named = ""
    if "named" in row:
        named = (
            f" · {row['named']} of {row['listed']} in-window starting labels paired"
            f" · {row['ambiguous']} ambiguous"
        )
    print(
        f"{row['experiment']} · {row['pairs']} increments · {row['tracks']} tracks{named}",
        flush=True,
    )
    return row


def scan_from_result(
    result,
    ft1,
    *,
    experiment=None,
    carriers=None,
    checkpoints=None,
    confidence=0.5,
    min_bend_hz=0.0,
):
    """Package the fitted parameters, thresholds and sampling grid without any labels."""
    s = result.spectrum
    settings = result.fit_options
    if not s.h_obs or not s.n_obs:
        raise ValueError("Both observation frequencies are required to export a scan")
    tracks = select_tracks(result, confidence, min_bend_hz)
    name = ft1.parent.name if ft1.name == "test.ft1" else ft1.name
    pairs, width = s.signal.shape
    meta = dict(
        format=FORMAT,
        stage="raw",
        experiment=experiment.name if experiment else name or ft1.name,
        protein=experiment.protein if experiment else None,
        control=experiment.control if experiment else False,
        start_c=experiment.start if experiment else None,
        hot_c=experiment.hot if experiment else None,
        source=str(ft1),
        source_sha256=digest(ft1),
        checkpoints=checkpoints or {},
        method=result.method,
        trajectory="curved" if result.paths is not None else "linear",
        amplitude="constant" if settings["constant_amplitude"] else "variable",
        confidence=confidence if settings["weights"] is not None else None,
        min_bend_hz=min_bend_hz,
        mode=s.mode,
        profile=result.schedule.kind,
        carriers=carriers,
        h_mhz=s.h_obs,
        n_mhz=s.n_obs,
        h_left=s.h_left,
        h_right=s.proton(width - 1),
        h_step=s.h_step,
        n_min=s.nitrogen(-pairs / 2),
        n_max=s.nitrogen(pairs / 2),
        pairs=pairs,
        width=width,
        hot_increment=result.hot_index,
        measured=np.any(s.signal, axis=1).tolist(),
        fraction=result.schedule.fraction.tolist(),
        t1_s=s.t1.tolist(),
        tracks=len(tracks),
    )
    for key in (
        "min_height",
        "position_points",
        "departure_ppm",
        "line_correction",
        "score_threshold",
        "residual_threshold",
    ):
        if settings.get(key) is not None:
            meta[key] = settings[key]
    if settings.get("adaptive_departure"):
        meta["adaptive_departure"] = True
    return Scan(meta, tracks)
