"""Run the single-FT1 CPU predictor on all catalogued acquisitions."""

import argparse
import csv
import gzip
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

from nmr_tracks.experiments import read_catalog, stable_path

from . import handoff as predict
from .guide import write_guide
from .viewer import write_viewer


def run_scan(exp, out, options, start_only=False):
    start = stable_path(exp, exp.start)
    argv = [str(exp.path / "test.ft1")]
    if start.is_file():
        argv.append(str(start))
        if not start_only:
            hot = stable_path(exp, exp.hot)
            if hot.is_file():
                argv.append(str(hot))
    args = predict.parser().parse_args([*argv, "--out", str(out / exp.name), *options])
    panel = predict.run(args, experiment=exp)
    panel["meta"].update(protein=exp.protein, directory=exp.name)
    return panel


def combine(out, panels):
    """Preserve scan-local track IDs, using the catalog name as a second key."""
    summary = []
    with gzip.open(
        out / "trajectories.csv.gz", "wt", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for panel in panels:
            meta = panel["meta"]
            name = meta["experiment"]
            with (out / name / "trajectories.csv").open(
                newline="", encoding="utf-8"
            ) as source:
                rows = csv.reader(source)
                header = next(rows)
                if not summary:
                    writer.writerow(["experiment", *header])
                writer.writerows([name, *row] for row in rows)
            summary.append(
                {
                    "experiment": name,
                    "control": meta["control"],
                    "start_c": meta["start_c"],
                    "hot_c": meta["hot_c"],
                    "profile": meta["profile"],
                    "mode": meta["mode"],
                    "h_mhz": meta["h_mhz"],
                    "n_mhz": meta["n_mhz"],
                    "confidence": meta["confidence"],
                    "min_bend_hz": meta["min_bend"],
                    "pairs": meta["pairs"],
                    "measured": sum(panel["measured"]),
                    "hot_increment": meta["hot_increment"],
                    "tracks": meta["tracks"],
                    "lists": meta["lists"],
                    "listed": meta["listed"],
                    "named": meta["named"],
                    "ambiguous": meta["ambiguous"],
                    "has_target": meta["has_target"],
                    "matched": meta["matched"],
                    "eligible": meta["eligible"],
                    "n_mae_hz": meta["n_mae_hz"],
                    "n_pearson_r": meta["n_pearson_r"],
                    "h_mae_hz": meta["h_mae_hz"],
                    "h_pearson_r": meta["h_pearson_r"],
                    "viewer": f"{name}/index.html",
                    "csv": f"{name}/trajectories.csv",
                    "keypoints_png": f"{name}/keypoints.png",
                    "assignments": f"{name}/assignments.csv" if meta["lists"] else "",
                    "shifts_csv": f"{name}/shifts.csv" if meta["lists"] else "",
                    "shifts_png": f"{name}/shifts.png" if meta["has_target"] else "",
                    "references": f"{name}/references.csv"
                    if meta["has_target"]
                    else "",
                }
            )
            if "snapshots" in meta:
                summary[-1].update(
                    fitted_energy=meta["fitted_energy"],
                    ft2_r=meta["ft2_r"],
                    snapshots=len(meta["snapshots"]),
                    ft2=f"{name}/reconstructed.ft2",
                    frames=f"{name}/frames.csv",
                )
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    guide = write_guide(out)
    for panel in panels:
        panel["meta"]["guide"] = guide
    write_viewer(out, panels)
    print(f"Saved {len(panels)} acquisitions in {out.resolve()}")


def new_handoff(parent):
    """Reserve a fresh UTC version without overwriting an earlier delivery."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = parent / f"HSQC_{stamp}"
    if out.with_suffix(".zip").exists():
        raise FileExistsError(out.with_suffix(".zip"))
    out.mkdir(parents=True, exist_ok=False)
    return out


def package(out, panels):
    """Add the reference comparison and archive a complete portable folder."""
    from .reconstruction_report import report

    report(out)
    if shutil.which("pandoc"):
        subprocess.run(
            [
                "pandoc",
                "-f",
                "gfm",
                "--standalone",
                "--toc",
                "--toc-depth=3",
                "--include-in-header",
                str(Path(__file__).resolve().with_name("guide_header.html")),
                "--metadata",
                "lang=en",
                "--metadata",
                "pagetitle=HSQC results guide",
                "README.md",
                "-o",
                "README.html",
            ],
            cwd=out,
            check=True,
        )
    for i, panel in enumerate(panels, 1):
        panel["meta"]["comparison_page"] = i
        panel["meta"]["html_guide"] = (out / "README.html").is_file()
    write_viewer(out, panels)
    archive = shutil.make_archive(
        str(out), "zip", root_dir=out.parent, base_dir=out.name
    )
    print(f"Handoff archive in {archive}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--out", type=Path, help="output directory, or parent of a versioned handoff"
    )
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument(
        "--start-only",
        action="store_true",
        help="use only each initial peak list and skip later comparisons",
    )
    cli.add_argument("--reconstruct", action="store_true")
    cli.add_argument(
        "--handoff",
        action="store_true",
        help="create a timestamped folder and ZIP including reconstructions and the comparison PDF",
    )
    args = cli.parse_args()
    os.environ.update(predict.CPU_ENV)
    options = ["--reconstruct"] if args.reconstruct or args.handoff else []
    if args.handoff:
        out = new_handoff(args.out or Path("results"))
    else:
        out = args.out or Path("results") / (
            "reconstructed" if args.reconstruct else "curves"
        )
    scans = read_catalog("gb1.csv") + read_catalog()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(run_scan, exp, out, options, args.start_only) for exp in scans
        ]
        panels = [job.result() for job in jobs]
    combine(out, panels)
    if args.handoff:
        package(out, panels)


if __name__ == "__main__":
    main()
