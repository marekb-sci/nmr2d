# Inspecting trajectories offline

The viewer opens in a browser and works without Python, network access or the original spectra. A recipient needs just `index.html` from the chosen viewer directory. It contains fitted trajectories, any supplied annotations and, if available, the measured ¹H magnitude. Treat the embedded data as part of the file when sharing it.

## Choose a display

The [project README](../README.md#run-the-example) creates `runs/example/input/` and `runs/example/paired/`. The paired output already includes the starting labels. Run the following examples from the repository root.

```bash
# Optional anonymous fit for display-only overlays
uv run --locked python predict.py runs/example/input/demo.ft1 --physics --profile linear --out runs/example/raw
uv run --locked python view.py runs/example/raw --out runs/example/unnamed

# Only a later annotated list is available
uv run --locked python view.py runs/example/raw \
    --hot-list runs/example/input/hot.list --out runs/example/hot-only

# Start from saved assignments and add two later overlays
uv run --locked python view.py runs/example/paired \
    --list-at 32 runs/example/input/middle.list \
    --hot-list runs/example/input/hot.list --out runs/example/overlays
```

Open `index.html` in `runs/example/unnamed/`, `runs/example/hot-only/` or `runs/example/overlays/` respectively.

| Input | How names appear |
| --- | --- |
| Raw with no list | Every track retains its numerical ID. |
| Raw with `--start-list`, `--hot-list` or one or more `--list-at INDEX LIST` options | The earliest supplied list names the tracks for display at that increment, subject to the same distance gate as pairing. Other overlays join by name. |
| Paired | The stored starting assignments and any unmatched starting labels are available automatically. Adding a different start list raises an error. Later lists cannot rename a track. |
| Catalog batch with `--catalog-lists` | Load the available lists for each scan. Place intermediate markers at the nearest increment on the heating leg. |

Save one list per distinct increment. `--hot-list` refers to the end of heating, which can precede the final cooling increment. `--list-at` takes a zero-based index and can place a marker during cooling. For explicit lists on a batch, select a single acquisition directory. The viewer never rewrites predictions or evaluation tables.

## Reading the plots

With one or more names assigned at the start, the viewer opens on **Named · largest shifts first**. The menu shows the fitted start-to-hot displacement in Hz, combining both axes by the Euclidean norm. This is the order in `shifts.csv` in the paired scan directory. Choose **All tracks** to see unlisted peaks as well. If no starting names were assigned, the viewer opens on all tracks.

The scan header identifies the fitting method, trajectory and height setting. When prediction used `--position-points K`, it also shows the number of spline control points per axis. The increment selector still covers the full acquisition. See the [control point study](ablations.md#spline-control-points-per-position-coordinate) for the corresponding comparison.

1. Choose an acquisition and then a track by name, ID, or by selecting its path on the map. **Peak detail** zooms in. **Largest bends first** orders tracks by perpendicular RMS distance in the ¹H–¹⁵N plane after conversion to Hz.
2. Drag the increment slider. The selected point moves on the map and the traces. A shaded band means the corresponding quadrature pair was missing. The estimate there is inferred from other increments. The lower trace shows the supplied temperature in °C when prediction used measured readings. Otherwise it shows the common motion coordinate or progress through a stable scan in percent.
3. Compare the ¹H line with the measured magnitude behind it. The ¹⁵N trace comes from phase and model constraints. Early ¹⁵N estimates can be weak even for a visible ¹H line.
4. Choose a list from the overlay menu to jump to its increment and show all its in-window peaks. Gold diamonds mark annotations for the selected label. The viewer uses discrete increments. The evaluator interpolates positions for fractional references, so small differences are expected.
5. Read fitted height in receiver noise units. Constant-height fits constrain this trace by design. Relaxation, overlap and the processing convention can also affect apparent height. **Download track CSV** exports all increments of the selected trajectory, including its display name when one is present.

A visible bend is a reason to inspect the data. Overlap, low height, missing pairs and phase ambiguity can also produce bends. A label assigned from a later list is useful for browsing but cannot serve as an independent test against that same list.

## Compare maps and displacement errors

The optional galleries use the paired data, the endpoint evaluation and the original FT1. This last file supplies the complex signal for a conventional contour background. The gallery checks its digest, uses the saved quadrature convention and verifies that the scores match the fitted endpoints. No refit or model checkpoint is required.

```bash
uv run --locked python -m nmr_viewer.galleries runs/example/paired \
    runs/example/evaluation --out runs/example/galleries
```

In `runs/example/galleries/`, open `maps/index.html` for the measured contours or `shifts/index.html` for ¹H and ¹⁵N displacement plots. Select a label, then use the link to the other view. Both directories include per-scan PNGs, a PDF and CSV tables. Keep the two directories together to preserve the cross-links and downloads.

The default view uses the **frozen starting assignments**. The optional **retrospective** view rematches with both reference positions. It accepts a root-mean-square endpoint distance up to four pixels on the direct grid and a 1,024-point indirect transform. Neural scores must exceed the gallery cutoff (default 0.5) when present. This view can preferentially retain small errors and is excluded from all published scores. It cannot restore tracks removed during prediction.

## Keeping the interface separate

In `nmr_viewer/`, `saved.py` reads the public format described in [usage](usage.md#saved-format-nmr-tracks1), builds display-only associations and encodes the optional magnitude image. `viewer.py` combines the data with `viewer.html`, `viewer.css` and `viewer.js` into one portable document. No model checkpoints, FT1 parser calls, optimization or evaluation outputs are required for the main viewer. The adapters reuse the scan, list and catalog utilities in `nmr_tracks/`. All HTML templates, galleries and optional combined distribution tools live under `nmr_viewer/`.
