# Running the analysis

Run the commands below from the repository root on Linux. Choose a new or empty directory for each step. If you have an assigned initial list, prediction can produce the final named tracks directly. Evaluation is optional.

## Install

```bash
uv sync --locked --inexact
uv run --locked python -m pytest -q
```

The locked Python 3.12 environment includes NumPy, SciPy, Matplotlib, contourpy and the test suite. Analytical prediction with `--physics`, pairing, evaluation, the viewer and the report work without PyTorch. The [example in the root README](../README.md#run-the-example) makes its own FT1 file and three incomplete lists.

For measured scans without checkpoints, start with `--physics --trajectory linear --amplitude variable`. This combination gave the highest endpoint agreement among the [analytical fits](evaluation.md#what-if-no-neural-checkpoints-are-available). The example uses curved paths to illustrate the viewer.

The test suite also exercises the exported viewer controls when Node.js is available. End users only need a browser to open the result.

For neural inference install CPU PyTorch in the same project environment. The version used for this analysis was 2.14.1+cpu.

```bash
uv pip install --torch-backend cpu 'torch==2.14.1'
```

PyTorch and the optional notebook kernel are outside the base lock. Use `uv sync --locked --inexact` to retain them. Put the detector at `learning/detector.npz` and, for neural curved fits, the temporal network at `learning/temporal/trajectory.npz`. Alternatively use `--weights PATH` and `--trajectory-weights PATH`. The [training guide](training.md) covers generating these arrays. The repository excludes both weights and measured spectra.

To run the tutorials in `notebooks/` interactively, use the project's Python interpreter as a Jupyter kernel. One option is the following local installation and launch.

```bash
uv pip install ipykernel jupyterlab
uv run --locked jupyter lab notebooks
```

Notebooks 01–03 and 05 need only the base scientific packages and a notebook kernel. Notebook 04 also uses PyTorch. The saved figures and tables are readable without a kernel.

## 1. Predict from a scan

Supply either the NMRPipe FT1 file or a directory containing `test.ft1`. The spectrum must be untransposed, direct-real and indirect-complex. It must contain at least eight observed quadrature pairs in acquisition order. Entirely zero pairs are missing observations. A fully transformed FT2 or a peak list cannot substitute for these data.

### With an assigned peak list at 25 °C

```bash
uv run --locked python predict.py data/ETH/GB3_VT/GB3_unstable_25_to_37.7/test.ft1 \
    --profile exponential --start-list data/ETH/GB3_VT/listy/25_stable_assigned.list \
    --out runs/gb3/paired
uv run --locked python view.py runs/gb3/paired --out runs/gb3/named-viewer
```

Open `index.html` in `runs/gb3/named-viewer/`. It starts with the assigned peaks ordered by movement. In `runs/gb3/paired/` the predictor saves the following tables.

| File | What to look for |
| --- | --- |
| `shifts.csv` | One row per named track. Sort by `shift_hz` for the combined ¹H and ¹⁵N displacement to the hot point or `max_shift_hz` for the largest excursion during the scan. Separate signed shifts are available in ppm and Hz. |
| `assignments.csv` | All named starting entries, including misses, positions outside the window and close alternatives marked `ambiguous`. |
| `trajectories.csv` | Every fitted increment, including cooling and estimates in gaps. A blank assignment identifies an extra track. |

Shifts are relative to the **fitted start**. To rank movement within a scan, the program converts each axis to Hz using its observation frequency and takes the Euclidean magnitude. The hot point in a cycle can precede the largest displacement. Check ambiguous names and weak signals before interpreting a large shift. See the [column guide](handoff.md#shiftscsv).

The output is already paired. Go directly to [evaluation](#3-evaluate-independently) when a later list is available. The list supplies names after fitting and never moves the fitted peaks. A partial list leaves other tracks available for reconstruction.

### Without a peak list

Omit `--start-list` for anonymous output. If a list becomes available, use step 2 on this output.

```bash
uv run --locked python predict.py data/ETH/GB3_VT/GB3_unstable_25_to_37.7/test.ft1 \
    --profile exponential --trajectory curved --amplitude variable \
    --out runs/gb3/raw
```

| Option | Interpretation |
| --- | --- |
| `--start-list FILE` | Single acquisition. Read assigned Sparky positions at the initial condition only. `--initial-list` is an alias. |
| `--catalog-start-lists` | Catalog run. Use the list at each scan's own starting temperature. |
| `--profile auto` | Infer a linear ramp, delayed exponential or heating and cooling cycle from ¹H motion. This is the single-scan default. Specify `linear`, `exponential` or `cycle` when the schedule is known. Catalog runs use the recorded profiles by default. |
| `--temperatures FILE --start 25 --hot 30` | For a single acquisition with an independently measured temperature series, replace `--profile` with these options. Supply one temperature in °C per increment in order, including gaps. Each value must be within the specified interval. |
| `--trajectory linear` | Fit one straight path in the shared motion fraction. Use only a detector checkpoint for neural prediction. |
| `--trajectory curved` | Default. Allow smooth, peak-specific departures. The neural version uses the detector and temporal checkpoints. |
| `--amplitude constant` | Constrain the apparent line-center height of each peak to one fitted value across the acquisition. |
| `--amplitude variable` | Default. Fit a separate smooth height profile per peak. |
| `--physics` | Use analytical peak search and signal refinement. Omit both weight options. |
| `--neural-only` | Inspect unrefined neural outputs for a mechanism comparison. This skips joint signal fitting and cannot enforce a constant-height constraint. |
| `--fixed-candidates` | Optimize the same neural candidates as `--neural-only` and preserve their IDs and scores. Use variable height and default internal thresholds. |
| `--no-temporal` | Fit curved splines from learned detector proposals without using the temporal network. Omit `--trajectory-weights`. |
| `--position-points K` | Set the cubic spline control count **per position coordinate** for fitted curved trajectories. Choose an integer from 4 to the number of increments. The sampling grid and height basis stay unchanged. |
| `--min-height VALUE` | Set a positive minimum height for fitting in receiver noise units. Internal detection thresholds also apply. |
| `--mode auto` | Infer the phase convention using positive indirect peaks. If ambiguous, check the acquisition and specify `states`, `echo` or `rance-kay`. |
| `--h-range LOW HIGH` | Fit the ¹H interval in ppm. The default is 5.8 to 11.5. |
| `--carriers H N` | Override both carrier labels in ppm. Only use this with independently verified acquisition settings. `--header-carriers` disables the checksum-based GB1 calibration. |
| `--confidence 0.5` | Retain neural scores strictly above this cutoff after fitting. Analytical predictions have no neural score. |
| `--min-bend-hz 0` | Optionally restrict export by perpendicular RMS departure from a line in Hz. A positive threshold removes straight paths. Keep zero for comparisons across geometries. |

For a controlled study use `uv run --locked python -m ablations plan` in the repository root. The [ablation guide](ablations.md) explains the permitted combinations, the frozen-name comparison and which interventions require training.

In `runs/gb3/raw/`, `metadata.json` records the format, acquisition grid, spectral window, frequencies, fitting choices, selected track count and SHA-256 digests of the source and weights. An explicit spline size is recorded in `position_points`. `trajectories.csv` holds all retained positions and heights. `magnitude.npy` holds the measured, cropped ¹H magnitude for visualization. It is optional after fitting.

With measured temperatures the fraction is (reading − start) / (hot − start). It must span at least 0.1. Use the actual starting and hottest values for the scale. The full vector and the temperature file digest are retained in the metadata as `fraction` and `temperatures_sha256`.

## 2. Pair once at the start

This step is for a previously saved **raw** prediction. Given the same inputs, it produces the same files as `predict.py --start-list`.

```bash
uv run --locked python pair.py runs/gb3/raw \
    --start-list data/ETH/GB3_VT/listy/25_stable_assigned.list \
    --out runs/gb3/paired
```

Use assigned Sparky lists in the same frequency frame. The first three whitespace-separated entries are the assignment, ¹⁵N in ppm and ¹H in ppm. An indexed export with an integer preceding a hyphenated label also works. Extra columns are ignored. Labels are case sensitive. Blank lines, the `Assignment` header and `?-?` are ignored. Duplicate assigned labels, invalid values and nonfinite positions raise errors.

```text
Assignment       w1       w2
D22N-H          115.432   7.347
```

In `runs/gb3/paired/`, `assignments.csv` contains every named starting annotation, its coordinates, pairing status, track ID, scaled distance and ambiguity flag. The copied grid and trajectories retain the same track numbers and sample values. The added `assignment` column is empty for unnamed detections. No later list is needed. The starting list name and digest are recorded in `metadata.json`.

## 3. Evaluate independently

```bash
uv run --locked python evaluate.py runs/gb3/paired \
    --gt data/ETH/GB3_VT/listy/37.7_stable_assigned.list \
    --out runs/gb3/evaluation
```

The default comparison is at the maximum inferred heating fraction. In a cycle this is the turning point. Use a separate output directory for each additional reference.

```bash
uv run --locked python evaluate.py runs/gb3/paired \
    --gt data/ETH/GB3_VT/listy/30_stable_assigned.list \
    --fraction 0.3937007874015748 --out runs/gb3/check-30
```

The fraction here is (30 − 25) / (37.7 − 25). It assumes that the inferred motion coordinate tracks the nominal temperature interval. `--fraction` interpolates the positions on the first rising leg. For a known observation time or for cooling, use `--increment INDEX` instead. Indices start at zero. The two options are mutually exclusive.

In `runs/gb3/evaluation/`, `comparisons.csv` records each label and its status, signed errors and baseline outcomes. `summary.csv` has one row per scan and target list. `groups.csv` pools counts within each target class, protein and profile. Empty values mark quantities that cannot be computed. See [scoring rules](method.md#scoring) and the [results dictionary](results/README.md).

## 4. Inspect or share

```bash
uv run --locked python view.py runs/gb3/paired \
    --hot-list data/ETH/GB3_VT/listy/37.7_stable_assigned.list \
    --out runs/gb3/viewer
```

Open `runs/gb3/viewer/index.html`. This stage accepts raw predictions too, including scans with only a later list. The [viewer guide](viewer.md) covers list overlays, interpretation and exporting one trajectory. You can skip evaluation when you have no independent reference.

## Process the catalog

In the root directory `experiments.csv` describes GB3 and PDZ scans under `data/ETH/GB3_VT/` and `data/ETH/PDZ_VT/`. The second catalog `gb1.csv` describes acquisitions under `data/GB1/GB1_2026Aug29/`. Each row specifies protein, directory, heating profile and nominal starting and hot temperatures. Equal temperatures identify a control. Use `--root` for an alternative data root when processing one collection.

```bash
uv run --locked python predict.py --catalog experiments.csv --catalog gb1.csv \
    --catalog-start-lists --workers 4 --out runs/catalog/paired
uv run --locked python evaluate.py runs/catalog/paired --out runs/catalog/evaluation
uv run --locked python -m benchmarks.shift_ranking runs/catalog/paired \
    runs/catalog/evaluation --top 10 --out runs/catalog/ranks
uv run --locked python view.py runs/catalog/paired --catalog-lists --out runs/catalog/viewer
```

The optional ranking check writes `rankings.csv` in `runs/catalog/ranks/`. It checks which of the ten largest predicted movements are among the ten largest reference movements, using the original order in each scan's `shifts.csv`. It also reports the Spearman correlation of the magnitudes among assigned eligible peaks. See [the results and denominators](initial-assignments.md).

A batch directory contains `scans.csv` and a directory per `protein/acquisition`. A single such subdirectory works as an input with explicit lists. For automatic lookup use the batch directory from the same working directory as prediction. The source paths in metadata then locate these stable lists.

| Protein | List directory under the collection | Example name |
| --- | --- | --- |
| GB3 | `GB3_VT/listy/` | `25_stable_assigned.list` |
| PDZ | `PDZ_VT/listy/PDZ_VT_vsav_ref_listy/` | `PDZ2_vsav_ref_25stable2.list` |
| GB1 | `GB1_2026Aug29/listy_pikow/` under `data/GB1/` | `25.list` |

Batch pairing looks up the starting list alone. With `--catalog-start-lists` the predictor checks that all required starting files exist before fitting. Omit the option for an unlabelled batch and use `pair.py` later if desired. An explicit `--start-list` belongs to one FT1. Batch evaluation requires a hot list and includes all available intermediate lists within the nominal interval. A stable control reuses its starting list at the last increment. If no later lists exist, skip evaluation and omit `--catalog-lists` on the viewer.

In the paired batch directory, `scans.csv` reports `listed`, `named` and `ambiguous` for each acquisition. The first count includes all in-window starting labels. The difference `listed − named` counts missed labels. The difference `tracks − named` counts retained tracks the list did not identify.

## Saved format `nmr-tracks/1`

The version and `stage` in `metadata.json` identify the contract. The files are ordinary UTF-8 CSV and JSON with an optional float32 NumPy array. A downstream program can load them through `nmr_tracks/artifacts.py`.

| Column in a scan's `trajectories.csv` | Definition |
| --- | --- |
| `track` | Positive scan-local ID. Filtering can leave gaps. |
| `neural_score` | Detector score used to select tracks, blank for analytical inference. Molecular labels are assigned separately. |
| `bend_rms_hz` | Geometric departure from a best straight line after both axes are converted to Hz. |
| `flags` | Pipe-separated review flags. Empty means none were raised. |
| `assignment` | Present only after pairing. Original label spelling or blank. |
| `increment`, `measured` | Zero-based quadrature pair and whether the signal was observed there. |
| `t1_s`, `fraction` | Indirect evolution time in seconds and the common dimensionless motion coordinate. |
| `h_ppm`, `n_ppm` | Predicted ¹H and ¹⁵N positions. The CSV puts ¹H first, whereas the Sparky list puts ¹⁵N first. |
| `height_noise_units` | Apparent fitted line-center height divided by the estimated noise scale. |

Within a scan, (`track`, `increment`) is the key. A batch also needs `experiment`. Every retained track has a complete grid, including estimates at missing observations. If no track passes the filter, the header and acquisition metadata remain available.

## Optional export with reconstructed spectra

With both checkpoints in place, build the portable predictor or use `uv run --locked python -m nmr_viewer.handoff` directly. Use a new directory for the [combined export](handoff.md).

```bash
uv run --locked python -m nmr_viewer.bundle
uv run --locked python dist/predict.pyz runs/example/input/demo.ft1 \
    --start-list runs/example/input/start.list --profile linear \
    --frames 0,32,63 --out runs/portable-named
```

In `runs/portable-named/`, `assignments.csv` and `shifts.csv` use exactly the same naming and displacement rules as the root scripts. The viewer, plots and exported Sparky lists carry those names. An optional `--hot-list FILE` adds a comparison by label. The positional forms `FT1 START` and `FT1 START HOT` also work. For a catalog export that skips later lists use `uv run --locked python -m nmr_viewer.predict_batch --start-only --out runs/named-batch`. Use the paired output of the root predictor for `evaluate.py`.

To package a different detector and temporal network, use the same checkpoint switches as prediction and choose a separate file with `--out`. This example keeps `dist/predict.pyz` available for comparisons.

```bash
uv run --locked python -m nmr_viewer.bundle \
  --weights runs/training/hsqc-v1/detector/detector.npz \
  --trajectory-weights runs/training/hsqc-v1/temporal/trajectory.npz \
  --out dist/predict-hsqc-v1.pyz
uv run --locked python dist/predict-hsqc-v1.pyz runs/example/input/demo.ft1 \
  --profile linear --out runs/portable-example
```

The app contains inference code, viewer resources and the selected weights. Keep the two original training directories for calibration files, histories, source archives and checksums.
