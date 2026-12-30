# Following ¹H–¹⁵N peaks while a sample heats

Follow assigned ¹H–¹⁵N peaks through **one HSQC acquisition**. Supply an NMRPipe FT1 with ¹H in frequency and ¹⁵N in time, plus a Sparky list from the initial condition. Each label is assigned once from the fitted position at increment zero. The same track carries it through heating, crossings and cooling. Later lists are optional checks.

[Main results PDF](docs/main-results.pdf) · [Method](docs/method.md) · [Usage](docs/usage.md) · [Simulation](docs/simulation.md) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Retraining](docs/retraining.md) · [Ablations](docs/ablations.md) · [Notebooks](notebooks/)

## Run the example

From the repository root, use Python 3.12 with `uv`. This small, reproducible example uses the analytical detector. It needs no experimental files, network weights, GPU or Colab session.

```bash
uv sync --locked --inexact
uv run --locked python -m benchmarks.demo --out runs/example/input
uv run --locked python predict.py runs/example/input/demo.ft1 --physics --profile linear \
    --start-list runs/example/input/start.list --out runs/example/paired
uv run --locked python view.py runs/example/paired --out runs/example/viewer
```

Open `index.html` in `runs/example/viewer/`. In `runs/example/paired/`, **`shifts.csv`** ranks the 14 named peaks by their fitted displacement. Check `assignments.csv` for ambiguity and missed names. In `trajectories.csv`, each of the 15 tracks has a position and height at every increment. Choose **All tracks** in the viewer to include the unnamed peak.

With an independent later list, score the 13 shared labels. The command keeps each starting assignment fixed. In `runs/example/evaluation/`, `comparisons.csv` records each label and `summary.csv` gives the scores.

```bash
uv run --locked python evaluate.py runs/example/paired --gt runs/example/input/hot.list --out runs/example/evaluation
```

For anonymous tracking omit `--start-list`. You can [name the saved tracks later](docs/usage.md#2-pair-once-at-the-start) without refitting. Use fresh output directories for each run.

## View evaluation results

Use **`nmr_viewer.galleries`** as the standard way to inspect evaluated runs. For GB3, run this from the repository root with the original FT1 accessible at its saved location.

```bash
uv run --locked python -m nmr_viewer.galleries \
    runs/gb3/paired \
    runs/gb3/evaluation \
    --out runs/gb3/galleries
```

Open either gallery in a browser.

- **Scatter plots** — Open `runs/gb3/galleries/shifts/index.html` to compare fitted and reference ¹H and ¹⁵N displacements.
- **Spectra** — Open `runs/gb3/galleries/maps/index.html` to inspect tracked peaks over experimental contours.

Select a label to switch between views for the same peak. Both directories include PNG, PDF and CSV exports. For the example above, replace `runs/gb3/` with `runs/example/` throughout the command. See the [gallery guide](docs/viewer.md#compare-maps-and-displacement-errors) for details.

## Generate a calibrated acquisition

From the project root, choose a protocol from `docs/results/inputs.csv` or specify the protein and temperature profile directly. Both commands run on a CPU without experimental data or checkpoints.

```bash
uv run --locked python -m benchmarks.generate --like GB3/25_to_45_unstable_128_t1_points --out runs/gb3-simulation
uv run --locked python -m benchmarks.generate --protein PDZ --profile cycle --pairs 64 --out runs/pdz-cycle
```

In each output directory, `test.ft1` is ready for prediction and `test.ft2` is the conventional Fourier plane. The directory also contains per-increment `truth.csv`, temperatures and two incomplete peak lists. With a stable SPARKY list available, `--reference-list` anchors the generated peaks at the nominal starting temperature. Add `--reference-ft1` with a separate stable spectrum at that temperature to estimate relative strengths and locate bright unlisted peaks. Later motions remain synthetic.

The numerical settings live in [nmr_learning/calibrations/v1.toml](nmr_learning/calibrations/v1.toml). Use `--calibration PATH` to select a complete alternative file for generation or calibrated training. Each output directory preserves the selected file as `calibration.toml`. See the [calibration example](docs/backlog/separate-simulation-calibration.md#compare-two-calibrations) and the [step-by-step guide](docs/spectrum-generation.md).

The [simulation guide](docs/simulation.md) compares GB3, PDZ and GB1 on [signed contours](docs/results/simulation/ft2.png), [proton signal during acquisition](docs/results/simulation/ft1.png) and [across-scan diagnostics](docs/results/simulation/diagnostics.png).

## Four independent steps

| Script in the project root | Reads | Writes to its own directory |
| --- | --- | --- |
| `predict.py` | FT1, acquisition settings and optional `--start-list FILE` or `--catalog-start-lists` | Trajectories, grid, provenance and measured magnitude. A starting list also produces assignments and ranked shifts |
| `pair.py` | Previously saved raw predictions and **only the starting list** | The same numerical samples plus one-to-one assignments and ranked shifts |
| `evaluate.py` | Paired predictions and later reference lists | Per-label comparisons, per-scan scores and pooled metrics |
| `view.py` | Raw or paired results, optionally lists from any increment | A self-contained offline browser viewer |

The viewer can run directly after prediction. Temporary labels on a raw viewer overlay are for display only. All HTML templates and rendering code live in `nmr_viewer/`. The [portable predictor](docs/usage.md#optional-export-with-reconstructed-spectra) accepts the same starting list and can also export reconstructed spectra.

The fifth root script, `train.py`, prepares or runs synthetic training through the Colab CLI. The training default is `--simulation calibrated`. Use `--simulation legacy` for the older stress distributions. Both training and prediction accept `--trajectory linear|curved` and `--amplitude constant|variable`. Heating schedules are a separate choice. A peak can move along a straight line at an exponentially changing speed.

## Current findings

### Does retraining on calibrated spectra help?

On the same 40 measurements, retraining improved direct curved predictions by 15 endpoint hits. After full signal fitting, the previous and calibrated pairs recovered **1,396 and 1,395 of 1,509 endpoints** and **1,758 and 1,744 of 1,913 intermediate positions**, respectively. The new pair reduced mean shift errors on shared assignments. The earlier checkpoints remain the defaults. The [retraining report](docs/retraining.md) compares both networks separately, checks signal reconstruction and gives commands to use the new weights.

### How well does the ranking work?

On 24 changing-temperature scans the default fit named **1,463 of 1,518** in-window starting labels. The median within-scan rank correlation with measured shift magnitudes was **0.942**. Its top ten included **197 of 240** reference leaders. See [the starting-list evaluation](docs/initial-assignments.md) for results by protein, ambiguous assignments and the revised fit.

### How do the original fits compare?

Across 24 changing-temperature acquisitions of GB3, PDZ and GB1, allowing variable heights raised endpoint agreement from 1,330 to **1,399 of 1,509** for linear paths and from 1,325 to **1,396** for curved paths. The two variable-height models agreed on the pass or fail outcome of 1,476 comparisons. Sparse stable lists alone cannot decide which path is correct between them.

With variable heights, the curved model predicted withheld complex signal more accurately in **23 of 24 scans**. On simulated curved paths with changing heights, [fixing identities at the start](docs/initial-assignments.md#six-fits-on-the-original-voigt-benchmark) gave whole-path F1 of **0.565** for the linear fit and **0.824** for the curved model with temporal initialization. The [evaluation](docs/evaluation.md) explains what each test measures and reports intermediate temperatures and 16 controls separately.

### What does signal fitting contribute?

Compared with direct neural predictions, full refinement gained **35 linear and 31 curved endpoint hits**. Optimizing the same candidates while preserving their original starting names changed those counts by **−2 and +1**. With candidates fixed, the optimizer improved held-out signal prediction on all 24 changing-temperature scans. The median gains were **10.43 and 10.06 percentage points** respectively. The [component studies](docs/ablations.md) also compare detection, temporal predictions and the number of spline control points per coordinate. Feature removal and network width have matched Colab training plans.

Run `uv run --locked python -m ablations plan` from the repository root to list the comparisons. [Notebook 05](notebooks/05_component_ablations.ipynb) works through the published results without raw spectra or network weights.

## Repository map

| Directory | Contents |
| --- | --- |
| `nmr_tracks/` | Signal model, inference, saved data format, pairing and scoring |
| `nmr_learning/` | Synthetic examples, networks, training workers and Colab launcher |
| `nmr_viewer/` | Offline viewer, optional spectrum export and plot galleries |
| `benchmarks/` | Example generator, controlled experiments, comparisons and PDF build |
| `ablations/` | Matched component comparisons, Colab job preparation, evaluation and summaries |
| `notebooks/` | Executed examples with plots and numerical checks |
| `docs/` | Current documentation, main PDF and compact results in `docs/results/` |
| `tests/` | Unit tests, method checks and end-to-end examples |

The root catalogs `experiments.csv` and `gb1.csv` identify the measured scans. Raw data under `data/`, Colab checkpoints under `learning/` and generated runs under `runs/` are local resources excluded from Git. The included tables and notebooks can be read without those resources. See [usage](docs/usage.md) for installing optional dependencies and [training](docs/training.md) for creating new checkpoints.

Run `uv run --locked python -m pytest -q` from the project root. Tests that require unavailable local measurements, checkpoints or optional PyTorch are skipped.
