# Tracking ¹H–¹⁵N peaks while a sample heats

**[GB1 viewer](learning/gb1/index.html)** · **[GB3 and PDZ viewer](learning/paths/index.html)** · [Training and evaluation](TRAJECTORIES.md) · [Synthetic examples](learning/temporal/examples.png)

This project estimates a two-dimensional ppm position for every detected peak at every complex indirect increment of **one HSQC acquisition**. It uses the direct-frequency, indirect-time signal in `test.ft1`. No peak list or stable spectrum is required to fit the trajectories.

## Sharing results

The [results guide](docs/README.md) in `docs/README.md` is written for an NMR spectroscopist receiving the exported files. It covers every CSV column, reading the images and opening the reconstructed spectra. To build a new delivery from the supplied GB1, GB3 and PDZ scans, run this from the project root.

```bash
uv run --locked python -m nmr_tracks.predict_batch --handoff
```

In `results/`, each delivery gets a new UTC-stamped `HSQC_YYYYMMDDTHHMMSSZ/` directory and a matching ZIP. Extract the ZIP and open `index.html`. Each scan directory contains `keypoints.png` with the measured contours and fitted paths. When two peak lists are supplied, `shifts.png` and `references.csv` give the reference comparison. **All retained peaks**, including those without assignments, are in `trajectories.csv`.

When changing result files, columns, units or interpretation, update `docs/README.md` in the same change. The exporter copies the guide into the results. Rebuild `dist/predict.pyz` with `uv run --locked python -m nmr_tracks.bundle` to refresh its embedded copy. The export tests check the documented headers against the generated CSVs.

## One-file CPU predictor

The file to copy is `dist/predict.pyz`. It includes the trained detector, temporal network, curve fit and offline viewer. On Linux with `uv`, run either example from the project root. The first launch may download Python and CPU dependencies.

```bash
./dist/predict.pyz data/ETH/GB3_VT/GB3_unstable_25_to_37.7/test.ft1 --out runs/curves

./dist/predict.pyz data/ETH/GB3_VT/GB3_unstable_25_to_37.7/test.ft1 \
  data/ETH/GB3_VT/listy/25_stable_assigned.list \
  data/ETH/GB3_VT/listy/37.7_stable_assigned.list \
  --reconstruct --out runs/reconstructed
```

In either output directory, open `index.html` and choose **Largest bends first** and **Peak detail**, or read `trajectories.csv`. The two optional lists name tracks after fitting. The default retains detector confidence **> 0.5**. All paths use the curved model. Use `--min-bend-hz` to require a minimum geometric bend.

The existing GB1, GB3 and PDZ runs are in `results/curves/` and `results/reconstructed/`. Open `index.html` in either directory to select any of the 40 scans. The second viewer also offers the fitted acquisition, snapshots and a Sparky list for every increment. See the [CPU and export guide](TRAJECTORIES.md#one-file-cpu-prediction) for file layouts and how to rebuild `dist/predict.pyz` from `predict.py` in the project root.

For a visual check, open `results/reconstructed/comparison.pdf`. Each page shows the original and fitted spectra at the same contour levels, one example of a curved path and its apparent height. The matching `results/reconstructed/comparison.csv` lists the file names, correlations and example peak numbers.

## Peak positions on the measured spectra

Open `learning/keypoints/index.html` for the [interactive maps](learning/keypoints/index.html) or `learning/keypoints/keypoints.pdf` for the [40-page PDF](learning/keypoints/keypoints.pdf). Each figure shows reference keypoints, predicted keypoints and an overlay on the same measured contours. Click a peak, zoom in, or switch from endpoint connectors to fitted paths.

Both galleries default to **confidence > 0.5**. The `learning/keypoints/` directory contains `predictions.csv` with all 3,935 retained tracks and `trajectories.csv.gz` with all 362,752 increments across those tracks. The [map guide](TRAJECTORIES.md#keypoint-maps-for-every-spectrum) covers units, matching and how to change the cutoff.

## Predicted and reference shifts in Hz

[Open the interactive plots](learning/shifts/index.html) · [All 40 spectra in one PDF](learning/shifts/shifts.pdf) · [Start-only assignments](learning/shifts/start_only.pdf) · [Per-scan metrics](learning/shifts/summary.csv)

In `learning/shifts/`, open `index.html` or `shifts.pdf` for paired ¹⁵N and ¹H plots with mean absolute error and Pearson’s r. Select a peak in the gallery to highlight the same assignment in both panels. The [plot guide](TRAJECTORIES.md#shift-plots-for-every-spectrum) explains the filters, frequency calibration and how to reproduce the plots.

## Intermediate positions and variable heights

The temporal network predicts ¹H, ¹⁵N and height at each increment. A joint signal fit then separates overlapping peaks and estimates smooth curves for each one. The height may decrease, increase or recover. Heating and cooling can take different paths. Both networks trained on synthetic spectra using the Colab CLI.

Open a viewer locally, select a peak and move the increment slider. Use **Download track CSV** for that peak or download the full tables for [GB1](learning/gb1/trajectories.csv.gz) and [GB3 and PDZ](learning/paths/trajectories.csv.gz). The GB1 batch contains five heating scans and six controls from the second spectrometer. [Inspect its acquisition checks](learning/gb1/acquisitions.csv).

The [GB1 evaluation](TRAJECTORIES.md#experimental-evaluation) compares the models on the measured scans. Two [controlled checks](TRAJECTORIES.md#controlled-checks-on-gb1) test intermediate positions at known temperature steps and recovery from an imposed amplitude dip.

![GB1 positions and apparent heights through five successive heating intervals](learning/gb1/examples.png)

To fit one scan, install the [CPU dependencies](TRAJECTORIES.md#run-a-fit) and run

```bash
uv run --locked python -m nmr_tracks fit data/ETH/GB3_VT/30_unstable \
  --profile exponential --start 25 --hot 30 --protein GB3 \
  --weights learning/detector.npz \
  --trajectory-weights learning/temporal/trajectory.npz --out runs/gb3-paths
```

See [the trajectory guide](TRAJECTORIES.md) for Colab training, the Python API, the GB1 frequency frame, quantitative comparisons and limitations. The sections below document the endpoint and analytical baselines.

## Neural endpoint baseline

**[Open the neural results](learning/refined/index.html)** · [Training and usage](LEARNING.md) · [Pretrained weights](learning/detector.npz) · [Neural trajectories](learning/refined/trajectories.csv.gz)

The convolutional network trained on 256,000 synthetic HSQC patches on a Colab T4. Neural detection followed by joint signal refinement recovered 1,842 of 1,872 peak instances on the original synthetic benchmark with straight paths in temperature, with **0.984 trajectory F1**. On the 19 changing-temperature ETH acquisitions it matched **1,143 of 1,238 eligible warm endpoints** and explained 95.9% of held-out complex signal energy. The [direct network outputs](learning/direct/index.html) are also available for inspection.

Use the included weights on one scan with the following command. A new checkout needs the [CPU PyTorch dependency](LEARNING.md#extract-trajectories).

```bash
uv run --locked python -m nmr_tracks fit data/ETH/GB3_VT/30_unstable \
  --profile exponential --start 25 --hot 30 --protein GB3 \
  --weights learning/detector.npz --out runs/gb3-neural
```

Add `--neural-only` to keep the CNN's predicted coordinates unchanged. To train a fresh model, run `uv run --locked python train_colab.py --out runs/retrain`.

## Analytical baseline

[Open the analytical viewer](results/index.html) · [Peak table](results/peaks.csv) · [All trajectories](results/trajectories.csv.gz) · [Validation by scan](results/summary.csv)

The files directly in `results/` and the following baseline evaluation use the original analytical search. The `results/curves/` and `results/reconstructed/` subdirectories contain the neural trajectory runs. Omit `--weights` to run the analytical search.

The included analysis covers 19 distinct changing-temperature acquisitions of GB3 and PDZ and 10 stable controls. The files are ready to inspect without rerunning the fits. Open `results/index.html` in a browser, choose a scan, select a peak on the map or in the list, and move the increment slider. The viewer stays on the same assignment when it is available in another scan of the same protein.

To investigate gaps in the lists, choose **Supported unnamed**, **8×** and **Both contours**. The map shows the actual stable spectra in teal at the start and orange at the hot temperature. These measurements are independent of the fitted trajectory. The filter keeps candidates with a nearby maximum at both temperatures and at least 80% fold recovery.

![Measured proton signal, fitted proton and nitrogen positions, stable list markers and estimated temperature in three acquisitions](results/examples.png)

For example, track 42 in `GB3/25_to_45_unstable_128_t1_points` was assigned to T49N-H after fitting. Its measured-frame position goes from (7.0208, 103.3392) to (7.1975, 103.4728) ppm in (¹H, ¹⁵N) order. It was recovered in all five refits. The inferred heating curve puts most of that motion in the first quarter of the scan.

## Analytical baseline results

| Changing-temperature scans | Scans | Candidate tracks | Named at start | Warm endpoints within tolerance / eligible | Median absolute error in Δ¹H / Δ¹⁵N (ppm) |
|---|---:|---:|---:|---:|---:|
| GB3 | 11 | 839 | 558 | 537 / 590 | 0.0036 / 0.0302 |
| PDZ | 8 | 954 | 610 | 577 / 648 | 0.0030 / 0.0313 |
| Both | 19 | 1,793 | 1,168 | **1,114 / 1,238** | **0.0033 / 0.0307** |

* **Endpoint agreement was 90.0%.** An endpoint must be within 0.020 ppm in ¹H and 0.150 ppm in ¹⁵N of the warm list. The denominator includes 72 missed assignments. Of 1,166 matched pairs, 52 fell outside tolerance. Median absolute warm-position errors among matches were 0.0030 and 0.0091 ppm. Estimating the change is harder because it depends on both ends.
* At intermediate temperatures, 1,699 of 1,913 eligible comparisons met the same two tolerances. The model was evaluated at the listed temperature fraction. The plotted diamonds are placed at the nearest heating increment.
* Among 625 unnamed candidates, 325 have a nearby positive maximum in both independently acquired stable endpoint spectra. Of those, 313 were recovered in at least four of five refits. These are useful candidates to inspect. Proximity cannot establish a molecular assignment.
* The most difficult case was the fast 64-pair PDZ linear acquisition, with 56 of 81 eligible endpoints within tolerance. The 25 to 30 °C GB3 acquisition had 52 of 54 within tolerance.
* The counts refer to peak–acquisition pairs. The same residue can occur in many scans. The 180,736 changing-temperature coordinates are samples of fitted paths. Adjacent samples are highly correlated.

[Grouped metrics](results/groups.csv) include the breakdown by heating profile. [Reference comparisons](results/validation.csv) include all misses and exclusions. These data were inspected during development, so the list comparisons describe agreement on these experiments. Predicting withheld increments tests interpolation in the same scan.

There is a separate [between-scan repeatability check](results/repeatability.csv) for labels found more than once over the same nominal temperature interval. The 64- and 128-pair GB3 scans from 25 to 45 °C shared 48 starting assignments. The median absolute difference between their fitted displacements was **0.00044 ppm in ¹H and 0.0182 ppm in ¹⁵N**. For 25 to 37.7 °C, the comparisons include different heating protocols. A shared label can still carry the same assignment error in both scans.

![Fitted changes versus changes in stable lists after separately removing each scan's median change](results/displacements.png)

## Run with uv

From this directory, use Python 3.12 and the dependencies in `uv.lock` on Linux or macOS. The output of a single run goes to `runs/` by default.

```bash
uv run --locked python -m nmr_tracks fit data/ETH/GB3_VT/30_unstable \
  --profile exponential --start 25 --hot 30 --protein GB3 \
  --folds 5 --h-drift-ppb 5.95 \
  --start-list data/ETH/GB3_VT/listy/25_stable_assigned.list \
  --hot-list data/ETH/GB3_VT/listy/30_stable_assigned.list
```

Omit both list options to discover peaks without labels. Omit `--folds` for one fit without cross-validation. A single-scan fit defaults to zero drift correction. The options `--h-range LOW HIGH`, `--min-height`, `--no-auto-phase` and `--out` control the window, detection threshold scale, phase correction and destination.

Use `--profile linear` for a programmed linear ramp or `--profile cycle` for one heating and cooling cycle. To use a measured temperature trace, replace `--profile ...` with `--temperatures temperatures.txt`. Provide one finite Celsius value per complex pair in file order. The values must be between `--start` and `--hot` and span at least 10% of that interval. Positions at the supplied bounds involve extrapolation if the trace never reaches them.

The following commands reproduce the entire batch, figures and checks. The first command replaces the tabular exports and viewer in `results/`. Use `--out` for an alternative batch directory. The figures command reads the complete ETH batch in `results/`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python -m nmr_tracks batch --workers 4
uv run --locked python -m nmr_tracks.figures
uv run --locked python -m pytest -q
```

The catalog defaults to [experiments.csv](experiments.csv) and `data/ETH`. Restricting the batch with `--protein PDZ` or `--protein GB3` writes to `runs/PDZ` or `runs/GB3` by default. Each experiment needs `test.ft1` and `acqu2s`. For a single file you can specify `--mode states` or `--mode echo` explicitly. The NMRPipe intermediate is already supplied with each experiment. Its generation from Bruker data is shown in each experiment's `master_script.com`. This reader expects the ETH processing conventions. A displayed real 2D spectrum has already combined increments and is unsuitable input to this reader.

The Python interface exposes the fit directly.

```python
from nmr_tracks import estimate, read_ft1

s = read_ft1("data/ETH/PDZ_VT/linear_25_to_37.7_N128_fast")
fit = estimate(s, "linear")
positions = fit.coordinates()   # [track, increment, (H, N)] in ppm
endpoints = fit.endpoints()     # [track, (H_start, N_start, H_hot, N_hot)]
nominal_c = 25 + 12.7 * fit.schedule.fraction
```

## How to read the files

Join files using `experiment` and `track`. Track numbers start at 1 within each scan. Increment numbers start at 0. Python array indices start at 0 on both axes. Empty cells indicate unavailable values.

| File | Contents |
|---|---|
| [peaks.csv](results/peaks.csv) | One row per fitted peak. Start and hot ppm, changes, ppm/°C, an optional name, stable-spectrum support, refit deviations and review flags. |
| [trajectories.csv.gz](results/trajectories.csv.gz) | One row per peak per increment. Native ¹H and ¹⁵N, a second proton reference frame, nominal temperature, evolution delay in seconds, repeatability and fitted height in noise units. Read with `gzip.open(path, "rt")`. |
| [increments.csv](results/increments.csv) | Schedule fraction, nominal temperature, refit variation and the common shift estimated from the proton envelopes. All-zero pairs have `measured=False` and are excluded from fitting and scoring. |
| [summary.csv](results/summary.csv) | One row per acquisition, including fit and prediction scores, processing corrections and endpoint errors. Filter on `control == False` for changing temperatures. |
| [validation.csv](results/validation.csv) | One row per reference label and target temperature. Signed errors are fitted minus reference. Change errors subtract the starting-position error. |
| [groups.csv](results/groups.csv) | Pooled comparison counts, median errors, correlations and means of per-scan prediction scores by protein and profile. |
| [repeatability.csv](results/repeatability.csv) | Median native displacement, unscaled median absolute deviation and full range across separately fitted scans of the same protein, temperature interval and starting assignment. All matches are retained, with an unflagged count. |

### Temperature and reference frames

The horizontal axis is the **acquisition increment**. The quantity `t1_s` is the evolution delay within a pulse sequence. The reader assumes successive pairs in file order lie on the regular indirect evolution grid used by the supplied processing scripts. Converting the increment index to elapsed laboratory time requires separate timing information. For the supplied scans no calibrated one-temperature-per-pair log was used. Start and hot temperatures are nominal settings taken from the experiment names and titles. A schedule fraction of 1 denotes the hottest point, which may occur well before the last increment.

Native ppm values include common reference drift. The batch also supplies `h_corrected_ppm`, corrected endpoints and corrected changes. It subtracts `0.00595 × (nominal_c − 25)` ppm from the native ¹H coordinate and leaves ¹⁵N unchanged. This reproduces the 0.075565 ppm difference for all 135 entries across the two supplied 37.7 °C corrected lists. Extending that offset linearly to other temperatures is an assumption. You can change the rate with `--h-drift-ppb`. Naming and scoring always use the native frame.

For a stable control, the fit allows linear change with increment at constant nominal temperature. The fields labelled `hot` then refer to the end of the acquisition and ppm/°C fields are empty. The duplicate GB3 directory `linear_25_37.8_128pts.fid` contains a byte-identical `test.ft1` to `linear_25_to_37.7_N128_slow.fid` and is counted once under the latter name.

### Assessing an individual track

Start with `fold_recovery`, `fold_rms_delta_h`, `fold_rms_delta_n` and `flags`. Small changes relative to the refit variation have uncertain direction. Shading in the viewer shows root mean square deviations from the full native fit for tracks recovered in at least two refits. This measures sensitivity to omitted data. It does not account for systematic calibration error, unresolved overlap or an incorrect temperature law.

| Flag | Interpretation |
|---|---|
| `ambiguous_assignment` | A second eligible name or track competes closely with the chosen pairing. |
| `inconsistent_folds` | Fewer than 80% of refits recovered this track within the endpoint gate. |
| `weak_signal` | Local projected residual scale exceeds 80% of the initial coherent peak height. |
| `width_limit` | A fitted proton half width is at a search bound. |
| `possible_n_alias` | A nitrogen endpoint reaches or exceeds the native indirect frequency band. |

The file keeps all candidates. Of the 1,025 matched changing-temperature pairs without flags, 1,002 passed both warm-endpoint checks. Among the 141 flagged matches, 112 passed. Stable peak support is an additional check that is available only when the corresponding control spectra were processed.

## Estimation and validation

1. Read the NMRPipe header and pair successive real and imaginary rows. With zero-based index `j`, States-TPPI uses `−(−1)^j (x + i y)` with a half dwell. Echo-AntiEcho uses `i (x + i y)` with zero delay. Tests reconstruct all 29 supplied conventional 2D transforms with relative array error below 0.000001, including the early half-dwell correction in the older PDZ scripts. The default proton window is 5.8–11.5 ppm.
2. Estimate the common displacement by cross-correlating proton magnitudes up to six measured rows apart and solving for a consistent sequence of shifts with robust weights.
3. For exponential heating, fit a delayed stretched exponential to the displacement, normalized to its peak. For a cycle, multiply the rise by a delayed cooling term. A custom linear ramp uses `g[j] = j / (n − 1)`. The exponential mode needs a measurable common movement. Supply measured temperatures if that assumption fails.
4. Balance the two Fourier halves of the proton traces and estimate a residual phase by concentrating the direct signal. Search over proton displacements and nitrogen frequency changes. Shift each proton trace along a trial path, remove the trial phase variation and find coherent maxima in the indirect Fourier sum. Refit overlapping candidates against the complex signal and search the residual twice for weak peaks.
5. For each nucleus and each peak, use `q[j] = q_start + g[j] × (q_hot − q_start)`. Nitrogen enters the complex phase as `φ + 2π t1[j] × Δν_N[j]`, with frequency relative to the carrier in Hz. Proton lines use a Gaussian–Lorentzian mixture with a dispersive term, varying width and a smooth amplitude envelope. Damped nonlinear least squares refines the peaks in turn, sharing line-shape information across strong peaks. The initial nitrogen frequency is weakly determined during rapid heating because early evolution delays are short. Regularization favors small nitrogen changes in that regime. The model assumes reversible shifts on cooling and a linear shift dependence on the temperature fraction. It cannot independently establish hysteresis or arbitrary temperature curvature.
6. Only after fitting, assign names from the starting list by one-to-one matching in a 0.035 ppm ¹H by 0.25 ppm ¹⁵N ellipse. Compare shared labels at subsequent temperatures without rematching. The native-frame references are GB3 `*_stable_assigned.list` and PDZ `PDZ2_vsav_ref_*stable2.list`. A missing label or a position outside either spectral window is logged separately. For instance, the supplied PDZ K38N-H entries near 171 ppm are outside the ¹⁵N band. No reference coordinates are substituted into a fit.
7. For independent support, find positive local maxima of a conventional transform of each stable acquisition above both eight noise units and 5% of its maximum. Match each endpoint once within a 0.030 ppm ¹H by 0.20 ppm ¹⁵N ellipse. These two support checks do not prove that the endpoints belong to the same physical peak.

### Predicting hidden increments

Five interleaved folds hide whole quadrature pairs, using a randomized assignment within blocks of five and seed 42. Each model re-estimates the heating curve when applicable, phase, peaks and line parameters using the remaining rows. The score is `1 − Σ|observed − predicted|² / Σ|observed|²` in the original complex signal coordinates over all omitted rows in the proton window. The same noise normalization from off-band data is used throughout. The three fits can detect different numbers of peaks.

Across the 19 changing-temperature scans, allowing both nuclei to move explained **95.96%** of held-out energy on average, versus **95.30%** with proton motion only and **85.19%** with fixed positions. The moving fit beat the stationary fit in every changing-temperature scan. The average improvement over fixed positions was 10.77 percentage points, compared with 0.38 points on the ten controls. The extra gain for ¹⁵N motion was only 0.25 points on average for exponential heating, versus 0.96 for linear ramps and 1.64 for cycles.

Each full-fit track is paired one-to-one with each refit using a four-coordinate distance. Divide the start and hot differences by 0.035 ppm for ¹H and 0.25 ppm for ¹⁵N, then require a combined Euclidean length of at most 1. RMS values use the recovered refits only. Inferred curves can vary across folds, so the per-increment RMS includes that variation.

![Prediction scores for both nuclei moving compared with fixed positions and with proton-only motion](results/validation.png)

## Local checkout

The original spectra are left under `data/ETH` and `data/GB1` and excluded from version control. In this workspace `.git` is mounted read-only. The Git repository lives in `.repo`. Use `git --git-dir=.repo status` and `git --git-dir=.repo log --oneline` from this directory. The local uv executable is also available at `/snap/astral-uv/current/bin/uv` if the Snap launcher is unavailable.

For an offline rerun in this workspace, the following settings keep the caches and temporary files local.

```bash
mkdir -p .cache/tmp
export PATH="/snap/astral-uv/current/bin:$PATH"
export UV_OFFLINE=1 UV_CACHE_DIR="$PWD/.cache/uv" TMPDIR="$PWD/.cache/tmp"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
```
