# Peak positions and heights during an HSQC acquisition

**[GB1 viewer](learning/gb1/index.html)** · **[GB3 and PDZ viewer](learning/paths/index.html)** · [Synthetic benchmark](learning/temporal/summary.csv) · [Temporal weights](learning/temporal/trajectory.npz)

[Shift plots for all 40 spectra](learning/shifts/index.html) · [PDF](learning/shifts/shifts.pdf) · [Correlation and error tables](learning/shifts/summary.csv)

[Keypoint maps for all 40 spectra](learning/keypoints/index.html) · [PDF](learning/keypoints/keypoints.pdf) · [Predictions above 0.5](learning/keypoints/predictions.csv)

Select a peak and move the increment slider. The solid curves give its estimated ¹H position, ¹⁵N position and apparent height for every complex indirect increment. Click any trace to move to that increment. The dotted position curves show the straight path through the same endpoints at the nominal temperature. The dashed overlays show the temporal network’s proposals before the final curve fit.

Use **Download track CSV** to save one peak from the offline viewer. For full precision and all peaks together, use the compressed tables for [GB1](learning/gb1/trajectories.csv.gz) and [GB3 and PDZ](learning/paths/trajectories.csv.gz). Each experiment has its own track numbers. An assignment can link scans when a starting list is available.

![Measured-data estimates for exponential and linear heating and a heating and cooling cycle](learning/paths/examples.png)

## One-file CPU prediction

Copy `dist/predict.pyz` to the machine where the spectra are stored. It contains the trained weights, inference code, results guide and viewer template. On Linux, with `uv` installed and the file executable, run the following from the directory containing the copied program and inputs. The first run may download Python 3.12, NumPy, SciPy, Matplotlib and CPU PyTorch. The spectra are processed locally.

```bash
./predict.pyz scan.ft1
./predict.pyz scan.ft1 start.list hot.list --reconstruct
```

In the project root, the equivalent commands are `uv run --locked python dist/predict.pyz scan.ft1` or `uv run --locked python predict.py scan.ft1` with the [CPU dependencies](#run-a-fit) installed. Rebuild the portable file with `uv run --locked python -m nmr_tracks.bundle`. The builder reads `learning/detector.npz` and `learning/temporal/trajectory.npz`. No Colab session or training is needed for prediction.

### Input and interpretation

* Supply one real, direct-frequency ¹H axis with alternating real and imaginary ¹⁵N time rows in an untransposed 2D NMRPipe FT1. Keep the original complex pairs in acquisition order. The default proton band is 5.8–11.5 ppm. Use `--h-range LOW HIGH` for another band.
* The program compares the three indirect phase conventions using the positive absorptive lines. It estimates the common motion from the proton envelopes. For known settings, override these choices with `--mode states`, `--mode echo` or `--mode rance-kay` and `--profile linear`, `--profile exponential` or `--profile cycle`. A linear common profile still allows each peak to curve independently.
* The FT1 header supplies the frequency axes. Exact copies of the supplied GB1 files are recognized by SHA-256 using `nmr_tracks/gb1.sha256`. These use the [audited GB1 carriers](#gb1-on-the-second-spectrometer). Use `--header-carriers` to keep their original labels or `--carriers H N` to specify both in ppm for any scan.
* Omit both lists or give them in start, hot order. Use whitespace-separated Sparky columns `Assignment w1 w2` with **w1 = ¹⁵N, w2 = ¹H**, both in ppm. The two lists should use the same labels and frequency frame as the data. A common in-window label can name one fitted trajectory within a start/hot RMS distance of four FT2 pixels. Lists are used only after fitting. Unmatched peaks keep a track number. For a heating and cooling cycle, use the list at the hottest point as the second input.
* The default `--confidence 0.5` retains detector scores strictly above 0.5. Every retained trajectory is a fitted curve. Its `bend_rms_hz` is the RMS perpendicular distance to the best straight line in the two-dimensional ¹H–¹⁵N plane in Hz. A peak can change speed along a straight path and have zero geometric bend. Use `--min-bend-hz 1` for an example filter, or sort by **Largest bends first**. There is no universal significance threshold. Check overlap, low apparent height and missing rows before interpreting a bend.

### Outputs and reconstruction

The [recipient's guide](docs/README.md) in `docs/README.md` defines every column of the CPU predictor and handoff tables. Both commands include the guide and a `keypoints.png` preview showing all fitted paths over the measured contours in ppm. With both lists, the scan folder also contains `shifts.png` with separate ¹⁵N and ¹H displacements, MAE and Pearson r, and `references.csv` with a row for each named reference, including missed and excluded labels. The trajectory table retains **all** predictions passing the confidence and bend filters.

By default the two examples write to `scan_trajectories/` and `scan_reconstructed/` beside the input. Use `--out DIRECTORY` to choose another destination. Both contain an offline `index.html` with a time slider, **Peak detail** zoom and per-track CSV export. The file `trajectories.csv` contains one row per retained track per increment, including the ¹H and ¹⁵N coordinates in ppm and apparent height in noise units. Heights can decay, rise or recover.

The zero-based `increment` is the acquisition index. `t1_s` is the indirect evolution delay in seconds. The common `fraction` runs from the start to the inferred hot point and decreases during cooling. It is a relative motion coordinate, with a linear fallback for weak motion and stable controls. Absolute temperatures and laboratory clock times require separate calibration. All-zero pairs have `measured=False` and their positions and heights are interpolated by the model.

With `--reconstruct`, the same confidence and bend filters apply to all of the following files in the output directory.

| File | Contents |
|---|---|
| `reconstructed.ft2` | Fitted acquisition with moving peaks, changing heights, fitted line shapes and phase. The fit is transformed back to the original signal scale before the indirect transform. |
| `keypoints/tNNN.ft2` | Simulated static HSQC at a selected increment. Positions, proton widths and apparent heights are frozen. The lines are absorptive with residual phase and skew removed. |
| `keypoints/tNNN.list` | Sparky positions for **every** increment. The peak note includes a persistent track number. |
| `frames.csv` | Index of all increments, measured flags, hot point and paths to the corresponding lists and available FT2 snapshots. |

Both kinds of FT2 are model reconstructions. The original ¹H grid is retained with zero signal outside the fit window. The ¹⁵N transform uses a cosine window, half first point and zero filling to at least 1,024 rows. The window sets the indirect line shape of a static snapshot. Snapshot peak heights already contain any attenuation at that increment. Overlapping lines can displace a local maximum from an individual peak's reported center.

Automatic snapshots include the start, acquisition quarters, hot point, end and the nearest increments to 25%, 50% and 75% of each leg of the common motion. Use `--frames 0,11,127` for specific zero-based indices or `--frames all` for every increment. Either option enables reconstruction. A 2,048 × 1,024 FT2 is about 8 MiB. Choose a fresh `--out` when changing the frame set to keep previous files separate.

For example, in `results/reconstructed/GB3/GB3_unstable_25_to_37.7/keypoints/`, the files `t011.ft2` and `t011.list` describe the same moment. With the [Sparky conversion utility](https://www.cgl.ucsf.edu/home/sparky/manual/files.html), run `pipe2ucsf t011.ft2 t011.ucsf` in that directory. Open `t011.ucsf` and use [Read Peaks (`rp`)](https://www.cgl.ucsf.edu/home/sparky/manual/extensions.html) to load `t011.list`. The nitrogen atom comes first in the exported assignment. Unassigned and unrecognized labels use `?-?`. Whenever conversion changes an input label the original appears in the note and is retained in the CSV.

### Versioned delivery for all three proteins

From the project directory, `uv run --locked python -m nmr_tracks.predict_batch --handoff` runs the full catalog with reconstruction, writes the comparison report and creates a timestamped directory and ZIP in `results/`. Use `--out DIRECTORY` to select another parent directory. The UTC timestamp is assigned at the start of the run. The two existing batches are left intact. The optional Pandoc executable adds a browser-formatted `README.html` at the top level, using the same guide as the Markdown copies. The ZIP contains one folder with relative links and all result files. It omits the original acquisitions and source code.

### Reproduce the two runs

Run the following from the project root with the CPU dependencies and supplied data present. The first two commands use the full-width acquisition for each unique scan in `gb1.csv` and `experiments.csv` and supply reference pairs when available.

```bash
uv run --locked python -m nmr_tracks.predict_batch
uv run --locked python -m nmr_tracks.predict_batch --reconstruct
uv run --locked python -m nmr_tracks.reconstruction_report
```

In `results/curves/` and `results/reconstructed/`, open `index.html` for the combined viewer, `summary.csv` for per-scan counts or `trajectories.csv.gz` for all positions. The subdirectories `GB1/`, `GB3/` and `PDZ/` contain the individual scan folders. Use `experiment` and `track` together to identify a trajectory across the combined table.

The reconstruction summary includes `fitted_energy`, the fraction of measured complex signal energy explained by retained peaks inside the fit window. The field `ft2_r` is Pearson's correlation of measured and fitted intensities in that window after the same indirect transform. Both are in-sample fit checks. Neither measures intermediate position accuracy. See the [controlled checks](#controlled-checks-on-gb1) for tests with known intermediate values.

The optional third command reads the supplied processed FT2s and the exported spectra and peak lists. In `results/reconstructed/`, `comparison.pdf` shows each acquisition next to its reconstruction. The corresponding `comparison.csv` records the source files and `reference_r`, Pearson's r against the supplied processed plane in the fit window. Some originals use different first-point or half-dwell processing, so this value can differ from `ft2_r`. The detail panel selects the largest bend among assigned peaks in the brighter half by median height. It shows an example of the model's output. A large bend in a stable control can reflect overlap or estimation error.

## Run a fit

The supplied weights are ready to use. On a fresh checkout, install the locked Python environment and CPU PyTorch once.

```bash
uv sync --locked
uv pip install --torch-backend cpu 'torch==2.14.1'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
```

Fit one acquisition without a reference spectrum or peak list. The example uses GB1’s common frequency labels, explained [below](#gb1-on-the-second-spectrometer).

```bash
uv run --locked python -m nmr_tracks fit \
  data/GB1/GB1_2026Aug29/gNhsqc_30stC_unstable.fid \
  --protein GB1 --carriers 4.773 117.897 --start 25 --hot 30 --profile exponential \
  --weights learning/detector.npz --trajectory-weights learning/temporal/trajectory.npz \
  --folds 5 --out runs/gb1-30
```

Open `runs/gb1-30/index.html` in a browser. To name tracks after fitting, pass `--start-list`. Add `--hot-list` for comparison. Single fits default to zero validation folds. Use `--profile linear`, `--profile exponential` or `--profile cycle` as appropriate. If the temperature is recorded, replace the profile with `--temperatures temperatures.txt`, containing one value in °C per quadrature pair in acquisition order, including any gaps.

Reproduce the two experimental batches. The default batch covers the original ETH catalog and `--protein GB1` selects the second instrument.

```bash
uv run --locked python -m nmr_tracks batch --workers 4 --folds 5 \
  --weights learning/detector.npz --trajectory-weights learning/temporal/trajectory.npz \
  --out runs/paths
uv run --locked python -m nmr_tracks batch --protein GB1 --workers 4 --folds 5 \
  --weights learning/detector.npz --trajectory-weights learning/temporal/trajectory.npz \
  --out runs/gb1
uv run --locked python -m nmr_tracks.gb1 --out runs/gb1/acquisitions.csv
uv run --locked python -m nmr_learning.gb1_checks --workers 4 --out runs/gb1
uv run --locked python -m nmr_tracks.trajectory_figures --eth runs/paths --gb1 runs/gb1
```

| Model options | Positions and heights |
|---|---|
| `--weights detector.npz --trajectory-weights trajectory.npz` | Both networks and a joint fit to the complex observations. Used for the supplied curves. |
| Both weights with `--neural-only` | Detector followed directly by the temporal network. No nonlinear optimization. |
| `--weights detector.npz --flexible` | Detector with independent smooth curves initialized from the coarse fit. |
| `--flexible` | Analytical search and independent curves. Runs without PyTorch. |
| `--weights detector.npz` | [Original endpoint model](LEARNING.md) with positions linear in temperature fraction. |

### Python API

```python
from nmr_tracks import estimate, read_ft1
from nmr_tracks.experiments import GB1_CARRIERS
from nmr_tracks.validation import validate_signal

s = read_ft1(
    "data/GB1/GB1_2026Aug29/gNhsqc_30stC_unstable.fid",
    carriers=GB1_CARRIERS,
)
fit = estimate(
    s, "exponential",
    weights="learning/detector.npz",
    trajectory_weights="learning/temporal/trajectory.npz",
)
ppm = fit.coordinates()       # [track, increment, (H, N)]
height = fit.heights()        # [track, increment]
proposal = fit.network_traces()  # [track, increment, (H, N, height)]
hot = ppm[:, fit.hot_index]
end = ppm[:, -1]
check = validate_signal(s, fit, folds=5)
```

Array indices start at zero. Track 1 in the CSV is `ppm[0]`. For a known temperature history pass `fraction=(degrees_c - start_c) / (hot_c - start_c)` to `estimate`. Use `fit.at_fraction(0.5)` for the first heating crossing, interpolated between adjacent fitted samples. Use the full arrays for cooling, repeated temperatures and plateaus.

## What the model estimates

The input is an untransposed NMRPipe `test.ft1` with real proton columns and alternating indirect quadrature rows. A final real 2D spectrum has already combined those rows. The reader accounts for the pulse sequence’s phase convention and delay, and estimates a receiver-noise scale. An all-zero pair is treated as unmeasured.

1. The [detector](nmr_learning/network.py) finds approximate starting and hot coordinates in a calibrated scan. The [schedule](nmr_tracks/temperature.py) is inferred from common proton motion for ordinary heating and cycles. Linear or supplied profiles use the specified fraction. An initial fit resolves nearby lines and estimates their widths, phase and scale.
2. The [temporal CNN](nmr_learning/sequence.py) reads a moving window of 17 proton samples per increment, demodulated at the approximate ¹⁵N frequency. It also receives the temperature fraction, timing, signal scale and observation mask. Nine dilated convolutional blocks predict a proton offset, nitrogen offset and log relative height at every increment. In the refined mode, other fitted peaks are subtracted before this step.
3. The [curve fit](nmr_tracks/curves.py) adjusts all overlapping contributions in turn against the complex signal. The position of each peak is the coarse path plus two independent cubic spline corrections. More knots cover rapid changes in temperature. Height has its own nonnegative spline coefficients in acquisition order. It may decline, increase, remain flat or recover. Neither positions nor heights have to retrace their heating values during cooling.
4. The detector checks the residual for additional peaks. The first score threshold is 0.52. A nearby-neighbour pass before curve fitting uses at least 0.80, and a final residual pass uses 0.15 plus signal strength checks. These are passes 1, 2 and 3 in `peaks.csv`. The curve thresholds were developed on simulations and inspected on the real scans. `--score-threshold` overrides the first and final thresholds and preserves the 0.80 minimum for neighbours.

At increment $j$, a peak contributes a height times a direct line shape, rotated by its indirect phase. In the model the phase is $2\pi t_{1,j}\,\nu_N [N_j-N_\mathrm{carrier}] + \phi$, with $t_1$ in seconds, observation frequency in MHz and shifts in ppm. Small $t_1$ gives little leverage on ¹⁵N. In particular, a zero-delay first pair cannot determine its own nitrogen frequency. The fit uses nearby increments, smoothness and the learned proposal to constrain this part of the curve. A weak, fading or unresolved peak may have several plausible paths.

The reported height is a **line-center amplitude in receiver-noise units**. It includes indirect relaxation, line-shape effects and any real intensity change. A decrease alone cannot establish loss of concentration. Unknown temperatures and common referencing drift can also look like peak motion. The `t1_s` column is the evolution delay within a pulse sequence. Elapsed laboratory time depends on the scan schedule.

### Research and validation tables

The following tables belong to the research fits under `learning/`. Use `docs/README.md` for the CPU predictor and timestamped results under `results/`.

| File | Interpretation |
|---|---|
| `trajectories.csv.gz` | One row per track and increment. `h_ppm`, `n_ppm`, `height_noise_units` are the final estimates. `network_h_ppm`, `network_n_ppm`, `network_height` retain the learned proposal for each refined track. `measured=False` marks predictions inside gaps. |
| `peaks.csv` | Start, hot and final positions, height extrema, departures from a straight path, assignment, detector score and review flags. On a cycle, hot and end refer to different samples. |
| `increments.csv` | Acquisition order, observation mask, indirect delay, estimated schedule and nominal temperature. |
| `validation.csv` | One row per reference comparison, including unmatched, missing and out-of-window entries. |
| `summary.csv`, `groups.csv`, `curve_checks.csv` | Scan and group totals, signal tests, median path and height diagnostics and full-trajectory checks on controls. |
| `repeatability.csv` | Comparisons across repeated temperature intervals. GB1 has no repeated heating interval. |

The ETH batch includes additional proton columns corrected by 5.95 ppb/°C relative to 25 °C. All validation uses the uncorrected analysis frame. The GB1 batch applies no such drift correction. The full CSV uses seconds for `t1_s`. The selected-track export uses the viewer’s display precision and milliseconds for `t1_ms`.

Five-fold validation hides whole pairs and repeats calibration, schedule estimation, detection and fitting. Existing gaps never serve as zero-valued test observations. Each signal score is one minus squared prediction error divided by observed signal energy, in the original receiver frame. Group scores give equal weight to scans. The ¹H-only and stationary comparisons use the analytical search and can vary peak heights. The fold RMS columns compare matched refits with the full fit. Check `fold_recovery` as well. The bands measure sensitivity to omitted data and exclude systematic errors.

## GB1 on the second spectrometer

The [GB1 catalog](gb1.csv) uses the full-width files in `data/GB1/GB1_2026Aug29`. Each raw FID is byte-identical to its counterpart one directory above. Only one copy enters the evaluation. The [acquisition audit](learning/gb1/acquisitions.csv) checks the `procpar` records in acquisition order. They alternate stable targets at 25, 30, 35, 40, 45 and 50 °C with five heating scans. The **nominal starting temperature** for each ramp is the preceding stable target. An exponential profile is estimated from that ramp. The sample may already have warmed by the first pair.

* The supplied `fid.com` uses Varian Rance-Kay processing. The 64 complex pairs have zero initial delay and a 2100 Hz indirect sweep. The direct FT has 2048 columns at about 0.00978 ppm per pixel. The code uses their native spacing. The indirect transform reproduces all 11 supplied full-width FT2 files with relative L2 error below 1.4 × 10⁻⁷. The 30 °C control uses a first-point weight of 0.7 and the others use 0.5.
* Transmitter frequencies and offsets are constant in `procpar`. Processing changed the carrier labels on some scans. For comparison with the six full-width stable spectra and their `listy_pikow/*.list` files, the GB1 batch uses their common 4.773 ppm ¹H and 117.897 ppm ¹⁵N labels. The resulting shifts of both axes are +0.048 ppm for the 30 and 35 °C heating files and +0.143 ppm for the others. No fitted or reference peaks determine those offsets. Single fits via `python -m nmr_tracks fit` retain header labels unless `--carriers` is supplied. The portable predictor recognizes the supplied GB1 acquisitions by their file contents.
* The curated lists contain 56, 56, 56, 56, 54 and 49 assignments. The top-level text lists use a different reference frame. The alternative set retaining disappearing peaks is excluded. Rows marked `missing_target` preserve the unknown outcomes. No zero heights are imputed from missing assignments.

![Three GB1 assignments in five successive heating scans with stable-list positions and fold variation](learning/gb1/examples.png)

The [GB1 curves](learning/gb1/curve_checks.csv) show median late-to-early height ratios of 0.68–0.75 in the heating scans and 0.77–0.87 in controls. Each track’s ratio uses the last and first tenths of the acquisition. These descriptive medians use named tracks without review flags. Height variation is expected even in a stable sample.

## Experimental evaluation

Each inference uses one scan. Reference lists and independent stable planes enter after fitting. A one-to-one match to the starting list names tracks within an elliptical gate of 0.035 ppm in ¹H and 0.25 ppm in ¹⁵N. Agreement requires both absolute errors to be at most **0.020 ppm in ¹H and 0.150 ppm in ¹⁵N**. Missing detections count against agreement. Labels absent at either temperature or outside the analysis window are itemized separately.

| Protein | Heating or cycle scans | Candidate tracks | Warm agreement | Intermediate agreement | Mean held-out energy | Stable controls within tolerance throughout |
|---|---:|---:|---:|---:|---:|---:|
| [GB1](learning/gb1/groups.csv) | 5 | 328 | 255 / 271 | No interior list | 96.56% | 313 / 327 |
| [GB3](learning/paths/groups.csv) | 11 | 1,084 | 555 / 590 | 953 / 1,022 | 98.67% | 314 / 322 |
| [PDZ](learning/paths/groups.csv) | 8 | 998 | 591 / 648 | 815 / 891 | 93.70% | 318 / 324 |
| All | 24 | 2,410 | 1,401 / 1,509 | 1,768 / 1,913 | 96.57% | 945 / 973 |

The final column uses 16 separate stable controls. Each control was allowed to move under a linear schedule at constant nominal temperature. A success requires an eligible assignment to stay close to the same listed position at **every** increment. See the [GB1 checks](learning/gb1/curve_checks.csv) and [GB3 and PDZ checks](learning/paths/curve_checks.csv).

The intermediate checks compare the fitted path with a separate stable scan at the same nominal temperature on the ascending branch. These are proxies for positions during a changing measurement. The timing of an inferred temperature crossing may differ from the actual crossing. The GB1 scans span adjacent lists, so only their endpoints have independent references. On GB1 the ¹H-only model explained 96.47% of held-out energy, close to the two-axis score. For the [GB1 endpoints](learning/gb1/validation.csv), median absolute errors among assigned eligible peaks were 0.00158 ppm in ¹H and 0.01313 ppm in ¹⁵N at the hot end.

### Keypoint maps for every spectrum

Open `learning/keypoints/index.html` for the [interactive gallery](learning/keypoints/index.html). Select a peak in any panel and zoom to inspect it across all three. Switch to **Fitted paths** for the estimated intermediate positions or **Axes in ppm** for chemical shifts. The **Shift correlations** link opens the corresponding experiment and matching mode in `learning/shifts/index.html`.

![Reference and predicted keypoints over measured GB3 contours at 25–37.7 °C](learning/keypoints/GB3/GB3_unstable_25_to_37.7.png)

The gray contours in all three panels come from the same measured acquisition. The left panel shows stable-list references (GT), the middle shows fitted predictions, and the right overlays both. Green and purple denote matched references and predictions. Black and red denote their unmatched counterparts. The open circle marks the start. The square marks the end of heating, or the end of acquisition for a stable control. The static lines connect endpoint pairs. On a cycle, the plotted interval ends at the hottest increment.

The maps display positive contours from the conventional indirect transform. The first contour uses the largest of 4.4 estimated noise units, 2.75% of the maximum and the 96.5th percentile of the amide window. Five further levels increase by a factor of 1.85. The proton crop expands to include all endpoints and stays fixed between matching modes. Both coordinates run from 0 to 255 for display, with high ¹H ppm at the left and high ¹⁵N ppm at the bottom. The matching calculation uses the full processed pixel spacings described below.

The following files are in `learning/keypoints/`.

| File | Contents |
|---|---|
| [keypoints.pdf](learning/keypoints/keypoints.pdf) | Confidence strictly above 0.5 with one-to-one matching of both endpoints. Individual PNGs are in `GB1/`, `GB3/` and `PDZ/`. |
| [start_only.pdf](learning/keypoints/start_only.pdf) | Original assignments from the starting list, with all scores. PNGs are under `start_only/`. |
| [predictions.csv](learning/keypoints/predictions.csv) | One row per retained prediction. Includes 3,935 tracks across all scans, including those without a GT match. |
| [trajectories.csv.gz](learning/keypoints/trajectories.csv.gz) | All 362,752 increments for the retained tracks with calibrated positions, apparent height and measurement mask. Includes cooling after the hot increment. |
| [keypoints.csv](learning/keypoints/keypoints.csv) | Both matching modes. Includes reference and prediction endpoints in ppm and display coordinates. |
| [summary.csv](learning/keypoints/summary.csv) | Per-scan counts, matching mode, threshold, crop bounds, PDF page and PNG location. |

Use `experiment` and `track` together to identify a prediction. In the filtered exports `assignment` comes from matching both endpoints and `start_assignment` preserves the original label. They can differ. The original fit flags pertain to the initial assignments. A blank assignment indicates an unmatched prediction.

The default confidence cutoff of 0.5 filters already fitted tracks by `neural_score`. The two plotting commands recompute matches from those tracks. They leave the detector’s internal search passes and the original evaluation unchanged. From the project root, run

```bash
uv run --locked python -m nmr_tracks.keypoint_plots --confidence 0.5
uv run --locked python -m nmr_tracks.shift_plots --confidence 0.5
```

For another cutoff, use the same `--confidence` value for both commands. Use sibling outputs such as `--out runs/comparison/keypoints` and `--out runs/comparison/shifts` to preserve the existing reports and the links between them.

### Shift plots for every spectrum

The [interactive gallery](learning/shifts/index.html) shows each matched peak on two equal-scale plots. Click an orange point or select its assignment to see both nuclei. The dashed line marks perfect agreement. All shift and keypoint PDFs share the same order. GB1 occupies pages 1–11, GB3 pages 12–22 and 31–36, and PDZ pages 23–30 and 37–40.

![GB3 reference and fitted frequency changes from 25 to 37.7 °C](learning/shifts/GB3/GB3_unstable_25_to_37.7.png)

The x-axis uses the change between stable reference lists (GT). The y-axis uses the corresponding change in the fitted trajectory. Each shift is the hot position minus the starting position in ppm, multiplied by the acquisition’s observation frequency in MHz. Both axes keep the original analysis frame and sign. Cycles use the heating leg. The 16 stable controls compare the first and last increments against the same list. Their GT shifts are all zero, so Pearson’s r is undefined and the CSV field is blank.

* **[Confidence above 0.5 and both endpoints](learning/shifts/shifts.pdf)** uses the saved detector score (`neural_score`) strictly above 0.5 and the final fitted positions. A one-to-one assignment maximizes the number of matches with an RMS distance of at most four pixels and then minimizes total RMS distance. The RMS is $\sqrt{(d_{start}^2+d_{hot}^2)/2}$ where each distance is Euclidean on the full processed 2,048 × 1,024 ¹H × ¹⁵N grid. Using the hot position to select pairs can favor smaller errors.
* **[Start-only assignments](learning/shifts/start_only.pdf)** keeps all saved detector scores and the original start-list assignments from `validation.csv`. This comparison tests the subsequent displacement without using the hot coordinates to choose pairs.

The reported MAE and signed Pearson r use exactly the points in each panel. Eligible GT requires both labels inside the spectral window. The plots separate missing labels and out-of-window entries from unmatched eligible peaks. The experimental lists are incomplete, so an unmatched prediction may still be a real peak.

| Changing-temperature scans | Matched pairs after filtering | Median ¹⁵N r | Median ¹H r | Matched pairs from starts | Median ¹⁵N r | Median ¹H r |
|---|---:|---:|---:|---:|---:|---:|
| GB1 (5) | 257 | 0.711 | 0.960 | 263 | 0.512 | 0.954 |
| GB3 (11) | 565 | 0.885 | 0.977 | 577 | 0.883 | 0.938 |
| PDZ (8) | 603 | 0.896 | 0.984 | 625 | 0.862 | 0.977 |
| All (24) | 1,425 | 0.828 | 0.978 | 1,465 | 0.776 | 0.951 |

These are medians of per-scan coefficients. The [summary](learning/shifts/summary.csv) links each scan and matching mode to its PNG and PDF page. The [point table](learning/shifts/matches.csv) records the assignment used in each plot, the track number, the original start assignment, detector score, RMS distance and the four shifts in Hz.

Rebuild with `uv run --locked python -m nmr_tracks.shift_plots`. The command reads the fitted tables in `learning/gb1` and `learning/paths` and obtains the axis scales from each FT1 header. To use the [saved frequency calibration](learning/shifts/axes.csv) without raw spectra, run

```bash
uv run --locked python -m nmr_tracks.shift_plots --axes learning/shifts/axes.csv --out runs/shifts
```

### How much each step adds

The [five-method comparison](learning/temporal/transfer_groups.csv) includes per-protein and combined results. The [scan rows](learning/temporal/transfer.csv) use identical five-fold partitions. All columns below summarize the 24 changing-temperature acquisitions, with GB1 warm agreement also broken out separately.

| Method | Warm hits / 1,509 | Intermediate hits / 1,913 | Held-out energy | GB1 warm hits / 271 |
|---|---:|---:|---:|---:|
| Analytical search and flexible fit | 1,251 | 1,575 | 95.93% | 240 |
| Detector and endpoint fit | 1,400 | 1,756 | 96.03% | 257 |
| Detector and flexible fit | 1,399 | 1,766 | 96.57% | 255 |
| Both networks directly | 1,365 | 1,672 | 84.03% | 254 |
| Both networks and signal fit | 1,401 | 1,768 | 96.57% | 255 |

Most of the gain in experimental signal prediction comes from fitting flexible curves. Adding the temporal network to that fit improved two intermediate comparisons and about 0.01 percentage points of held-out energy on average. Its benefit is clearer on simulated curved paths with known truth. Direct network reconstruction assumes a nominal line shape and phase, which limits its signal score.

On GB1, the full model explained 96.56% of held-out signal energy and the endpoint model explained 96.55%. The endpoint model recovered two more warm references. Choose the full fit when the intermediate coordinates or varying heights are of interest. Both models found similar endpoints in this dataset.

All learned weights came from synthetic examples. We inspected experimental spectra, reference comparisons and fold diagnostics while developing the refinement, including close neighbours on GB1. The experimental scores therefore describe performance on the available scans after development.

### Controlled checks on GB1

The five real ramps lack independent interior lists and amplitude standards. Two [additional checks](nmr_learning/gb1_checks.py) reuse the measured data with known changes. They are separate from the 40 real acquisitions above.

**[Stepped temperature](learning/gb1/stepped_controls.csv)**. Each composite uses three to six consecutive stable temperatures, with 64 increments divided as evenly as possible among them. Pair $j$ comes from the same delay $j$ of the corresponding noise-scaled stable scan. This preserves both quadratures and the spectral overlap. The estimator receives the known step schedule. Only after fitting do we assign names from the initial list and check the same tracks against each interior list. A hit requires both coordinates within tolerance at every increment of that plateau.

Across 10 composites and 20 interior plateaus, the full fit passed **1,053 of 1,112** eligible comparisons and the endpoint fit passed 1,049. The same six spectra supply both the composite rows and the reference lists. The count includes repeated uses of the same peaks. These results test motion under known temperature steps and cannot resolve the actual thermal history of a continuous ramp.

**[Amplitude dip and recovery](learning/gb1/gain_recovery.csv)**. For each of the five heating scans we multiplied both quadratures, including noise, by $1 - 0.5\sin^2(\pi j / 63)$ after the initial noise scaling. The multiplier starts and ends at one and falls to about one half midway. Each method refits the modified scan without access to the multiplier or the original fit. We compare tracks named independently from the same starting list. A track passes if both positions stay within tolerance of the original fit throughout and its height RMS error is at most 10% of the mean expected height. The expected height is the original fitted height multiplied by the known gain.

The full model passed **259 of 266** originally named tracks, including any lost matches in the denominator. The endpoint fit passed 258 of 267. Median relative height RMS across the five scan medians was 0.75% for the full model and 0.46% for the endpoint fit. Both models can follow a shared gain change. The synthetic benchmark below tests distinct amplitude histories for individual overlapping peaks.

## Train on synthetic data with Colab

The two jobs are independent. Both use the Colab CLI and default to a T4, which may consume compute units. The launcher sends only the required Python sources. All generated signals, peak labels, optimizer state and gradient updates stay on the Colab runtime. It downloads NumPy weights, history and metrics and requests shutdown in a cleanup step. Choose a new output directory for each run.

```bash
colab sessions
uv run --locked python train_colab.py --out runs/new-detector
uv run --locked python train_colab.py --trajectories --out runs/new-temporal
```

The [detector training](LEARNING.md) used 256,000 synthetic patches. The [temporal simulator](nmr_learning/sequence_data.py) generates 64- and 128-pair acquisitions around approximate tracks with imperfect positions, width, phase, scale and temperature estimates. Neighbours, receiver noise, scattered omissions and contiguous gaps are randomized. Motion includes terms in both acquisition time and temperature. The six height families are decay, growth, flat, recovery, transient gain and a mixture. The loss covers positions, log height and their first differences, including at omitted increments.

The delivered 226,307-parameter temporal model trained for 8,000 updates with 96 examples per batch on a Colab T4, totaling **768,000 synthetic time series**. Separate seeds 29451, 29452 and 29453 generated training, validation and test examples. Validation loss selected step 7,500. On 4,096 test tracks with approximate locations supplied, 90.94% met the position tolerances at every increment. Median per-track RMS errors were 0.00094 ppm in ¹H, 0.01588 ppm in ¹⁵N and 5.71% of mean height. This conditional test assumes a detection. The full-spectrum experiment below also counts false and missing tracks.

[Training history](learning/temporal/history.csv) · [Test scores by profile and height](learning/temporal/metrics.json) · [Downloaded hashes](learning/temporal/SHA256SUMS) · [Training source hashes](learning/temporal/SOURCES.sha256)

## Full-spectrum benchmark

The [independent simulator](nmr_learning/trajectory_benchmark.py) makes noisy Voigt mixtures from scratch. It withholds the number, positions, true temperature fraction and heights of the peaks from inference. Twenty-four underlying layouts cover three heating profiles, two scan lengths, isolated and crowded cases and two random draws. Each layout is evaluated with curved and straight paths, full and incomplete observations, and zero and half-dwell delays. The 192 scans are paired variants. The same 24 layouts contribute to each condition.

A full-path hit requires a single one-to-one match satisfying both position tolerances throughout acquisition. F1 pools all candidates and true peaks. The final column further requires height RMS error at most 10% of the true track’s mean height. Its denominator includes missed tracks.

| Curved paths, 96 scans | Hits / true | Predicted | Whole-path F1 | Hits also meeting height criterion |
|---|---:|---:|---:|---:|
| Endpoint model | 1,926 / 3,120 | 4,614 | 0.498 | 679 / 3,120 |
| Detector and flexible fit | 2,681 / 3,120 | 3,342 | 0.830 | 2,383 / 3,120 |
| Both networks directly | 2,555 / 3,120 | 2,930 | 0.845 | 2,041 / 3,120 |
| Both networks and signal fit | 2,753 / 3,120 | 3,330 | 0.854 | 2,451 / 3,120 |

For paired errors, a broader one-to-one RMS gate matches each method to truth. All four must localize the same underlying peak. The comparison retains 2,725 of 3,120 curved track instances. Within a scan we take median per-track RMS error, then the median across scans. Intermediate position errors exclude the first, last and hottest samples. Relative height error covers all increments.

| Curved paths | Interior ¹H RMS, ppm | Interior ¹⁵N RMS, ppm | Relative height RMS |
|---|---:|---:|---:|
| Endpoint model | 0.00537 | 0.03813 | 14.65% |
| Detector and flexible fit | 0.00053 | 0.01334 | 1.71% |
| Both networks directly | 0.00066 | 0.01307 | 3.88% |
| Both networks and signal fit | 0.00052 | 0.01245 | 1.65% |

On the 96 straight-path controls, whole-path F1 was 0.978 for the full model and 0.957 for the endpoint model. Exponential heating was the hardest of the three curved cases at 0.802 F1. The [full summary](learning/temporal/summary.csv) separates profile, gaps, crowding, delay and scan length. Per-scan errors by height family are in the [benchmark rows](learning/temporal/benchmark.csv).

![Known simulated shifts and amplitudes compared with the endpoint and temporal estimates, including gaps](learning/temporal/examples.png)

The figure shows the brightest common detection in three height classes on the first isolated, gapped 128-pair cycle with half-dwell delay. Differences near the beginning of the nitrogen trace illustrate the weak early phase constraint.

### Reproduce the comparisons

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
uv run --locked python -m nmr_learning.trajectory_benchmark --workers 4 \
  --out runs/curves/benchmark.csv
uv run --locked python -m nmr_learning.transfer --workers 4 --out runs/curves
uv run --locked python -m pytest -q
```

To rebuild the checked-in synthetic example and summary from the included benchmark, run `uv run --locked python -m nmr_learning.trajectory_report`. It reads `learning/temporal/` by default. To use a different run, supply `--folder` with that run’s `trajectory.npz` and `benchmark.csv`, and `--weights` for the detector.
