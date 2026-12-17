# Learn peak endpoints from synthetic HSQC acquisitions

For **intermediate positions and varying heights**, start with [the temporal model](TRAJECTORIES.md). It uses the detector described here, followed by a second network trained to estimate the full trajectory. [Browse GB1](learning/gb1/index.html) or [browse GB3 and PDZ](learning/paths/index.html). The rest of this page covers the original endpoint model and its own benchmarks.

The network detects peaks and predicts both their cold and hot positions from one complex `test.ft1`. It can process a programmed linear ramp, standard heating, a heating and cooling cycle, or a supplied temperature trace. No peak count, assignment, or reference spectrum is required.

**[Inspect the refined trajectories](learning/refined/index.html)** · [Direct CNN predictions](learning/direct/index.html) · [Download the weights](learning/detector.npz) · [Training history](learning/history.csv) · [Synthetic test metrics](learning/metrics.json)

The included 375,558-parameter model trained on 256,000 synthetic patches on a Colab Tesla T4. All 8,000 updates and the synthetic evaluations took about three minutes on the VM. The selected checkpoint achieved **92.7% precision, 84.1% recall and 0.882 F1** for joint detection and endpoint localization on 1,024 held-out patches. The training code never accessed the protein spectra or peak lists.

![Direct and refined CNN positions overlaid on measured GB3 and PDZ examples, with stable list coordinates and temperature fractions](learning/refined/examples.png)

## Results on GB3 and PDZ

Each method processed the same 19 changing-temperature measurements and 10 stable controls. In the changing scans, an eligible warm endpoint must be within **0.020 ppm in ¹H and 0.150 ppm in ¹⁵N** of the stable list. A missed starting assignment counts as a miss. Median errors in the displacement use matched pairs only.

| Method | Warm hits / eligible | Intermediate hits / eligible | Median absolute Δ¹H / Δ¹⁵N error in ppm | Mean held-out signal energy explained |
|---|---:|---:|---:|---:|
| [Analytical search](results/groups.csv) | 1,114 / 1,238 | 1,699 / 1,913 | 0.00330 / 0.03067 | 95.96% |
| [CNN alone](learning/direct/groups.csv) | 1,110 / 1,238 | 1,678 / 1,913 | 0.00376 / 0.03672 | 84.55% |
| [CNN with refinement](learning/refined/groups.csv) | **1,143 / 1,238** | **1,756 / 1,913** | **0.00314 / 0.02948** | **95.90%** |

The refined run matched 555 of 590 GB3 and 588 of 648 PDZ warm endpoints. Its weakest measurement was the fast 64-pair PDZ linear ramp, with 57 of 81 hits. The 128-pair version reached 69 of 81. Of 1,197 paired assignments, 54 were outside tolerance. Another 41 eligible pairs lacked a starting match. The analytical model retained a small advantage in held-out signal reconstruction. The direct CNN's reconstruction uses approximate amplitudes and widths, so its energy score also reflects those assumptions.

* [Peaks](learning/refined/peaks.csv) and [trajectories](learning/refined/trajectories.csv.gz) contain **2,034 candidates and 206,016 positions** across changing scans, plus separate control rows. Of 835 unnamed candidates, 339 had a nearby maximum in both endpoint control spectra and appeared in at least four of five refits. These candidates still need review before assigning names.
* [Validation by scan](learning/refined/summary.csv) and [per-label comparisons](learning/refined/validation.csv) include exclusions and misses. The [displacement comparison](learning/refined/displacements.png) subtracts each scan's median change so a shared reference drift cannot account for the correlation alone.
* Try track 44, T49N-H, in `GB3/25_to_45_unstable_128_t1_points`. Its refined position goes from (7.02065, 103.33791) to (7.19743, 103.47272) ppm. It was recovered in all five refits. Toggle the dashed CNN prediction to inspect the larger refinement of the starting nitrogen coordinate.

### How much motion is credible?

In the GB3 **25 to 30 °C** scan, the refined model recovered 52 of 54 eligible warm positions. Two tracks illustrate why the displacement needs its own check. Track 32 (T49N-H) moved by (0.04756, 0.03549) ppm in (¹H, ¹⁵N), close to the (0.048, 0.035) ppm change between stable lists. Track 51 (A20N-H) ended within 0.0021 ppm of the listed ¹⁵N position, yet its estimated ¹⁵N change was 0.0615 ppm against 0.018 ppm in the lists. Most of the difference arose at the start. Both peaks appeared in every refit.

The ten stable controls were fitted as if motion were possible. Among 640 named tracks, the median absolute apparent change was 0.00092 ppm in ¹H and 0.00831 ppm in ¹⁵N. The 95th percentiles were 0.00368 and 0.06345 ppm. Six nitrogen changes exceeded 0.150 ppm even at constant temperature. Treat small shifts cautiously, especially in ¹⁵N. These control measurements describe the supplied samples and acquisition settings.

The [repeatability table](learning/refined/repeatability.csv) compares independent fits across heating protocols. For the 25 to 37.7 °C interval, 50 GB3 assignments and 66 PDZ assignments appeared in all five scans of their respective proteins. Among those assignments, the median of the per-assignment median absolute deviations in (¹H, ¹⁵N) was (0.00294, 0.01224) ppm for GB3 and (0.00210, 0.01832) ppm for PDZ.

## Extract trajectories

This workspace already has the CPU inference dependency. For a fresh checkout, install the locked base environment and PyTorch. The Colab launcher itself uses only the Python standard library.

```bash
uv sync --locked
uv pip install --torch-backend cpu 'torch==2.14.1'
```

Apply learned detection and refine the predicted trajectories on a single experimental spectrum with

```bash
uv run --locked python -m nmr_tracks fit data/ETH/GB3_VT/30_unstable \
  --profile exponential --start 25 --hot 30 --protein GB3 \
  --weights learning/detector.npz --out runs/gb3-neural
```

Open `runs/gb3-neural/index.html` to inspect a track against the measured proton signal. `peaks.csv` contains both endpoints, displacements, flags and a `neural_score` per detection. Use the score for ranking within a pass. Its calibration as a probability has not been established. The four `cnn_*` columns preserve the original network endpoints of each refined candidate in native ppm. `trajectories.csv.gz` gives one ¹H and ¹⁵N coordinate per peak and complex increment. [File definitions and reference frames](README.md#how-to-read-the-files) are shared with the analytical estimator.

* Add `--neural-only` to keep the CNN's predicted positions unchanged. The displayed amplitude then uses the predicted mean height and the common scan envelope. The signal reconstruction assumes a nominal line width.
* The default mode fits all CNN detections together on the complex signal, then applies the same CNN to the residual to detect additional peaks. The `detection_pass` column records their origin. All candidates come from the network. The optimizer can adjust positions, widths, phase and amplitudes or reject weak signals.
* The included model uses a score threshold of 0.57 on the first pass and 0.15 on the residual, where additional signal checks apply. Set `--score-threshold` between 0 and 1 to override both. The strength cutoff `--min-height` defaults to 0.7 during neural refinement and 1.3 during analytical search.
* Use `--profile linear`, `--profile cycle`, or replace the profile with `--temperatures temperatures.txt` for a measured trace in °C. Both the temperature trace and the FT1 rows must follow acquisition order.

The Python API has the same options.

```python
from nmr_tracks import estimate, read_ft1
from nmr_tracks.validation import validate_signal

spectrum = read_ft1("data/ETH/PDZ_VT/linear_25_to_37.7_N128_fast")
fit = estimate(spectrum, "linear", weights="learning/detector.npz")
tracks = fit.coordinates()   # [peak, increment, (1H, 15N)] in ppm
endpoints = fit.endpoints()  # [peak, (H_start, N_start, H_hot, N_hot)]
scores = [p.neural_score for p in fit.peaks]

# Optional five-fold check that repeats detection and fitting on masked data.
check = validate_signal(spectrum, fit, folds=5)
print(check.moving_score)
```

## Train on Colab

To repeat training in the project directory, use an authenticated Colab CLI and uv. Pick a fresh output directory if one already contains a completed job.

```bash
uv run --locked python train_colab.py --out runs/retrain
```

This starts a named **T4** session and can use Colab compute units. The launcher sends [five Python files](train_colab.py) and generates the spectra on the VM. Experimental measurements, references, and local dependencies stay on your machine. The VM uses its installed PyTorch, NumPy and SciPy. Leave the command running until download and shutdown finish.

| Local file under `--out` | Purpose |
|---|---|
| `detector.npz` | Best weights, normalization statistics, format version and detection threshold. Loaded without pickle. |
| `metrics.json` | Seeds, versions, device, selected step and independent test results by acquisition type and length. |
| `history.csv` | Optimization loss, learning rate, elapsed time, validation precision, recall and F1. |
| `progress.log` | Colab training output, updated while the job runs. |
| `source.zip`, `run.py` | Exact code and command used by the remote session. |
| `SHA256SUMS` | Content hashes for the uploaded code, launcher script and three downloaded outputs. |

The original job used the default `runs/neural/`. The checked-in copies in `learning/` match the [downloaded hashes](learning/SHA256SUMS). To use your own run, pass its `detector.npz` to `--weights`. For an inexpensive integration check, use `--steps 10 --batch-size 4 --out runs/smoke`. This small run only tests the pipeline. `--prepare-only` creates the source archive and remote script offline. `--gpu cpu` selects a slower Colab CPU, and `--gpu L4` or `--gpu A100` requests a different GPU if available.

The launcher calls `colab stop` after success or a training or download error. If your terminal is forcibly closed, use the manual cleanup command printed at launch. It contains the session name and the path to the isolated Colab session configuration. Keep the session configuration private.

## What is learned

![Known positions of two synthetic peaks that overlap in the proton dimension during linear heating, exponential heating and a thermal cycle](learning/synthetic.png)

The two highlighted peaks cross in ¹H while remaining separated in ¹⁵N. In the cycle, the hottest point occurs near the middle of the acquisition. This example shows the known paths in a simulated spectrum. Recreate it with `uv run --locked python -m nmr_learning.figure`.

[The simulator](nmr_learning/synthetic.py) builds complex indirect-time traces from moving, overlapping pseudo-Voigt lines. For a peak at normalized temperature `g[j]`, the direct line center is `x₀ + g[j] Δx` pixels. Its indirect phase is `φ + 2π (j + delay) (f₀ + g[j] Δf) / n` radians, with frequencies in native bins. The phase at an increment reflects that increment's evolution delay and temperature. The two axes can move in either direction.

Training alternates 64 and 128 quadrature pairs, with zero and half-dwell conventions. Each patch has a random number of peaks, nearby pairs, off-band signals, varying widths, relaxation, phase errors and complex noise. It includes empty patches, stationary controls, missing increments and imperfect estimates of the heating curve. The signal is generated with additional proton columns on both sides, then cropped after shifting. The model sees only the complex measurements, sample mask, estimated heating fraction, approximate common shift, indirect delay and frequency calibration. The simulated peak list supplies the targets.

[The detector](nmr_learning/network.py) evaluates seven trial proton motions around the common shift. It projects each onto a phase-sensitive Fourier grid with two points per native nitrogen bin, retaining the real and imaginary parts of five temporal weightings. A residual CNN processes these projections and acquisition metadata. Each grid point predicts a center score, two subpixel offsets, two displacements and a log height. A focal loss handles the many empty cells. Smooth L1 losses train the regression outputs near true centers. Local maxima above threshold give a variable number of trajectories.

The reference point of a track is chosen near the well-observed part of each axis. Nitrogen gets greater weight at larger evolution delays. Decoding converts both offsets and both displacements back to cold and hot coordinates. At inference, the common heating fraction and rough displacement are estimated from proton magnitudes. A supplied temperature trace replaces the estimated fraction.

### Signal refinement

[The joint fit](nmr_tracks/estimator.py) starts from all CNN predictions. It renders a complex signal for every line, subtracts the other lines and updates one peak at a time. This allows overlapping peaks to separate before applying a strength threshold. The second pass uses the same calibration and schedule and masks all unobserved pairs again. Its amplitude cutoff scales up with the brightest signal to limit false detections near strong peaks. The final fit rejects peaks whose integrated strength is below seven times the projected local residual scale, with a noise floor of one.

The refinement settings were checked on separate synthetic full scans with additional low-amplitude cases. We also inspected the real spectra and masked signal scores during development. The comparisons on these two proteins describe performance on the supplied data. Generalization to another protein or acquisition protocol remains untested.

## Evaluate

The default job makes **256,000 training patches** over 8,000 AdamW updates. A fixed set of 256 validation patches selects both the checkpoint and the score threshold by one-to-one endpoint F1. The selected model is reloaded and tested on 1,024 further synthetic patches. The three random streams use seeds 15021, 15022 and 15023 by default. Hardware and library versions can affect exact reproducibility. A hit requires both endpoints to agree within 0.020 ppm in ¹H and 0.150 ppm in ¹⁵N, with 0.00782 ppm per synthetic proton pixel. Extra detections count against precision, missed peaks against recall.

![Validation precision, recall and F1 during training and test F1 by temperature profile](learning/training.png)

Validation selected the final checkpoint. On the independent patch test, the median absolute displacement errors among the 3,201 simultaneous hits were 0.00157 ppm in ¹H and 0.02109 ppm in ¹⁵N. The weakest profile was exponential heating at 0.803 F1, compared with 0.951 for linear ramps.

Run a second benchmark on **complete, independently simulated spectra**, then compare both modes on the experimental catalog with

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
uv run --locked python -m nmr_learning.benchmark --weights learning/detector.npz
uv run --locked python -m nmr_learning.benchmark --weights learning/detector.npz --study-gaps
uv run --locked python -m nmr_learning.heating --weights learning/detector.npz
uv run --locked python -m nmr_learning.heating --summary runs/heating.csv
uv run --locked python -m nmr_tracks batch --weights learning/detector.npz \
  --neural-only --folds 5 --out runs/cnn-direct
uv run --locked python -m nmr_tracks batch --weights learning/detector.npz \
  --folds 5 --out runs/cnn-refined
uv run --locked python -m pytest -q
```

Regenerate the supplied figures with `uv run --locked python -m nmr_learning.report --experimental`. The two experimental plots use the supplied ETH batch and the checked-in refined tables. To plot a new training history alone, use `uv run --locked python -m nmr_learning.report runs/retrain`.

[The full-scan benchmark](nmr_learning/benchmark.py) uses a separate NumPy simulator with true Voigt profiles, calibration errors, peak crossings and weak signals. It hides the actual schedule from the estimator. Each of 18 cases runs with zero and half a dwell of initial delay, giving 36 scans with 936 distinct trajectories observed twice. In `runs/benchmark.csv` a detection must track the same truth within both tolerances at **every increment**. Compare the direct CNN, the refined CNN and the analytical estimator on identical input scans. Omit `--weights` to run the analytical baseline alone.

| [Full-scan results](learning/benchmark.csv) | Predicted | Complete hits / true | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Analytical search | 1,858 | 1,785 / 1,872 | 96.1% | 95.4% | 0.957 |
| CNN alone | 2,271 | 1,792 / 1,872 | 78.9% | 95.7% | 0.865 |
| CNN with refinement | 1,872 | 1,842 / 1,872 | 98.4% | 98.4% | 0.984 |

The [gap study](learning/gaps.csv) reruns the same weak signals with all pairs present, random gaps, or every eleventh pair missing. Random and periodic masks remove equal counts. Direct CNN F1 fell from 0.959 with complete signals to 0.922 with random gaps and 0.725 with periodic gaps. In the periodic case the CNN proposed 1,081 tracks for 672 true peaks. Joint fitting and residual checks reduced that count to 673 and raised F1 to 0.974. Use refinement when increments are missing.

In the experimental batch, only the starting list is used for naming after inference. The warm list is used for scoring. `groups.csv` counts eligible warm endpoints, including missed assignments, and reports matched displacement errors. Incomplete assignments prevent measuring full detection precision on the real samples. With folds enabled, the moving model reruns inference on masked inputs. The stationary and ¹H-only comparisons use the existing analytical models. There is no network retraining during validation.

### Heating speed and early nitrogen motion

The [heating study](learning/heating.csv) uses the frozen CNN with refinement on ten new, crowded 128-pair spectra of 76 peaks each. The same peaks and noise draws recur under a linear ramp and three stretched exponentials. The rise time in pairs measures the interval from heating onset to about 63% of the temperature change. The study also repeats each condition with both displacements reduced to 40%. These motion scales describe simulated shifts in ppm and have no fixed conversion to degrees.

For exponential heating, each acquisition is fitted twice, first estimating the temperature curve from the signal and then supplying the true curve. The linear ramp uses the programmed curve. To inspect the 140 saved fits without rerunning inference, use `uv run --locked python -m nmr_learning.heating --summary learning/heating.csv`.

The hot F1 score checks only the last position. Whole-track F1 requires a one-to-one match at every increment. Both pool the ten scans per condition. For motion errors, matching uses only the hot end, retaining tracks with poor starting estimates. The reported error is the median across scans of the median absolute displacement error per scan.

| Full motion scale, 760 true peaks per row | Hot F1 | Whole-track F1 | Δ¹H error (ppm) | Δ¹⁵N error (ppm) |
|---|---:|---:|---:|---:|
| Linear ramp | 0.997 | 0.997 | 0.00014 | 0.00182 |
| 30-pair rise, inferred | 0.998 | 0.997 | 0.00040 | 0.00576 |
| 11-pair rise, inferred | 0.997 | 0.993 | 0.00098 | 0.01818 |
| 4-pair rise, inferred | 0.996 | 0.849 | 0.00134 | 0.05359 |
| 4-pair rise, supplied | 0.995 | 0.865 | 0.00031 | 0.04857 |

During the fastest rise, **the final position can be accurate even when the path is uncertain**. Providing the true curve improved the proton displacement estimate substantially. The nitrogen estimate still depends on a few early measurements with short evolution delays. At 40% motion and a four-pair rise, inferred whole-track F1 was 0.966, yet the typical nitrogen displacement error of 0.03754 ppm approached the typical true change of 0.04605 ppm. A fixed tolerance can conceal errors in small changes.

The fit checks how strongly the initial nitrogen position affects the measured phase. It uses stronger regularization when the norm of `t1 × (1 − g)` on observed pairs falls below half the value for a linear ramp. This rule applies equally to inferred and supplied curves. It was introduced after inspecting the supplied-curve comparison in this study. The same 140 fits were then rerun, so these results characterize sensitivity during development.

### Limits

The simulator is tailored to the provided ETH processing conventions, sweep widths, noise normalization and sampling densities. The training ranges reflect those acquisition scales. Assess transfer before using a different experiment type. The model assumes an approximately linear, reversible shift response to the temperature fraction. Early ¹⁵N motion can be poorly constrained when the sample heats rapidly. Peaks unresolved in both dimensions may collapse to one detection. Strong overlap, low signal, aliasing and a wrong temperature curve can affect the whole inferred path. The stable controls, independent reference lists and withheld-increment scores address different parts of this uncertainty.
