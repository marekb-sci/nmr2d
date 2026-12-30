# Training on synthetic spectra with the Colab CLI

The project-root `train.py` launches one network per run. It uses a private Colab CLI session and sends selected source modules from `nmr_learning/`, the Python launch instructions and, for calibrated runs, one numerical calibration file. Training examples are generated on the Colab device. Measured spectra, peak lists, existing model weights and local credentials are excluded from the package.

## Choose a scenario

Both networks now default to `--simulation calibrated`. The [simulation guide](simulation.md) gives the measured comparisons and assumptions. The two workers share one population model, direct acquisition kernels and noise process. No experimental arrays are embedded in the code. Each new job records the simulation choice in `metrics.json`.

The [generation guide](spectrum-generation.md#how-training-examples-differ) details the protocol probabilities, random errors and sampling rules that turn a complete scan into detector crops and temporal windows.

The default settings are in [nmr_learning/calibrations/v1.toml](../nmr_learning/calibrations/v1.toml). Use `--calibration PATH` with a complete snapshot to change them. This option is incompatible with `--simulation legacy`. The launcher validates the file before requesting compute. Both prepared and completed run directories retain `calibration.toml`, identical to `nmr_learning/calibrations/selected.toml` inside `source.zip`. The launcher checks the returned calibration ID, schema, SHA-256, algorithm revision, source digest and training policy in `metrics.json`. Keep `source.zip` and `run.py` alongside the data file to reproduce the training implementation and arguments.

Use `--simulation legacy` for the older stress distributions, including larger bends, more gaps, artificial neighbors and frequent transient gains. The original Colab sources at `5c74602` had different random draw ordering and temporal bend sampling. The [paired replay](retraining.md#synthetic-protocol) tests both versions separately. The published full-scan stress benchmark in `benchmarks/trajectories.py` is another independent generator. A change in synthetic validation loss across generators cannot establish a change in performance on measured data.

For an experiment mixing both generators, add `--legacy-fraction 0.5` to a calibrated job. This is a training setting. It leaves the numerical calibration file and the validation and test streams unchanged. The worker draws half the examples in **each optimizer batch** from the current legacy implementation and half from the calibrated generator, at the same acquisition length. Any fraction strictly between zero and one is allowed if the rounded number of legacy examples leaves both streams represented. The launcher checks the counts and the source hash of `nmr_learning/mixtures.py` in the returned `augmentation` record. Omit the option for an entirely calibrated stream. Mixed training supports the two apparent-height modes shared by both generators.

Both networks support the full cross of position and amplitude. These choices determine the **physical targets** for training, validation and synthetic testing.

| `--trajectory` | `--amplitude` | Simulated target |
| --- | --- | --- |
| `linear` | `constant` | A straight path in motion fraction with one line-center height |
| `linear` | `variable` | A straight path with varying height |
| `curved` | `constant` | A perturbed path with one line-center height |
| `curved` | `variable` | A perturbed path with varying height |
| Either | `intrinsic` | Fixed initial intrinsic signal with effective ¹⁵N attenuation, calibrated generator only |

The calibrated distributions include linear heating schedules, exponential rises, cycles and stationary controls. Stationary controls have no physical positional motion. The initial schedule and candidate position estimates are deliberately imperfect. Even a physically straight path may therefore require a nonlinear correction to the candidate. A constant amplitude fixes the apparent line-center height before receiver noise. Line width, noise, overlap and observation gaps still vary. Prediction accepts `constant` and `variable` only. Use `variable` when fitting the attenuated intrinsic control.

### Detector

In `nmr_learning/`, `Simulator` in `synthetic.py` delegates calibrated generation to `stream.py`. Each acquisition supplies up to eight 96-column patches with 64 or 128 pairs. All resonances contribute to the signal. Only centers on the target grid receive labels. A zero mean height marks a padding slot. The linear target interpolates between the initial and hottest positions in the true motion fraction $g$. Curved examples use the temperature-dependent paths with those same endpoints. The physical pixel size used in validation follows the instrument.

In `nmr_learning/network.py`, the detector sees projected features and predicts candidate locations, displacements, strength and detection scores. The objective combines a focal center loss with weighted smooth L1 regression. The detector provides initial positions for **both** prediction geometries.

For each trial threshold, [detector validation](../nmr_learning/metrics.py) converts starting locations to ppm with the instrument's pixel sizes and uses the [same initial assignment](method.md#pairing) as prediction. It then scores both endpoints of those fixed pairs. A hit requires both axes at both ends within 0.020 ppm for ¹H and 0.150 ppm for ¹⁵N. Validation still selects the checkpoint and threshold by F1. New detector metrics record `matching=start_only`. Older training reports used both endpoints to choose the pairs. Existing checkpoint weights, their saved cutoffs and the training loss are unchanged.

### Temporal network

In `nmr_learning/`, `SeriesSimulator` in `sequence_data.py` uses `windows.py` to estimate a coarse path for each peak and subtract imperfect fits to its neighbors. Up to 24 candidates share an acquisition. The worker interpolates a moving 17-sample window, demodulates by the candidate nitrogen frequency, masks missing observations and encodes the same 39 channels as inference. These online approximations need no frozen checkpoint. The separate `benchmarks/windows.py` audit runs the real detector and first fit, checks matches and optionally caches synthetic examples locally.

In the calibrated stream, the variable-height breakdown reports the realized direction of the last-quarter versus first-quarter median. Constant height is labeled flat. In the legacy stream these labels describe six sampled envelope families. Heating and cooling follow the same shift versus temperature function in the calibrated model. The legacy temporal generator includes explicit time harmonics for departures from this behavior.

In `nmr_learning/sequence.py`, the model regresses proton and nitrogen corrections and relative log height. A smooth L1 objective penalizes both errors and changes in error between increments. Validation selects the lowest combined mean of per-track RMS errors scaled by 0.020 ppm, 0.150 ppm and 0.50 relative height, respectively. It assesses a proposed track conditional on a candidate being present. It does not measure detection recall.

The detector and temporal networks can be trained independently. A temporal network trained on linear examples is useful for a sensitivity study. The strict linear predictor skips the temporal network because it constrains positions to the chord. To test a temporal checkpoint, use `--trajectory curved` at prediction time and specify `--trajectory-weights`.

## Feature and network size studies

In `nmr_learning/`, `features.py` builds the detector input using [phase-sensitive projections](method.md#detector-projections). For each of seven trial proton shifts the projection produces five complex values. The real and imaginary parts give 70 channels. Ten additional planes encode acquisition information. `--features` applies only to the detector and controls which channels are visible throughout training, validation and inference.

| Setting | Channels zeroed before the first convolution |
| --- | --- |
| `full` | None |
| `no-moments` | 28 signed motion moments |
| `no-chirps` | 28 projections probing opposite nitrogen motions |
| `no-metadata` | 10 acquisition planes |

All four variants compute the same projections and preserve the 80-channel input shape. The experiment measures what information those channels contribute. It does not measure faster execution from omitting the calculations. Metadata also influences the projection itself and the decoding of predicted coordinates.

Use `--width` to set the hidden channels per layer for the selected network. The study changes one network at a time. Both simulators have a dedicated random generator so that initializing a different number of weights preserves the batch stream for a given seed. At widths 32 and 64, respectively, the detector has 95,622 and 375,558 trainable parameters and the temporal network has 57,859 and 226,307. Newly exported weights store the width and, for the detector, the feature setting. The existing version 1 weights load with width 64 and the complete feature set.

From the project root, `uv run --locked python -m ablations prepare --out runs/architecture` packages seven matched jobs offline. See [training comparisons](ablations.md#prepare-the-training-comparisons) for the controls, seeds and evaluation procedure. Preparing a job provides no evidence about its accuracy.

## Prepare without a VM

From the repository root, prepare the eight combinations of the two fitting geometries and two apparent-height settings offline.

```bash
for network in detector temporal
do
  for shape in linear curved
  do
    for height in constant variable
    do
      uv run --locked python train.py --network "$network" \
        --trajectory "$shape" --amplitude "$height" --prepare-only \
        --out "runs/prepared/$network-$shape-$height"
    done
  done
done
```

Under each subdirectory of `runs/prepared/`, inspect `source.zip` for the packaged source and `run.py` for the worker arguments. Preparation neither allocates a runtime nor updates any weights. [Notebook 04](../notebooks/04_training_inputs.ipynb) samples the calibrated distributions, checks their physical labels and demonstrates the additional intrinsic control.

## Launch a training job

An authenticated Colab CLI with available compute is required. The commands below start real sessions and may consume compute units. Use the launcher from the repository root. Do not invoke the worker modules directly for local training.

```bash
uv run --locked python train.py --network detector --trajectory linear \
    --amplitude variable --gpu T4 --out runs/training/detector-linear-variable

uv run --locked python train.py --network temporal --trajectory curved \
    --amplitude variable --gpu T4 --out runs/training/temporal-curved-variable
```

| Default | Detector | Temporal |
| --- | ---: | ---: |
| Trajectory | linear | curved |
| Amplitude | variable | variable |
| Updates (`--steps`) | 8,000 | 8,000 |
| Batch size (`--batch-size`) | 32 | 96 |
| Training seed (`--seed`) | 15,021 | 29,451 |
| Validation and test seeds | seed + 1 and seed + 2 | seed + 1 and seed + 2 |
| Weights in the run directory | `detector.npz` | `trajectory.npz` |

Both workers use AdamW, alternate 64 and 128 pairs, clip gradient norms to 3 and use mixed precision on CUDA. A validation set with a fixed seed is reused across checkpoints. The synthetic test uses a separate seed after selecting the checkpoint. Choose a new directory for each run. Each successful run also records `history.csv`, `metrics.json`, `progress.log`, `results.zip` and `SHA256SUMS`. The metrics include the scenario, seeds, device, numerical library versions and selected validation step.

The launcher prints its session-specific stop command, prevents concurrent launches in the same directory, verifies the returned scenario and seeds, and attempts to stop the session on exit. If the launcher is forcibly interrupted, use the printed command to check cleanup. Available device choices are `T4`, `L4`, `A100` and `cpu` on Colab.

Use trained weights without moving them.

```bash
uv run --locked python predict.py runs/example/input/demo.ft1 \
    --weights runs/training/detector-linear-variable/detector.npz \
    --trajectory-weights runs/training/temporal-curved-variable/trajectory.npz \
    --trajectory curved --amplitude variable --profile linear --out runs/new-fit/raw
```

## Comparing training runs

The [calibrated retraining study](retraining.md) compares both generations of checkpoints on the same measurements, withheld quadrature pairs and synthetic inputs. It also swaps one network at a time. See [the replay commands](retraining.md#reproduce-the-comparison) to use or evaluate the new weights.

The results in [evaluation](evaluation.md) hold the original Colab checkpoints fixed across fitting conditions. Those checkpoints predate the new explicit scenario switches. Each trained for 8,000 updates on a Tesla T4 with PyTorch 2.14.1+cu130 and NumPy 2.4.6. The retained detector was the step-8,000 checkpoint with validation threshold 0.57. The temporal network was retained at step 7,500. Their digests appear in [the input manifest](results/inputs.csv). A new run with the same seed and updated simulator need not reproduce those arrays.

The [original comparison](evaluation.md) changes inference constraints. A full retraining study for every trajectory and amplitude combination would require additional matched runs. Keep a fixed benchmark, pair the layout seeds, repeat the training seeds and compare the resulting checkpoints against the same target lists. Record both the training distribution and the inference settings.
