# Reproducing the HSQC follow-up experiments

The [study](improvement.md) explains the development comparisons. The [data dictionary](results/README.md#repeated-training-robustness-and-fit-settings) defines the results. Run the commands below from the repository root with the project's locked environment. The measured tests require the local spectra, lists and catalogues described in the [evaluation guide](evaluation.md). New run directories must be empty. Choose new output names in a working copy that already contains results.

## Recreate training settings

The numerical variants are generated from the immutable `nmr_learning/calibrations/v1.toml`. Each variant is parsed and compared with that starting snapshot, and the script fails on unexpected differences.

```bash
uv run --locked python -m benchmarks.robustness.calibration
```

The `arguments` column of `docs/results/improvement/recipes/training.csv` gives the arguments to `uv run --locked python train.py` for each experiment and network. The calibrated `v1` commands are also in the [original comparison](retraining.md#reproduce-the-comparison). A detector and a temporal network are separate jobs. In the following example `--prepare-only` builds the source archive, launcher and numerical snapshot locally.

```bash
uv run --locked python train.py --network detector --gpu T4 \
  --simulation calibrated --calibration runs/improvement/calibrations/gap33.toml \
  --legacy-fraction 0.5 --amplitude variable --steps 8000 --width 64 \
  --trajectory linear --batch-size 32 --seed 15021 --features full \
  --out runs/improvement/training/mix50/detector --prepare-only
```

To train, omit `--prepare-only`. The wrapper starts a Colab CLI session, uploads only the worker modules and settings, streams progress, downloads the selected weights and metrics and requests termination. This uses Colab compute units. The [training guide](training.md) covers setup. No measured file, reference list or historical checkpoint is used for training.

The two original `hsqc-v1` jobs and the `gap33` and `gap67` detector jobs used worker code from commit `f9fbeaf`. Commit `d4750b2` added optional mixed training. Later runs use those updated workers. The saved source archives identify the actual worker files. Each archived `run.py` records the exact remote command. Floating-point GPU training can vary even at the same seed. Reuse the saved checkpoints for an exact comparison.

## Assemble the detector

The `arguments` column of `docs/results/improvement/recipes/averages.csv` gives the arguments to `uv run --locked python -m benchmarks.robustness.blend`. For example, with the original detector installed in `learning/` and the calibrated detector in `runs/training/hsqc-v1/detector/`, build the equal average as follows.

```bash
uv run --locked python -m benchmarks.robustness.blend detector \
  learning/detector.npz runs/training/hsqc-v1/detector/detector.npz \
  --shares 0.5 0.5 --out runs/improvement/blends/balanced/detector
```

The result contains the independent hidden channels of both models and averages their output logits. It loads like a single width-128 detector. The selected temporal network is still a separate checkpoint.

## Run the paired comparisons

In `docs/results/improvement/recipes/methods.csv`, one row identifies the exact fit arguments for each name. The `tasks` field lists completed runs. The benchmark stores all fitted candidates and evaluates several reporting cutoffs on the same fit. A suffix such as `:score30` belongs only in **reporting** commands. It selects a score strictly above 0.30. With no suffix the cutoff is 0.50.

This Bash example runs one split and one simulation study for two configurations. Use a fresh `--root` for reruns, especially if a software version has changed. The readers verify both the settings and the recorded hashes of completed results.

```bash
root=runs/replay
fit=(--detector runs/improvement/blends/balanced/detector/detector.npz
     --temporal learning/temporal/trajectory.npz
     --threshold 0.46 --residual-threshold 0.15
     --departure-ppm 0.002 0.0075 --adaptive-departure --line-correction 0.06)

uv run --locked python -m benchmarks.robustness.run \
  --root "$root" --name previous --split development --workers 8
uv run --locked python -m benchmarks.robustness.run \
  --root "$root" --name balanced46-d --split development --workers 8 "${fit[@]}"
uv run --locked python -m benchmarks.robustness.simulate \
  --root "$root" --name previous --study screen --workers 8
uv run --locked python -m benchmarks.robustness.simulate \
  --root "$root" --name balanced46-d --study screen --workers 8 "${fit[@]}"
uv run --locked python -m benchmarks.robustness.report \
  --root "$root" previous balanced46-d:score30 --split development \
  --study screen --details --out "$root/summary"
```

- In `benchmarks/robustness/run.py`, run `--split check` separately. Use `--split both` only in the reporting tools. This joins disjoint scans after verifying the settings.
- For `benchmarks/robustness/simulate.py`, use `--study screen` or `--study stress` for development. Confirmation uses `confirm`, `voigt` and the separate `anchored` test. Each report can include multiple `--study` options if all methods have the same studies.
- For resampling, replace `benchmarks.robustness.report` with `benchmarks.robustness.resample`, remove `--details` and choose a new output directory. Resampling keeps the two predictions on each test case together.
- For raw masking, replace `benchmarks.robustness.run` with `benchmarks.robustness.raw_masks` in both measured commands. Then run `benchmarks.robustness.raw_report` with the same names, root and split, a new output directory and no `--study` or `--details`. Add `--pattern block` or `--pattern interleaved` to the raw commands for a single pattern.
- For known GB1 gains and stepped controls, use `uv run --locked python -m benchmarks.gb1_checks --curved-variable`. Pass the detector as `--weights`, the temporal network as `--trajectory-weights`, the initial cutoff as `--score-threshold` and the reporting cutoff as `--confidence`. Use the other fit options unchanged and supply a new `--out` directory.

## Audit the artifacts

After restoring the working directories and the weights, rebuild the inventories in a fresh output directory.

```bash
uv run --locked python -m benchmarks.robustness.recipes --out runs/replay/recipes
uv run --locked python -m benchmarks.robustness.jobs \
  --out runs/replay/recipes/training.csv
```

The recipe inventory verifies the hashes of completed evaluations, identifies the checkpoints by digest and checks that the reconstructed options reproduce every fit setting. The training inventory checks the calibration, worker, checkpoint, validation step and final history step. The archived source zip and launcher record what ran on each GPU. The separate `benchmarks/robustness/portable.py` check runs the packaged application without lists in an isolated Python interpreter and compares every exported trajectory row with a saved measured fit.
