# Reproducing the HSQC follow-up experiments

Use revision `3c641d2` to reproduce the original scoring and portable builds in this report. Current code fixes simulated identities at the first increment. Use a new run directory for [the new evaluation](initial-assignments.md) so the two matching rules stay separate.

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

The local stdout monitor for `block25-c` disconnected at update 1,600. The same Colab process continued to update its checkpoint and exited successfully. We retrieved `results.zip` from that session, used the normal archive validation and checked the 16 validation records through update 8,000. The first three F1 values matched the local log. The selected checkpoint came from update 7,500. In `runs/improvement/training/block25-c/detector/` the full history is in `history.csv`. The partial `progress.log` is retained as recorded.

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

The early ramp experiment recorded a source digest for `benchmarks/robustness/ramps.py` that differed from the committed version. To check for any numerical change, we repeated both runs using the committed source and a fresh root in `runs/improvement/ramp-replay/`. For `previous-ramp` and `mix40-ramp`, all 42 full-scan files and both withheld tables matched byte for byte. The two tables contain 210 independent refits and five reporting policies per refit. Only these two development methods enabled `--refine-ramp`. All confirmation runs used the nominal protocol.

## Reproduce the fixed comparison

Use `docs/results/improvement/frozen.csv` to select the detector, temporal network and fit arguments. Its `final_above` column gives the strict final score cutoff. Populate the runs first using the preceding commands. The following Bash example selects the same rows for the reserved and pooled reports. Each simulated panel is shared by the two reports. Count it once.

```bash
methods=(previous v1 balance-d previous46-h:score30 balanced46-d:score30
         recreated-fit:score30 pdz46-d:score30 mix50-d balanced46-d:score40)
for split in check both
do
  uv run --locked python -m benchmarks.robustness.report "${methods[@]}" \
    --split "$split" --study confirm --study voigt --details \
    --out "runs/replay/$split"
  uv run --locked python -m benchmarks.robustness.resample \
    balanced46-d:score30 recreated-fit:score30 pdz46-d:score30 \
    --split "$split" --study confirm --study voigt \
    --out "runs/replay/$split-sampling"
done
uv run --locked python -m benchmarks.retraining_figure --follow-up \
  --tables runs/replay/both --out runs/replay/scan-changes.png
```

After running both raw masking patterns on both splits and the `anchored` simulation for the same methods, use the `methods` array above for the sensitivity checks. Only the combined raw table needs to store individual fold energies. The `check` and `both` rows use the same fold results for the 19 reserved scans.

```bash
uv run --locked python -m benchmarks.robustness.raw_report "${methods[@]}" \
  --split check --out runs/replay/raw-check
uv run --locked python -m benchmarks.robustness.raw_report "${methods[@]}" \
  --split both --details --out runs/replay/raw-both
uv run --locked python -m benchmarks.robustness.report "${methods[@]}" \
  --split check --study anchored --out runs/replay/conditioned
uv run --locked python -m benchmarks.robustness.resample balanced46-d:score30 \
  --split check --study anchored --out runs/replay/conditioned-sampling
uv run --locked python -m benchmarks.robustness.resample balanced46-d:score30 \
  --split check --draws 100000 --study confirm --study voigt --study anchored \
  --out runs/replay/draws-check
uv run --locked python -m benchmarks.robustness.resample balanced46-d:score30 \
  --split both --draws 100000 --out runs/replay/draws-both
```

For the plot alone, pass `--tables docs/results/improvement/both`. It uses just the published comparison tables, acquisition metadata and split definitions.

Run `uv run --locked python -m benchmarks.robustness.explore` from the repository root to regenerate the interactive comparison at `docs/results/improvement/comparison.html`. It reads the published tables, works offline and needs no measured spectra or model files.

The direct comparisons keep either the revised fit or the detector average fixed. Recompute the paired differences for each comparison. In particular, a difference of two medians can give a misleading answer about the typical change on the same scan. Include the three fresh simulation studies once, alongside the reserved results. The final command compares displacement errors on one common set of assignments across the four settings.

```bash
for split in check both
do
  studies=()
  if [[ "$split" == check ]]
  then
    studies=(--study confirm --study voigt --study anchored)
  fi
  uv run --locked python -m benchmarks.robustness.resample \
    balanced46-d:score30 --baseline previous46-h:score30 --split "$split" \
    "${studies[@]}" --out "runs/replay/detector-$split"
  uv run --locked python -m benchmarks.robustness.resample \
    balanced46-d:score30 --baseline balance-d --split "$split" \
    "${studies[@]}" --out "runs/replay/inference-$split"
  uv run --locked python -m benchmarks.robustness.raw_report \
    balanced46-d:score30 --baseline previous46-h:score30 --split "$split" \
    --out "runs/replay/raw-detector-$split"
  uv run --locked python -m benchmarks.robustness.raw_report \
    balanced46-d:score30 --baseline balance-d --split "$split" \
    --out "runs/replay/raw-inference-$split"
done
uv run --locked python -m benchmarks.robustness.common \
  previous balance-d previous46-h:score30 balanced46-d:score30 \
  --split check --split both --out runs/replay/common
```

For GB1, run one perturbation test per fit in the frozen file, using the primary cutoff for `balanced46-d`. For example, the following command recreates the candidate rows.

```bash
uv run --locked python -m benchmarks.gb1_checks \
  --curved-variable --out runs/replay/perturb/balanced46-d --workers 4 \
  --weights runs/improvement/blends/balanced/detector/detector.npz \
  --trajectory-weights learning/temporal/trajectory.npz \
  --score-threshold 0.46 --residual-threshold 0.15 \
  --departure-ppm 0.002 0.0075 --adaptive-departure \
  --line-correction 0.06 --confidence 0.30
```

The tables in `docs/results/improvement/gb1/` concatenate `stepped_controls.csv` and `gain_recovery.csv` separately, adding the method name. The `inputs.json` in each run records source FT1s, reference lists, both checkpoint hashes, confidence and overrides. The original pair reproduced all 20 plateau rows and five gain rows in the previous curved, variable-height comparison.

## Reproduce the development repeats

The mask comparison keeps the historical temporal network and uses the same three seeds for both distributions. The PDZ comparison runs both inference settings on each detector. These commands assume that the development tasks listed in `docs/results/improvement/recipes/methods.csv` have finished.

```bash
masks=(previous scatter25 scatter25-b scatter25-c block25 block25-b block25-c)
pdz=(pdz-weight pdz-weight-b pdz-weight-c
     pdz46-d:score30 pdz46-b:score30 pdz46-c:score30)
uv run --locked python -m benchmarks.robustness.report "${masks[@]}" "${pdz[@]}" \
  --study screen --study stress --out runs/replay/repeated
uv run --locked python -m benchmarks.robustness.raw_report "${masks[@]}" \
  --pattern block --out runs/replay/repeated-blocks
uv run --locked python -m benchmarks.robustness.report \
  previous pdz46-d:score30 pdz46-b:score30 pdz46-c:score30 \
  pdz3-fit:score30 balanced46-d:score30 --positions-only --study stress \
  --out runs/replay/pdz-average
```

The three-detector PDZ check asks about two named errors on complete development acquisitions and precision on simulated curved paths. For `pdz3-fit` use `--task observed` on measured data and `--study stress` for simulations. `--positions-only` excludes the measured masked-signal analysis for **all** methods in that comparison. Without the option, reporting requires all five masked refits for every acquisition.

## Rebuild and verify the portable predictor

The command below creates a separate zipapp with the averaged detector, the archived temporal network and the primary inference settings. It requires the two detector checkpoints used in the average, the original temporal network and the project source tree. No calibration file is needed at prediction time.

```bash
uv run --locked python -m nmr_viewer.bundle \
  --out dist/predict-hsqc-robust.pyz \
  --weights runs/improvement/blends/balanced/detector/detector.npz \
  --trajectory-weights learning/temporal/trajectory.npz \
  --score-threshold 0.46 --residual-threshold 0.15 \
  --departure-ppm 0.002 0.0075 --adaptive-departure \
  --line-correction 0.06 --confidence 0.30

uv run --locked python -m benchmarks.robustness.portable \
  --app dist/predict-hsqc-robust.pyz --name balanced46-d \
  --split both --workers 4 --out runs/replay/portable

uv run --locked python -m nmr_viewer.bundle \
  --out dist/predict-hsqc-fit.pyz \
  --weights learning/detector.npz \
  --trajectory-weights learning/temporal/trajectory.npz \
  --score-threshold 0.46 --residual-threshold 0.15 \
  --departure-ppm 0.002 0.0075 --adaptive-departure \
  --line-correction 0.06 --confidence 0.30

uv run --locked python -m benchmarks.robustness.portable \
  --app dist/predict-hsqc-fit.pyz --name previous46-h \
  --split both --workers 2 --out runs/replay/portable-fit

uv run --locked python -m benchmarks.robustness.portable \
  --app dist/predict-hsqc-robust.pyz --name balance-d --standard-fit \
  --split both --workers 10 --out runs/replay/portable-average
uv run --locked python -m benchmarks.robustness.portable \
  --app dist/predict-hsqc-fit.pyz --name previous --standard-fit \
  --split both --workers 7 --out runs/replay/portable-original
```

The replay checks the embedded checkpoints and inference settings, then calls the zipapp from an isolated interpreter on each FT1. It compares all exported track IDs, increments, positions and heights to the corresponding saved fit. If the automatic profile differs from the catalog profile, the table lists both and the export check uses an explicit profile. Supply `--standard-fit` when running the zipapp to retain the averaged detector and restore the usual fitting and retention settings.

## Measure CPU cost on the same inputs

The timing check reads `docs/results/improvement/recipes/methods.csv`, validates the completed fits under `runs/improvement/` and reruns the four settings used in the detector and inference comparison. Each worker reads the FT1 once, then times the four fits in sequence using process CPU seconds. The timed function includes encoding and writing the complete, unfiltered fit to a temporary file. It excludes initial FT1 reading, verification, naming, portable-app startup and viewer rendering. Each temporary file must match its original SHA-256.

```bash
uv run --locked python -m benchmarks.robustness.runtime \
  --workers 10 --out runs/replay/runtime
uv run --locked python -m benchmarks.robustness.runtime \
  --workers 10 --reverse --out runs/replay/runtime-reverse
```

Every method occupies each order position on ten scans. The second pass reverses the order within each acquisition. The model reader can reuse loaded weights in each worker. For a method and scan, average the two CPU times. Compute the ratio of these averages per scan before taking a median across scans. This controls for scan size and reduces sensitivity to which model ran first. CPU times depend on the machine, other workloads and library versions.
