# Separate HSQC calibration from the simulation algorithms

**Implemented.** [nmr_learning/calibrations/v1.toml](../../nmr_learning/calibrations/v1.toml) contains the numerical settings. [nmr_learning/calibration.py](../../nmr_learning/calibration.py) loads and validates the file. The full-spectrum generator, reference conditioning, detector and temporal training streams all use the selected snapshot. The [generation guide](../spectrum-generation.md) explains the equations, sampling distributions and sources for the numbers.

The [calibrated retraining study](../retraining.md) compares the first pair of networks trained with this snapshot against the original checkpoints. The regression checks below test whether extracting the numbers changed any generated examples. Those are two separate comparisons.

The practical test is whether we could update a number after measuring another control using the same method. If so, it belongs in calibration. If we change how a measurement produces a signal, that is an algorithm change. A different choice of examples to show a network is a training decision.

## Why separate them?

Revision `4ba19a9` introduced both experimental calibration and new simulation methods. Revision `61cd31b` added matching to a separate stationary FT1 and changed the PDZ echo intensity of unlisted pairs. Both types of change previously required Python edits. The training switch `--simulation legacy` replaces several mechanisms and their parameters together. A comparison with it measures the combined effect.

For example, the low-N pairs in PDZ had a multiplier of 2.35 in both modes. The current value is 1.60 for echo and 2.35 for States. Replacing 1.60 now changes only a calibration file. Introducing a different way of producing the two coupled trajectories would require a change to the model. The [measured comparison in docs/simulation.md](../simulation.md#peak-populations-and-heights) also shows why to keep both versions. The revised values improved the spatial power match and worsened the collective proton shift error on two check echoes.

## What goes where?

| Concern | Numerical values or choices to store | Behavior to keep in code |
| --- | --- | --- |
| Experiment requested by the user | Existing catalog or manual protocol, pair interval override, seed, trajectory and amplitude choices, mask flag, optional starting data | Parse arguments, resolve defaults and reject incompatible settings in `benchmarks/generate.py` |
| Instrument and processing | Frequencies, carriers, sweep widths, acquired lengths, dwell offsets, first-point factors, baseline region and pair intervals | Grid conversion, phase conventions, windowing and NMRPipe layout |
| Temperature | Methanol rate table, lag coefficients, spread of response times, initial equilibration and cooling constants | Interpolation, delayed rise, cooling law, normalization and the order of random draws |
| Protein population | Counts, cluster centers and spreads, slope correlations, bend knots, coupling mixture weights and scales | Generating groups, linking partners, drawing correlated samples and evaluating the path |
| Amplitudes and artifacts | Rate and loss coefficients, gains, jitter scales, event probabilities, imbalance, solvent and baseline coefficients | Attenuation, brightness correction, doublet rendering, quadrature distortion, noise synthesis and normalization |
| Optional reference data | Record input digests separately from calibration. Group matching thresholds with the matching method | List parsing, peak finding, assignment, translation and intensity blending in `benchmarks/conditioning.py` |
| Training policy | Protocol weights, gap probability, crop selection and simulated fit errors in a separate training section | Drawing examples, rendering kernels and forming network inputs and targets |

Keep unit conversions, Fourier signs, array layout, supported grid sizes, kernel resolution and network channel counts with the implementations. A change to a sampling family, sharing between peaks or order of RNG calls needs an algorithm review even if the means and variances stay the same.

## How a run resolves the settings

1. Load a complete TOML snapshot with `load_calibration(path)`. Omitting the path uses the cached bundled file. Explicit paths are read once per invocation. Frozen dataclasses and tuples carry the values and the original bytes. A process may hold several calibrations without changing any globals.
2. Check the schema, names, types, finite values, counts, probability bounds, coefficient ranges, positive widths and timing, ordered knots, supported grids and compatible protein and instrument settings. Unknown or missing fields are errors. These checks cover mathematical and implementation constraints. The choice of plausible values for a particular experiment still needs evidence.
3. Build the protein interpolants once per set of values. Resolve a catalog preset or a manual protocol using the selected settings. An explicit `--pair-seconds` overrides the nominal value for either path. For example, `[thermal] log_sd = 0.045` scales one standard normal per scan in the response time multiplier $e^{0.045 Z}$. Changing it to a per-peak draw would change the algorithm.
4. Save `calibration.toml` next to `simulation.json` for a scan or `metrics.json` for a calibrated training job. The manifest contains the file ID, schema and SHA-256, algorithm revision and a separate digest of the relevant generator sources. The calibration digest includes comments. The algorithm digest is specific to standalone, detector or temporal generation. Compare digests within one target. Version the source for exact replay.
5. [nmr_learning/colab.py](../../nmr_learning/colab.py) sends one validated snapshot and an allowlist of Python modules, checks the returned settings and saves checksums. `--simulation legacy` uses the older generators and rejects `--calibration`. Keep training policy changes separate in reports even when they share the file with the physical model.

## Compare two calibrations

From the repository root, copy the bundled calibration, give the copy a new ID and revert a single numerical adjustment. The following commands create the alternative file in `runs/pdz-comparison/` and use the same preset and seed twice.

```bash
mkdir -p runs/pdz-comparison
sed -e 's/^id = "hsqc-v1"$/id = "pdz-echo-235"/' \
    -e 's/^echo_side_gain = 1.60$/echo_side_gain = 2.35/' \
    nmr_learning/calibrations/v1.toml > runs/pdz-comparison/pdz-echo-235.toml

uv run --locked python -m benchmarks.generate \
    --like PDZ/linear_25_to_37.7_N128_fast --seed 347 \
    --out runs/pdz-comparison/default
uv run --locked python -m benchmarks.generate \
    --like PDZ/linear_25_to_37.7_N128_fast --seed 347 \
    --calibration runs/pdz-comparison/pdz-echo-235.toml \
    --out runs/pdz-comparison/alternative
```

In each output directory, compare `simulation.json` and `truth.csv`. Both scans should have the same algorithm digest and trajectories. The calibration digest and PDZ echo side-pair heights should differ. The exact height ratio applies before the brightness adjustment and normalization. Those operations can propagate small changes to other peaks.

Use the same `--calibration` switch for `benchmarks.fidelity`, `benchmarks.windows` or the root `train.py`. In Python, pass `calibration=load_calibration(path)` to `protocol()`, `Simulator` or `SeriesSimulator`. Keep the preset, seed and algorithm fixed for parameter studies. For a method change, hold compatible calibration values fixed and reuse latent draws where possible. If a method requires new parameters, describe the joint change explicitly.

## Verification

The [frozen tables](../results/README.md#calibration-regression-checks) were collected from `61cd31b` before extraction. Using the bundled calibration reproduced **all 42 acquisition rows and eight CPU batches byte for byte**. This includes all 40 catalog presets, two examples with optional starting information, both lengths, both networks, forced gaps and complete scans. Each acquisition also checks its NMRPipe header and normalized FT1 round trip. The original metadata fields are compared separately so that the new provenance can be added.

From the project root, with the [CPU PyTorch dependency](../usage.md) installed, use a fresh directory.

```bash
uv run --locked python -m benchmarks.snapshot --training --out runs/calibration-check
diff -r docs/results/calibration runs/calibration-check
uv run --locked python -m pytest -q tests/test_calibration.py \
    tests/test_acquisition.py tests/test_calibrated_training.py tests/test_colab.py
```

Exact hashes assume the library versions in [docs/results/calibration/versions.json](../results/calibration/versions.json) and the same numerical platform. FFT implementations and CUDA kernels may differ in their last bits. The float32 FT1 readback permits absolute error `3e-5` and relative error `2e-7`. The CPU training renderer test limits the relative norm of the complex difference from the finite FID to `5e-4`. Use these numerical checks alongside exact protocol, mask, label and RNG comparisons on other machines.

In [tests/test_calibration.py](../../tests/test_calibration.py) the 1.60 to 2.35 change affects only the expected unlisted tracks in the five PDZ echoes before brightness correction and normalization. States, other proteins, positions, sampled rates, receiver and background draws are unchanged. Invalid configurations fail before generating outputs or allocating a Colab VM.

The [spectral and window comparisons](../simulation.md#reproduce-the-comparisons) were repeated with the explicit `v1.toml` file, the original detector, 16 spectral seeds and four window seeds per protocol. All six spectral CSVs, all three window CSVs and the detector digest matched the published files in `docs/results/simulation/` byte for byte. There was no change for any protein or protocol. The 21 development and 19 internal check acquisitions retain their original roles. New measurements would be needed for independent validation.
