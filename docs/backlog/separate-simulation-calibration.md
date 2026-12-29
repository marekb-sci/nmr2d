# Separate HSQC calibration from the simulation algorithms

**Status — proposed.** The current generator is described in [docs/spectrum-generation.md](../spectrum-generation.md) at revision `61cd31b`. The files and interfaces proposed below have yet to be implemented.

**Recommendation.** Put the numerical description of each experimental family in a versioned, read-only calibration file. Load it once and pass the same validated values to the full-spectrum generator and both training streams. Keep equations, random sampling and transforms in Python. Record the calibration and the algorithm version with every result.

The practical test is whether we could update a number after measuring another control using the same method. If so, it belongs in calibration. If we change how a measurement produces a signal, that is an algorithm change. A different choice of examples to show a network is a training decision.

## Why make this change now?

Revision `4ba19a9` introduced both experimental calibration and new simulation methods. Revision `61cd31b` added matching to a separate stationary FT1 and changed the PDZ echo intensity of unlisted pairs. Today both types of change need Python edits. The training switch `--simulation legacy` replaces several mechanisms and their parameters together. A comparison with it measures the combined effect.

For example, the low-N pairs in PDZ had a multiplier of 2.35 in both modes. The current value is 1.60 for echo and 2.35 for States. Once mode selection exists, replacing 1.60 is a calibration change. Introducing a different way of producing the two coupled trajectories would require a change to the model. The [measured comparison in docs/simulation.md](../simulation.md#peak-populations-and-heights) also shows why to keep both versions. The revised values improved the spatial power match and worsened the collective proton shift error on two check echoes.

## What can be changed today?

- **Run options.** In `benchmarks/generate.py` the command line selects the experiment, trajectory, amplitude, optional reference inputs, gaps and seed. The Python function `simulate()` also switches the brightness correction and early solvent term on or off. These controls select existing behavior.
- **Calibration embedded in Python.** In `nmr_learning/acquisition.py`, `ENSEMBLES`, `COMMON`, the methanol tables and the rate and height coefficients are numerical calibration. In `nmr_learning/processing.py` the same is true of the imbalance and artifact coefficients. Replacing such a number currently creates a code diff even when the algorithm stays the same.
- **Simulation algorithms.** Correlating slopes, stretching the heating curve, transforming a finite FID, generating correlated noise and assigning reference peaks are methods. For example, changing the SD of a normal draw adjusts a parameter. Replacing it with a heavy-tailed draw changes the sampling method.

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

## First implementation

1. **Freeze the baseline.** Save reproducible summaries from `61cd31b` for all 40 presets, including truth, raw and normalized signal, gap masks and metadata. Include both training streams and examples with each reference option. Record the seed and dependency versions. Use small fixtures and regenerate the larger arrays locally.
2. **Extract values without retuning.** Start with a single proposed `nmr_learning/calibrations/v1.toml`, loaded using `tomllib` into frozen dataclasses in `nmr_learning/calibration.py`. Use explicit units, keyed tables for instrument, protein and mode, and a separate training policy. Build interpolants once. Pass resolved values through `nmr_learning/acquisition.py`, `nmr_learning/processing.py`, `nmr_learning/stream.py` and the reference matcher. Keep the existing default behavior and draw order.
3. **Validate at load time.** Reject missing and unknown fields, unsupported mode combinations, nonfinite values, invalid probabilities or correlations, negative spreads, inconsistent counts and unordered knots. Check processing lengths against the supported grids. Fail before drawing a scan.
4. **Preserve provenance.** For each group of values, record source type, units, scope, data or script path, selection criteria, estimator, rounding and known uncertainty. Label judgment calls explicitly. A diagnostic table can support a choice without being its estimator.
5. **Select the snapshot explicitly.** Default to the bundled version. Add a proposed `--calibration PATH` option to the standalone generator and calibrated training launcher for comparing complete snapshots. Keep `--like` exclusive with manual protocol choices and allow `--pair-seconds` on either path. Resolve run options after loading the snapshot. Reject the new option with `--simulation legacy` to prevent silently ignoring it.
6. **Make runs replayable.** Store the resolved protocol, calibration ID and file SHA-256, algorithm revision, seed, reference digests and applicable training policy in the output directory's `simulation.json` or `metrics.json`. Archive the exact snapshot with the run. Include the loader and selected snapshot in the explicit Colab package list in `nmr_learning/colab.py`. Check the returned digest and keep measured files out of training archives.

### Excerpt from a proposed calibration file

```toml
[protein.PDZ.side_pair_gain]
states = 2.35
echo = 1.60
units = "relative center height"
source = "Empirical adjustment using three development echoes and stable States scans"

[thermal.response_time]
log_sd = 0.045
units = "dimensionless"
source = "Modeling choice for scan-to-scan variation"
```

Python would still draw one standard normal per scan and multiply the response time by $e^{0.045Z}$. Only the value of the log standard deviation would come from the snapshot. Changing to a separate draw for every peak would change the physical model.

## Acceptance and subsequent experiments

- With the initial snapshot, require identical protocol choices, assignments, RNG progression and masks. Check numerical arrays against the frozen baseline in the same environment. Document tolerances for FFT and device differences. Verify all 40 header round trips and the fast renderer against the finite FID.
- Verify that changing only the PDZ echo gain affects the intended tracks before normalization and leaves States, other proteins and the underlying receiver draw unchanged. Allow for downstream effects on measured noise scale and brightness-dependent attenuation.
- For a calibration comparison, hold the algorithm fixed and pair the same protocols and seeds. For an algorithm comparison, hold compatible calibration values fixed and reuse latent draws where possible. If a method requires new parameters, report the joint change explicitly.
- Repeat the [spectral and training-window comparisons in docs/simulation.md](../simulation.md#reproduce-the-comparisons). Report improvements and regressions by protein and protocol. Preserve the current internal split for continuity and reserve new measurements for independent validation.

The first delivery is complete when the bundled calibration reproduces the current generator, a second calibration can be compared without Python edits, and each saved run identifies exactly what generated it.
