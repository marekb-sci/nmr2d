# HSQC trajectory analysis

The [main results PDF](main-results.pdf) summarizes the comparison on 40 measured acquisitions and a controlled simulation. The [project README](../README.md) runs a complete example using synthetic data on a CPU.

## Choose a starting point

| Goal | Guide |
| --- | --- |
| Fit a single acquisition, name tracks or check later lists | [Usage and file formats](usage.md) |
| Follow identified residues from one initial list and check the effect of freezing their identities | [Starting-list evaluation](initial-assignments.md) |
| Inspect a scan or distribute an offline viewer | [Viewer guide](viewer.md) |
| Understand the signal, heating schedule and trajectory fit | [Method](method.md) |
| Generate a realistic FT1 with known paths and compare it with measurements | [Simulation guide](simulation.md) · [Original fidelity audit](simulation-fidelity.md) |
| Trace a simulated peak from a temperature setting to an FT1 pixel | [Generation steps, parameter sources and distributions](spectrum-generation.md) |
| Change numerical calibration independently of the simulator | [Versioned calibration, worked example and verification](backlog/separate-simulation-calibration.md) |
| Prepare training examples or launch a Colab run | [Training scenarios](training.md) |
| Compare the original and calibrated training runs | [Retraining on calibrated spectra](retraining.md) |
| Choose a predictor and see which gains held up on reserved scans | [Robustness results](robustness.md) · [Interactive comparison](results/improvement/comparison.html) |
| Isolate the effects of simulated gaps, mixtures, prediction averages and fitting | [Follow-up experiments and controls](improvement.md) |
| Interpret the comparisons and reproduce the tables | [Evaluation](evaluation.md) |
| Measure signal refinement, detection, the temporal network and spline resolution | [Component studies](ablations.md) |
| Reuse the numerical results | [Data dictionary](results/README.md) |

## Work through a method

In `notebooks/`, open the following notebooks in order or read their saved outputs.

1. [Motion and height](../notebooks/01_motion_and_height.ipynb) separates heating speed from path geometry, estimates a height from complex samples and builds a smooth path from spline coefficients.
2. [From FT1 to named tracks](../notebooks/02_prediction_pairing_evaluation.ipynb) ranks the largest shifts from a single starting list, verifies that separate pairing gives the same answer and checks the ranking against later annotations.
3. [Comparing models](../notebooks/03_evaluating_the_models.ipynb) checks the largest shifts, examines a GB3 resonance, tests a known gain change and compares whole-path F1 under the original and starting-only assignment rules.
4. [Training inputs](../notebooks/04_training_inputs.ipynb) checks physical paths and heights, decodes the observation mask, compares temporal errors and checks the detector matcher in the offline Colab packages.
5. [Component studies](../notebooks/05_component_ablations.ipynb) separates signal fitting from changes in assignment, compares spline control counts and explains the matched retraining plan.

For the optional export with reconstructed spectra, see [Reading a combined export](handoff.md).
