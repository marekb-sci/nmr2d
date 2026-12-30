# Can we improve experimental HSQC tracking after retraining?

This log records the original experiment. Its synthetic results use whole-path matching. The [starting-list replay](initial-assignments.md) checks how the results change when names are fixed at the start.

[Reserved results and recommended use](robustness.md) · [Compare by scan](results/improvement/comparison.html) · [Reproduce the experiments](improvement-reproduction.md) · [Data dictionary](results/README.md#repeated-training-robustness-and-fit-settings)

## Experiment plan

This follow-up to the [first calibrated training comparison](retraining.md) began on 29 December 2026 at 20:30 UTC. The working window ends on 30 December at 08:30 UTC. The primary baseline is the previous detector and temporal network with the full curved fit, variable heights and a final score strictly above 0.5. The second baseline uses the two `hsqc-v1` checkpoints with exactly the same fit. Keep both sets of weights available throughout.

Three results motivate separate experiments.

1. With simulated observation gaps, the calibrated pair lost nearly all its advantage on whole paths. On the two measured fast PDZ ramps, five-fold signal reconstruction lost 3.46 and 6.08 percentage points. First vary just `training.gap_probability` from 0.10 to 1/3 and 2/3. These settings correspond to 1.50%, 5.01% and 10.03% of rows missing on average. Keep the 8,000 detector updates, architecture, seed 15021 and previous temporal network fixed. Changing the pattern of missingness is a separate experiment.
2. On the independent mixtures with strongly curved paths the previous temporal network performed better. Test whether including a wider range of motions and amplitudes in training, or combining predictions, retains the advantages of both models. Check the behavior of each network separately.
3. The previous detector and the calibrated detector both discarded some fitted signal at the final score cutoff. Compare this decision separately from the training changes. Check whether a gain in reconstruction comes at the expense of spurious tracks, assignment errors or path precision. Investigate fit errors that remain after improving detection.

## How to compare the experiments

- Use the existing [internal split](simulation.md). Develop on 13 changing scans and eight controls. Set aside the other 11 changing scans and eight controls for comparison after choosing candidates. Earlier studies used these acquisitions, which share proteins and reference lists. They cannot establish generalization to new samples.
- Keep the FT1 input, carrier conventions, initial naming, reference lists, tolerances and target definitions from [the original evaluation](evaluation.md#design). Use only observed signal in each refit. Assign names from the starting list **after** fitting. Read target coordinates only for evaluation. Count unassigned eligible labels as misses.
- Compare the two changing-temperature recalls separately and give both equal weight when summarizing position recovery. Check displacement MAE and Pearson correlation for each nucleus on shared assignments. Report controls separately. A method that improves a count by degrading the shifts needs explicit qualification.
- For reconstruction compare the fraction of withheld complex energy explained on five disjoint groups of quadrature pairs, with full refitting. Report the median of paired differences across scans and check individual losses. Use the same masks for every model. Report false detections using simulations with complete truth. An unlisted experimental track may be real.
- Favor improvements that also hold on repeated training seeds and across scan types. Compare shortlisted methods on fresh complete and gapped simulated spectra and the separate Voigt stress test. Record any trade-offs and leave the established defaults intact during development. A recommendation for replacement requires corroboration on the internal checks. Separate a training effect from changes to the predictor, including the score cutoff.

Training uses one T4 at a time through the Colab CLI. Only synthetic training code and settings are sent to Colab. Local CPU jobs do the measurement comparisons. All checkpoints, source archives, metrics and logs for this study are under `runs/improvement/` in the working copy.

## Planned comparisons beyond missing rows

- **Mixed training.** Keep the total batch size and the number of optimizer updates fixed. Draw part of each batch from the older stress distribution in the current implementation. Leave checkpoint selection and test cases calibrated. The historical checkpoints predate the current legacy code. Use them as a deployment baseline, not a random-seed replicate. In matched replicates, advance the seed by 100 for each network.
- **Prediction averaging.** Keep independent hidden layers, concatenate their channels, then average the outputs before decoding peaks or exponentiating log heights. The detector averages logits. A wider checkpoint has a cost in both space and computation. Evaluate an equal mixture first, with the original temporal network and then with both temporal networks.
- **Retention.** For each fixed fit compare strict score cutoffs of 0.50, 0.40 and 0.30. Also test retaining all positive scores, and retaining scores above 0.50 plus peaks with fitted signal norm at least 40 times the estimated local noise. These decisions affect the tracks that are exported and used for naming and reconstruction. They leave the joint optimizer unchanged. Report the cost in unmatched simulated predictions on identical spectra.
- **Trajectory regularization.** [Measurements of amide temperature coefficients](https://doi.org/10.1002/pro.3785) support approximately linear motion with temperature for many sites. Curvature can carry structural information. [Temperature-swept protein NMR](https://doi.org/10.1002/chem.202003678) also motivates using information from the entire acquisition. Test a weak preference for a common temperature dependence, keeping different slopes and allowing deviations for each peak. Evaluate the effect on early nitrogen positions, on the full fitted path and on simulated curved motion. This hypothesis and any numerical regularization choices are our own.

Development simulations use one population seed per protocol, starting at 8,112,400. Keep the complete acquisition, one version with the calibrated gaps, and one with an interleaved fifth of the observations masked. Generate three fresh populations per protocol starting at 8,262,000 for confirmation. Use the independent Voigt simulator with seed offsets 9,120,000 for the curved, variable-height screen and 9,270,000 for the final four scenarios. Repeated masks on an acquisition share the same underlying trajectories.

### What the extra fit penalty does

Let $g$ be the motion fraction estimated from the scan. Each site has its own starting coordinate and slope. Take $M=[1-g,g]$ and let $B$ be the cubic design matrix on the acquisition grid. For the spline corrections $c$, the additional quadratic term for each enabled axis is

$$
\frac{K}{J s^2}\left\| (I-MM^+) Bc \right\|_2^2.
$$

$M^+$ denotes the pseudoinverse. $J$ is the number of indirect increments, $K$ the number of spline coefficients and $s$ the departure scale in ppm. The code converts the proton scale to pixels. The penalty is zero for any straight path in $g$, even when the heating is nonlinear in time. For nitrogen the previous prior can be centered on a network proposal. Adding precision while preserving its original linear term keeps the new penalty centered on zero departure. Heights and the original coefficient smoothness penalties are unchanged.

Use `--departure-ppm H N` with the comparison tools in `benchmarks/robustness/`. A smaller positive value favors a straighter path more strongly. Zero disables the additional term on that axis. Omitting both scales recovers the previous solver. The initial comparison uses one tenth of the benchmark tolerances, 0.002 ppm for ¹H and 0.015 ppm for ¹⁵N. These are exploratory fitting choices, not measured noise levels. Cross-validation re-estimates $g$ on the unmasked rows of each fit.

### Relaxing the penalty for strongly curved spectra

The existing coarse fit already estimates a number $e_i$ in $[0,1]$ for each peak. It measures coherent residuals along the direct line slope and the imaginary component of the fitted line. It uses the noise in other projections and adjacent differences as a reference. A value of one indicates strong evidence for an inadequately fitted path. Overlaps and line-shape errors can also increase this statistic.

With `--adaptive-departure`, compute $E$, the 90th percentile of $e_i$ over the initial candidates, once before the curve fit. Multiply the extra quadratic penalty by $(1-\max(E,e_i))^2$. A strongly curved site can therefore escape this penalty individually. If many sites show coherent deviations, all tracks can use the more flexible fit. Later detections use their own evidence together with the same $E$. Each masked refit computes its own values. The percentile and squared attenuation are development choices.

This extension followed a negative result on the curved, variable-height Voigt screen. With equal-weight detector and temporal ensembles, detection cutoffs of 0.40 and a final cutoff of 0.30, a fixed 0.0075 ppm nitrogen scale lowered full-path F1 from 82.92% to 78.52%. With the adaptive rule the numbers of hits and reported paths matched the unpenalized counts on all 96 of those scans. These simulations informed development. The later confirmation uses separate seeds.

## Detector training with missing observations

The [2019 neural reconstruction study](https://link.springer.com/article/10.1007/s10858-019-00265-1) trained a separate model per sampling schedule. [FID-Net](https://link.springer.com/article/10.1007/s10858-021-00366-w) tested one model across different sampling schedules and acquisition settings. Both concern recovery from nonuniform sampling. Our downstream task also requires following peak positions while the sample changes. That difference makes a long gap at the onset especially informative. The following probabilities and cutoffs are choices for this project.

These runs change the simulated masks and keep the previous temporal network and original inference settings. Each new detector had 8,000 updates on one Colab T4 with seed 15021, linear position targets, variable heights, width 64, 32 examples per batch and all features. The initial comparison on the 21 development scans is available as [pooled changes](results/improvement/masks/summary.csv), [paired assignments](results/improvement/masks/positions.csv) and [synthetic counts](results/improvement/masks/synthetic.csv).

| Detector | Missing rows in training | End / 807 | Intermediate / 1,078 | Control / 490 | Median ΔQ, pp | Worst ΔQ, pp | Full F1 % | Gap F1 % | Interleaved F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | Historical | 733 | 967 | 479 | 0 | 0 | 88.87 | 83.83 | 85.38 |
| `hsqc-v1` | 1.50% | 742 | 974 | 481 | −0.092 | −3.544 | 90.54 | 84.49 | 84.29 |
| `gap33` | 5.01% | 738 | 972 | 479 | −0.032 | −0.237 | 90.40 | 85.44 | 85.31 |
| `gap67` | 10.03% | 735 | 971 | 477 | +0.007 | −0.202 | 89.96 | 85.68 | 85.72 |
| `scatter25` | 4.79% | 746 | 977 | 483 | −0.002 | −0.598 | 90.52 | 85.72 | 85.83 |

The three calibrated mask variants are numerical changes. Recreate them with `uv run --locked python -m benchmarks.robustness.calibration` in the project root. The command writes complete snapshots in `runs/improvement/calibrations/` and checks every other setting against `nmr_learning/calibrations/v1.toml`. The two higher gap probabilities use the same generator and mask algorithm as `hsqc-v1`. The expected masked share in each affected acquisition is $1-(1-0.09375)(1-0.0625)$, allowing for overlap and the integer number of scattered pairs.

`scatter25` uses `training.gap_probability = 0.25`, `gaps.block_fraction = 0` and `gaps.scatter_fraction = 0.20`. It removes 12 of 64 or 25 of 128 pairs without replacement when selected. The mean is close to `gap33`. Both the proportion of affected acquisitions and the missing pattern change. The older generator independently drops rows with probability 0.20 in one quarter of examples. These distributions have different mask sizes even when the expected fraction is similar.

For a second, matched comparison, `block25` keeps the same 0.25 selection probability and exchanges the two fractions. It removes the same number of observations in one contiguous block. Training draws the start uniformly from the interior positions that retain both endpoint rows. The raw block evaluation also removes the first or last group in two of the five folds, a harder extrapolation test.

Heavier masking helped recovery across missing rows but cost measured endpoints. On the first seed, `scatter25` preserved complete-scan performance and recovered the most measured labels. It still lost signal on some acquisitions and lowered the endpoint proton shift correlation by 0.0013 compared with the previous model. The gap treatments change the simulation stream, including the validation and test draws used by the training worker. All F1 values in the table therefore come from a **separate paired test** on the same 40 signal realizations and 4,193 trajectories per condition, with inputs and truth checked before comparing counts.

## Profile correction and signal prediction

The local [line-shape comparison](simulation.md) found small, repeatable discrepancies between finite, processed FIDs and the pseudo-Voigt profile used by the fitter. [Work on lineshape mismatch in quantitative NMR](https://mr.copernicus.org/articles/1/141/2020/) motivates checking whether any discrepancy is predictable. We tested the following post-fit correction specifically for these time-varying HSQC signals.

1. Complete detection, all position and height fits, and pruning. Freeze them. Keep the residual of the full model, including weak peaks.
2. In descending strength order, undo each site's fitted phase in its local window. Work on the real part in this rotating frame. The raw grid stays fixed while direct-axis offsets are computed from the moving fitted center.
3. Express an extra, signed profile as piecewise linear interpolation between integer pixel offsets. Fix it at zero at the center and at and beyond ±9 pixels. The two sides can share the eight coefficients at distances 1 through 8 or have sixteen independent coefficients. The same coefficients multiply the center height at every time point.
4. Estimate the coefficients by weighted least squares on observed pairs only. The first pair has weight 0.01 if present. Add a ridge penalty with precision $(\sigma/s)^2$ for local noise $\sigma$ and fractional coefficient scale $s$. Clip each coefficient to ±0.15 and subtract its contribution before fitting the next site. Apply the report cutoff only when summing the selected tracks.

The ±9 pixel support, coefficient limit and tested scales of 0.02 and 0.06 are empirical fitting choices. The two-sided 0.06 setting is exposed by `--line-correction 0.06`. A value of 0.06 specifies the scale of the prior relative to line-center height. It does not impose a fixed change of 6%. Omit this option to reproduce the uncorrected model. The correction contributes to the fitted acquisition. Idealized static snapshots continue to omit phase, dispersion and the residual profile. The reported position is the center of the underlying fitted line and can differ from the maximum of an asymmetric corrected line.

The [paired profile trials](results/improvement/profiles.csv) use the same fitted tracks for each of the four corrections. Columns `even-2` and `even-6` constrain the two sides to be identical. Columns `free-2` and `free-6` fit them separately. The `original` column reports the percentage of withheld energy explained before correction. Each trial column gives the change in percentage points on that acquisition.

With the previous networks and original cutoffs, independent shoulders at scale 0.06 improved all 13 changing scans and all eight controls. Median gains were 0.128 and 0.144 percentage points, respectively. Symmetric shoulders at the same scale gained 0.051 and 0.063. The independent correction also improved all 21 scans with the mixed detector and original temporal network at the 0.30 reporting cutoff. Its median gains were 0.130 and 0.142. These differences isolate the effect of profile adjustment with the same model on each side.

A second run using the predictor implementation preserved all 2,375 eligible comparisons per configuration. Its 210 withheld-fold residual energies agreed with the two profile trials to within $6\times10^{-16}$ relative error. The [profile experiment](../benchmarks/robustness/profiles.py) verifies the masked inputs and the uncorrected residual energies against a completed reference run. Because all fitted positions and center heights are identical, the profile option cannot improve the full-path hit metric.

### Does this also help on simulated spectra?

The [synthetic profile check](results/improvement/profile-check.csv) uses one withheld fold per spectrum, selected by the population seed modulo five. We used the complete development FID simulations and the curved variable-height independent Voigt screen. In the latter we hid a fifth of the observations still available after any original gaps. Results from the 96 Voigt spectra include variants sharing the same peak populations. The table gives paired changes from fitting independent shoulders with scale 0.06, keeping the same positions, heights and reporting decisions.

| Fit | FID improved | FID median ΔQ, pp | Voigt improved | Voigt median ΔQ, pp | Voigt worst ΔQ, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 39/40 | +0.0677 | 48/96 | +0.00013 | −0.0317 |
| Mixed | 40/40 | +0.0715 | 50/96 | +0.00035 | −0.0356 |

The mixed fit uses the two `mix50` checkpoints with cutoffs of 0.40, 0.15 and 0.30 and adaptive nitrogen regularization at 0.0075 ppm. The effect on Voigt mixtures is small and inconsistent. Their individual lines are already close to the fitted profile. On processed FIDs the gain is reproducible and roughly half the median gain on measured scans. This test isolates a difference in prediction error. It cannot identify its physical cause. Reproduce it with `benchmarks/robustness/profile_check.py`, passing uncorrected fits and `--policy standard` or `--policy score30`.

## Mixing generators and averaging predictions

Use the [development summary](results/improvement/initial/summary.csv), [paired displacement errors](results/improvement/initial/positions.csv) and [full-path tests](results/improvement/initial/synthetic.csv) to separate training from retention. The table keeps the original detection and reporting cutoffs. The Voigt column uses the independent curved, variable-height test with 3,120 true paths. Q differences compare the same 13 changing scans with the previous network pair.

| Training and predictions | End / 807 | Intermediate / 1,078 | Control / 490 | Median ΔQ, pp | Full F1 % | Gap F1 % | Interleaved F1 % | Voigt F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 733 | 967 | 479 | 0 | 88.87 | 83.83 | 85.38 | 82.86 |
| Calibrated `v1` pair | 743 | 976 | 481 | −0.095 | 90.44 | 84.29 | 84.51 | 80.53 |
| `gap33` detector with previous temporal | 738 | 972 | 479 | −0.032 | 90.40 | 85.44 | 85.31 | 84.17 |
| `mix50-d` with previous temporal | 743 | 981 | 482 | +0.042 | 90.53 | 85.46 | 86.58 | 84.80 |
| `mix50` pair | 743 | 980 | 482 | +0.035 | 90.60 | 85.52 | 86.72 | 84.85 |
| `balance-dt` averages both pairs | 742 | 971 | 481 | −0.094 | 89.78 | 84.65 | 85.30 | 83.41 |

`mix50-d` made the most direct comparison with `gap33`. Both used the same calibrated validation and test streams. The mixed training code in `nmr_learning/mixtures.py` replaced 16 of 32 detector examples with older stress examples at every update. The fixed worker test contained 5,737 true targets in both cases. Its detector F1 fell from 85.22% to 84.94% while the subsequent whole-scan fits improved. The `mix50` temporal network replaced 48 of 96 training examples. Adding it to the mixed detector gained 0.14 percentage points of interleaved full-path F1 and lost one measured intermediate hit.

`balance-dt` averages predictions from the original and `hsqc-v1` networks with equal weight. Lowering its final confidence cutoff to 0.30 gained two endpoints and six intermediate hits. Voigt F1 rose to 85.10%. On the complete calibrated test this admitted 13 additional tracks with a net gain of six path hits and seven unmatched predictions. The training mixture and prediction average have different costs. Only the latter needs wider inference layers.

The temporal checkpoints use seed 29451 and the detector checkpoints use seed 15021 in this comparison. Single-seed rankings require replication.

## A test of the nominal ramp

[Temperature-swept 2D NMR](https://doi.org/10.1002/cphc.201402191) records data while the temperature changes. We asked whether the proton tracks suggest a delayed response to a programmed linear ramp. The following shape and selection rules are our own exploratory model. They cannot establish an absolute temperature or identify the physical cause of the delay.

In `benchmarks/robustness/ramps.py` the optional `--refine-ramp` uses the first fit. Select tracks with score above 0.5, fitted signal norm at least 40 times the local noise and movement of at least 0.035 ppm in ¹H. Normalize each track using its first and last observed rows and take the pointwise median across at least eight such tracks. With $t$ in acquisition increments, fit an intercept and slope against

$$
g(t;\tau)=\frac{t+\tau(\exp(-t/\tau)-1)}{T+\tau(\exp(-T/\tau)-1)}
$$

where $T$ is the last index. Search $0<\tau\le T/4$. Accept a delay of at least one increment if the residual norm falls by more than 25% relative to the straight ramp. Repeat the entire fit once with the new fraction. Every withheld fold estimates its own delay. The observations used in the fit exclude both the hidden spectra and the peak lists.

Only two of the development acquisitions changed. The table gives the fitted delay with all rows present, changes in recovered labels and the change in withheld signal relative to the corresponding fit without a delay. The mixed fit uses the `mix50` pair, detection cutoffs 0.40 and 0.15, final cutoff 0.30, adaptive 0.0075 ppm nitrogen regularization and independent profile corrections at scale 0.06.

| Method | 64-pair acquisition | Delay, pairs | Δ end | Δ intermediate | ΔQ, pp |
| --- | --- | ---: | ---: | ---: | ---: |
| Previous | GB3 | 4.23 | −1 | −3 | −0.016 |
| Previous | PDZ fast | 3.60 | +1 | +3 | +0.179 |
| Mixed | GB3 | 4.12 | +1 | +3 | −0.079 |
| Mixed | PDZ fast | 4.19 | −1 | +2 | −0.348 |

With the mixed fit the five extra intermediate hits came with worse signal reconstruction on both scans. Endpoint proton MAE rose by 0.48 Hz on the fast PDZ scan. Moreover, changing the time-to-temperature mapping changes where we sample the fitted curves for intermediate comparisons. We kept the original mapping for the primary comparison. The delay experiment remains confined to the benchmark.

## Sensitivity to missing data before preprocessing

The [established evaluation](evaluation.md) infers the quadrature convention and noise scale once when reading a file. It holds them fixed for all five refits. All other fitted quantities, including the phase and gain correction, are estimated again for each subset. We kept that definition for the primary comparison so that the numbers can be compared to earlier results.

For an additional test in `benchmarks/robustness/raw_masks.py`, remove both raw rows across **all** frequencies of each withheld quadrature pair, including the noise bands. Keep the header unchanged. Read each partial file with automatic quadrature selection and a fresh noise estimate, then fit it without access to the full input. In scoring only, convert the target into the selected convention and put both the prediction and target in the original instrument units. This avoids giving a particular fold extra weight if its estimated noise is lower. The same policies select tracks as in the main analysis.

- `interleaved` uses the original five folds. A difference relative to the primary score quantifies sensitivity to preprocessing.
- `block` partitions the observed indices, in order, into five groups differing in size by at most one. Each group in turn is missing. This tests interpolation over a long gap and extrapolation at either end. Every measured pair is a target once. The original acquisition grid and the nominal protocol are retained.

The 21 development files supplied 1,792 observed pairs. The automatic quadrature convention agreed with the original on all 210 partial files. Relative to the full-input estimate, noise ranged from 0.986 to 1.011 for the interleaved pattern and 0.967 to 1.017 for blocks. The reader gave an ambiguity warning on some subsets. The comparison uses its automatic selection throughout.

The nominal exponential estimator failed on the first block of `PDZ/30_unstable` for both the previous and mixed predictors. The visible data had too little apparent common motion to fit the transient. For this sensitivity test only, on that specific class of error, record a failure and retry with automatic schedule selection. On this fold it returned a linear schedule. Each method gets the same fallback and every affected fold stays in the overall score. This fold measures extrapolation from later signal with an uncertain onset. It provides no independent evidence for a linear thermal response. No interleaved development fold needed this exception.

Run `uv run --locked python -m benchmarks.robustness.raw_masks --name previous` from the repository root for the previous pair on development scans. Supply the same detector, temporal weights and fit arguments used for each additional comparator. Use `benchmarks/robustness/raw_report.py` to check input identities and settings and to compute paired changes.

### Results with consecutive missing rows

The [preprocessing sensitivity](results/improvement/raw-masks/summary.csv) was small on the original interleaved pattern. Re-estimating the reader settings changed Q by at most 0.008 percentage points for the previous pair and 0.017 for the mixed fit. A [scan-level breakdown](results/improvement/raw-masks/scans.csv) includes both patterns.

Consecutive gaps were much harder. The table covers the 13 changing development scans. ΔQ is the median of changes *within* scans relative to the original pair. It can differ substantially from subtracting two medians. Use `--pattern block` for the [paired comparison](results/improvement/blocks/summary.csv) and [acquisition scores](results/improvement/blocks/scans.csv). The first seven detector comparisons use the original temporal network. All cutoffs are unchanged except where indicated.

| Model | Median Q, % | Median ΔQ, pp | Worst ΔQ, pp | Improved / 13 | Control median ΔQ, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 60.05 | 0 | 0 | — | 0 |
| Previous, report above 0.30 | 76.65 | +6.45 | +2.73 | 13 | +6.09 |
| `v1` detector | 77.69 | +10.06 | −0.22 | 12 | +8.62 |
| `gap33` detector | 80.38 | +15.64 | +5.15 | 13 | +10.38 |
| `gap67` detector | 83.32 | +17.41 | +5.30 | 13 | +10.94 |
| `scatter25` detector | 72.87 | +13.02 | −0.90 | 12 | +7.33 |
| `mix50` detector | 76.03 | +15.28 | +0.51 | 13 | +7.62 |
| `v1` pair | 77.69 | +10.17 | −0.57 | 12 | +8.61 |
| `mix50` pair | 75.77 | +15.52 | +0.65 | 13 | +7.65 |
| `mix50` pair, report above 0.30 | 75.84 | +17.43 | +1.15 | 13 | +8.02 |
| Mixed fit with the settings from the ramp experiment, no delay | 82.88 | +16.99 | +4.39 | 13 | +8.81 |

With the same calibrated mask pattern, increasing its frequency improved prediction across long gaps. The `gap67` detector also gave up eleven endpoints on complete development scans relative to `scatter25`. This makes the sampling protocol important to the choice of model. Simply lowering the reporting cutoff on the old pair recovered part of the missing signal. Changing only the detector gave much of the gain seen with two newly trained networks. These two observations concern separate interventions and their effects need not add.

On the mixed fit, the median Q over moving scans for each successive missing fifth was 56.9%, 95.1%, 95.8%, 95.9% and 86.1%. The worst first-block result was −10.0% on GB3 from 25 to 45 °C. Extrapolating the entire onset could give higher error than predicting no signal at all. The masked tests quantify a difficult reconstruction problem. They do not imply that actual measured scans had long gaps.

## Additional training hypotheses

The second `scatter25` detector gained three development endpoints over the previous model compared with thirteen for the first seed. This calls for replicated comparisons. The first detector and temporal seeds are 15021 and 29451. Suffixes `-b` and `-c` denote offsets of 100 and 200. Compare `v1`, `scatter25` and `mix50` detectors with the previous temporal network to separate detector effects. For a test with lower seed dependence we can also average predictions from all three detectors of one treatment. This costs three times the width of one network.

The same command in `benchmarks/robustness/calibration.py` also writes three broader training distributions. Each uses `gap33` as its starting point. These are exploratory stress settings. They do not update any estimated instrument parameters or the public calibration.

| Snapshot | Numerical change | Reason to test |
| --- | --- | --- |
| `pdz-weight` | Double the PDZ selection weight at both lengths. Its share becomes 1/2 for 64 pairs and 2/3 for 128. | Expose the network more often to the low-intensity, crowded spectra. |
| `intensity` | Raise SD of the log brightness from 0.19 to 0.32 per site and 0.07 to 0.20 per scan. Raise each of the probabilities for a gain or a dip from 0.025 to 0.10. | Cover a wider range of heights and less predictable amplitudes than the central calibration. |
| `curvature` | Multiply the per-protein scales of random departures from the position chord by three on both axes. | Test stronger bends without adding a separate change of the heating law. Use curved trajectories for this comparison. |

The `intensity` settings keep the same log-normal gain model and mutually exclusive events. Brightness also feeds the existing empirical decay adjustment. The `curvature` experiment leaves the shared position trend and distribution of slopes unchanged. For example, the PDZ ramp from 25 to 37.7 °C has the same two endpoints for any one set of draws but a different interior path. A ramp or step spanning only part of the underlying chord can also change endpoint motion. These variants affect the synthetic draws used internally for model selection. Use the fixed external spectra to compare models.

## How much does the composition of the test set matter?

The sensitivity calculation in `benchmarks/robustness/resample.py` resamples **whole acquisitions** with replacement within each protein. It draws changing scans and controls separately. Each draw preserves all the temperature lists, matches, missed labels and masked fits from that scan, and the same sampled indices apply to both methods. We pool the counts again and recompute shift MAE and Pearson correlations from the shared assignments. Each scan contributes one paired signal difference before taking the median. Rows without an eligible denominator are omitted from that particular measure. The tables give the number retained.

In simulations we keep all masks and populations belonging to a calibrated protocol together. For independent Voigt spectra we group all delay and missingness variants of a layout seed together. Recompute the pooled path scores from each resample. The results show the 2.5th and 97.5th percentiles over 10,000 draws with seed 50827. This measures sensitivity to the mix of scans or layouts in our test set. Repeated proteins, common reference lists, the small number of experiments and method selection on development scans limit inference beyond this collection. Training-seed variation is assessed separately.

## Separating the fit from the weights on development scans

For this comparison the revised fit uses a first detection cutoff of 0.40, a residual cutoff of 0.15, a final score strictly above 0.30, adaptive departure scales of 0.002 ppm for ¹H and 0.0075 ppm for ¹⁵N and profile correction at scale 0.06. The nitrogen-only variant sets the first scale to zero. The revised fit is identical for the previous pair, the mixed pair and the equal-weight prediction average of the previous and `v1` pairs.

The [summary](results/improvement/fit/summary.csv) and [position table](results/improvement/fit/positions.csv) compare every row to the original pipeline. The shift statistics use the same starting labels on both sides of each contrast, restricted to those assigned by both. A different method can have a slightly different common set. Negative error changes and positive correlation changes are favorable.

| Predictor | End / 807 | Intermediate / 1,078 | ΔMAE ¹H / ¹⁵N, Hz | Δr ¹H / ¹⁵N | Median ΔQ, pp | Scans with better Q / 13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 733 | 967 | 0 / 0 | 0 / 0 | 0 | — |
| Previous, only lower reporting cutoff | 735 | 973 | 0 / 0 | 0 / 0 | +0.050 | 10 |
| Previous, revised fit | 737 | 978 | −0.191 / −0.135 | +0.0016 / +0.0094 | +0.178 | 13 |
| `mix50`, original fit | 743 | 980 | −0.029 / −0.134 | −0.0018 / +0.0115 | +0.035 | 8 |
| `mix50`, revised fit with nitrogen only | 746 | 987 | −0.073 / −0.205 | −0.0012 / +0.0181 | +0.138 | 12 |
| `mix50`, revised fit | 743 | 984 | −0.139 / −0.206 | −0.0032 / +0.0179 | +0.138 | 12 |
| Equal prediction average, revised fit | 743 | 985 | −0.264 / −0.212 | +0.0029 / +0.0243 | +0.125 | 13 |

The [sensitivity table](results/improvement/fit-sampling/sensitivity.csv) shows why the hit count alone is insufficient. On the equal average with the revised fit, the middle 95% of the resampled changes in combined recall ran from +0.11 to +2.89 percentage points. The ranges for proton and nitrogen MAE changes were −0.407 to −0.131 Hz and −0.343 to −0.081 Hz. For the mixed fit with nitrogen regularization only, the combined recall change ranged from −0.24 to +3.34 points. One ambiguous initial PDZ assignment, T96 on the 25 to 37.7 °C transient, accounted for nearly 50 Hz of additional absolute proton shift error in that comparison. All initial names and eligibility criteria remained unchanged.

The [paired simulations](results/improvement/fit/synthetic.csv) also show a trade-off. On complete calibrated spectra the revised mixed fit reached 90.92% full-path F1. The equal average reached 90.46%. On the curved variable-height Voigt screen they achieved 83.56% and 83.61%, respectively, compared with 82.86% for the previous method. However, the revised mixed fit reported 652 unmatched trajectories on that screen, the revised average 551 and the original pipeline 441. Precision fell from 85.10% to 80.59% and 82.72%, respectively. An unmatched trajectory may still follow part of the correct path. It failed the all-increment, one-to-one criterion. This cost motivates testing more selective detection.

## A more selective initial search

Moving the first threshold halfway back from 0.40 to the original 0.52 gives 0.46. For this comparison we retained final scores above 0.40. We kept the residual threshold at 0.15, both adaptive departure penalties at 0.002 and 0.0075 ppm and profile correction at 0.06. The same candidate settings were applied to every network pair. The [measured comparison](results/improvement/selective/summary.csv), [displacement results](results/improvement/selective/positions.csv) and [full-path tests](results/improvement/selective/synthetic.csv) include a sensitivity check with final cutoff 0.30.

| Weights | End / 807 | Intermediate / 1,078 | Controls / 490 | Median ΔQ, pp | Full F1 % | Gap F1 % | Interleaved F1 % | Voigt F1 % | Voigt precision % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous with original fit | 733 | 967 | 479 | 0 | 88.87 | 83.83 | 85.38 | 82.86 | 85.10 |
| Previous | 733 | 967 | 481 | +0.130 | 89.49 | 84.82 | 85.79 | 83.53 | 83.60 |
| Calibrated `v1` | 741 | 981 | 481 | +0.083 | 90.88 | 85.21 | 85.32 | 80.94 | 80.35 |
| Mixed `mix50` | 743 | 985 | 482 | +0.131 | 90.89 | 86.15 | 87.05 | 84.31 | 82.60 |
| Average previous and `mix50` | 739 | 980 | 482 | +0.110 | 90.34 | 85.95 | 86.42 | 85.33 | 85.09 |
| Average previous and `v1` | 744 | 987 | 480 | +0.125 | 90.42 | 85.28 | 85.71 | 84.44 | 85.14 |

Both averages use half of each network's output in both stages. The `v1` average retained the largest number of heating labels at intermediate temperatures in this comparison. Compared with the previous pair and original fit, ¹H and ¹⁵N mean absolute endpoint shift errors fell by 0.280 and 0.221 Hz. Pearson correlations increased by 0.0035 and 0.0231, respectively. All 13 changing scans improved in reconstruction, with a smallest gain of 0.022 points. Precision on the calibrated simulations was 96.01%, 95.40% and 95.30% on full, gapped and interleaved acquisitions. These are development results with both temporal and detector networks averaged. We test separately whether both averages are necessary.

Lowering only the final cutoff to 0.30 for this average left all three measured hit totals unchanged. It increased the F1 on curved Voigt mixtures by 0.56 percentage points but decreased precision by 0.33 points. The mixed training pair had the best calibrated gap and interleaved F1 in the table. At the same inference settings the previous pair alone achieved a comparable median improvement in Q. This ties much of the improved interleaved reconstruction to the fitting and reporting changes.

## Repeating detector training

Each row averages **three independent trainings** using seeds 15021, 15121 and 15221. We used the previous temporal network and original fitting and reporting settings throughout. The number after ± is the sample standard deviation over the three seeds. For Q we took each seed's median paired difference from the previous predictor, then averaged those three medians. Repeated evaluation on the same measurements adds no new biological samples.

| Training distribution | End / 807 | Intermediate / 1,078 | Controls / 490 | Mean ΔQ, pp | Full F1 % | Gap F1 % | Interleaved F1 % | Voigt F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1` | 741.7 ± 0.6 | 973.7 ± 3.5 | 480.3 | −0.085 | 90.49 | 84.52 | 84.26 | 83.10 |
| `scatter25` | 741.3 ± 5.0 | 971.7 ± 4.7 | 480.3 | +0.000 | 90.42 | 85.57 | 85.86 | 84.27 |
| `mix50` | 742.3 ± 2.1 | 977.7 ± 4.9 | 481.0 | +0.023 | 90.30 | 85.56 | 86.33 | 84.89 |

All nine fitted models, together with the original pair for comparison, appear in the [per-seed results](results/improvement/seeds/summary.csv), [paired position errors](results/improvement/seeds/positions.csv) and [full-path tests](results/improvement/seeds/synthetic.csv). The first run of each arm is called `v1-detector`, `scatter25` or `mix50-d`. The next two have suffixes `-b` and `-c` on the training distribution name. The three seeds also change the worker validation and test samples. The external test inputs were identical for all nine.

The first `scatter25` seed beat `v1` by four measured endpoints. On the other two seeds it lost five and tied, respectively. All three improved interleaved full-path F1. The mixed training improved interleaved F1 by 2.07 percentage points on average relative to `v1`, and by at least 1.92 points on each seed. The full-scan F1 cost averaged 0.19 points. All three mixed detectors improved median withheld reconstruction compared with the previous pair. Their worst individual changes were −0.284, −0.160 and −0.257 points. The corresponding losses for `v1` were 3.544, 3.174 and 2.280 points. Mixed training improved robustness to missing observations more consistently than measured recall.

## Which network benefits from averaging?

We held the historical predictor fixed and combined its detector with each of three `v1` detectors in turn. We used the previous temporal network alone or an equal prediction average of that network and the first `v1` temporal network. Only the calibrated detector seed changes within each group. All the fits here use the same initial cutoff of 0.46, residual cutoff of 0.15 and adaptive two-axis and line corrections from the preceding section.

| Temporal prediction | `v1` detector seed | Report above | End / 807 | Intermediate / 1,078 | ΔMAE ¹H / ¹⁵N, Hz | Median ΔQ, pp | Voigt F1 % | Voigt precision % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Average | 15021 | 0.40 | 744 | 987 | −0.280 / −0.221 | +0.125 | 84.44 | 85.14 |
| Average | 15121 | 0.40 | 741 | 974 | −0.257 / −0.186 | +0.124 | 83.99 | 84.57 |
| Average | 15221 | 0.40 | 741 | 979 | −0.223 / −0.190 | +0.092 | 84.27 | 84.38 |
| Previous | 15021 | 0.40 | 745 | 987 | −0.280 / −0.214 | +0.125 | 85.68 | 86.43 |
| Previous | 15121 | 0.40 | 741 | 974 | −0.259 / −0.176 | +0.124 | 85.18 | 85.74 |
| Previous | 15221 | 0.40 | 740 | 978 | −0.206 / −0.152 | +0.092 | 85.77 | 85.87 |
| Previous | 15021 | 0.30 | 745 | 987 | −0.280 / −0.214 | +0.130 | 86.19 | 86.04 |
| Previous | 15121 | 0.30 | 742 | 978 | −0.259 / −0.176 | +0.126 | 85.99 | 85.42 |
| Previous | 15221 | 0.30 | 740 | 978 | −0.206 / −0.152 | +0.164 | 86.02 | 85.38 |

The [per-method table](results/improvement/averages/summary.csv) and [shared-assignment errors](results/improvement/averages/positions.csv) show gains in both shift correlations across all three seeds. Averaging the temporal network slightly improved nitrogen MAE, especially on the last seed. Using the previous temporal network alone improved both precision and F1 on the [independent curved mixtures](results/improvement/averages/synthetic.csv) in all three trials. This also keeps its original width of 64 channels.

**Development candidate.** Combine the two original detector checkpoints with equal weights, keep the previous temporal network and report scores above 0.30. This is `balanced46-d:score30`. The cut increases the number of predictions compared with 0.40, but it improved the worst reconstruction change on the second and third seeds, kept the two shift metrics and maintained Voigt precision above the original pipeline's 85.10% on all three seeds. For the first seed, the cost of lowering the cutoff was 0.39 points of Voigt precision. The [paired sensitivity analysis](results/improvement/average-sampling/sensitivity.csv) puts the middle 95% of the development recall gains at +0.39 to +2.94 points. The sensitivity range for simulated interleaved path F1 still crosses zero. The first detector seed is the checkpoint already used in the original retraining experiment. We retain the other seeds as sensitivity tests.

At this stage the choice is a hypothesis to test on the reserved acquisitions. The additional training comparisons below assess whether the wider detector remains necessary.

## Additional checks planned before model selection

The following three checks will use the fixed shortlist. These tests complement the unconditioned simulations and the measured comparison.

1. For each of 24 changing-temperature protocols, generate three fresh populations. Use seeds starting at 8,436,000, advancing by three per catalog row. Render each population on its own, with the corresponding measured starting list, and with both that list and a separate stationary FT1 at the starting temperature. In all 216 cases the predictor will see only the synthetic signal and protocol. [Conditioning](simulation.md#add-a-separate-stationary-spectrum) changes the overlap pattern and can change relative heights. The absolute positions are deliberately closer to a particular sample. Displacements, attenuation and instrument imperfections still come from the simulator. The unconditioned draws in this study use the same seeds as their conditioned counterparts. These are sensitivity tests on known proteins.
2. Repeat the [GB1 checks](evaluation.md) with the selected fit and reporting cutoff. Construct stepped scans by taking rows from stable spectra at known temperatures, then test all increments of the interior plateaus. Separately apply a known smooth gain dip to the five changing GB1 scans and check whether independent refits preserve the positions and recover the gain. These checks reuse measured rows. They do not constitute new acquisitions.
3. Run the portable application in an isolated Python interpreter with no lists or supplied schedule. Compare the selected IDs, positions and heights against the corresponding benchmark export. Where automatic and catalog schedules differ, record that difference and check the numerical export using the catalog schedule. The primary numerical benchmark uses the known protocol throughout. On development data, automatic inference selected the catalog profile for all 21 observed scans and all 105 interleaved fits.

## Training controls for the remaining detector experiments

Use the previous temporal network, the original fit, the same external development scans and the same simulation seeds for all the following comparisons. Keep the 0.50 score cutoff for this part. Varying the fit is a separate comparison. Unless specified, the detector has 64 hidden channels and receives 8,000 updates with 32 examples per batch. These experiments use seed 15021. They test hypotheses with one training seed each. The replicated comparison above gives a measure of how much seed variation alone can affect the results.

- Compare `scatter25` against `block25` to isolate the geometry of the missing observations.
- Compare `gap33` against `pdz-weight` and `intensity` with linear targets, then `gap33` with curved targets (`gap-curve`) against the increased `curvature` variant. The first curved run isolates the target change. The second isolates the bend distribution within that target family.
- Vary the legacy share of the training batches in quarters of a batch of 32. The main settings use 0, 8, 16 or 24 examples from the legacy stream. Within each training, validation and test examples all use the calibrated stream. For the half-and-half mixture also test scattered gaps in that stream (`mix-scatter`) and curved trajectories in both streams (`mix-curve`), changing one factor at a time.
- Compare 8,000 against 16,000 updates of the half-and-half detector (`mix-long`). In both runs the same 300 warmup steps precede a cosine decay over the remaining updates. If resources permit, test one 128-channel detector (`mix-wide`) trained from scratch with the same mixture and 8,000 updates. It has the same output dimensions and hidden width as two combined detectors, but all its channels can interact within every residual block.

## Rechecking signal gains with raw preprocessing

For [interleaved masking at the FT1 input](results/improvement/raw-fit/summary.csv), the detector average with the previous temporal network (`balanced46-d:score30`) improved Q on all 13 changing and eight stationary development scans. Median paired changes were +0.131 and +0.183 percentage points respectively. The previous pair with the **same revised fit and cutoff** also improved on all 21 scans, by medians of +0.176 and +0.155 points. The two `v1` networks with the original fit lost 0.095 points on the changing scans. This test confirms the importance of the fit and cutoff for Q. The extra benefit of using the new detector in this comparison was in recovering positions and reducing displacement errors.

[Per-scan results](results/improvement/raw-fit/scans.csv) show one appreciable sensitivity to re-estimating the preprocessing. On the 128-pair PDZ cycle with the previous networks and revised fit, withholding raw bytes reduced Q by 0.218 points compared with masking the processed input. It still beat the original pipeline by 3.292 points on that acquisition. For the detector average the largest difference between the two masking procedures was 0.013 points.

## A reproducible legacy control

The previous production checkpoints predate the current generator options. As a separate control, train the current implementation with `--simulation legacy` at the original seed, learning schedule, batch size, feature set and width for each network. Verify the archived worker and launcher as well as the downloaded weights. The worker uses its own legacy validation and test samples in this arm. Compare these models on the same external inputs as the calibrated runs. This controls for having to retrain under today's implementation. It also checks whether an average can be recreated entirely from the available source code.

For [contiguous raw gaps](results/improvement/raw-fit-block/summary.csv), the detector average improved the median paired Q change on moving scans to +14.91 points, compared with +10.13 for the previous pair using the same fit. Directly comparing these two revised fits [scan by scan](results/improvement/raw-fit-block/scans.csv) gives a median gain of 4.58 points across a block and a loss of 0.031 points under interleaved masking. The average was better on 11 of 13 changing scans with blocks, and four of 13 with interleaved masks. Whole-trajectory localization, interpolation and extrapolation have different failure modes.

## Does the trained temporal network add to the detector?

All six combinations below use the original inference settings. The detector and temporal networks in this table use seeds 15021 and 29451, respectively, unless they are the historical checkpoints. The [measured comparison](results/improvement/temporal/summary.csv), [paired errors](results/improvement/temporal/positions.csv) and [full-path tests](results/improvement/temporal/synthetic.csv) also include the second and third mixed seeds.

| Detector | Temporal | End / 807 | Intermediate / 1,078 | ΔMAE ¹⁵N, Hz | Median ΔQ, pp | Interleaved F1 % | Curved Voigt F1 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gap33` | Previous | 738 | 972 | −0.138 | −0.032 | 85.31 | 84.17 |
| `gap33` | `gap33` | 738 | 974 | −0.190 | −0.023 | 85.30 | 82.31 |
| `gap33` | `mix50` | 737 | 972 | −0.149 | −0.022 | 85.39 | 84.15 |
| `mix50` | Previous | 743 | 981 | −0.123 | +0.042 | 86.58 | 84.80 |
| `mix50` | `gap33` | 744 | 985 | −0.178 | +0.035 | 86.63 | 82.97 |
| `mix50` | `mix50` | 743 | 980 | −0.134 | +0.035 | 86.72 | 84.85 |

Deltas in the table are relative to the original pair. For a direct comparison, keep the same detector on both sides, then restrict shift errors to names assigned by both fits. With the `gap33` detector, changing the temporal network from the previous one to `gap33` reduced nitrogen MAE by 0.051 Hz. With the mixed detector this reduction was 0.056 Hz. In exchange, full-path F1 on curved Voigt mixtures fell by 1.86 and 1.83 points. The internal `gap33` temporal test loss was 0.2151 compared with 0.2422 for `mix50` on the same simulated windows. The calibrated windows favored the network trained exclusively on that distribution.

For all three `mix50` detectors we also replaced the previous temporal network with the mixed temporal network of the corresponding seed. The changes in endpoint count were 0, 0 and −2, in intermediate count −1, 0 and −1, and in controls 0, −1 and 0. The direct median Q changes were all smaller than 0.002 points in magnitude. Subsequent detector comparisons retain the previous temporal network. For example, to reproduce the direct comparison at the first seed, use `--baseline mix50-d mix50` with the reporting module in `benchmarks/robustness/`.

## Testing the geometry of the gaps

On the first seed, moving a detector's training mask from dispersed pairs to a contiguous block improved reconstruction on [12 of 13 changing scans and all eight controls](results/improvement/shape-block/scans.csv) with block withholding. Across moving scans the median paired change was +3.88 percentage points relative to `scatter25`. The benefit depended on the location of the gap. It was +8.76 points for the missing first fifth and −0.36 points for the last fifth. The worst individual first-fifth Q remained negative at −16.91%. The [summary](results/improvement/shape-block/summary.csv) gives each comparison against the historical pair.

This is a distributional comparison. The algorithms use different numbers of random draws to select the affected rows, so equal training seeds do not keep later training populations identical. The measured files, masks and external simulations are paired exactly. To test repeatability, compare `scatter25` and `block25` again with detector seeds 15121 and 15221, on the development acquisitions only. These extra runs address the specific mask question and are excluded from model selection. Also evaluate whether using contiguous gaps for the calibrated half of `mix50` helps (`mix-block`).

The [matched synthetic tests](results/improvement/geometry/synthetic.csv) reveal a cost that is hard to diagnose from incomplete experimental lists. On full scans the two detectors were within 0.1 points of one another in whole-path F1. After hiding an interleaved fifth of the signal, the block-trained detector recovered slightly more real paths but reported many more unmatched tracks. Lowering its final cutoff did not resolve that problem.

| Mask in training | End / 807 | Intermediate / 1,078 | Controls / 490 | Complete F1 % | Gap F1 % | Interleaved precision % | Interleaved recall % | Interleaved F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dispersed `scatter25` | 746 | 977 | 483 | 90.52 | 85.72 | 95.26 | 78.11 | 85.83 |
| Contiguous `block25` | 741 | 978 | 479 | 90.45 | 81.63 | 70.39 | 80.63 | 75.17 |
| Shorter block and dispersed `gap33` | 738 | 972 | 479 | 90.40 | 85.44 | 94.97 | 77.44 | 85.31 |

The [measured comparison](results/improvement/geometry/summary.csv) and [assignment changes](results/improvement/geometry/positions.csv) use the previous temporal network throughout. Here `gap33` also changes the probability of applying a mask and its severity. Strong block reconstruction alone would give a misleading choice for general use.

## Rebuilding the predictor with freshly trained networks

The new legacy detector and temporal runs completed 8,000 updates each on a single Colab T4, with the original seeds and settings. The Python sources in each archive matched the corresponding pure calibrated `gap33` training archive. The legacy archive omitted the TOML calibration and the training command selected `--simulation legacy`. Internal model selection and testing used each arm's own generator. The [measured comparison](results/improvement/reproduction/summary.csv), [paired errors](results/improvement/reproduction/positions.csv) and [full-path tests](results/improvement/reproduction/synthetic.csv) use common inputs across arms.

| Detector | Temporal | Fit | End / 807 | Intermediate / 1,078 | Controls / 490 | Median ΔQ, pp | Interleaved F1 % | Curved Voigt F1 % |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical | Historical | Original | 733 | 967 | 479 | 0 | 85.38 | 82.86 |
| Fresh legacy | Fresh legacy | Original | 736 | 969 | 480 | +0.006 | 85.76 | 82.10 |
| `v1` | `v1` | Original | 743 | 976 | 481 | −0.095 | 84.51 | 80.53 |
| Historical | Historical | Revised | 734 | 971 | 481 | +0.176 | 85.83 | 84.39 |
| Historical + `v1` | Historical | Revised | 745 | 987 | 480 | +0.130 | 85.86 | 86.19 |
| Fresh legacy + `v1` | Historical | Revised | 746 | 989 | 480 | +0.108 | 86.50 | 86.12 |
| Fresh legacy + `v1` | Fresh legacy | Revised | 745 | 987 | 480 | +0.117 | 86.53 | 86.14 |

Here + denotes an equal average of the detector logits. The revised fit uses cutoffs 0.46, 0.15 and 0.30 and the adaptive two-axis and line corrections. Replacing both historical checkpoints in the average (`balanced46-d:score30` → `recreated-fit:score30`) left all three hit totals unchanged. It gained and lost two endpoints, four intermediate positions and one control label. On the shared endpoint assignments, displacement MAE increased by 0.070 Hz for ¹H and 0.048 Hz for ¹⁵N. The correlation changes were −0.0033 and −0.0027. Rebuilding the method from the current software reproduced much of the benefit while leaving room for variation in individual assignments.

The two original-fit retrainings also show different failure cases. The new legacy pair lost 3.37 points of Q on the 128-pair PDZ cycle. The two `v1` networks lost 3.46 points on the fast 64-pair PDZ ramp. The archived and current legacy generators sample different sequences of examples. A fixed seed and training budget alone do not reconstruct an older model.

## How much weight to give the calibrated detector

This experiment changes only the contribution of the original `v1` detector to the output logits. Its weight is complementary to that of the historical detector. Both endpoints of the comparison are individual detectors. All five runs retain the historical temporal network, revised fit and score cutoff of 0.30. The changes in MAE and Q use the original pipeline as reference. [Measured results](results/improvement/proportions/summary.csv) · [Paired assignment errors](results/improvement/proportions/positions.csv) · [Whole paths](results/improvement/proportions/synthetic.csv)

| `v1` weight | End / 807 | Intermediate / 1,078 | ΔMAE ¹H / ¹⁵N, Hz | Median ΔQ, pp | Full F1 % | Curved Voigt F1 % | Curved Voigt precision % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 734 | 971 | −0.189 / −0.100 | +0.176 | 89.51 | 84.39 | 83.36 |
| 0.25 | 738 | 978 | −0.212 / −0.182 | +0.129 | 89.86 | 85.81 | 85.45 |
| 0.50 | 745 | 987 | −0.280 / −0.214 | +0.130 | 90.37 | 86.19 | 86.04 |
| 0.75 | 741 | 982 | −0.162 / −0.191 | +0.131 | 90.80 | 85.41 | 84.71 |
| 1 | 740 | 980 | −0.151 / −0.167 | +0.141 | 91.03 | 84.50 | 83.17 |

On complete calibrated simulations, F1 increased steadily as the calibrated detector received more weight. On the curved Voigt mixtures the highest precision and F1 both came from the equal average. The same average recovered the most measured endpoints and intermediate positions among the five settings. These are development results. The historical detector alone with the revised fit still had the best interleaved signal reconstruction in this comparison.

## Changing the detector paired with the archived one

With the historical temporal network and revised fit held fixed, the second detector mattered. Using `scatter25` gave the highest gapped F1 at 86.09% while `mix50` gave the highest interleaved F1 at 86.46%. The average with `pdz-weight` had the largest median Q improvement among these pairs, +0.176 points. The historical detector alone with this fit gave almost exactly the same median improvement. The average with `v1` retained the most measured endpoints and intermediate positions among these six **averages**, and had the best precision and F1 on curved Voigt mixtures.

| Second detector at 50% | End / 807 | Intermediate / 1,078 | Controls / 490 | Gap F1 % | Interleaved F1 % | Voigt F1 % | Voigt precision % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1` | 745 | 987 | 480 | 85.48 | 85.86 | 86.19 | 86.04 |
| `gap33` | 738 | 977 | 482 | 85.77 | 86.01 | 86.01 | 85.54 |
| `scatter25` | 740 | 984 | 478 | 86.09 | 86.26 | 86.14 | 85.55 |
| `block25` | 740 | 982 | 478 | 85.69 | 85.56 | 85.67 | 84.55 |
| `mix50` | 739 | 980 | 482 | 86.00 | 86.46 | 85.90 | 84.75 |
| `pdz-weight` | 741 | 985 | 481 | 85.63 | 85.92 | 85.45 | 84.54 |

See the [measured comparison](results/improvement/detector-choices/summary.csv), [paired assignment errors](results/improvement/detector-choices/positions.csv) and [full-path tests](results/improvement/detector-choices/synthetic.csv). The `block25` average recovered much of the precision lost on interleaved simulations by the `block25` detector alone. Its interleaved precision was 93.05%, compared with 95.31% for the `v1` average.

## Changing one part of the calibrated detector training

These comparisons use the [numerical variants](#additional-training-hypotheses) at seed 15021, the historical temporal network and original inference settings. `gap-curve` changes the training option `--trajectory` from `linear` to `curved`. It uses exactly the `gap33` TOML. Both curved rows generate the intermediate positions along the acquisition that the detector sees. The supervised detector labels are still endpoints. The final row changes the numerical bend scales as well. All use the same simulator algorithms.

| Variant | End / 807 | Intermediate / 1,078 | Controls / 490 | Median ΔQ, pp | Full F1 % | Gap F1 % | Interleaved F1 % | Voigt F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gap33` | 738 | 972 | 479 | −0.032 | 90.40 | 85.44 | 85.31 | 84.17 |
| `pdz-weight` | 742 | 984 | 480 | +0.032 | 90.57 | 85.14 | 85.27 | 84.10 |
| `intensity` | 743 | 979 | 480 | +0.003 | 90.61 | 85.64 | 85.84 | 84.26 |
| `gap-curve` | 740 | 975 | 481 | −0.005 | 90.37 | 85.38 | 85.44 | 84.93 |
| `curvature` | 725 | 947 | 480 | −0.068 | 90.25 | 84.59 | 85.10 | 82.75 |

The [pooled changes](results/improvement/numerical/summary.csv) are relative to the original pair. Relative to `gap33`, oversampling PDZ gave four more endpoints and 12 more intermediate hits. Most of the difference came from GB3 (+4 and +10). PDZ itself lost one endpoint and gained two intermediate hits. Broadening the height distribution gained five endpoints and seven intermediate hits, and improved all four simulated F1 values slightly. These individual differences have a scale comparable to training seed variation in the replicated experiments.

The [full trajectory tests](results/improvement/numerical/synthetic.csv) favor training on the calibrated curves over multiplying their bend scales by three. Stronger bends raised curved Voigt precision from 86.25% to 87.41%, but recall fell from 83.65% to 78.56%. The [shared-assignment errors](results/improvement/numerical/positions.csv) also show worse nitrogen shift estimation in the stronger-bend run. We kept the measured calibration unchanged.

## Can one detector suffice with the revised fit?

This comparison uses the previous temporal network throughout. It fixes the two detection cutoffs at 0.46 and 0.15, the final cutoff at 0.30 and the adaptive two-axis and line corrections. Each single detector has width 64. The last row uses the previously selected width-128 average for comparison. [Measured results](results/improvement/single-fit/summary.csv) · [Paired assignment errors](results/improvement/single-fit/positions.csv) · [Whole paths](results/improvement/single-fit/synthetic.csv)

| Detector | End / 807 | Intermediate / 1,078 | Controls / 490 | Median ΔQ, pp | Worst ΔQ, pp | Interleaved F1 % | Curved Voigt F1 % | Curved Voigt precision % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical | 734 | 971 | 481 | +0.176 | +0.081 | 85.83 | 84.39 | 83.36 |
| `v1` | 740 | 980 | 481 | +0.141 | −0.030 | 85.51 | 84.50 | 83.17 |
| `gap33` | 738 | 979 | 477 | +0.116 | +0.059 | 85.88 | 84.67 | 83.18 |
| `scatter25` | 742 | 983 | 483 | +0.115 | +0.017 | 86.25 | 84.42 | 82.87 |
| `mix50` | 742 | 985 | 482 | +0.131 | −0.159 | 87.06 | 84.46 | 82.30 |
| `pdz-weight` | 747 | 995 | 479 | +0.171 | −0.099 | 85.42 | 83.90 | 81.59 |
| `intensity` | 744 | 985 | 479 | +0.184 | +0.063 | 86.58 | 83.76 | 81.75 |
| `gap-curve` | 743 | 982 | 482 | +0.121 | −0.066 | 86.18 | 85.80 | 84.86 |
| Historical + `v1` | 745 | 987 | 480 | +0.130 | +0.024 | 85.86 | 86.19 | 86.04 |

The `pdz-weight` detector (`pdz46-d:score30`) recovered two more endpoints and eight more intermediate positions than the average. Its advantage came with a drop of 4.45 points in curved Voigt precision. Both recovered 86.35% of simulated paths, but the single detector produced 608 unmatched predictions versus 437 for the average. The single `intensity` detector had the highest median improvement in Q. The single `gap-curve` detector came closest to matching the average on the stress test. The gap between these outcomes motivates reporting precision independently of the hit counts on incomplete measured lists.

The PDZ-weighted result is sufficiently promising to repeat with seeds 15121 and 15221. Use the already fixed settings above on development acquisitions. Like the repeated `block25` checks, this test measures reproducibility and will not select a new seed on the reserved scans.

## Raw masking of the additional candidates

Under [raw masking on development scans](results/improvement/raw-development/summary.csv), the PDZ-weighted single detector had the highest median improvement in Q when withholding a contiguous fifth of the signal, +17.37 points. The historical and `v1` average improved by +14.91 points and the average rebuilt entirely from fresh training by +13.87. The last of these lost 3.82 points on its [worst acquisition](results/improvement/raw-development/scans.csv). On the standard interleaved pattern the same three gains were +0.171, +0.131 and +0.118 points. The historical and `v1` average improved Q on every changing scan under both masking patterns. The previous pair with the revised fit also did so. The initial naming step was not involved in these measurements.

## Changing the proportion of legacy examples

The calibrated examples here use `gap33` and the remaining examples come from the current legacy simulator. Each row uses the same detector seed, 8,000 updates with 32 examples, the historical temporal network and original inference settings. There is one detector per row. The quantities below measure training mixtures. The earlier [prediction averages](#how-much-weight-to-give-the-calibrated-detector) combine the outputs of two independent detectors after training.

| Legacy share | End / 807 | Intermediate / 1,078 | Controls / 490 | Median ΔQ, pp | Worst ΔQ, pp | Full F1 % | Gap F1 % | Interleaved F1 % | Voigt F1 % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 738 | 972 | 479 | −0.032 | −0.237 | 90.40 | 85.44 | 85.31 | 84.17 |
| 0.25 | 739 | 977 | 483 | +0.003 | −0.125 | 90.66 | 85.79 | 86.17 | 83.85 |
| 0.50 | 743 | 981 | 482 | +0.042 | −0.284 | 90.53 | 85.46 | 86.58 | 84.80 |
| 0.75 | 742 | 982 | 479 | +0.035 | −0.061 | 89.89 | 85.41 | 85.96 | 84.59 |
| 1 | 737 | 970 | 480 | +0.006 | −3.623 | 89.18 | 84.07 | 85.74 | 82.19 |

The half-and-half mixture was competitive across the [measured comparison](results/improvement/mixture-shares/summary.csv) and [full-path tests](results/improvement/mixture-shares/synthetic.csv). Moving from one half to three quarters exchanged one endpoint hit for one intermediate hit and reduced the worst Q loss by 0.223 points. The two fits improved nitrogen displacement MAE by 0.123 and 0.107 Hz, with small losses of 0.0018 and 0.0015 in proton correlation on [shared assignments](results/improvement/mixture-shares/positions.csv). The mean recall difference was smaller than the variation between `mix50` training seeds. The pure legacy row also changed the internal validation distribution.

## Combining contiguous and dispersed gaps in training

The earlier `block25` run gained 18.04 points of median paired Q for contiguous holdouts but lost over ten points of interleaved full-path F1 against `scatter25`. The next test mixed in legacy examples with independently missing observations. These examples also differ in simulated populations, noise and line shapes. The effect of mixing cannot be attributed exclusively to the masks.

| Calibrated source | Legacy examples / 32 | Raw block median ΔQ, pp | Interleaved precision % | Interleaved recall % | Interleaved F1 % | Voigt F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gap33` | 0 | +15.64 | 94.97 | 77.44 | 85.31 | 84.17 |
| `gap33` | 16 | +15.28 | 95.22 | 79.37 | 86.58 | 84.80 |
| `scatter25` | 0 | +13.02 | 95.26 | 78.11 | 85.83 | 84.49 |
| `scatter25` | 16 | +11.30 | 95.48 | 78.58 | 86.21 | 83.71 |
| `block25` | 0 | +18.04 | 70.39 | 80.63 | 75.17 | 81.32 |
| `block25` | 16 | +17.34 | 91.91 | 79.66 | 85.35 | 85.24 |

The mixed `block25` treatment, `mix-block`, recovered much of the lost precision on interleaved gaps and retained a large gain on [raw block reconstruction](results/improvement/mixed-gaps/summary.csv). Its worst [block change](results/improvement/mixed-gaps/scans.csv) among changing scans was +3.95 points. It was less successful on [complete measurements](results/improvement/mixed-masks/summary.csv) with 738 endpoints and 977 intermediate hits compared with 743 and 981 for the `gap33` mixture. The [paired shifts](results/improvement/mixed-masks/positions.csv) and [full-path tests](results/improvement/mixed-masks/synthetic.csv) retain the original fit and temporal network.

## Fixed shortlist for confirmation

**Decision recorded on 30 December 2026 at 04:20 UTC, before evaluating any of these methods on the reserved scans in this study.** The [frozen settings](results/improvement/frozen.csv) identify both weight files by SHA-256, the inference arguments and the final cutoff. All nine recipes have been checked against the existing development outputs. The two reporting cutoffs on the primary fit share one estimation run.

The **primary comparison** is `balanced46-d:score30` against `previous`. The equal detector average improved both recalls, both displacement errors and both correlations in development. It maintained whole-path precision on the curved Voigt test and improved interleaved reconstruction in every changing development scan. The result also held in direction for two additional detector seeds. The highest single-model recall came at a larger cost in simulated precision.

- Evaluate `previous46-h:score30` and `balance-d` to separate fit and detector changes. Report `balanced46-d:score40` as cutoff sensitivity only.
- Evaluate `v1` as the original calibrated retraining and `mix50-d` as the repeated mixed-training intervention. Both retain the original fit and cutoff.
- Evaluate `pdz46-d:score30` as the high-recall single detector and `recreated-fit:score30` as the version that can be trained entirely with the current source. These are secondary comparisons.
- Preserve the original split. Compare all nine recipes on the 19 reserved scans and fresh unconditioned and Voigt simulations. Compare selected methods on additional raw masks, reference-conditioned simulations and GB1 perturbations. Give the primary comparison the full set of checks. Report combined results only alongside the reserved results.
- Keep the two capacity and duration controls and the extra mask and weighting seeds separate. They are still running or planned. Use them on development data to answer their own questions. They cannot change this shortlist or its inference settings.

The main question is whether the position improvements extend to the reserved acquisitions while preserving shift accuracy and reconstruction. Check both kinds of recall, the MAE and correlation for each nucleus, the median and individual changes in Q, controls and full simulated path precision. If support is mixed, report the trade-offs and retain the established default. These checks use the same proteins as development and include acquisitions from earlier published comparisons. They are internal replication tests.

## Training mixtures under the revised fit

The same [mixture comparison with the revised fit](results/improvement/mixture-fit/summary.csv) used cutoffs of 0.46, 0.15 and 0.30 and the original temporal network. Here the legacy share refers to examples in a training batch. All gains in Q and changes in correlation are relative to the original predictor with its original settings. The last row uses the primary detector average as a reference.

| Detector | End / 807 | Intermediate / 1,078 | Controls / 490 | Δr ¹⁵N | Median ΔQ, pp | Interleaved F1 % | Curved Voigt F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% legacy | 738 | 979 | 477 | +0.0180 | +0.116 | 85.88 | 84.67 |
| 25% legacy | 744 | 988 | 483 | −0.0019 | +0.122 | 86.87 | 85.15 |
| 50% legacy | 742 | 985 | 482 | +0.0134 | +0.131 | 87.06 | 84.46 |
| 75% legacy | 741 | 979 | 479 | +0.0120 | +0.195 | 86.40 | 84.57 |
| 100% legacy | 736 | 976 | 480 | +0.0045 | +0.181 | 86.29 | 84.85 |
| 50%, curved | 735 | 973 | 480 | +0.0000 | +0.149 | 86.71 | 86.70 |
| 50%, block | 739 | 983 | 479 | −0.0103 | +0.178 | 85.25 | 84.88 |
| Detector average | 745 | 987 | 480 | +0.0231 | +0.130 | 85.86 | 86.19 |

The best mixture for hit counts used one quarter legacy examples. It recovered one more intermediate and three more control positions than the detector average. On [shared endpoint assignments](results/improvement/mixture-fit/positions.csv) its gains in ¹H and ¹⁵N MAE over the original predictor were 0.177 and 0.098 Hz, compared with 0.280 and 0.214 Hz for the average. Changing both training streams to curved targets increased [curved Voigt F1](results/improvement/mixture-fit/synthetic.csv) by 2.24 points at the cost of seven endpoint and twelve intermediate hits relative to linear training with the same mixture. These are development results from the first seed.

## Training for longer or increasing detector width

All four runs drew half the training examples from the legacy stream. The calibrated half used `gap33`. The [measured comparison](results/improvement/capacity/summary.csv) kept the original temporal network and original inference settings. The detector test in the fourth column uses each network's own validation cutoff on 1,024 small simulated examples. The [full-path tests](results/improvement/capacity/synthetic.csv) use the same complete spectra, masks and Voigt mixtures across methods.

| Detector | Channels | Selected / trained steps | Detector F1 % | End / 807 | Intermediate / 1,078 | Controls / 490 | Median ΔQ, pp | Full F1 % | Gap F1 % | Interleaved F1 % | Curved Voigt F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mix50-d` | 64 | 8,000 / 8,000 | 84.94 | 743 | 981 | 482 | +0.042 | 90.53 | 85.46 | 86.58 | 84.80 |
| `mix-curve` | 64 | 8,000 / 8,000 | 84.32 | 735 | 967 | 479 | −0.008 | 90.10 | 85.55 | 86.37 | 85.49 |
| `mix-long` | 64 | 15,000 / 16,000 | 86.51 | 745 | 977 | 482 | +0.051 | 90.64 | 86.09 | 86.74 | 83.99 |
| `mix-wide` | 128 | 8,000 / 8,000 | 86.49 | 740 | 978 | 481 | +0.051 | 90.83 | 86.59 | 86.92 | 83.30 |

The two larger training budgets gave similar detector F1. Doubling the number of updates raised detector recall from 76.61% to 79.17% while precision stayed at 95.34%, close to the original 95.32%. Doubling width increased recall to 79.90% and reduced precision to 94.26%. The wider single network had 1,488,390 trainable parameters compared with 375,558 for the smaller one. The detector average in the primary candidate also has 128 channels, but the two sets of hidden channels operate independently.

The [paired displacement results](results/improvement/capacity/positions.csv) illustrate a transfer problem. The wide detector gave the best calibrated full-path scores in this comparison. Its ¹⁵N correlation on measured endpoints fell by 0.0337 relative to the original predictor. On the 778 labels shared directly with `mix50-d`, ¹⁵N r fell from 0.8247 to 0.7797. The largest increases in absolute error were on E67H-H in the PDZ exponential scan to 37.7 °C and V54N-H in the corresponding GB3 scan. For the first label, the reference displacement was +6.63 Hz and the wide network's fitted path gave −52.41 Hz. All reported metrics retain those cases. The longer run reduced the worst Q loss relative to the original predictor from 0.284 to 0.018 points but lost 0.81 points of curved Voigt F1 relative to `mix50-d`.

The comparisons use one training seed per change and remained on development data. They support checking experimental displacement and outliers alongside the training loss and synthetic scores.

## Repeating the gap and protein weighting tests

We repeated training with detector seeds 15021, 15121 and 15221, keeping the previous temporal network throughout. Every comparison in this section uses development acquisitions only. These repetitions were excluded from the [fixed shortlist](#fixed-shortlist-for-confirmation). The [per-seed measured results](results/improvement/repeated/summary.csv) and [trajectory results](results/improvement/repeated/synthetic.csv) give counts on the same reference lists and simulated populations.

### Dispersed and consecutive gaps

With original inference, changing the shape of the missing portion had little effect on average endpoint hits or complete-scan F1. The consequences for incomplete scans were much larger. The following entries are means over the three training seeds.

| Mask during training | End / 807 | Intermediate / 1,078 | Controls / 490 | Complete F1 | Simulated gap F1 | Interleaved precision | Interleaved recall | Interleaved F1 | Curved Voigt F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dispersed | 741.3 | 971.7 | 480.3 | 90.42% | 85.57% | 95.22% | 78.18% | 85.86% | 84.27% |
| Consecutive | 741.0 | 976.7 | 480.3 | 90.48% | 81.41% | 68.66% | 80.21% | 73.98% | 80.17% |

With a fifth of the observations missing at regular intervals, the block-trained detector lost 10.67, 12.38 and 12.58 points of full-path F1 against the dispersed-mask detector. All three runs showed slightly higher recall and substantially more unmatched tracks. The precision loss is reproducible even though the number of training rows hidden by each mask was the same.

On measured scans with [a consecutive fifth withheld before preprocessing](results/improvement/repeated-blocks/scans.csv), the gain was equally consistent. Comparing block training directly to dispersed training on the same scan, it improved Q for 12 of 13 changing scans on **each** seed. The median gains were +3.88, +2.65 and +2.45 points. The corresponding gains on the eight controls were +4.46, +1.31 and +1.61 points. The [summary](results/improvement/repeated-blocks/summary.csv) compares both treatments to the historical detector. The [section scores](results/improvement/repeated-blocks/blocks.csv) show where the gaps occurred. A simulator intended for both sampling patterns needs to expose the detector to both during training.

### Weighting PDZ more heavily

The PDZ-weighted detectors were especially informative about seed dependence. Each used the same calibrated distribution, increasing the sampling weight for the PDZ protocols. All three improved median interleaved reconstruction with the ordinary fit. The trend persisted with the revised fit, but the improvement in the number of measured hits was much larger on the first seed.

| Seed | Fit | End / 807 | Intermediate / 1,078 | Controls / 490 | Median ΔQ, pp | ΔMAE ¹⁵N, Hz | Δr ¹⁵N |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 15021 | Original | 742 | 984 | 480 | +0.032 | −0.161 | +0.0213 |
| 15121 | Original | 742 | 979 | 479 | +0.038 | −0.195 | +0.0173 |
| 15221 | Original | 738 | 966 | 482 | +0.044 | +0.082 | −0.0473 |
| 15021 | Revised | 747 | 995 | 479 | +0.171 | −0.249 | +0.0255 |
| 15121 | Revised | 739 | 979 | 478 | +0.159 | −0.230 | +0.0192 |
| 15221 | Revised | 740 | 976 | 482 | +0.181 | +0.041 | −0.0481 |

Differences are relative to the original predictor with its original settings. The [shared-assignment errors](results/improvement/repeated/positions.csv) show a deterioration in ¹⁵N shifts for the third seed with either fit. With the revised fit, V54N-H on the 128-pair GB3 exponential scan to 37.7 °C moved by −33.88 Hz against a reference shift of +13.82 Hz. K2N-H on the fast 64-pair PDZ ramp moved by −8.12 Hz against +35.79 Hz. Both had been recovered by the original pair. The two large errors remain in all summaries.

### Do the other two seeds correct the large errors?

We combined the three sets of 64 channels and averaged their output logits equally before decoding the peaks. The resulting 192-channel detector, `pdz3-fit:score30`, uses the revised fit and the original temporal network. We evaluated it on the same 21 development acquisitions and kept the reserved comparison fixed.

| ¹⁵N displacement | Reference | Original | Seed 15021 | Seed 15121 | Seed 15221 | Three-seed average | Primary candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB3 V54N-H | +13.82 | +10.77 | +5.71 | Unmatched | −33.88 | Unmatched | +10.60 |
| PDZ K2N-H | +35.79 | +35.54 | +35.72 | +36.17 | −8.12 | +34.98 | +36.19 |

Values are in Hz. The three-seed average corrected K2N-H and left V54N-H without a starting match. An unmatched label remains a miss in recall and drops out of paired displacement errors. This matters when interpreting the 0.194 Hz lower ¹⁵N MAE and the 0.0161 higher correlation relative to the original pair. It recovered 738 endpoints, 979 intermediates and 479 control positions. The primary candidate recovered both labels with fewer detector channels.

On the [96 curved Voigt mixtures](results/improvement/pdz-average/synthetic.csv), this average recovered 2,703 of 3,120 complete paths with 506 unmatched predictions. Its F1 of 85.42% was slightly above the best of its component networks at 85.34%. The primary candidate recovered nine fewer paths with 69 fewer unmatched predictions and reached 86.19% F1. See the [complete-scan comparison](results/improvement/pdz-average/summary.csv) and [paired displacement errors](results/improvement/pdz-average/positions.csv). This additional check concerned naming and full paths. It did not repeat masked-signal reconstruction.
