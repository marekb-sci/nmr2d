# Making simulated HSQC acquisitions resemble the measurements

This is the **original diagnostic study**. Its generator descriptions and samples refer to the legacy training distributions. The [calibrated simulation guide](simulation.md) documents the implementation, tests with measured spectra, and remaining gaps. The original model checkpoints remain unchanged.

## Recommendation

**Follow-up.** The [calibrated retraining study](retraining.md) tests the new online simulation and compares temporal corrections on cached windows from fitted synthetic scans. The [subsequent experiments](improvement.md) cover repeated training seeds, missing data, mixtures of training distributions and the contributions of each network. The design below describes the earlier recommendations.

Start by changing **what the temporal network is asked to correct**. Generate a complete mixed-domain acquisition, run the real detector and first signal fit, then extract the same moving, neighbor-subtracted windows that the temporal network receives during inference. Keep the existing spline estimator unchanged during this experiment.

The strongest measured differences are in apparent height evolution, the severity of simulated bends, and correlations between neighboring proton samples. The stable controls also suggest distinct linewidth distributions across collections. A more sophisticated line shape alone is unlikely to address all four differences. For temperature, preserve the five controlled linear ramps as a separate calibration group and investigate lag on the remaining protocols independently.

At the time of this audit the recommendations had yet to be tested by retraining. The original checkpoints predate the explicit generator options. The numerical comparisons below describe the training environment at the time of this audit. They cannot reconstruct the exact batches used to train those checkpoints.

## 1. What the existing comparison tells us

The [temporal ablation](ablations.md#detection-and-temporal-prediction) holds the detector and spline families fixed. On 24 changing-temperature acquisitions, adding temporal prediction gave the following results.

| Outcome | Splines | Splines with temporal network |
| --- | ---: | ---: |
| Eligible hot positions within tolerance | 1,393 / 1,509 | 1,396 / 1,509 |
| Intermediate positions within tolerance | 1,755 / 1,913 | 1,758 / 1,913 |
| Hot ¹H displacement MAE, Hz | 4.075 | 4.063 |
| Hot ¹⁵N displacement MAE, Hz | 2.935 | 2.981 |
| Median withheld signal energy explained | 97.85% | 97.85% |
| Whole-path F1 on curved, variable-height simulations | 0.804 | 0.829 |

Of the three additional hot hits, two were previously unmatched. The per-fit MAEs use slightly different assigned subsets. The median paired signal improvement was only 0.00294 percentage points, despite improvement in 21 of 24 scans. See the [measured comparisons](results/ablations/measured.csv) and [signal comparisons](results/ablations/signal.csv).

Three explanations remain plausible. The network may see unrealistic inputs during training. Real trajectories may be close enough to straight that splines already recover most resolvable movement. Finally, the optimizer may converge to similar solutions from either initialization. The simulated F1 checks both axes at every increment and penalizes extra detections, whereas experimental lists sample a few temperatures. The difference between these metrics cannot identify a cause.

## 2. Evidence from this collection

The audit covers 17 GB3, 12 PDZ and 11 GB1 acquisitions, including 16 stable controls. Calculations use the [catalogued frequency frames and quadrature modes](results/inputs.csv). Protein, preparation, hardware and processing differ together, so a group difference cannot be attributed to protein alone. All positions below retain their supplied reference frame.

### 2.1 Apparent height changes are much more often downward

For each named peak, divide its median height in the last quarter by its median height in the first quarter. This avoids giving the first pair disproportionate weight. For cycles it compares the end of cooling to the start. The experimental values in this table are **fitted proxies** from the curved variable-height model, conditional on successful starting assignment.

| Changing scans | Named tracks | Ratio, 10th / median / 90th percentiles | Ratio above 1 | Median of track mean heights, noise units |
| --- | ---: | ---: | ---: | ---: |
| GB3 | 577 | 0.27 / 0.58 / 0.78 | 5 | 46.0 |
| PDZ | 620 | 0.24 / 0.48 / 0.70 | 12 | 11.7 |
| GB1 | 266 | 0.64 / 0.81 / 0.86 | 3 | 21.1 |
| Temporal generator, 64 pairs | 1,024 | 0.20 / 0.92 / 2.23 | 394 | — |

Only 20 of 1,463 fitted tracks (1.37%) finished stronger by this definition, compared with 38.5% of simulated targets. The simulated batch includes the generator’s full schedule mixture, including controls. A separate 128-pair draw with the same seed gave nearly identical ratios. This is a large discrepancy worth testing. The fits may suppress unusual envelopes, and the synthetic labels are noiseless, so 1.37% should **not** become a fixed prior.

In `nmr_learning/sequence_data.py`, the temporal generator gives equal probability to six envelope families, including growth and transient gains. Its central intensity scale is sampled log-uniformly from approximately 2.2 to 121 noise units. In `nmr_learning/synthetic.py`, detector training favors a decaying envelope. This creates a difference between the two training tasks as well as a difference from the measurements.

**Proposed change.** Separate intrinsic intensity, indirect attenuation and processing. For increment $j$ acquired at laboratory time $\tau_j$, use

$$
A_{pj}=G_j I_p(T(\tau_j))\exp[-R^{\rm eff}_{2,N,p}(T(\tau_j))t_{1j}].
$$

Here $G_j$ captures shared receiver or preparation variation. Estimate effective decay first from stable scans. Learn the distribution of temperature-dependent relative intensity from repeated labels after accounting for scan gain and decay. Retain rare dips, growth and weak peaks as explicitly labeled stress cases. Distinguish constant **intrinsic intensity** with relaxation from the existing constant **observed height** control. Keep both controls available.

The measured indirect evolution spans are approximately 28.8–30.0 ms for 64 pairs and 58.0–59.6 ms for 128 pairs. An envelope expressed solely in normalized acquisition order implies a different physical decay rate when this span doubles. Use the actual dwell and delay for each acquisition. The effective rate may also include sequence-specific losses.

### 2.2 Line shape and width differ across collections

I screened assigned stable-control peaks for isolation, then estimated the leading complex signal component of a 13-column window by singular value decomposition. This uses the measured FT1 directly, independently of the trajectory network. I fitted a symmetric Gaussian–Lorentzian mixture to the magnitude of the leading direct profile. The width is the nominal half-width at half maximum in direct pixels. The mixture fraction is the Gaussian weight in a weighted sum.

| Stable control group | Accepted peak–scan windows | Width, 10th / median / 90th percentiles | Median Gaussian weight | Median late / early height |
| --- | ---: | ---: | ---: | ---: |
| GB3, 64 pairs | 21 | 2.27 / 2.55 / 2.93 | 0.49 | 0.68 |
| PDZ, 128 pairs | 10 | 1.94 / 2.12 / 2.43 | 0.35 | 0.39 |
| GB1, 64 pairs | 29 | 0.94 / 1.07 / 1.66 | 0.84 | 0.88 |

The temporal simulator starts each line with a width uniform between 1.3 and 2.3 pixels and a Gaussian weight centered on 0.5. Both the GB3 and GB1 medians fall outside that initial width interval. Direct digital resolution also differs, approximately 0.00782 ppm/pixel for GB3 and PDZ and 0.00978 for GB1. These 60 windows favor strong, isolated, nearly rank-one signals. Repeated labels and differing evolution spans limit interpretation. The mixture weight is a descriptive fit parameter, not a measured relaxation mechanism.

**Proposed change.** Record direct acquisition length, dwell, window, zero fill and phase convention per scan. In representative processing scripts for all three collections, the direct dimension uses solvent suppression, a cosine window, zero filling to 2,048 points, Fourier transformation and phase correction. Model a direct time-domain line before processing,

$$
s_{pj}(t_2)=A_{pj}\exp(-R^{\rm eff}_{2,H,p}t_2-b_p t_2^2)
\exp\{i[2\pi\nu_{H,pj}t_2+2\pi\nu_{N,pj}t_{1j}+\phi_p]\}.
$$

Apply the actual direct window and acquisition truncation before zero filling. A product of exponential and Gaussian decays yields a Voigt convolution in the ideal infinite-duration limit. The current pseudo-Voigt is a weighted *sum* of frequency-domain profiles. Compare both against held-out stable complex lines, including wings, skew and phase residuals. Avoid applying apodization a second time to an already processed empirical kernel.

For fast training, cache oversampled processed line kernels indexed by acquisition family and width, then shift and interpolate them. Preserve a smaller full time-domain simulator for independent tests. Reserve exchange simulations for peaks with reproducible broadening, asymmetric lines or correlated height and shift changes. [Waudby et al., Two-Dimensional NMR Lineshape Analysis](https://www.nature.com/articles/srep24826) show why pulse-sequence evolution matters for exchange-sensitive peak shapes.

### 2.3 Background samples are correlated along ¹H

I measured the real part of the normalized complex correlation between neighboring columns in a background band from −2.5 to −1.5 ppm, pooling rows within each scan. The table gives medians across scans. A second band from −1.5 to −0.5 ppm and a clipped real-channel calculation checked sensitivity to outliers.

| Group | Adjacent ¹H pixels | Two pixels apart | Adjacent indirect rows | Adjacent pixels, second band |
| --- | ---: | ---: | ---: | ---: |
| GB3 | 0.568 | 0.062 | 0.016 | 0.592 |
| PDZ | 0.554 | 0.030 | 0.007 | 0.561 |
| GB1 | 0.595 | 0.194 | −0.015 | 0.585 |

The clipped real-channel adjacent correlations were 0.572, 0.556 and 0.582 respectively. The effect therefore survives both checks. These are background statistics, which may include coherent artifacts. They do not measure raw receiver noise in isolation.

Both generators initially add independent complex Gaussian samples in the direct frequency domain. Temporal training then interpolates the window, which itself creates correlation. Experimental windows inherit the measured correlation *before* interpolation. Matching raw FT1 statistics and checking the final 17-column network inputs are separate steps.

**Proposed change.** Add noise before the direct processing transform or sample complex background blocks from training acquisitions. Preserve the two quadratures and contiguous columns. Compare lag covariance, quadrature imbalance, upper tails and residual spectral power after demodulation and interpolation. Keep the noise model separate from structured errors left by a misfit neighbor. [Practical aspects of machine learning for biomolecular NMR peak picking](https://pmc.ncbi.nlm.nih.gov/articles/PMC9246764/) discuss the success of simpler simulations for detection. Whether these effects matter for phase-sensitive trajectory correction requires a paired experiment.

### 2.4 Stable lists show much smaller bends than many training examples

I intersected assignments across every available temperature within each collection, then interpolated the two endpoint positions linearly in nominal temperature. The table shows absolute deviations from that chord at 30 and 35 °C for the 25–37.7 °C GB3 and PDZ intervals and the 25–40 °C GB1 interval. Each entry gives median / 90th percentile in ppm. This is a per-axis departure at a specified fraction, which can include a change in speed along the line.

| Source | Complete labels or trajectories | ¹H deviation | ¹⁵N deviation |
| --- | ---: | ---: | ---: |
| GB3 | 52 | 0.0040 / 0.0054 | 0.0118 / 0.0216 |
| PDZ | 81 | 0.0008 / 0.0025 | 0.0042 / 0.0137 |
| GB1 | 49 | 0.0010 / 0.0020 | 0.0102 / 0.0352 |
| Curved temporal targets, linear heating, 64 pairs | 373 | 0.0062 / 0.0187 | 0.0348 / 0.1087 |

For the generated paths, sample the nearest increments to the GB3/PDZ fractions and use the ETH pixel spacing. The synthetic population spans different displacements and does not condition on this temperature interval. Stable lists can miss transient departures, and complete labels favor easier peaks. Consequently these values establish a discrepancy in the sampled examples, without measuring the full experimental distribution of curvature.

For GB3, the median **signed** ¹H deviations are +0.0028 and +0.0048 ppm at the two interior temperatures. This common component is substantial. In the uncorrected 25–37.7 °C lists the median ¹H slopes are +6.69 ppb/K for GB3 and +6.06 ppb/K for PDZ. Reference drift can influence these slopes. [Trainor et al., Temperature dependence of NMR chemical shifts](https://doi.org/10.1002/pro.3785) discuss temperature-dependent referencing, uncertainty and tests for departures from linearity.

**Proposed change.** Sample a scan-wide reference offset plus a joint distribution of residue-specific H and N slopes in ppm/K. Estimate slope covariance and curvature after separating the common component. Fit a straight line first. Allow small smooth departures with shrinkage toward zero, and retain a distinct challenge set with strong bends or hysteresis. Compare raw and independently reference-corrected lists. Blind median subtraction can also remove genuine common molecular motion. Do not infer hysteresis from static lists alone.

### 2.5 Temperature alignment requires a separate control

There are three clocks. The sample experiences laboratory time $\tau_j$, the nitrogen phase depends on $t_{1j}$, and the proton FID evolves over $t_2$. Build the thermal schedule in laboratory time and evaluate it at the actual acquisition times, including delays and averaging, before mapping it to the indirect grid.

I treated the five controlled linear protocols as linear in acquisition order. For each scan I fitted an offset and scale between the inferred proton-envelope displacement and the prescribed linear ramp. The residual RMS divided by the absolute fitted full-range displacement was:

| Controlled scan | Normalized RMS |
| --- | ---: |
| GB3, 64 pairs | 2.4% |
| GB3, 128 pairs | 1.3% |
| GB3, 128 pairs, slow | 0.9% |
| PDZ, 64 pairs, fast | 4.5% |
| PDZ, 128 pairs, fast | 3.6% |

These are discrepancies in a collective **motion proxy**. They are not temperature calibration errors. Peak-specific slopes, changing heights, overlaps and reference drift affect the proxy even under perfect temperature control. The fast PDZ experiments are good tests of these confounders. For the 16 catalogued exponential rises the fitted common fraction first reaches 0.5 between 7.9% and 19.0% of the acquisition. This descriptive range comes from the fitted model itself.

**Proposed change.** Keep known linear schedules exact in a baseline set. For the other acquisitions, test lag, incomplete equilibration, cooling and common drift as separate factors. Model the commanded temperature, the actual sample temperature and the noisy schedule supplied to the estimator separately. Derive correlated schedule errors by running the same estimator used during inference on simulated spectra. Use independent temperature logs or a calibrated internal reference in a repeat experiment to distinguish true lag from shift misreferencing. I did not establish an independent per-increment thermometer trace for this collection. [An experimental temperature-jump NMR study](https://pubmed.ncbi.nlm.nih.gov/25616187/) illustrates why response time and temperature gradients should be characterized for the specific apparatus. Its heating rates should not be transferred to these scans.

## 3. The most direct test of the temporal network

In `nmr_learning/sequence_data.py`, a synthetic target is perturbed around an imperfect coarse path. Up to three artificial neighboring lines are added. In `nmr_tracks/neural.py`, refined inference extracts a moving window from the current residual plus the selected fitted peak. The remaining neighbors are often subtraction errors. Such errors can have either sign, phase structure and strong correlation with the seed error. This difference is especially relevant to a network trained to correct a coarse fit.

The 24 changing scans had no entirely missing quadrature pairs in the saved analysis grid. In the generator sample, 47.1% of 64-pair examples and 47.5% of 128-pair examples contained at least one masked pair. Retain gaps for robustness and for the masked-signal benchmark, but track clean and gapped performance separately.

### Recommended experiment sequence

1. **Diagnose the current model before training.** Fix detector candidates, starting identities, score cutoff and source spectra. Save coarse positions, direct temporal proposals, spline fits without temporal input and final refined fits. Compare proposal error and change after optimization. Cross temporal initialization on/off with the learned nitrogen prior on/off. A useful proposal that disappears after refinement calls for a different intervention than a biased proposal.
2. **Train on realistic coarse-fit residuals.** Generate whole scans with known identities, fit them with the frozen detector and initial optimizer, match candidates to truth once, then construct the actual 39-channel temporal inputs. Cache candidate errors, residual neighbors and signal scales. Keep ambiguous and failed detections in a separate detection audit. A temporal correction cannot recover a missing input candidate.
3. **Vary one generator component at a time.** Compare current training with residual-matched windows, empirical height/decay, calibrated motion, correlated noise, processed lines and protocol-specific schedules, then combine the successful changes. Hold training budget, architecture, detector, evaluation scans and random seeds fixed. Repeat promising comparisons across at least three training seeds. Include a freshly trained original-generator baseline to avoid confusing a checkpoint change with a simulator change.
4. **Use real backgrounds with known changes.** Extend the [stepped-control and gain tests](evaluation.md#can-a-track-stay-near-the-correct-reference-on-a-temperature-plateau). Inject known weak and strong peaks into reserved experimental FT1 backgrounds. Use a held-out measured line kernel or an independent time-domain renderer. Test crossings, weak starts, isolated dips and monotone decays. Add a peak-specific perturbation because the existing global gain test scales noise and every peak together.
5. **Validate transfer.** Keep complete acquisitions and related reference lists together in each split. Fit simulator parameters on two proteins and rotate the third as an exploratory holdout. GB1 also changes acquisition conditions, so report its results separately. A new protein or prospectively held acquisition series is needed for an independent confirmation.

### Decision criteria

| Question | Paired measurement |
| --- | --- |
| Are the network inputs more realistic? | Compare residual window covariance, amplitude ratios, line widths, gap rates and coarse-fit error by instrument, overlap and strength. |
| Does the temporal proposal improve? | Position RMS by nucleus and acquisition quarter, normalized height RMS, fraction of whole-path hits on injections and independently rendered scans. |
| Does the improvement survive optimization? | Same candidates, with and without the network. Record initial and final errors separately. Also report full-pipeline detection and assignment changes. |
| Does it help real measurements? | Fixed-label errors in Hz, intermediate hits, withheld complex signal and repeatability. Report paired per-scan changes and training-seed spread. |
| Is the network inventing bends? | False bends in stable controls and genuinely straight simulated paths, especially for early ¹⁵N and overlapping lines. |

If direct proposals improve but the final scores remain tied, test whether the network reduces the number of optimization sweeps needed for equivalent accuracy. If gains occur only on strongly curved artificial examples, retain the temporal model as an optional component until the relevant experimental conditions can be demonstrated.

## 4. Audit details for replication

- **Inputs.** Root catalogs `experiments.csv` and `gb1.csv`. Use the mode in `docs/results/inputs.csv`, full FT1 proton range and audited GB1 carriers. The measured overlays and fitted-height summaries use the local `runs/publication/curved-variable/paired/` directories. The FT1 data and run directories are local resources. No raw measurements are included here.
- **Background.** Select the stated open ppm intervals. For lag $k$, flatten the two aligned complex slices, center each, normalize by its own standard deviation and take the real part of their correlation. Compute the median across files. The clipped check clips the real channel to ±3 noise units before repeating the adjacent-column calculation.
- **Stable lines.** Use labels in 5.9–11.4 ppm with no other listed proton closer than eight direct pixels, irrespective of nitrogen. Extract ±6 columns around the nearest direct coordinate. Require the largest squared singular value to account for at least 90% of the squared Frobenius norm. Fit the magnitude of the first right singular vector times its singular value divided by the square root of the number of pairs. Minimize unweighted squared error with nonnegative scale, center within ±2 pixels, half-width 0.25–6 pixels and Gaussian fraction 0–1. Use the magnitude of the first left singular vector for the late/early ratio. Selection by rank and list completeness can bias this small sample.
- **Motion.** Use `nmr_tracks/temperature.py` function `envelope_shift` in the 5.8–11.5 ppm band and the saved motion fractions in `runs/publication/curved-variable/raw/`. Compute the first half-rise index divided by $N-1$. For the list analysis use every label shared across six GB3, four PDZ or six GB1 reference temperatures, without any trajectory-based assignment.
- **Synthetic targets.** From `nmr_learning/sequence_data.py` instantiate a fresh `SeriesSimulator("cpu", 347, trajectory="curved", amplitude="variable", simulation="legacy")` per length. Draw `sample(1024, n)` with $n=64,128$. Exponentiate the third target channel for height ratios. Use the physical `path` on the linear schedule subset for chord departures, with $g=j/(n-1)$ and the nearest indices to $5/12.7$ and $10/12.7$. The two lengths reuse seeds and are not independent replicates.
- **Scope.** The calculations are descriptive checks of the available data and current simulator. No new training, independent temperature calibration, or causal test of the proposed changes was performed.
