# Simulating changing-temperature HSQC spectra

Run the calibrated simulator to get a complete acquisition with a known position and height for every resonance at every quadrature pair. It models the GB3, PDZ and GB1 collections in this project. A simulation takes its experimental settings from a preset or the command line. The default run needs neither measured arrays nor trained networks.

The [step-by-step guide](spectrum-generation.md) follows one peak through the calculation and lists the source, units and sampling distribution of the parameters. The default [calibration](../nmr_learning/calibrations/v1.toml) reproduces the numerical behavior of revision `61cd31b`. Use `--calibration PATH` on generation, fidelity, window and calibrated training commands to select a complete alternate snapshot. The [worked example](backlog/separate-simulation-calibration.md#compare-two-calibrations) changes only the PDZ echo side-pair gain.

On a **19-scan internal check**, the calibrated generator reduced mean absolute error on all 21 original spectral measures compared with the earlier crowded simulations. **19 improvements** persisted when omitting any one check scan. The mean distance between 2D power distributions fell from **193.0 to 79.7 Hz**. Giving the simulator a stable starting list reduced it further to **56.8 Hz**. This measures the spatial distribution of signal. A single peak can be misplaced even when that distribution matches closely.

For the **11 changing-temperature scans** in that check, a separate stationary FT1 and its starting list reduced the distance to **37.8 Hz**, compared with **57.6 Hz** with the list alone. The extra input improved spatial agreement in every one of those scans.

## Generate a scan

Run from the project root and use fresh output directories. See [the catalog](results/inputs.csv) for the 40 names accepted by `--like`. The two root catalogs `experiments.csv` and `gb1.csv` supply the nominal temperatures. The GB1 preset uses the same common carrier labels as the experimental analysis.

```bash
uv run --locked python -m benchmarks.generate --out runs/gb3-simulation \
  --like GB3/25_to_45_unstable_128_t1_points --seed 347

uv run --locked python -m benchmarks.generate --out runs/pdz-cycle \
  --protein PDZ --profile cycle --pairs 64 --seed 347

uv run --locked python -m benchmarks.generate --out runs/gb1-control \
  --protein GB1 --profile control --start-c 40 --amplitude intrinsic
```

Each chosen output directory contains the following files.

| File | Meaning |
| --- | --- |
| `test.ft1` | Direct-real NMRPipe data. Each of 64 or 128 complex ¹⁵N pairs occupies two rows of 2,048 proton samples. |
| `test.ft2` | Signed, conventional plane on a 1,024 × 2,048 grid, using the project's standard indirect cosine window and half first point. |
| `start.list` and `hot.list` | Incomplete SPARKY lists at the first and hottest scheduled pairs, even if masked. A stationary control uses the final pair for the latter. |
| `temperatures.txt` | Simulated sample temperature in °C, one value per pair including gaps. |
| `simulation.json` | Seed, settings, resolved timing, achieved start and peak temperatures, hottest index, scaling, quadrature error, reference provenance, calibration identity and algorithm revision and digest. |
| `calibration.toml` | Exact numerical settings used to generate this acquisition, including comments. |
| `truth.csv` | One row per peak and increment, including unobserved pairs and unnamed peaks. Peak numbers start at 1. Increments start at 0. |

In `truth.csv`, `seconds` is elapsed laboratory time, `t1_s` is indirect evolution time, `fraction` is normalized achieved heating, and `h_ppm` and `n_ppm` give the instantaneous coordinates. `height_noise_units` is the absorptive response of the individual line at its continuous center before receiver distortion, baseline subtraction and noise. The highest sampled point of an overlapped or split peak may differ. The table also gives effective decay rates, splitting, phase, dispersion and the assignment if present.

Use `--trajectory curved` for the default smooth temperature dependence. `linear` connects the same starting and hottest positions by a chord in heating fraction. `--amplitude variable` includes indirect attenuation and intensity changes. `intrinsic` fixes the starting intrinsic intensity and keeps the attenuation. `constant` fixes the apparent height at its mean. `--missing` suppresses a contiguous block and scattered full quadrature pairs, preserving their truth. Reusing the seed with these factors preserves the population and underlying noise realization before normalization.

Manual protocols support `control`, `linear`, `exponential` and `cycle`. Use `--start-c` and `--hot-c` in the 25–50 °C range. `--pair-seconds` overrides the nominal laboratory interval. `--slow` selects the slower GB3 linear ramp. Only the combinations represented in the catalog have measured comparisons.

### Supply one stable list when available

```bash
uv run --locked python -m benchmarks.generate --out runs/gb3-anchored \
  --like GB3/25_to_45_unstable_128_t1_points --seed 347 \
  --reference-list data/ETH/GB3_VT/listy/25_stable_assigned.list
```

The optional list sets coordinates at the **nominal starting temperature**. A stable control drawn with the same seed provides the corresponding unconditioned positions. The simulator finds a one-to-one assignment minimizing squared distance in standardized H and N coordinates. When the usable SPARKY `Data Height` values are positive and vary, it also compares fractional brightness ranks at unit variance. This uses the ordering of intensities and preserves the generated intensity distribution. Using assigned shifts as the basis for simulation has a precedent in [nightshift](https://doi.org/10.1002/pro.4181).

The simulator translates the selected trajectories and retains their sampled displacements. It never reads a later list. The named subset uses the supplied labels. Other resonances stay in the signal without assignments. At least one in-band label is required, with maxima of 54 for GB3, 82 for PDZ and 56 for GB1. Entries outside 5.8–11.5 ppm in ¹H or the acquired ¹⁵N band are recorded in `simulation.json`. For example, the low-temperature PDZ lists include an entry near 171 ppm in ¹⁵N. Anonymous `?-?` entries are ignored. If heating has already started at pair zero, the simulated `start.list` reflects that change.

The supplied coordinates and any brightness ranks are extra information. Use the unconditioned generator for evaluating generalization. Keep reference lists from an evaluation series out of training. The training workers never read these files.

### Add a separate stationary spectrum

When a stable FT1 and its list are available at the same nominal starting temperature, use both to estimate the strengths of the listed lines and locate bright, unassigned peaks.

```bash
uv run --locked python -m benchmarks.generate --out runs/gb3-with-control \
  --like GB3/25_to_45_unstable_128_t1_points --seed 347 \
  --reference-list data/ETH/GB3_VT/listy/25_stable_assigned.list \
  --reference-ft1 data/ETH/GB3_VT/25_stable/test.ft1
```

In `benchmarks/conditioning.py`, the simulator computes a signed plane from the stable FT1, padding the indirect dimension to eight times its native length. Each named height is the maximum across three H pixels and five padded N rows around the supplied position. Both measured and simulated control heights are divided by their own named medians. When a stable FT1 is supplied, its relative heights replace any heights in the list. The generated control uses the cosine-weighted sum of its individual line heights.

The simulator also searches for [local maxima above a threshold](https://link.springer.com/article/10.1007/s10858-016-0029-x). A maximum has to exceed both a quarter of the named median and six nominal noise standard deviations after windowing. It must lie more than 1.5 scaled units from any named point, using three H pixels and one native N bin as units. A second one-to-one assignment places unlisted lines using squared standardized distance plus twice the squared log ratio of relative heights. The number of peaks stays fixed. The extra peaks remain anonymous.

Local maxima can contain overlapping signals. For each match, the relative height ratio is clipped to 0.25–4 and its square root scales the whole simulated track. A common rescaling preserves the sum of squared center heights across all peaks and pairs. This preserves the within-track intensity ratios, sampled motions and independent receiver noise. In the generated directory, `simulation.json` records both reference digests, the detected quadrature mode and counts of unlisted peaks. The program checks for signal at the supplied positions. Choose a stationary reference from the correct temperature and frequency frame.

### Fit the generated spectrum

For the first GB3 example in `runs/gb3-simulation/`, run these commands from the project root with the usual checkpoints installed.

```bash
uv run --locked python predict.py runs/gb3-simulation/test.ft1 \
  --profile exponential --out runs/gb3-fit/raw
uv run --locked python pair.py runs/gb3-fit/raw \
  --start-list runs/gb3-simulation/start.list --out runs/gb3-fit/paired
uv run --locked python evaluate.py runs/gb3-fit/paired \
  --gt runs/gb3-simulation/hot.list --increment 127 --out runs/gb3-fit/evaluation
uv run --locked python view.py runs/gb3-fit/paired \
  --start-list runs/gb3-simulation/start.list \
  --list-at 127 runs/gb3-simulation/hot.list --out runs/gb3-fit/viewer
```

The offline viewer opens from `runs/gb3-fit/viewer/index.html`. The [usage guide](usage.md) also explains checkpoint-free prediction with `--physics`. Use `hot_increment` from the input directory's `simulation.json` for a cycle. To supply an exact nonconstant schedule to prediction, use `--temperatures` with `temperatures.txt` and pass `achieved_start_c` and `achieved_hot_c` as `--start` and `--hot`. For a control use `--profile linear` so fitting can reveal any spurious motion.

The existing checkpoints recovered 52/54 named positions at the hottest pair in this synthetic GB3 example. The same procedure at seed 347 gave 72/82 for the 64-pair PDZ cycle (pair 36) and 55/56 for GB1 heating from 40 to 45 °C (pair 63). Each hit required agreement within 0.020 ppm in H and 0.150 ppm in N. These three examples check the end-to-end interface. Experimental accuracy is evaluated [separately](evaluation.md).

For an independent file-format check, [nmrglue](https://nmrglue.readthedocs.io/en/stable/reference/pipe.html) 0.12 read both FT1 and FT2 for all 40 protocols, using seed 12,752 plus the zero-based catalog index. Shapes and samples agreed with the simulation to single precision. The reconstructed axes agreed within 0.000001 ppm in H and 0.000005 ppm in N. The project reader identified all 40 quadrature modes automatically.

## Spectral evidence

All simulation examples use seed 347. Each row uses the same underlying simulated population across the three calibrated columns. The third column uses a stable starting list. The fourth also uses a separate FT1 at the starting temperature. Positive and negative contour levels are shared across examples. The mixed-domain comparison uses the same magnitude scale in every panel.

![Measured and simulated acquisitions with signed positive and negative contours for GB3, PDZ and GB1](results/simulation/ft2.png)

![Time evolution of measured and simulated proton profiles for the same three scans](results/simulation/ft1.png)

The evaluation covers 17 GB3, 12 PDZ and 11 GB1 acquisitions, including 16 stable controls. Each protocol has 16 seeds per variant. The 21 development and 19 check scans are disjoint by acquisition. This is **internal calibration**. The [earlier audit](simulation-fidelity.md) summarized the entire collection, the priors use stable-list summaries, and repeated scans share proteins and references. The brightness adjustment and solvent correction followed inspection of the check results, with the settings assessed on development scans. A subsequent change to unlisted PDZ intensities uses three development echoes and applies to all calibrated variants, including the two ablations. The updated results are exploratory. They cannot establish accuracy for an unseen protein.

| Check-set metric, mean absolute error ↓ | Legacy | Base model | Calibrated | With starting list |
| --- | ---: | ---: | ---: | ---: |
| 2D power distance, Hz | 193.04 | 79.74 | 79.69 | 56.80 |
| Signal RMS, noise units | 11.73 | 1.98 | 2.00 | 1.97 |
| Late / early signal RMS | 0.359 | 0.055 | 0.042 | 0.041 |
| Collective proton displacement, ppb | 18.50 | 4.48 | 4.49 | 4.11 |
| Adjacent-row signal correlation | 0.147 | 0.050 | 0.050 | 0.036 |
| Adjacent-column blank correlation | 0.571 | 0.009 | 0.009 | 0.009 |
| Blank magnitude, 99.9th percentile | 0.137 | 0.147 | 0.136 | 0.134 |

The base model omits the brightness-dependent loss and early solvent signal. It improved 20 of 21 measures. The extreme-noise result improved only after adding the solvent signal, and its small advantage over legacy is **inconclusive**. Leaving out one acquisition at a time gives changes in error ranging from a 0.0046 loss to a 0.0085 gain. Adjacent-row background correlation is similarly sensitive. For comparison, the reduction in 2D power distance is 110.6–115.3 Hz across all such omissions. These ranges assess sensitivity to individual scans and have no confidence level.

The legacy simulation covers just 400 proton columns. Its blank comparison uses a fresh patch of the independent Gaussian noise used by that simulator. Its 50-peak crowded setting matches the profile, delay and number of pairs. It has no protein-specific calibration.

![Measured values versus simulated medians for signal strength, decay, displacement and high background magnitudes](results/simulation/diagnostics.png)

The points show medians. To score a method, average the absolute difference from the measurement over individual draws of each protocol, then average protocols equally. The [full table](results/simulation/fidelity.csv) also gives the [continuous ranked probability score](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) for individual descriptors. It accounts for the spread of the simulated distribution. The calibrated generator improved this score on all 18 check descriptors. For late/early RMS it fell from 0.293 to 0.039 to 0.026 across the first three variants. The central 10th–90th percentile interval still covered only 9 of 19 check scans, up from 5 in the base model. A single simulated ensemble can be too narrow.

For FT1, compare complex samples in the common 7–10 ppm proton band. The blank band is −2.5 to −1.5 ppm. For FT2, apply the same cosine window, half first point and twice the native indirect grid to both sources. Normalize the squared signed plane in 7–10 ppm by 100–134 ppm to unit mass. Convert ppm differences using a common 600 and 60 MHz frame. Project along 12 directions at 15° intervals and integrate the absolute differences of cumulative power on a 1 Hz grid. The mean of these one-dimensional Wasserstein distances is the 2D power distance above. It improved on every check scan, both from legacy to calibrated and from calibrated to list-conditioned.

### How much does a stationary reference help?

The [paired comparison](results/simulation/conditioned.csv) excludes all 16 stationary targets so the input control and the changing measurement are always different acquisitions. The 24 changing scans reuse some of the same starting spectra. Each row below gives the mean 2D power distance in Hz on the indicated subset, using 16 paired seeds per protocol.

| Changing scans | Legacy | Calibrated | With starting list | With list and stable FT1 |
| --- | ---: | ---: | ---: | ---: |
| Development, 13 | 197.82 | 75.50 | 54.95 | 33.99 |
| Check, 11 | 196.79 | 79.43 | 57.57 | 37.75 |
| GB3 check, 5 | 184.74 | 76.29 | 56.57 | 30.55 |
| PDZ check, 4 | 213.86 | 83.39 | 66.08 | 52.05 |
| GB1 check, 2 | 192.79 | 79.34 | 43.05 | 27.16 |

Adding the stationary FT1 reduced 2D power distance relative to the starting list alone on all 24 changing scans. Omitting any one check scan leaves an average gain of 18.6–21.7 Hz. On these 11 checks, error in collective proton motion decreased from 5.78 to 5.40 ppb. Overall signal RMS error stayed near 1.83 noise units. Error in the first-pair ratio **increased from 0.095 to 0.137**. The first pair is especially sensitive to the relative phase of overlapping resonances. The extra input mainly improves where power is concentrated.

## What generates the signal

### Three clocks and changing chemical shifts

The physical starting point is an experiment in which temperature changes across indirect increments, as in [Shchukina et al.](https://doi.org/10.1002/chem.202003678). In `nmr_learning/acquisition.py`, laboratory time determines temperature, the indirect delay $t_{1j}=(j+d)/SW_N$ determines nitrogen phase, and $t_2=k/SW_H$ is the direct FID time. The model holds temperature fixed within a pair. It restarts the indirect phase at each pair using that pair's frequency. The States mode uses a half-dwell offset. Echo and Rance–Kay use zero.

Controlled ramps are linear in acquisition order. For exponential heating the simulator uses a delayed, stretched rise $1-\exp[-(\max(0,\tau-L)/\tau_h)^b]$. Cycles include a cooling factor and can fall short of the nominal maximum. A control stays fixed. The normalized fraction is the achieved temperature change divided by its maximum, with zero throughout controls.

The response times are constrained by local methanol calibrations. In `data/calibration/methanol_calibration_Brucker/` the four `temp_spectra_*.png` plots give post-dummy rates of 0.0231, 0.0236, 0.0216 and 0.0206 s⁻¹. In `data/calibration/methanol_calibration_Varian/` the five plots from `25_30.png` to `45_50.png` give 0.0121, 0.0119, 0.0119, 0.0120 and 0.0117 s⁻¹. For the final Varian step, the [fit to the peak separation](results/simulation/methanol.csv) uses the first 50 traces of `45_50_Warszawa.csv` and `time_Warszawa.txt` in the same directory. Parabolic interpolation locates the two maxima. Fitting the 42 traces from 44.5 to 270 s gives 0.01165 s⁻¹ and residual RMS 0.000248 ppm. Including the first eight gives 0.00811 s⁻¹. This supports a response timescale. Absolute thermometry requires a suitable [calibration of the methanol reference](https://pubmed.ncbi.nlm.nih.gov/34486171/).

Nominal pair intervals of 4.65 s on Bruker and 5.36 s on Varian approximate the acquisition durations after dummy scans. The lag, stretch, cooling and initial equilibration are modeling assumptions informed by collective H motion. In particular, GB1 begins on average about 23% of the way through its nominal rise. There is no independent thermometer trace for each protein acquisition. Across 16 exponential scans with four synthetic replicates each, the median fractions of acquisition time at half rise were 0.159 for the measured estimate, the simulated estimate and the simulated truth. The mean absolute measured-versus-simulated estimate difference was 0.011.

Within each collection, the simulator draws correlated H and N slopes and a shared reference component. A small peak-specific bend and a smooth interpolant of common departures describe curvature in the supplied reference frame. Heating and cooling reuse the same shift function. This follows the distinction between temperature coefficients, reference changes and detectable curvature in [Trainor et al.](https://doi.org/10.1002/pro.3785). The simulated coefficients describe these particular data and processing choices. They should not be interpreted as intrinsic thermodynamic coefficients.

### Peak populations and heights

| Protein | All / named | H bend, ppb | N bend, ppb | Late / early peak height |
| --- | ---: | ---: | ---: | ---: |
| GB3 | 105 / 54 | 4.02 / 3.98 | 11.79 / 12.12 | 0.576 / 0.570 |
| PDZ | 131 / 82 | 0.83 / 0.93 | 4.23 / 4.87 | 0.478 / 0.457 |
| GB1 | 76 / 56 | 1.00 / 0.97 | 10.17 / 10.96 | 0.811 / 0.794 |

The counts are for the unconditioned population. Each other column gives the experimental proxy followed by the simulated median. The [bend comparison](results/simulation/positions.csv) uses absolute departures at 30 and 35 °C from the chord joining 25 and 37.7 °C, or 25 and 40 °C for GB1. It uses complete labels across the stable lists and 64 draws per protein. The [height comparison](results/simulation/heights.csv) uses named paths in changing scans, with a median over each end quarter. Growth occurred for 20 of 1,463 fitted tracks (1.37%) and 1,586 of 97,920 simulated named tracks (1.62%). The fitted values are conditional on successful detection and assignment.

The height comparison uses simulated populations before the final scan-wide noise normalization. This changes absolute heights slightly and leaves the within-track ratios unchanged.

A peak's variable height has the form

$$
A_{pj} = G_j I_p(T_j) \,\epsilon_{pj}\, \exp[-R^{\mathrm{eff}}_{2,N,p}(T_j)t_{1j}].
$$

Receiver variation $G_j$ is shared. Intrinsic brightness, broadening, temperature response and occasional gains or dips vary across peaks. Small jitter $\epsilon_{pj}$ adds local variation. Strong unlisted low-N pairs share a nitrogen trajectory. They coexist with weak unassigned resonances. The number of peaks, widths, strengths and overlap patterns reflect rounded population summaries.

In the three development PDZ echoes, the low-N cluster contributed less relative power than in the stable States spectra. Its height multiplier is 1.60 for PDZ echo acquisitions and 2.35 for PDZ States. Compared with using 2.35 throughout (commit `4ba19a9`), this lowered 2D power distance on the two check echoes from 101.8 to 81.9 Hz and RMS level error from 1.24 to 0.82 noise units. Collective proton motion error grew from 7.28 to 10.70 ppb on those echoes. These few scans cannot isolate a pulse-sequence effect from other differences between experiments.

The base model underpredicted energy loss in bright peaks, especially in warm GB1. The calibrated variant adds an empirical adjustment to the effective N decay. Its weight rises from zero to one as preliminary mean height rises from 1.25 to 1.75 times the named median. The rate change is $3w-0.5$ s⁻¹, with up to $8w$ s⁻¹ extra on warming GB1 from 35 to 45 °C. An intensity offset pivots the change near the first quarter. This is a statistical association, with no identification of a microscopic exchange process. In `benchmarks/generate.py`, use `simulate(..., bright_loss=False, transient=False)` for the base model and `simulate(..., transient=False)` to retain only the brightness adjustment.

### Direct lines and receiver noise

In `nmr_learning/processing.py` each resonance starts with a finite proton FID proportional to

$$
\exp(-R^{\mathrm{eff}}_{2,H,p} t_2)
\cos(\pi J_p t_2)
\exp(i2\pi \nu_{H,pj} t_2).
$$

The doublet term represents an effective splitting. Amide proton coupling to Hα during direct acquisition motivates it, as discussed by [Waudby and Christodoulou](https://link.springer.com/protocol/10.1007/978-1-0716-0524-0_24). A full [sequence-dependent exchange model](https://www.nature.com/articles/srep24826) would require additional constraints. The simulated splitting and decay rates are descriptive parameters.

The direct window uses the recorded [NMRPipe SP](https://spin.niddk.nih.gov/NMRPipe/ref/nmrpipe/sp.html) cosine on 955 States, 946 echo or 1,024 Rance–Kay points, then zero fills to 2,048. Most scans halve the first sample. Five echo acquisitions retain it and use [constant baseline correction](https://spin.niddk.nih.gov/bax-apps/NMRPipe/ref/nmrpipe/cbf.html) on the last 206 columns. Conjugate reflection gives a real proton line in each quadrature. A small dispersive component, local phase and global gain and phase imbalance are included. Complex receiver noise inherits the cosine window covariance. A frequency response approximates [boxcar solvent suppression](https://spin.niddk.nih.gov/bax-apps/NMRPipe/ref/nmrpipe/sol.html). Broad correlated baseline terms and selected off-band artifacts supplement it. The raw FT1 noise scale follows the experimental reader.

For a separate [line-shape check](results/simulation/lines.csv), 60 isolated stable-control windows passed the original rank and isolation screens. The signed leading profile in each 13-column window was fitted with two five-parameter models. Both fit center, height and dispersion. The earlier mixture fits width and Gaussian weight. The processed doublet fits decay and splitting. Each fit omitted every third column in rotation. Median relative error on omitted columns fell from **0.059 to 0.034**, improving 53 of 60 windows, including 28 of 29 for GB1. Selection and singular-vector estimation used the full windows, so the diagnostic still shares information across folds.

### Solvent region and outer bands

The first two measured pairs show a broad sign change near the water carrier, especially on GB3. Without the early solvent signal this region was nearly flat. The updated model adds a filtered dispersive profile to the real channel of these pairs. It follows the frequency response of [time-domain convolution for solvent suppression](https://doi.org/10.1016/0022-2364(89)90391-0). The profile uses the response of the 33-point high-pass filter divided by the offset from 4.773 ppm, with the limit zero at the carrier. Small cosine terms describe broad baseline curvature. The five full-first-point echo scans use periodic wings before subtraction of the tail mean. The second pair has 47% of the first-pair coefficient in echo mode and 30% otherwise. These are rounded empirical coefficients. Several acquisition effects could produce the observed baseline.

![First real quadrature in the solvent region, showing the measurement and a paired simulation with and without the early contribution](results/simulation/solvent.png)

The figure uses a five-column moving average for display. The [secondary diagnostic](results/simulation/background.csv) uses the unsmoothed complex signal at proton shifts below −0.3 ppm, between 2.65 and 5.94 ppm and above 11.1 ppm. These regions include the solvent and possible non-amide signals. It also checks extreme values separately in −1.5 to −0.5 ppm and 11.5 to 12.5 ppm. These checks were added after examining the outer bands and are separate from the original 21 measures.

On the 19 check scans, adding this signal reduced first-pair RMS level error from 3.52 to 0.85 noise units. The RMS of the complex difference itself fell from 6.00 to 2.84, improving on all 19 scans. Second-pair level error fell from 0.98 to 0.67. The low-band 99.9th percentile error fell from 0.319 to 0.228, while the high-band error **increased from 0.151 to 0.168**. The baseline model leaves some receiver and edge effects unresolved.

## Training inputs and cached examples

The calibrated [training streams](training.md) use the same generator with a faster PyTorch renderer in `nmr_learning/kernels.py`. It interpolates processed singlet responses at 1/32-pixel resolution for the two components and adds distant wings by convolution. Against the full finite-FID reference, the relative L2 error of the noiseless peak sum before instrument distortion was below 0.017% for every catalog protocol on CPU at seed 744. The online streams approximate global calibration and schedule errors. They use the noise-only scale and retain local phase errors. Ten percent of synthetic acquisitions are selected for gap augmentation.

The detector sees crops from complete acquisitions. The temporal worker estimates a coarse chord, subtracts imperfect neighbor fits and follows a moving 17-column window. The separate audit runs the frozen detector, its actual first fit and the inference feature extractor on both measured and simulated data. The [window comparison](results/simulation/windows.csv) uses unambiguous measured assignments, four synthetic acquisitions per protocol and the same 19 check scans.

| Window metric, mean absolute error ↓ | Legacy online | Calibrated online | Calibrated online, matched names | Full synthetic fit, matched names |
| --- | ---: | ---: | ---: | ---: |
| Candidate scale, noise units | 15.51 | 6.30 | 3.39 | 3.36 |
| Late / early center magnitude | 0.211 | 0.031 | 0.028 | 0.027 |
| Edge / center RMS | 0.108 | 0.029 | 0.024 | 0.020 |
| Imaginary / total center RMS | 0.170 | 0.028 | 0.027 | 0.025 |

The regular calibrated stream improved all eight window measures on average and retained these gains when omitting any single check acquisition. Its random subset includes weak and unnamed candidates. The last two columns compare the same named synthetic peaks. The legacy stream uses its original schedule mixture for each length. This input comparison keeps the original detector fixed. It measures the realism of the training windows. See the [training guide](training.md) for experiments with learned weights.

Across 160 full synthetic fits the detector produced 14,605 candidates for 16,772 simulated peaks. Starting positions matched 14,343. Excluding 351 ambiguous matches and 62 with path RMS above 0.020 ppm in H or 0.150 ppm in N left **13,930** examples, including 9,443 named peaks. [The matching table](results/simulation/matching.csv) accounts for exclusions. Conditioning on a successful match favors easier candidates.

With `--cache`, the audit creates `windows/synthetic-<seed>.npz` beneath its output directory. These files contain only synthetic examples. `inputs` are 39 channels per candidate and pair. `targets` contain two corrections and relative log height. For channels $x,n,a$ the truth is $H=H_\mathrm{coarse}-1.5\,h_\mathrm{step}x$, $N=N_\mathrm{coarse}+0.08n$ and $A=\mathrm{scale}\,\exp(a)$. The files retain the true and estimated fractions, starting match indices and named mask. The online Colab worker generates fresh data independently of this audit cache.

## Reproduce the comparisons

The [results directory](results/README.md#calibrated-simulation) includes compact descriptors, summaries and figures. The following commands run from the project root with local `data/`, using new output directories. `--reference-lists` adds the starting-list variant. `--reference-spectra` includes it and adds the separate stable FT1 comparison on changing scans. The optional `--paired` comparison needs the published curved variable-height fits. The window audit also needs PyTorch and the original `learning/detector.npz`. The other comparison commands use only the locked scientific dependencies.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked python -m benchmarks.fidelity --workers 6 --repeats 16 \
  --reference-spectra --out runs/reproduction/fidelity
uv run --locked python -m benchmarks.lines --out runs/reproduction/lines
uv run --locked python -m benchmarks.populations --repeats 64 \
  --paired runs/publication/curved-variable/paired --out runs/reproduction/populations
uv run --locked python -m benchmarks.windows --workers 6 --repeats 4 \
  --cache --out runs/reproduction/windows
uv run --locked python -m benchmarks.simulation_figures --reference-spectra \
  --fidelity runs/reproduction/fidelity/scans.csv --out runs/reproduction/figures
```
