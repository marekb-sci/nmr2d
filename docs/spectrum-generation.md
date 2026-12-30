# How the simulator generates a changing-temperature HSQC spectrum

For each quadrature pair, the simulator asks **how warm is the sample, where is each resonance, and how much signal does it contribute?** It builds the proton line of every resonance at that temperature, gives it the appropriate nitrogen phase and adds the complex signals. Receiver imperfections, solvent signal, noise and optional gaps complete the acquisition.

The resulting **FT1** has a proton frequency axis and an indirect time axis. Each complex row comes from two quadrature channels at one indirect delay. The **FT2** combines all of those rows into a conventional two-frequency plane. During heating, a single FT2 can contain contributions from many different temperatures. The instantaneous peak positions are available separately in the output directory's `truth.csv`.

This guide describes algorithm `hsqc-fid-1` with the bundled `hsqc-v1` calibration. The numerical examples reproduce revision `61cd31b`. Paths are relative to the project root. [docs/simulation.md](simulation.md) gives measured comparisons, figures and commands for fitting the output. The [calibration guide in docs/backlog/](backlog/separate-simulation-calibration.md) explains how to change the numbers and compare two versions.

## Follow one scan

| Step | What it produces | Main source of the values |
| --- | --- | --- |
| [1. Protocol](#1-choose-a-protocol) | Protein, temperature endpoints, mode and length | User or experiment catalog |
| [2. Sampling](#2-set-the-grid-and-the-three-clocks) | Time and frequency grids | Instrument headers and processing scripts |
| [3. Temperature](#3-compute-the-temperature-at-each-pair) | A temperature for every pair | Setpoints, methanol response and empirical thermal model |
| [4. Population](#4-draw-the-resonances-at-25-c) | Named and unlisted resonances | Stable lists and assumptions about incomplete assignments |
| [5. Motion](#5-move-each-resonance-with-temperature) | H and N positions at each temperature | Stable-list slopes and curvature, with random variation |
| [6. Line properties](#6-set-decay-rates-and-splitting) | Decay rates and splitting | Isolated line fits and effective line model |
| [7. Heights](#7-calculate-the-height-and-phase-of-each-line) | Center intensity and local phase | Attenuation law, fitted tracks and empirical fluctuations |
| [8. Optional reference](#8-optionally-use-a-stable-starting-measurement) | Positions and relative strengths tied to one sample | Supplied starting list and optional stationary FT1 |
| [9. Signal](#9-build-the-complex-ft1-signal) | Sum of all complex peak contributions | Phase evolution, finite acquisition and Fourier processing |
| [10. Background](#10-add-instrument-errors-noise-and-solvent-signal) | Receiver distortion, correlated noise and solvent | Processing settings and measured spectral patterns |
| [11. Output](#11-mask-normalize-and-write-the-acquisition) | FT1, FT2, truth and lists | Gap policy, measured noise scale and file conventions |

For a numerical walkthrough, [follow peak 20 to a stored FT1 pixel](#worked-example). For machine learning, [follow a scan into a detector crop or temporal window](#how-training-examples-differ).

### Where the values come from

- **Run settings** are choices exposed by the command line or Python API. The default simulator needs no measured spectrum, peak list or network weights.
- **Instrument and processing settings** describe the observed acquisition families. They come from acquisition metadata, NMRPipe headers, processing scripts and the project's reference conventions.
- **Physics and signal processing** give relationships such as frequency times evolution time determining phase. The choice of which physical effects to approximate is part of the model.
- **Measured summaries** describe the local data, including stable peak lists, thermal calibration curves and statistics of measured FT1 samples. **Fitted proxies** depend on a fit or a selection criterion, such as successful assignment.
- **Model choices** include rounded coefficients, distribution shapes, clipping limits and sampling probabilities. The tables identify the evidence for each group. Many individual coefficients have no recorded independent fit or uncertainty. Treat them as modeling choices even when their collective behavior agrees with measurements.

The [command-line options](#1-choose-a-protocol) specify a run. In [nmr_learning/calibrations/v1.toml](../nmr_learning/calibrations/v1.toml) the following sections specify the numerical model and how it is sampled for training. The [evidence index](#evidence-and-limits) points to the underlying data and calculations. Equations, distributions, draw order, supported grids, transforms, reference matching rules and network shapes live in Python.

| Steps | TOML sections | Example |
| --- | --- | --- |
| 1–3 | `instrument.*`, `mode.*`, `thermal` | Pair durations, indirect delays, rate tables, response-time variability |
| 4–5 | `protein.*`, `geometry` | Counts, slopes, correlations and knots of the shared bend |
| 6–7 | `protein.*`, `relaxation`, `coupling`, `height` | Mode-specific gains, effective rates, splitting and intensity fluctuations |
| 8 | External reference inputs, selected at run time | Digests of the starting list and optional stationary FT1 |
| 9–11 | `mode.*`, `receiver`, `background`, `transient`, `gaps` | First-point factors, imbalance, noise and solvent strength, mask sizes |
| Training | `training`, `coarse` and shared `gaps` | Protocol frequencies, gap probability, crop selection and errors of provisional tracks |

### How to read the random draws

The standalone generator in [benchmarks/generate.py](../benchmarks/generate.py) starts a NumPy `default_rng(seed)`. A **scan** draw is shared by the whole acquisition. A **peak** draw follows that resonance through all pairs. A **pair** draw affects all peaks at one increment. A **peak × pair** draw varies independently at every combination. Repeated uses of the same symbol denote the same draw. Other draws are independent unless a dependency is specified.

| Notation | Meaning and reason for use |
| --- | --- |
| $Z$ or $N(\mu,\sigma)$ | Standard normal, or normal with mean $\mu$ and **standard deviation** $\sigma$. Used for small fluctuations about a typical value. Vector parameters apply component by component. |
| $\exp(\sigma Z)$ | Positive multiplicative factor with median 1. Its log has SD $\sigma$. For example, 0.03 produces roughly 3% typical jitter. Its mean is slightly above 1. |
| $U(a,b)$ | Continuous uniform draw on $[a,b)$. Used when a bounded range is specified without a preferred value. Choices from a list are equally likely unless weights are given. |
| $B(p)$ | Bernoulli event with probability $p$. It switches on an effect for a subset of scans or peaks. |
| $\mathrm{Exp}(1)$ | Exponential draw of mean 1. Used for occasional large positive broadening. |
| $t_\nu$ | Student's t with $\nu$ degrees of freedom and unit scale. Allows more large deviations than a normal. Its scale is not its standard deviation. |
| $\operatorname{clip}(x,a,b)$ | Values beyond the limits are set to the closer limit, creating probability at the boundaries. There is no redraw. |

## 1. Choose a protocol

**Purpose.** Fix the experiment before drawing the sample. Either reproduce the settings of a catalogued scan or specify a manual experiment. The preset supplies metadata only.

From the project root, choose a fresh output directory for the [worked example](#worked-example). If `runs/guide-gb3-347/` already contains this example, go directly to the verification command. The writer refuses to overwrite a nonempty directory.

```bash
uv run --locked python -m benchmarks.generate \
  --like GB3/25_to_45_unstable_128_t1_points \
  --seed 347 --out runs/guide-gb3-347
```

In `benchmarks/generate.py`, `catalog()` reads protein, temperature endpoints and profile from [experiments.csv](../experiments.csv) and [gb1.csv](../gb1.csv) in the project root. It joins them to [docs/results/inputs.csv](results/inputs.csv) for pair count and quadrature mode. Equal endpoints define a control. The name identifies a slow ramp. In particular, `--like` does not replay the measured temperature trace, hottest index, positions or noise.

| Run setting | Default and effect |
| --- | --- |
| `--out` | Required directory for the eight output files. |
| `--calibration` | Defaults to `nmr_learning/calibrations/v1.toml`. Supply a complete TOML file for another calibration. Works with a preset or a manual protocol. |
| `--like` | One of 40 catalog names. Use this or the manual settings in the next five rows. |
| `--protein` | `GB3` by default, also `PDZ` or `GB1`. Selects the protein population and associated instrument family. |
| `--profile` | `exponential` by default, also `linear`, `cycle` or `control`. Controls temperature versus time. |
| `--pairs` | 64 by default or 128. Each pair produces two real rows on disk. |
| `--start-c`, `--hot-c` | Start defaults to 25 °C. A control ends at the start. Otherwise add 5 °C for GB1 or exponential heating and 12.7 °C in the remaining cases. Both endpoints must lie in 25–50 °C with positive span for changing scans. |
| `--mode`, `--slow` | GB1 requires `rance-kay`. GB3 and PDZ default to `echo` for a linear ramp, cycle or changing scan targeting exactly 37.7 °C, and `states` otherwise. `--slow` is allowed only for a linear GB3 ramp. |
| `--pair-seconds` | Positive finite laboratory interval, including with `--like`. Defaults appear in step 2. |
| `--trajectory` | `curved` by default or `linear`. Controls position versus heating fraction, independently of `--profile`. |
| `--amplitude` | `variable` by default, `intrinsic` or `constant`. Step 7 separates the three definitions. |
| `--reference-list`, `--reference-ft1` | Both absent by default. A stationary FT1 requires its starting list. See step 8. |
| `--missing` | Off by default. Add missing pairs after generating the signal. |
| `--seed` | 347 by default. Set a nonnegative integer seed to repeat a draw with the same code and settings. |

Two further controls are Python-only arguments of `benchmarks.generate.simulate()`. `bright_loss=True` enables a brightness-dependent adjustment in step 7. `transient=True` enables the early solvent signal in step 10. The command-line writer uses both. In the rest of the guide, **fast ramp** means `linear` profile, `echo` mode and `slow=False`.

## 2. Set the grid and the three clocks

**Purpose.** Heating occurs over seconds to minutes. The two nuclear evolution times are much shorter. Using the laboratory clock in the phase or relaxation equations would give the wrong spectrum.

In [nmr_learning/acquisition.py](../nmr_learning/acquisition.py), `Protocol` supplies these instrument and processing values. $F$ denotes observation frequency in MHz and $SW$ denotes sweep width in Hz. Multiplying a ppm difference by $F$ gives the offset in Hz.

| Quantity | GB3 / PDZ States | GB3 / PDZ echo | GB1 Rance–Kay |
| --- | ---: | ---: | ---: |
| $F_H$ / $F_N$, MHz | 600.633 / 60.868 | 600.633 / 60.868 | 599.833 / 60.787 |
| $SW_H$ / $SW_N$, Hz | 9615.385 / 2191.060 | 9615.385 / 2130.379 | 12019.231 / 2100 |
| H / N carrier, ppm | 4.773 / 117.075 | 4.773 / 117.079 | 4.773 / 117.897 |
| Direct points $D$ after filter correction | 955 | 946 | 1024 |
| Indirect offset $d$ in dwells | 0.5 | 0 | 0 |
| Nominal seconds per pair $\Delta s$ | 4.65 | 4.65 | 5.36 |
| First direct sample multiplier | 0.5 | 1 for exponential or cycle, otherwise 0.5 | 0.5 |
| Direct baseline tail, columns | 0 | 206 when first multiplier is 1, otherwise 0 | 0 |

The frequencies, widths, lengths and processing choices are rounded from the experimental families. For GB1 the common carrier labels come from the full-width stable spectra and lists, as explained in [nmr_tracks/experiments.py](../nmr_tracks/experiments.py). Pair intervals approximate the durations excluding dummy scans. The direct full-first-point rule covers five catalogued echoes. Manual protocols inherit the family rules even when there is no corresponding measurement.

Let $M$ be the number of pairs, $j=0,\ldots,M-1$, $k=0,\ldots,D-1$ and $C=2048$ the final proton width.

| Clock | Time in seconds | Use |
| --- | --- | --- |
| Laboratory | $s_j=j\,\Delta s$ | Temperature at this pair |
| Indirect evolution | $t_{1j}=(j+d)/SW_N$ | Nitrogen phase and attenuation |
| Direct evolution | $t_{2k}=k/SW_H$ | Proton decay and doublet modulation within a pair |

The proton axis decreases to the right. Its step is $\Delta H=SW_H/(F_H C)$, and $H_\mathrm{left}=4.773+1024\,\Delta H$. The native nitrogen bin is $\Delta N=SW_N/(F_N M)$. A position $(H,N)$ in ppm has continuous proton column $x=(H_\mathrm{left}-H)/\Delta H$ and nitrogen offset $f=(N-N_\mathrm{carrier})/\Delta N$ in native bins. Padding a transform makes the displayed grid finer while leaving these native sampling intervals unchanged.

## 3. Compute the temperature at each pair

**Purpose.** All peaks experience one sample temperature $T_j$ at pair $j$. It is held fixed during that pair. This approximates a temperature change during multidimensional acquisition, as in [Shchukina et al.](https://doi.org/10.1002/chem.202003678).

Let $T_0^\mathrm{set}$ denote `start_c` and $S$ the nominal span `hot_c - start_c`. The function `heating()` in `nmr_learning/acquisition.py` returns both **temperature in °C** and a **dimensionless fraction** $g_j$.

- **Control.** $T_j=T_0^\mathrm{set}$ and $g_j=0$ throughout.
- **Linear.** $g_j=j/(M-1)$ and $T_j=T_0^\mathrm{set}+Sg_j$. The ramp is fixed by pair order. Changing `--pair-seconds` changes the time stamps and °C/s. The `--slow` flag changes the response and artifact parameters below. Neither setting changes the fraction at a given index for this profile.
- **Exponential and cycle.** A lag, a response time and a stretch exponent determine the rise. A cycle also cools. The attained maximum may be below `hot_c`.

### How the thermal calibration enters

The simulator linearly interpolates the following post-dummy methanol rates $r$ in s⁻¹ at the **nominal starting temperature**. It uses the nearest endpoint outside each table.

| Instrument and data | 25 °C | 30 °C | 35 °C | 40 °C | 45 °C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bruker, GB3 and PDZ | 0.0231 | 0.0236 | 0.0216 | 0.0206 | — |
| Varian, GB1 | 0.0121 | 0.0119 | 0.0119 | 0.0120 | 0.0117 |

The local sources are the four `temp_spectra_*.png` plots in `data/calibration/methanol_calibration_Brucker/` and the five plots from `25_30.png` to `45_50.png` in `data/calibration/methanol_calibration_Varian/`. The spelling `Brucker` is the directory name.

One rate has a reproducible cross-check. In [benchmarks/populations.py](../benchmarks/populations.py), `methanol()` locates two maxima in 4.2–5.0 and 3.0–3.8 ppm, refines each by a local parabola and fits their separation to $a+b e^{-rs}$. It uses `45_50_Warszawa.csv` and `time_Warszawa.txt` in the Varian directory. Omitting eight dummy traces leaves 42 traces and gives [0.01165 s⁻¹](results/simulation/methanol.csv), compared with 0.00811 s⁻¹ for all 50. These measurements constrain the response time. Absolute temperatures require a suitable [methanol thermometer calibration](https://pubmed.ncbi.nlm.nih.gov/34486171/).

### How the scan varies around that calibration

The code consumes five independent standard normals $Z_1,\ldots,Z_5$ for **every** profile, including controls. This keeps the following population draws aligned across protocols for a given protein and seed. The scale factors, spreads, lag, shape and initial warming are empirical model choices informed by collective H motion. There is no independent thermometer trace for each protein scan.

| Parameter | GB3 and PDZ | GB1 |
| --- | --- | --- |
| Response time $\tau$ in s | $(1.15/r)\exp(0.045Z_1)$ | $(0.96/r)\exp(0.045Z_1)$ |
| Stretch $b$, clipped to 0.85–1.70 | $1.37+0.08Z_2$ | $1.13+0.08Z_2$ |
| Lag $L$ in s | $\max(0,0.68S+2Z_3)$ | $\max(0,3+2Z_3)$ |
| Initial fraction $a$ | 0 | $\operatorname{clip}(0.23+0.035Z_5,0,0.4)$ |

First compute $q_j=1-\exp[-(\max(0,s_j-L)/\tau)^b]$. For a cycle only, set the turn time to $s_\mathrm{turn}=s_{M-1}/2+22+3Z_4$ seconds and multiply $q_j$ by $\exp[-(\max(0,s_j-s_\mathrm{turn})/(1.1\tau))^{1.5}]$. Finally,

$$
T_j=T_0^\mathrm{set}+S\,[a+(1-a)q_j], \qquad
g_j=\frac{q_j}{\max_k q_k}.
$$

Zero rise across a changing exponential or cycle scan is an error. For GB1, pair zero can already be warm even though $g_0=0$. At seed 347 a 64-pair GB1 exponential from 25 to 30 °C starts at 26.09 °C. A 64-pair PDZ cycle from 25 to 37.7 °C reaches 37.65 °C at pair 36, then returns to 25.40 °C. Both have maximum $g=1$.

## 4. Draw the resonances at 25 °C

**Purpose.** A spectrum contains peaks missing from the assignment list, weak neighbors and groups with shared N frequencies. The generator creates the entire population before selecting what appears in the lists. Its 25 °C reference point also supports simulations starting at warmer temperatures.

In `nmr_learning/acquisition.py`, `_positions()` uses the selected protocol's protein and geometry tables. Counts are fixed for the protein. Cluster sizes, spreads and clipping are model choices. A **side pair** below means two distinct side-chain-like resonances with one shared N trajectory. A **quadrature pair** is a time sample.

| Protein | Named, including low N | Low N within named | Unlisted side pairs | Other unlisted | Total | Center H, N in ppm | Spread H, N in ppm |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| GB3 | 54 | 6 | 5 | 41 | 105 | 8.39, 121.3 | 0.61, 4.5 |
| PDZ | 82 | 10 | 7 | 35 | 131 | 8.49, 120.6 | 0.56, 4.3 |
| GB1 | 56 | 6 | 3 | 14 | 76 | 8.38, 121.2 | 0.65, 4.5 |

For comparison, reading the local 25 °C lists gives 54 assigned entries for GB3, 82 for PDZ and 56 for GB1. Only 81 of the PDZ entries pass the frequency limits in step 8. The 25 °C GB3 in-band list has mean H 8.380 ppm and SD 0.668 ppm. The model's center 8.39 and spread 0.61 apply to the main group before adding outlying clusters. They describe a component of the population. Counts of unlisted peaks cannot be obtained by counting the labels.

1. For each peak draw two standard normals. Set $z_H=2.2\tanh(Z_H/1.86)$ to taper the edges and $z_N=0.23z_H+0.973Z_N$ for mild correlation. The starting point $P$ is the center plus the componentwise product of spread and $z$.
2. Replace peak 1 by $(N(10.42,0.12),N(130.3,1.0))$ and the next low-N group by $(N(8.05,0.57),N(108,2.45))$. GB1's last named point is peak 1 plus $(N(-0.16,0.10),N(0,0.5))$. The last six named PDZ points form a dense cluster at $(N(8.3,0.11),N(120.4,1.3))$.
3. Clip H to 6.25–10.6 and N to 102–132.9 ppm. This applies to the 25 °C base points before the side-pair replacement and temperature shifts.
4. For each unlisted side pair draw $h\sim N(6.91,\sigma_h)$, separation $l\sim N(0.67,\sigma_l)$ and shared $n\sim N(112.6,\sigma_n)$ in ppm. Use $(0.066,0.07,0.38)$ for the three SDs in PDZ and $(0.14,0.14,1.5)$ otherwise. Subtract 0.44 ppm from the first GB3 pair's $h$. Set the two points to $(h,n)$ and $(h+l,n)$.

Without a supplied list the named peaks receive synthetic labels such as `S20N-H`. These numbers do not identify residues in an experimental protein.

## 5. Move each resonance with temperature

**Purpose.** Combine collective motion, different temperature coefficients for each peak and small departures from a straight path. The code works in the experimental reference frame. Referencing can contribute to the apparent temperature dependence of a shift, as discussed by [Trainor et al.](https://doi.org/10.1002/pro.3785).

**Evidence.** In `benchmarks/populations.py`, `positions()` keeps assignments present in every stable list for each protein. It compares 25 °C with 37.7 °C for GB3 and PDZ or 40 °C for GB1. Dividing the endpoint difference by this span and multiplying by 1000 gives ppb/K. Departures from the endpoint chord at 30 and 35 °C quantify bending. The [measured and simulated summaries](results/simulation/positions.csv) include 52, 81 and 49 complete measured labels, respectively. For example, the median GB3 H slope is 6.693 ppb/K, close to the model's 6.7. The following coefficients are rounded and adjusted together. They need not equal the output medians or SDs.

| Protein | Base H, N slope, ppb/K | H, N slope scales, ppb/K | H, N bend scales, ppb | Residual slope correlation $\rho$ |
| --- | --- | --- | --- | ---: |
| GB3 | 6.7, 5.7 | 2.5, 10.1 | 1.7, 9.0 | 0.31 |
| PDZ | 6.0, 1.7 | 3.3, 15.2 | 1.5, 7.0 | 0.23 |
| GB1 | 7.35, 4.8 | 2.2, 11.6 | 1.35, 15.5 | 0.31 |

**Slopes.** In `_positions()`, draw $v=(Z_H,\rho Z_H+\sqrt{1-\rho^2}Z_N)$ per peak and standardize $P$ using the center and spread from step 4 to get $z$. Add one shared scan offset $o=(N(0,0.3),N(0,1.1))$ in ppb/K. Products between vectors below are componentwise.

$$
m=m_\mathrm{base}+o+s_\mathrm{slope}
\,[0.92v-(0.40,0.25)\operatorname{clip}(z,-2,2)].
$$

This makes the slopes depend weakly on the starting position. For unlisted side pairs in GB3 and PDZ, replace the whole formula by $(4.6,-13)+(1.6,9)v$ or $(4.6,-17)+(1.6,9)v$, respectively. For every protein the second partner copies the first partner's N slope.

**Bends.** Draw $e_H$ and $e_N$ per peak as independent standard normals. For PDZ and GB1 replace $e_N$ with $t_3$ clipped to $[-5,5]$ to allow rarer large N bends. Side partners share the first partner's $e_N$. The vector $c(T)$ is a shape-preserving cubic interpolant (`common_trend()` in `nmr_learning/calibration.py`, SciPy PCHIP) through the following **shared** H, N departures in ppb. Above a protein's last knot the last value is held fixed.

| Protein | 25 °C | 30 °C | 35 °C | 37.7 °C | 40 °C | 45 °C | 50 °C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB3 | 0, 0 | 2.8, −7.5 | 4.8, −15 | 0, 0 | 3, −12 | 4, −17 | — |
| PDZ | 0, 0 | 0.8, −1.7 | 0.5, −3 | 0, 0 | — | — | — |
| GB1 | 0, 0 | 1, 1 | 0.3, 0 | — | 0, 0 | 1, −1 | −1, −2 |

Write $t=T_j-25$ in degrees and $u=t/12.7$ for GB3 and PDZ or $u=t/15$ for GB1. The default `--trajectory curved` gives

$$
(H_j,N_j)=P+10^{-3}\left[
c(T_j)+t\,m+\frac{4u(1-u)}{1+\max(0,u-1)}\,e\,s_\mathrm{bend}
\right].
$$

The individual bend vanishes at both reference temperatures. The denominator softens extrapolation. The $10^{-3}$ factor converts ppb to ppm. Heating and cooling reuse the same shift function. Under `--trajectory linear` the simulator first evaluates the curved path, then connects the first and hottest points by a chord parameterized by $g_j$. This preserves the endpoints and still allows nonlinear motion in laboratory time.

## 6. Set decay rates and splitting

**Purpose.** Proton decay changes the shape of the direct line. Nitrogen decay reduces the center amplitude with indirect evolution time. Shared broadening lets wider lines also be weaker. The values in `_relaxation()` describe the processed spectra. They are effective rates, with several physical and instrumental contributions possible.

**Evidence.** Isolated stable-control profiles constrain plausible direct widths and splittings. [docs/results/simulation/lines.csv](results/simulation/lines.csv) reports fits in 60 selected windows. The [height comparisons](results/simulation/heights.csv) and [acquisition descriptors](results/simulation/scans.csv) constrain the overall loss. The two samples in the following table answer different questions. Stable windows give medians of the fitted direct decay and splitting. Changing tracks give the median ratio of final-quarter to first-quarter heights.

| Protein | Stable windows | Fitted $R_H$, s⁻¹ | Fitted $J$, Hz | Assigned changing tracks | Fitted late / early height |
| --- | ---: | ---: | ---: | ---: | ---: |
| GB3 | 21 | 48.78 | 8.94 | 577 | 0.576 |
| PDZ | 10 | 44.59 | 6.76 | 620 | 0.478 |
| GB1 | 29 | 14.35 | 4.91 | 266 | 0.811 |

These summaries pool temperatures and can include repeated observations of a residue. The temperature curves, joint distribution and bounds below are empirical approximations. The measured envelopes alone cannot uniquely separate intrinsic intensity from indirect decay.

Set $t=T_j-25$ and $[x]_+=\max(0,x)$. The table gives baseline rates $h,n$ in s⁻¹ and a dimensionless intrinsic log loss $\ell$.

| Family | $h$ | $n$ | $\ell$ |
| --- | --- | --- | --- |
| GB3 States | $34+0.85t+0.014t^2$ | $15.6+0.12t$ | $0.021t+0.00065t^2$ |
| GB3 echo | $38+0.45t$, or $36-0.15t$ for slow | GB3 States $n$ × 0.49 for linear, × 0.71 otherwise | GB3 States $\ell$ × 0.45 for fast ramp, × 0.75 otherwise |
| PDZ | $40-0.5t$ | $17.1-0.15t$ | $0.008t+0.065[t-10]_+$, plus $0.021t$ for fast ramp |
| GB1 | $12+3.5e^{-t/8}$ | $3.4+4e^{-t/6}$ | $0.018t+0.045[t-12]_+$ |

For each peak draw a common broadening $b_p\sim N(0,1)$ and a tail $a_p=B(0.28)\,\mathrm{Exp}(1)$. The latter is exactly zero 72% of the time. Reuse both in step 7. Draw independent H and N deviations **once per peak** to scale the entire temperature curve.

$$
R_H=h\exp[0.18b_p+N(0,0.11)+0.15a_p],\qquad
R_N=n\exp[0.16b_p+N(0,0.12)+0.60a_p].
$$

Multiply both rates of side-pair peaks by 0.65. Clip $R_H$ to 5–140 and $R_N$ to 1–85 s⁻¹. Step 7 may further change $R_N$ after clipping.

**Splitting.** In `draw()`, select a mean of 4.7 Hz with probability 0.40 or 8.9 Hz with probability 0.60 per peak. Draw $J$ from a normal centered there with SD 1.05 Hz. Replace side-pair values with individual $U(0,5)$ draws and clip all $J$ to 0–11 Hz. This mixture provides weakly and more strongly split lines. Amide proton coupling to Hα motivates the doublet term [described by Waudby and Christodoulou](https://link.springer.com/protocol/10.1007/978-1-0716-0524-0_24). The mixture weights and widths are local choices. Each resonance, including each member of a side pair, has its own effective splitting.

## 7. Calculate the height and phase of each line

**Purpose.** An apparent peak height can change because the sample warms, the indirect delay grows or the receiver varies. Keeping the factors separate allows controlled tests. All of the gains, jitter and event probabilities in `_heights()` are empirical choices guided by the signal levels and fitted height ratios in [docs/results/simulation/](results/README.md#calibrated-simulation). They describe this collection.

### Base intensity and temperature response

Use a nominal scale $I_{25}$ of 94, 28 or 33 before the final noise normalization for GB3, PDZ or GB1. Use a gain $G$ of 1 in States and Rance–Kay. For GB3 echo use 0.67 on fast ramps, 0.94 on slow ramps and 0.83 otherwise. For PDZ echo use 0.25 on fast ramps and 0.75 otherwise.

For each peak, using $b_p,a_p,J$ from step 6, start with

$$
I_p=I_{25}G\exp[N(0,0.19)-c_b b_p-c_J(J-7)-0.11a_p].
$$

Here $c_b=0.28$ for PDZ and 0.14 otherwise. $c_J=0.09$ for GB1 and 0.035 otherwise, with $J$ in Hz. The negative coefficients make broader and more strongly split peaks tend to have lower centers. Apply the following additional multipliers.

| Peaks affected | Factor and purpose |
| --- | --- |
| Last six named PDZ peaks | 2.2 in States and 1.5 in echo, to represent the bright central cluster |
| First GB1 peak | 1.4 for a prominent downfield peak |
| Unlisted side pairs | GB3 1.65, GB1 0.12, PDZ States 2.35, PDZ echo 1.60. The PDZ mode dependence follows the lower relative power of this cluster in three development echoes. |
| Last 36 GB3, 25 PDZ or 14 GB1 peaks | Independent $U(0.032,0.18)$ per peak, with the upper limit raised to 0.28 for PDZ. These are weak unlisted neighbors. |
| Entire scan | One shared $\exp[N(0,0.07)]$ for overall sensitivity variation |

The intrinsic multiplier is $D_{pj}=\exp[\lambda_p(T_j-25)-\ell_j]$, where $\lambda_p=N(0,0.009)-0.02a_p$ per degree. Subtract another 0.055 per degree from $\lambda_p$ for the side pairs. This combines the family loss in step 6 with peak-specific sensitivity to warming.

For changing scans, draw one event per peak with a single uniform variate. Let $v=j/(M-1)$ denote acquisition order. The event multiplies $D_{pj}$ by one of the following functions of $v$, so a dip can persist even when heating reverses.

| Probability | Multiplier | Interpretation |
| --- | --- | --- |
| 2.5% | $\exp[k(v-0.5)]$, $k\sim U(0.6,1.4)$ | A growth tendency |
| 2.5% | $\exp[-d\exp(-0.5((v-c)/0.12)^2)]$, independent $c,d\sim U(0.2,0.8)$ | A transient dip of random time and depth |
| 95% | 1 | No extra event |

The first category can still end below its starting height because of attenuation. Event probabilities describe latent perturbations. They differ from the observed fraction of tracks with a net gain.

### Receiver variation and attenuation

1. Draw $G_j=\exp[N(0,0.012)]$ per pair, shared across all peaks. Multiply $G_0$ by one extra uniform draw. For a linear profile use $U(0.92,1.12)$ in GB3 and $U(0.76,0.90)$ otherwise. For other profiles use $U(1,1.18)$ in GB3 and $U(0.93,1.09)$ otherwise. These reproduce differences in the first pair.
2. Draw independent local jitter $E_{pj}=\exp[N(0,0.03)]$ per peak × pair. The preliminary intrinsic signal including receiver effects is $V_{pj}=I_pD_{pj}G_jE_{pj}$. Save $I_pD_{p0}$ separately for the `intrinsic` option.
3. For `bright_loss=True`, compute each peak's mean of $V_{pj}\exp(-R_{N,pj}t_{1j})$ across all pairs. Divide by the median of those means over the original named group to obtain $r_p$. This precedes reference matching and gap insertion.
4. Set $w_p=\operatorname{clip}((r_p-1.25)/0.5,0,1)$ and $W=\operatorname{clip}((\mathrm{hot\_c}-35)/10,0,1)$ for GB1, with $W=0$ otherwise. Add $\delta_p=(3+8W)w_p-0.5$ s⁻¹ to $R_N$. Multiply both $V_{pj}$ and the saved intrinsic value by $\exp(\delta_p\,\overline{t_1}/2)$. This pivots the change near the first quarter and captures stronger losses in bright, warm GB1 lines. Even dim lines get a −0.5 s⁻¹ correction. With `bright_loss=False` skip steps 3–4.
5. Apply the indirect attenuation $\exp(-R_{N,pj}t_{1j})$ using the final effective rate. The amplitude option controls which terms survive.

| `--amplitude` | Result before reference conditioning and final scaling |
| --- | --- |
| `variable` | The corrected $V_{pj}$ times the attenuation at $j$ |
| `intrinsic` | The corrected initial $I_pD_{p0}$ times that attenuation. No subsequent intrinsic changes, receiver fluctuations or jitter are applied. |
| `constant` | The time mean of the variable result, repeated at every pair for each peak |

The generator makes the same initial draws for all three options. The indirect rate can still vary with temperature in `intrinsic` mode. A constant center height also permits changing proton width and interference from neighbors.

### Local phase

Draw one scan phase $N(0,0.025)$ radians plus a separate $N(0,0.05)$ radians per peak to obtain $\phi_p$. Draw a dimensionless dispersion coefficient $d_p\sim N(0,0.055)$ per peak. For echo add $0.13(H_{p0}-8.3)$ to dispersion. For fast ramps also add $0.12(H_{p0}-8.3)$ radians to phase, with H in ppm. These frequency-dependent terms approximate residual phase patterns in the echo data. Both quantities stay fixed through the scan and are set before any reference translation.

## 8. Optionally use a stable starting measurement

**Purpose.** A stable list can place peaks at the measured starting coordinates. A separate stationary FT1 can also inform relative intensities and the positions of unassigned peaks. The default unconditioned run skips this step. Using supplied shifts to simulate spectra has precedent in [nightshift](https://doi.org/10.1002/pro.4181).

In the example, the optional inputs would be `--reference-list data/ETH/GB3_VT/listy/25_stable_assigned.list` and `--reference-ft1 data/ETH/GB3_VT/25_stable/test.ft1`. Supply a stationary measurement in the same frequency frame and at the nominal start. The user supplies its identity. The code checks the grid and signal, and does not infer a temperature from the file.

In [benchmarks/conditioning.py](../benchmarks/conditioning.py), `anchor()` performs the following operations. Distances, thresholds and shrinkage are matching choices.

1. Read the SPARKY list, discard `?-?`, exclude labels outside H 5.8–11.5 ppm or the open acquired N band, and sort by label. The remaining count must be between one and the named capacity in step 4.
2. Replay a simulated **control at the nominal starting temperature** with a separate RNG initialized from the same seed. Use 128 pairs for PDZ and 64 otherwise, or the supplied FT1 length. This gives a reference even when pair zero is already warm. The main RNG does not advance during the replay.
3. With the list alone, take expected strengths from the control's time-mean heights. With an FT1, detect its quadrature, transform to a signed plane of $8M_\mathrm{ref}$ N rows in noise units and take the maximum within five padded N rows by three H columns around each label. Require the median of these maxima to reach $6\lVert w\rVert_2$, where $w$ is the indirect cosine window with half first point. Use the control's cosine-weighted height sums for comparison. Divide measured and simulated strengths by their respective named medians.
4. Match labels one-to-one to the simulated control's named slots by minimum total squared H,N distance, dividing each axis by the protein spread in step 4. If the measured strengths are all positive and vary, add $12(r_\mathrm{meas}-r_\mathrm{sim})^2$ to each cost, where $r=(\mathrm{rank}-0.5)/\mathrm{count}$. The factor 12 compensates for the variance of a uniform rank. An FT1 supersedes the list's `Data Height` values. List heights alone influence matching only.
5. With an FT1, search for additional maxima in neighborhoods of 17 padded N rows by seven H columns. Require a value above both 25% of the named median and $6\lVert w\rVert_2$. Keep maxima more than 1.5 scaled units from the nearest label, using three H pixels and one native N bin as units. Match to remaining slots using the same standardized spatial distance squared plus twice the squared log ratio of relative strengths.
6. Translate each matched trajectory by the measured point minus its simulated control position. Retain the sampled displacements. With an FT1, multiply matched heights by $\sqrt{\operatorname{clip}(A_\mathrm{meas}/A_\mathrm{sim},0.25,4)}$, then rescale **all** heights to preserve the original sum of squared center heights. This limits the influence of blended maxima.

The number of peaks stays fixed. Only matched list labels enter the output lists. Extra maxima stay anonymous. The procedure reads no later peak list or changing target spectrum. It preserves within-track displacements and height ratios, while matching partners separately can change their original common N position. Keep these reference-assisted simulations separate when assessing performance without starting data.

## 9. Build the complex FT1 signal

**Purpose.** Simulate a finite, processed proton acquisition for each pair. A line near a column boundary, a split line and two overlapping peaks then affect neighboring columns according to the same window and sampling grid.

In [nmr_learning/processing.py](../nmr_learning/processing.py), `direct_fid()`, `oscillation()` and `transform()` implement the following steps. A free induction decay (FID) is the time signal preceding the direct Fourier transform.

1. **Apply the recorded direct window.** For $D$ acquired samples take $w_k=\cos(\pi k/[2(D-1)])$. Multiply $w_0$ by the value in step 2. This is the cosine form of [NMRPipe SP](https://spin.niddk.nih.gov/NMRPipe/ref/nmrpipe/sp.html) with offset 0.5, end 1 and power 1. It tapers the end of the acquisition.
2. **Form a damped doublet.** For a peak at pair $j$, let $b_k=w_k e^{-R_Ht_{2k}}\cos(\pi Jt_{2k})$. The cosine represents two equal components separated by $J$ Hz. Divide by $\sum_k b_k$ to make the absorptive response exactly one at the continuous line center. This separates apparent height from width.
3. **Place the proton line.** At column $c$ the phase difference is $\alpha_k=2\pi(c-x)k/C$. The real proton profile including dispersion is

$$
L_{pj}(c)=\frac{\sum_k b_k\,[\cos\alpha_k+d_p\sin\alpha_k]}{\sum_k b_k}.
$$

4. **Give the line its indirect phase.** With height $A_{pj}$ from steps 7–8, form the complex coefficient

$$
Q_{pj}=A_{pj}\exp\left(i[2\pi t_{1j}F_N(N_{pj}-N_\mathrm{carrier})+\phi_p]\right).
$$

5. **Sum before taking magnitudes.** The ideal mixed-domain signal is $S_j(c)=\sum_p Q_{pj}L_{pj}(c)$. Overlapping peaks can reinforce or cancel. Each indirect phase starts afresh using that pair's frequency. There is no phase accumulation over the elapsed laboratory seconds.

The implementation computes the same sum efficiently. It shifts each finite FID to its fractional column, uses conjugate reflection to get a real proton line in each quadrature, puts the **same** complex N factor on both halves and uses a 2048-point inverse FFT with positive sign and no amplitude division. The zero-time sample is shared between the halves. [tests/test_acquisition.py](../tests/test_acquisition.py) checks this against the explicit sum above. The effective model omits detailed pulse-sequence and exchange evolution, which can matter for [two-dimensional NMR lineshapes](https://pmc.ncbi.nlm.nih.gov/articles/PMC4843008/).

## 10. Add instrument errors, noise and solvent signal

**Purpose.** Real FT1 data show unequal Fourier halves, noise correlated across proton columns, broad baseline variation and large early signals near solvent. The calibration uses comparisons of the measured signal and blank bands. The numbers below are family-level approximations. They are never estimated from the requested target scan during default generation.

### Quadrature imbalance and baseline

In `instrument()` draw the ratio $r\sim N(\mu_r,0.014)$ and phase $\psi\sim N(\mu_\psi,0.035)$ radians independently once per scan. The model columns give the means used in the code. The comparison columns show medians of estimates computed from the 40 local FT1 files, rounded to three decimals.

| Family | Scans | Model $\mu_r$ | Fitted median $r$ | Model $\mu_\psi$, rad | Fitted median $\psi$, rad |
| --- | ---: | ---: | ---: | ---: | ---: |
| GB3 States | 12 | 0.94 | 0.946 | 0.045 | 0.050 |
| GB3 fast ramp | 2 | 0.74 | 0.725 | 0.35 | 0.372 |
| GB3 other echo | 3 | 0.91 | 0.920 | 0.04 | 0.058 |
| PDZ States | 7 | 0.94 | 0.921 | −0.015 | −0.016 |
| PDZ fast ramp | 2 | 0.74 | 0.741 | 0.06 | 0.053 |
| PDZ other echo | 3 | 0.91 | 0.888 | −0.18 | −0.179 |
| GB1 Rance–Kay | 11 | 0.97 | 0.966 | 0 | 0.002 |

To reproduce the comparison, iterate over `(exp, p)` in `benchmarks.generate.catalog()`. In `nmr_tracks/spectrum.py` use `scan = read_ft1(exp.path, p.mode, carriers=exp.carriers)` with the default amide crop, then `calibrate(scan.signal)`. Group by protein and mode, separating `p.fast_ramp`, and take medians of `ratio` and `phase`. The estimator excludes the first pair, compares the norms of the Fourier halves and finds a phase that concentrates signal power. This is a check on the chosen means. The small groups give limited evidence for the assumed SDs.

In `distort()` take a Fourier transform across H columns, multiply its bins by $r^{s/2} e^{-i\psi s}$ with $s$ the sign of each FFT frequency, then transform back. The zero bin is unchanged. This is the inverse of the global correction in [nmr_tracks/spectrum.py](../nmr_tracks/spectrum.py). The peak-specific phase and dispersion from step 7 remain.

For the full-first-point echoes, `correct_baseline()` subtracts each row's mean over the final 206 columns, following the [NMRPipe CBF tail correction](https://spin.niddk.nih.gov/bax-apps/NMRPipe/ref/nmrpipe/cbf.html). The code applies it separately to the distorted peaks and the completed background. The background is added after peak distortion.

### Receiver noise and broad baseline

1. **Correlate neighboring columns.** Start with independent standard normals for real and imaginary parts at each pair × Fourier bin. Mirror the direct cosine window about zero, filling unused bins with zero, and multiply its zero coefficient by $\sqrt{2}$. Weight the complex noise by this array, take an unscaled inverse FFT across columns and divide by the array's Euclidean norm. This gives unit variance per quadrature before subsequent corrections and the covariance of a windowed transform.
2. **Approximate solvent suppression.** Let $u=H-4.773$ in ppm, $f=uF_H/SW_H$ and $\operatorname{sinc}(x)=\sin(\pi x)/(\pi x)$ with value 1 at zero. The low-pass response $L=\operatorname{sinc}(33f)/\operatorname{sinc}(f)$ comes from a 33-point boxcar, corresponding to the ±16 points in [NMRPipe SOL](https://spin.niddk.nih.gov/bax-apps/NMRPipe/ref/nmrpipe/sol.html). Set $P=1-L$ and multiply noise by $\sqrt{P^2+(0.35L)^2}$. The 0.35 floor leaves residual noise near the carrier. Call the result $Y$.
3. **Correlate broad offsets across pairs.** Draw $z_j$ with independent standard normal real and imaginary parts, once per pair. Set $B_0=z_0$ and $B_j=(z_j+\rho z_{j-1})/\sqrt{1+\rho^2}$ thereafter. Use $\rho=-0.09$ for GB1 and 0.30 otherwise. This shares a small part of the preceding offset without wrapping the last pair into the first.
4. **Combine by family.** For GB1 multiply the imaginary part of $B$ by 1.18, then use $0.89Y+0.40B$. For GB3 or PDZ take $a=0.22$ or 0.10 respectively and multiply $a$ by 0.68 in echo mode. Use $\sqrt{1-a^2}Y+aB\,6.7Pu/(u^2+0.12^2)$. The latter term changes sign across the carrier.

### Additional measured patterns

- **GB3 States only.** In $0<H<2.8$ ppm add 21 weak lines. Each has a center $h\sim U(0.35,2.45)$ ppm and phase increment $\theta\sim N(\pi,0.48)$ radians per pair. Its contribution is $3.4\exp[-0.02(\mathrm{hot\_c}-25)]\,\exp[j(i\theta-0.008)]/(1+((H-h)/0.019)^2)$. These nearly alternate sign and affect the noise estimate even outside the amide crop.
- **Fast ramps only.** Add a broad Gaussian centered at 4.23 ppm for GB3 or 5.12 ppm for PDZ with SD 0.21 ppm. Its coefficient is 21 times a fresh complex standard normal per pair, shared across the profile. This models residual fluctuations around water.
- **First two pairs.** With `transient=True` add a deterministic real solvent profile to pair 0. Add 47% of it to pair 1 in echo mode or 30% otherwise. This term captures a broad early feature that the stationary noise model misses. Switching it off consumes the same random draws.

For the early profile define $D=-P/u$ with $D=0$ at the carrier, $a=2\pi f$, $v=\mathrm{start\_c}-25$ and $K=\operatorname{sinc}(2f)/\operatorname{sinc}(f)^2$. In `_solvent_transient()` the first-pair shapes before any tail subtraction are as follows.

| Condition | Added real signal |
| --- | --- |
| GB3 States | $(11-0.21v)D-0.6\cos a$ |
| PDZ States | $6D$ |
| GB1 | $(2.6-0.06v)D$ |
| Full-first-point echo | $q(DK+0.21\cos a-0.25\cos(2a))$ with $q=12$ for GB3 and 4.5 for PDZ |
| Other PDZ echo | $D$ |
| Other GB3 echo | $qD+0.75-0.55\cos a$ with $q=14$ for slow and 9 otherwise |

The filtered wing follows the idea of [time-domain convolution for solvent suppression](https://doi.org/10.1016/0022-2364(89)90391-0). The cosine terms and their coefficients approximate the measured baselines. [docs/results/simulation/background-scans.csv](results/simulation/background-scans.csv) compares measurements with paired simulations with and without this profile.

## 11. Mask, normalize and write the acquisition

**Purpose.** Match the input format and units used for experimental analysis, while retaining complete truth even where no sample is observed.

1. With `--missing`, zero a block of $\lfloor M/16\rfloor$ pairs starting at $\lfloor M/3\rfloor$. Also draw $\lfloor M/10\rfloor$ distinct pair indices uniformly without replacement from the whole scan and zero them. The sets can overlap. Both quadratures and all columns disappear together. The block location and counts are stress-test choices.
2. On pairs that still contain signal, take the median magnitude in columns with $H<2$ or $H>11.5$ ppm. Divide it by $\sqrt{2\ln 2}$ to get the scale $\sigma$. For independent equal-variance Gaussian quadratures this converts the Rayleigh median to a single-quadrature SD. With structured background it is an operational noise estimate, identical in definition to the experimental reader's.
3. Divide the complex data, the clean peak sum and the individual truth heights by $\sigma$ in memory. `Simulation.clean` includes distortion and baseline correction for **all** pairs, before background or masking. Only the data and truth are exported. Because the scale is estimated from the completed scan, a paired change to the signal or mask can slightly change all normalized values.
4. Save the eight files below. The hottest index is the final pair when it attains the maximum fraction, including in controls. Otherwise use the first maximum. Lists describe the simulated state even at a missing pair.

| File in the requested output directory | Contents and units |
| --- | --- |
| `test.ft1` | Undo normalization by multiplying by $\sigma$. For States negate even zero-based pairs, for echo multiply by $-i$, and for Rance–Kay leave the phase unchanged. Write a 512-word NMRPipe header and alternating real and imaginary rows of little-endian float32, shape $2M\times2048$. |
| `test.ft2` | Use the in-memory phased data, apply a cosine across the $M$ pairs with half first point, pad to 1024, transform along N, correct the dwell offset and center the signed real plane. Write 1024 × 2048 float32 values in raw intensity units after the header. |
| `truth.csv` | One row per peak and increment. Includes assignment, observed flag, both clocks, °C, fraction, H and N in ppm, normalized height, effective rates in s⁻¹, $J$ in Hz, local phase in radians and dispersion. Peaks start at 1, increments at 0. |
| `temperatures.txt` | One simulated temperature per pair, including gaps. |
| `start.list` and `hot.list` | Named subset only, at pair zero and at `hot_increment`. SPARKY column order is assignment, N ppm, H ppm. |
| `simulation.json` | Protocol, seed, scenario, hottest index, achieved temperatures, counts, $\sigma$ under `noise`, **global** imbalance, optional reference provenance, generator switches, NumPy version, calibration ID, schema and SHA-256, algorithm revision and source SHA-256. A null `pair_seconds` selects the nominal interval. `resolved_pair_seconds` records the resulting value. |
| `calibration.toml` | Exact bytes of the selected snapshot. Pass this path with `--calibration` to reuse the settings. |

The FT2 path in `nmr_tracks/spectrum.py` uses `Spectrum.conventional()`. It multiplies the indirect inverse FFT by $\exp(2\pi i d\,\mathrm{fftfreq}(1024))$, shifts the real result and multiplies by $1024\sigma$. [nmr_tracks/reconstruct.py](../nmr_tracks/reconstruct.py) writes the plane. This is the project's common display convention. Some original experimental processing scripts differ. The finer display grid does not provide 1024 independent acquisition times.

## Worked example

The command in [step 1](#1-choose-a-protocol) produces a 128-pair GB3 States scan with 105 peaks, 54 names and $105\times128=13{,}440$ truth rows in `runs/guide-gb3-347/`. The seed gives a 9.392 s lag, a 48.530 s response time and a stretch of 1.405. The hottest pair is 127. Here are five rows for `S20N-H` from `runs/guide-gb3-347/truth.csv`, rounded for display.

| Pair | Lab time, s | $t_1$, ms | °C | $g$ | H, ppm | N, ppm | Center height, noise units |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00 | 0.228 | 25.000 | 0.0000 | 9.44977 | 126.45245 | 83.68 |
| 8 | 37.20 | 3.879 | 32.342 | 0.3671 | 9.48516 | 126.44223 | 52.20 |
| 16 | 74.40 | 7.531 | 40.572 | 0.7786 | 9.51856 | 126.43673 | 34.62 |
| 32 | 148.80 | 14.833 | 44.755 | 0.9878 | 9.53662 | 126.42976 | 25.63 |
| 127 | 590.55 | 58.191 | 45.000 | 1.0000 | 9.53764 | 126.42957 | 9.25 |

By pair 32 most of the motion is complete. Height keeps falling because the indirect evolution time keeps increasing.

### From one peak to one stored pixel

At pair 8, peak 20 is at column $x=421.1735$ and nitrogen offset $f=33.3085$ bins. Its $R_H=61.386$ s⁻¹, $R_N=20.245$ s⁻¹ and $J=9.104$ Hz. Indirect attenuation is 0.9245. Its local phase is −0.01270 radians and its dispersion coefficient is 0.09306. At the nearest full-grid column, 421, the direct profile is 0.99231 and the total indirect phase is 13.88505 radians.

| Stage at pair 8, column 421 | Real | Imaginary |
| --- | ---: | ---: |
| Peak 20 alone, normalized | 12.9203 | 50.1570 |
| All 105 peaks summed, normalized | 13.3119 | 52.6157 |
| After global imbalance, normalized | 12.6717 | 50.7472 |
| After adding background, normalized | 12.6216 | 51.5415 |
| Raw rows 16 and 17 on disk, after scaling and States sign | −13.1867 | −53.8490 |

For comparison the first four rows use the same final $\sigma=1.04477024$. The global ratio is 0.929729 and the global phase is 0.048926 radians. Only the last row has the file's quadrature convention.

Verify the example from the project root. Request the whole H axis so that column 421 means the same thing on disk and in memory. By default `read_ft1` crops to 5.8–11.5 ppm.

```bash
uv run --locked python - <<'PY'
import csv
import json
from pathlib import Path

from nmr_tracks import read_ft1

folder = Path("runs/guide-gb3-347")
meta = json.loads((folder / "simulation.json").read_text())
with (folder / "truth.csv").open() as stream:
    track = [row for row in csv.DictReader(stream) if row["peak"] == "20"]
scan = read_ft1(folder, mode="auto", h_range=(-8, 18))
assert scan.signal.shape == (128, 2048) and scan.mode == "states"
assert len(track) == 128 and meta["hot_increment"] == 127
assert abs(scan.signal[8, 421] - (12.6216 + 51.5415j)) < 0.001
print(track[8]["assignment"], track[8]["temperature_c"], scan.signal[8, 421])
PY
```

## How training examples differ

The calibrated detector and temporal streams reuse the same `draw()`, `instrument()` and `background()` as a standalone scan. The training code samples **which** acquisition to generate and approximates the imperfect estimates available during prediction. These are training choices. They do not describe the frequency of protocols, missed peaks or fit failures in nature.

The project-root `train.py` uses [nmr_learning/colab.py](../nmr_learning/colab.py). Both workers default to `--simulation calibrated` and `--amplitude variable`. The detector defaults to `--trajectory linear` and seed 15021, the temporal worker to `--trajectory curved` and seed 29451. Validation and test seeds are the training seed plus 1 and 2, respectively. Neither worker reads a reference spectrum or list. See [docs/training.md](training.md) for Colab commands.

### A. Sample a protocol

In [nmr_learning/stream.py](../nmr_learning/stream.py), `random_protocol()` selects a scan for a batch of a given length. The training loops alternate 64 pairs on odd steps with 128 on even steps. Each scan supplies several examples within a batch. Those examples share a sample and a noise realization.

1. For 64 pairs choose uniformly from GB3, PDZ and GB1. For 128 choose uniformly from GB3 and PDZ.
2. With probability 0.20 choose a control. Choose its temperature uniformly on a 5 °C grid from 25 through 45 for GB3, 35 for PDZ or 50 for GB1.
3. For the remaining 80%, GB1 always heats exponentially by 5 °C from a uniformly chosen start in 25, 30, 35, 40 or 45 °C.
4. For changing GB3 or PDZ scans, choose the ramp/cycle branch with probability 0.50, rising to 1 for 64-pair PDZ. Within that branch use a cycle with probability 0.40 and a linear ramp otherwise, both from 25 to 37.7 °C. Only 128-pair linear GB3 draws can be slow, with conditional probability 0.50.
5. The remaining branch uses exponential heating. Choose uniformly from 25→30 and 30→35 °C, extended by 35→40, 40→45 and 25→45 for GB3 or 25→35 for PDZ. For 128 pairs add 25→37.7 to the applicable list.

For instance, among 64-pair PDZ draws the unconditional profile probabilities are 20% control, 32% cycle and 48% linear. This deliberate sampling favors moving spectra. It is different from drawing a uniform row from the catalog.

### B. Render a scan and emulate the information available at inference

- **Rendering.** [nmr_learning/kernels.py](../nmr_learning/kernels.py) tabulates processed singlets on an integer decay grid of 0–140 s⁻¹ at 1/32-pixel resolution. Around the nearest column it interpolates the two components at offsets $\pm J/(2F_H\Delta H)$ across ±48 columns and normalizes at the continuous center. It approximates the distant absorptive and dispersive wings by convolution, adds any extra first-point contribution and corrects the tail baseline where applicable. This avoids evaluating a full finite FID for every peak in every batch.
- **Calibration.** `scene()` estimates the scale from the background alone before masking. It leaves the global peak distortion out and applies the known inverse imbalance to the normalized background, approximating the result of calibration. Local phases and dispersion remain. This is one reason the same seed does not imply identical standalone and training arrays.
- **Estimated heating.** A control is offered as a possible linear ramp with estimated H shift $N(0,0.2)$ pixels. A linear ramp keeps its exact fraction. For exponential or cycle scans use $\hat g=\operatorname{clip}(g+g(1-g)[a+b(2g-1)],0,1)$, with independent scan draws $a\sim N(0,0.095)$ and $b\sim N(0,0.16)$. This perturbs intermediate estimates smoothly while preserving the endpoints at $g=0,1$.
- **Estimated H displacement.** For changing scans take $m$, the median peak displacement in pixels between pair zero and the first maximum of $\hat g$. Add a scan error $N(0,0.2+0.055\operatorname{abs}(m))$. True positions and temperatures remain available for targets.
- **Gaps.** With probability 0.10 per scan, mask $\lfloor M/10\rfloor$ distinct uniformly sampled pairs and a block of length $b=\lfloor M/16\rfloor$ starting at a uniform integer from 1 through $M-b-1$. Overlap is permitted. The Python constructors `Simulator` and `SeriesSimulator` expose `gap_probability` in `nmr_learning/synthetic.py` and `nmr_learning/sequence_data.py`. The networks receive the observation mask and zeroed signal at gaps.

### C. Detector crops

**Purpose.** Show the detector both crowded patches and regions it should leave empty. `_crop()` in `nmr_learning/stream.py` takes up to eight patches per scan.

- Estimate a representative point on each peak's endpoint chord. Average $\hat g$ with weights $\exp(-j/M)$ on observed pairs, reducing the first weight to one quarter. For N also weight by squared phase sensitivity, proportional to $t_1^2$.
- Choose anchor peaks uniformly without replacement. With 70% probability per crop place the anchor between 0 and 48 pixels from the left target edge using $U(0,48)$ and offset its N center by $U(-8,8)$ native bins. Otherwise choose a left H edge uniformly in 6.6–10.8 ppm and an N center uniformly across the native band. Round and constrain the crop to the allowed grid, with half-bin N spacing.
- Keep 48 target H columns with 24 context columns on each side. Demodulate by the chosen N center. All peaks contribute to the 96-column input, including lines whose centers land outside the 32 × 48 target grid. In-band labels include first and hottest coordinates and mean height. Zero height marks padding.
- [nmr_learning/features.py](../nmr_learning/features.py) evaluates seven trial H shifts, spaced by four pixels around the estimated shift. Five complex projections per trial give 70 real feature planes. Ten metadata planes bring the total to 80. The model uses a 32 × 48 grid per plane.

### D. Temporal windows

**Purpose.** Approximate the errors and leftover neighbors seen after a coarse fit. [nmr_learning/windows.py](../nmr_learning/windows.py) selects up to 24 peaks per scan without replacement, with weights $\min(1,\bar A/3)$ using each peak's mean normalized height $\bar A$. Weak lines are less likely to be picked. Unnamed peaks remain eligible.

1. **Fit a chord.** Fit a straight line in $\hat g$ to each true H column and N coordinate. Weight observed pairs by squared height, reduce the first weight by a factor of 100 and include $t_1^2$ for N. This approximates the varying sensitivity of the fit.
2. **Perturb the fit.** Let $w=1/\max(\bar A,0.7)$, $s=J/(2F_H\Delta H)$ and $d_p$ be dispersion. Each $E$ in the following table is a separate per-peak $t_5$ draw clipped to $[-4,4]$. The endpoint errors are interpolated across the scan. The heavy tails allow occasional large fitting errors.

| Quantity | Correction used by `coarse()` |
| --- | --- |
| H column | Add $d_p(0.13+0.23s^2)+(0.022+0.28w)[(1-\hat g)E_1+\hat g E_2]$ pixels |
| N coordinate | Add $(a+0.036w)(1-\hat g)E_3+(0.0016+0.014w)\hat g E_4$ ppm, with $a=0.043$ for exponential and 0.005 otherwise |
| Estimated height scale $S$ | $\max(0.3,\bar A\exp[b+0.022s^2+(0.013+0.09w)E_5])$ with $b=0.016$ for GB1 and 0.008 otherwise |

3. **Subtract imperfect neighbors.** Approximate each line by a pseudo-Voigt profile, a weighted sum of Lorentzian and Gaussian profiles, with 90% of the dispersion. With $\gamma=R_H/(2\pi F_H\Delta H)$ in pixels, use width $\sqrt{\gamma^2+0.8^2+2.45s^2}$ times 1 for GB1 or 1.05 otherwise. The Gaussian weight is $(0.29+0.43s^2)/\gamma$ clipped to 0.04–1. Smooth the heights with a Gaussian SD of $M/32$ pairs and rescale to mean $S$. Omit each fit with probability $0.13/S$. A fitted phase absorbs the weighted mean N phase error plus a per-peak $N(0,0.015)$ radian error. Subtract the retained fits and add the selected candidate's own fit back.
4. **Follow the candidate.** Linearly interpolate 17 H samples about the moving coarse center and demodulate by its estimated N frequency. In [nmr_learning/sequence.py](../nmr_learning/sequence.py), normalize by $S$ and apply the inverse hyperbolic sine separately to real and imaginary parts. Add five channels for $\hat g$, $2\pi t_1F_N/20$, observation mask, normalized pair order and $\log(S)/4$. This gives 39 channels per pair.
5. **Supply the targets.** Use $(x-x_\mathrm{coarse})/1.5$ in pixels, $(N-N_\mathrm{coarse})/0.08$ in ppm and $\log(A/S)$. Supervision retains truth through gaps. For reporting, constant heights are flat. Other examples are labeled growth if the final-quarter median exceeds the first-quarter median and decay otherwise.

The online proxy mimics errors seen with the detector and fitter. [benchmarks/windows.py](../benchmarks/windows.py) separately runs the actual frozen detector and first fit for the [window comparison](results/simulation/windows.csv). That audit is independent of the online data stream. The training option `--simulation legacy` selects the earlier generators described in [docs/simulation-fidelity.md](simulation-fidelity.md). The historical stress benchmark in `benchmarks/trajectories.py` also has a separate generator.

### E. Optional mixed training batches

The [follow-up experiments](improvement.md#changing-the-proportion-of-legacy-examples) also test whether exposure to a second distribution improves robustness. Omitting `--legacy-fraction` keeps the calibrated training stream described above. When supplied to a calibrated job, this setting changes the composition of each optimization batch. It leaves the numerical calibration and the standalone spectrum generator unchanged.

1. For a batch of size $B$ and fraction $f$, [nmr_learning/mixtures.py](../nmr_learning/mixtures.py) sets $m=\operatorname{round}(B f)$ using Python's nearest-integer rounding with ties to even. Both counts must be positive. With `--batch-size 32 --legacy-fraction 0.5` every batch has 16 calibrated and 16 legacy detector examples. These counts are fixed by design. Only the examples within each stream are random.
2. Both simulators start from the training seed, keep separate state and use the same number of indirect pairs, path family and apparent-height mode for the batch. Their internal distributions and sequences of draws differ. They produce $B-m$ calibrated examples followed by $m$ legacy examples. For detection, pad peak lists to the longer of the two batch lengths along the peak dimension. The temporal network combines windows directly. The intrinsic amplitude mode is only available to the calibrated generator.
3. Use the calibrated generator alone for validation and checkpoint selection at `seed + 1` and for testing at `seed + 2`. The [training guide](training.md) explains how to launch the jobs. The [training inventory](results/improvement/recipes/training.csv) gives the actual batch counts and numerical calibration for each experiment.

## Evidence and limits

The following sources let you distinguish a number recorded by the instrument from a number chosen to reproduce a distribution. The local `data/` directories are needed only to inspect the original measurements or supply optional references. The compact summaries live in [docs/results/simulation/](results/README.md#calibrated-simulation).

| What to check | Source and interpretation |
| --- | --- |
| GB3 States settings | In `data/ETH/GB3_VT/25_to_45_unstable_128_t1_points/`, `master_script.com` gives observation frequencies, sweep widths, carrier labels, cosine window and zero fill. The `test.ft1` header gives 955 direct points after filter correction, whereas the conversion command specifies 1024 before correction. |
| PDZ echo processing | In `data/ETH/PDZ_VT/PDZ_unstable_25_to_37.7_to_25_N64/`, `master_script.com` specifies the full direct first point and CBF. The test in `tests/test_acquisition.py` checks the final 206-column mean and the instrument grids against local FT1 data. |
| GB1 Rance–Kay settings | In `data/GB1/GB1_2026Aug29/gNhsqc_25stC_stable.fid/`, `fid.com` records the quadrature convention and grid, `procpar` describes the acquisition and `nmrproc.com` contains processing instructions. |
| Temperature and geometry | `benchmarks/populations.py` reproduces the [Varian fit](results/simulation/methanol.csv) and [stable-list slopes and bends](results/simulation/positions.csv). The lists are in `data/ETH/GB3_VT/listy/`, `data/ETH/PDZ_VT/listy/PDZ_VT_vsav_ref_listy/` and `data/GB1/GB1_2026Aug29/listy_pikow/`. |
| Direct line and height estimates | [benchmarks/lines.py](../benchmarks/lines.py) selects 13-column isolated windows with at least 90% of squared singular values in the leading component. [Height ratios](results/simulation/heights.csv) compare final- and first-quarter medians for assigned fitted paths in changing scans. The simulated named heights in this audit precede final noise scaling. Both selections favor recoverable peaks. |
| Signal, artifacts and conditioning | [benchmarks/fidelity.py](../benchmarks/fidelity.py) compares [whole scans](results/simulation/scans.csv), [outer bands](results/simulation/background.csv) and [separate starting references](results/simulation/conditioned.csv). These are checks on the combined model. A good match cannot uniquely determine its individual coefficients. |
| Training approximations | [docs/results/simulation/matching.csv](results/simulation/matching.csv) and [window-scans.csv in the same directory](results/simulation/window-scans.csv) record candidate selection and window diagnostics. The online error distributions are approximations to those effects. |

The comparison includes 40 acquisitions, with 21 for development and 19 for internal checks. Stable references, proteins and prior exploratory analyses overlap across the collection. Some adjustments followed inspection of those checks. Treat these numbers as local calibration for GB3, PDZ and GB1. Generalization to another protein, spectrometer or pulse sequence needs new measurements.

For a reproducible comparison, retain the source revision, `simulation.json`, `calibration.toml` and any external inputs. Compare one option at a time with the same protocol and seed. Changing protein, length or conditional branches can change the number of draws, so a shared seed alone does not ensure every random variable remains paired.
