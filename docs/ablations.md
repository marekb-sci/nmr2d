# Which components improve peak tracking?

The simulated path tables here used whole-path matching. New runs [choose partners at increment zero](initial-assignments.md). The measured comparisons already used starting assignments.

**On 1,509 measured endpoints, fitting the original neural candidates with their original names changed the hit count by −2 for straight paths and +1 for curved paths.** The complete refinement procedure gained 35 and 31 hits, respectively. It also changed which peaks were reported and which could be named. This makes the larger gains a measure of the combined procedure.

**Signal fitting showed its clearest benefit on withheld observations.** With the same candidate set, the median paired gain in explained complex signal energy was 10.43 percentage points for straight paths and 10.06 for curved paths. Both improved on all 24 changing-temperature acquisitions. These gains include adjustments to line shapes, phase and heights.

[Main results, pages 7–8](main-results.pdf) · [Worked notebook](../notebooks/05_component_ablations.ipynb) · [Study definitions](../ablations/design.py) · [Numerical results](results/README.md#component-studies)

## What changes in each experiment?

The files in `ablations/` describe comparisons independently of the four analysis stages. Each pair changes one declared setting. Shared models run once per dataset. All current component comparisons use the variable-height configuration. The [primary experiment](evaluation.md#results-against-stable-lists) crosses constant and variable heights with linear and curved positions separately.

| Study | Before → after | Held fixed | Status |
| --- | --- | --- | --- |
| `optimization` | Direct network output → fixed candidates or full refinement | Checkpoints, initial detector settings and input signal | Evaluated |
| `detector` | Analytical search → learned detection | Geometry and absence of temporal network | Evaluated |
| `temporal` | Detector and splines → add temporal predictions | Detector, position and height bases | Evaluated |
| `points` | Adaptive position basis → 6 or 24 control points per coordinate | Both checkpoints, measured grid, height basis and penalty parameters | Evaluated |
| `features` | Omit one group of detector inputs → full inputs | Width, training distribution, seeds, temporal checkpoint and inference | Colab jobs prepared |
| `size` | 32 → 64 channels in one network | Other network, inputs, training distribution, seeds and inference | Colab jobs prepared |

The arrow sets the sign of each difference. All matched runs use the same acquisitions or simulation layouts. Neural predictions pass a final score cutoff **strictly above 0.5**. The analytical detector has no neural score. A shared switch can affect several downstream operations. The comparisons below describe those operations explicitly.

## How much does physics-based optimization add?

`--physics` selects analytical detection **and** fitting to the complex signal. To measure optimization starting from neural predictions, keep the same detector and compare these stages.

1. **Direct** (`--neural-only`). Use the learned positions without a joint signal fit. For a straight path, the detector supplies a single height scale applied to the common acquisition envelope. For a curved path, the temporal network supplies a position and height at each increment. Both use nominal line-shape parameters.
2. **Fixed candidates** (`--fixed-candidates`). Start from those same proposals, retaining all candidate IDs and scores. The straight model fits endpoints, height coefficients and line shape. The curved model projects the proposals onto splines and performs eight sweeps against the shared residual. There is no new search, removal of candidates or second temporal prediction. Projection and regularization are part of the curved intervention.
3. **Full refinement** (the default). Fit the initial peaks, look for additional components in residuals and remove weak fits. Curved fits can also look for close companions and use temporal predictions on neighborhoods corrected for other fitted peaks. This measures the whole procedure a user would run.

For each direct and fixed fit we compare two naming rules. **Frozen** reuses the direct fit's start-list mapping, including every miss. **Per fit** uses the same starting list independently after each fit. Within either rule the names are frozen before consulting later lists. The full pipeline can add and drop tracks, so the original ID mapping would have no consistent meaning there.

### Measured endpoint agreement

The [measured table](results/ablations/measured.csv) counts a hit when both position errors are at most 0.020 ppm in ¹H and 0.150 ppm in ¹⁵N. Unassigned eligible labels count as misses. Each comparison uses the same 24 changing-temperature acquisitions. Gains and losses refer to individual label–scan pairs, always relative to direct output. “pp” means percentage points.

| Shape and fit | Naming | Hits / 1,509 | Gained | Lost | Change (pp) | Scans better / tied / worse |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linear direct | Start list | 1,364 | — | — | — | — |
| Linear fixed | Frozen | 1,362 | 9 | 11 | −0.13 | 1 / 20 / 3 |
| Linear fixed | Per fit | 1,383 | 36 | 17 | +1.26 | 11 / 10 / 3 |
| Linear full | Per fit | **1,399** | 49 | 14 | **+2.32** | 13 / 10 / 1 |
| Curved direct | Start list | 1,365 | — | — | — | — |
| Curved fixed | Frozen | 1,366 | 11 | 10 | +0.07 | 2 / 19 / 3 |
| Curved fixed | Per fit | 1,369 | 21 | 17 | +0.27 | 5 / 14 / 5 |
| Curved full | Per fit | **1,396** | 53 | 22 | **+2.05** | 11 / 9 / 4 |

Where did the full gains come from? Of the 49 newly correct linear endpoints, 36 previously had no assignment. Five previously correct endpoints became unassigned. For the curved fit those counts were 33 of 53 and five. The net contributions from transitions between a miss due to no assignment and a hit were therefore **+31** and **+28**. Other gains and losses involve labels assigned in both runs, potentially to different tracks.

With names frozen, 1,426 of 1,509 endpoints were assigned for each geometry. On these same labels, mean absolute **displacement** error for ¹H / ¹⁵N changed from 3.96 / 3.01 to 3.90 / 2.93 Hz for straight paths and from 4.04 / 3.53 to 4.15 / 3.30 Hz for curved paths. Displacements use the fitted cold and hot positions. A small change in hits at one tolerance can coexist with changes in continuous error.

We also compared **Pearson correlations of shifts** in Hz using only assignments shared by each pair. With fixed names the ¹⁵N correlation decreased for the linear solver even as its mean absolute error fell. Correlation is insensitive to an additive shift or positive rescaling and can be affected by a few large errors.

| Direct → fitted | Assigned in both | ¹H r, before → after | ¹⁵N r, before → after |
| --- | ---: | ---: | ---: |
| Linear fixed, frozen | 1,426 | 0.971 → 0.973 | 0.829 → 0.821 |
| Linear full, per fit | 1,415 | 0.973 → 0.974 | 0.840 → 0.869 |
| Curved fixed, frozen | 1,426 | 0.971 → 0.974 | 0.787 → 0.794 |
| Curved full, per fit | 1,418 | 0.971 → 0.976 | 0.790 → 0.851 |

A sensitivity check in [notebook 05](../notebooks/05_component_ablations.ipynb) selects the scan with the largest fall in ¹⁵N correlation across the two frozen comparisons. For GB1 heated to 40 °C, the linear fit changed r from +0.231 to −0.211 over 54 tracks. The reference shift for track 14 was −17.20 Hz, versus +7.17 Hz directly and +25.12 Hz after fitting. Omitting that track for diagnosis alone gives +0.590 and +0.722. All reported scores retain the track. The [individual shifts](results/ablations/frozen-shifts.csv) support repeating this check on every scan.

Removing one scan at a time gives ranges of −0.42 to +0.14 pp and −0.21 to +0.21 pp for the fixed, frozen comparisons. For the two full procedures the ranges are +2.13 to +2.52 pp and +1.68 to +2.24 pp. These [scan-level checks](results/ablations/measured-scans.csv) describe sensitivity to a single acquisition. Repeated proteins, labels and lists limit independent replication.

| Other reference sets | Eligible | Direct | Fixed, frozen | Fixed, per fit | Full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intermediate, linear | 1,913 | 1,678 | 1,674 | 1,723 | 1,754 |
| Intermediate, curved | 1,913 | 1,672 | 1,677 | 1,680 | 1,758 |
| Stable control, linear | 973 | 950 | 949 | 947 | 953 |
| Stable control, curved | 973 | 944 | 947 | 947 | 954 |

Intermediate comparisons use 30 lists across 14 scans at the first ascending crossing of each nominal temperature fraction. The 16 stable controls reuse the starting list at the last increment. These are consistency checks. See [evaluation design](evaluation.md#design) for the selection rules and their limits.

### Predicting hidden signal

The [five-fold test](results/ablations/signal-folds.csv) hides each observed quadrature pair once. For each scan, sum the squared complex errors across all hidden rows, divide by the summed energy of those rows and subtract the ratio from one to obtain $Q$. This compares signal reconstruction without using any peak list.

| Fit | Median Q, 24 changing scans | Median gain from direct (pp) | Median Q, 16 controls |
| --- | ---: | ---: | ---: |
| Linear direct | 84.80% | — | 87.68% |
| Linear fixed | 96.62% | +10.43 | 98.05% |
| Linear full | 97.32% | +11.49 | 98.26% |
| Curved direct | 86.91% | — | 87.64% |
| Curved fixed | 97.24% | +10.06 | 98.28% |
| Curved full | 97.85% | +11.03 | 98.52% |

**The fixed-candidate optimizer improved Q in all 24 changing scans and all 16 controls for each geometry.** The [paired gain](results/ablations/signal.csv) takes the median of within-scan differences. Subtracting the displayed medians gives a different quantity. Signal prediction depends on line shape, phase, height and position throughout the acquisition. Strong signals contribute more than weak ones. This test is especially sensitive to aspects that an endpoint tolerance cannot see.

### Known paths and heights

In the [simulation](results/ablations/synthetic.csv), 96 acquisitions per condition contain 3,120 true paths. Each row uses a position model matching the true geometry. The true height regime varies across rows. The fit allows variable height throughout. A whole-path hit requires agreement on **every increment**, including missing rows. F1 penalizes extra and missing detections. Joint recall uses all true paths as the denominator and also requires height RMS error at most 10% of the true mean.

| True geometry and height | Direct F1 | Fixed F1 | Full F1 | Direct joint | Fixed joint | Full joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear, constant | 0.973 | 0.982 | 0.995 | 57.8% | 95.6% | 97.3% |
| Linear, variable | 0.901 | 0.904 | 0.935 | 0.0% | 76.0% | 80.4% |
| Curved, constant | 0.883 | 0.880 | 0.889 | 77.1% | 79.2% | 80.4% |
| Curved, variable | 0.823 | 0.809 | 0.829 | 63.2% | 69.8% | 71.6% |

The direct linear prediction has a single scale per peak on a common envelope. On these variable-height scans, none of the 2,811 position hits also met the strict height criterion. Fitting six peak-specific height coefficients recovered 2,370 joint hits on the same candidate set. This comparison includes the additional freedom to change height.

For curved paths with changing height, fixed refinement reduced whole-path position hits from 2,480 to 2,438 with exactly 2,907 reported candidates in both cases. Joint hits rose from 1,971 to 2,177. The full model reported 3,008 candidates, 2,540 position hits and 2,233 joint hits. **Optimizing signal improved height recovery while sometimes losing a position hit.** The full fit gives a small positive F1 change over direct temporal predictions here.

## Detection and temporal prediction

For a straight fit, replacing analytical search with the neural detection procedure gained 34 endpoint hits. For a curved fit, comparing analytical detection directly with the default fit changes **both** the detector and temporal prediction. An intermediate model (`curved-spline`) fits the same spline family from learned detections without temporal proposals. It provides two separate comparisons.

| Variable-height fit | Endpoints | Intermediate | Stable controls | Endpoint gains / losses from preceding fit |
| --- | ---: | ---: | ---: | ---: |
| Linear analytical | 1,365 | 1,699 | 938 | — |
| Linear neural | 1,399 | 1,754 | 953 | 62 / 28 |
| Curved analytical | 1,251 | 1,575 | 868 | — |
| Curved neural, splines | 1,393 | 1,755 | 953 | 165 / 23 |
| Curved neural, splines and temporal network | 1,396 | 1,758 | 954 | 3 / 0 |

All 24 changing scans gained endpoint hits when switching the curved detector. The net increase was 142 hits (+9.41 pp). Candidate generation, intensity and confidence cutoffs, suppression of close candidates and residual passes differ by detector. Analytical fits use no neural filter. These numbers measure those procedures together. For straight paths the neural detector recovered more endpoints even though the median paired change in withheld signal was −0.041 pp.

The temporal network supplies a position and height sequence and contributes to the nitrogen prior. It gained three measured endpoints, with 21 scans tied. On simulated curved paths with variable height, it raised F1 from 0.804 to 0.829 and joint recall from 69.4% to 71.6%. A list at the end of heating cannot directly test most of that sequence.

### Do the detectors rank the same way on known paths?

The table below compares both search procedures across the **same simulated populations**. All simulated peaks have variable height. Each F1 column refers to the true geometry. The last column also requires correct height on curved paths. The signal column uses the 24 changing-temperature measured acquisitions.

| Fitted model | Median Q | Linear truth F1 | Curved truth F1 | Joint recall on curved truth |
| --- | ---: | ---: | ---: | ---: |
| Linear analytical | 97.42% | 0.973 | 0.494 | 23.1% |
| Linear neural | 97.32% | 0.935 | 0.574 | 19.6% |
| Curved analytical | 97.08% | 0.937 | 0.828 | 75.0% |
| Curved neural, splines | 97.85% | 0.952 | 0.804 | 69.4% |
| Curved neural, splines and temporal network | 97.85% | 0.953 | 0.829 | 71.6% |

Analytical detection gave higher F1 on straight paths with a straight fit and on curved paths with splines alone. The ordering changed on the measured endpoint lists. A simulated test counts false detections and checks every increment. The measured test scores only named positions in incomplete lists. Both the data distribution and the outcome differ, so neither ranking can directly explain the other.

For curved fits, switching detectors increased Q in 15 of 24 measured scans, with a median paired gain of 0.126 pp. Adding temporal predictions increased Q in 21 scans, but the median paired change was only 0.003 pp. The two displayed medians round to the same value.

## Spline control points per position coordinate

`--position-points K` uses $K$ clamped cubic coefficients for **each** of ¹H and ¹⁵N, giving $2K$ position corrections per peak. The [default](method.md#geometry-and-amplitude) uses $K=\max(6,\mathrm{round}(J/9)+3)$ for $J$ complex increments. It selects 10 for 64 and 17 for 128. We compared it with 6 and 24. All three settings retain every acquisition index. The separate height basis has 14 or 24 coefficients respectively, including when $K$ is six.

The full curved pipeline uses identical networks and the same penalty parameters in each setting. A second difference spans a different fraction of the curve as the knots move. Effective smoothing can therefore change with $K$. Residual searches and pruning can also respond to the fit.

| Target class | Increments | Scans | Eligible | K = 6 | Adaptive | K = 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Endpoint | 64 | 14 | 807 | 744 | 739 | 739 |
| Endpoint | 128 | 10 | 702 | 657 | 657 | 655 |
| Intermediate | 64 | 6 | 808 | 729 | 733 | 723 |
| Intermediate | 128 | 8 | 1,105 | 1,023 | 1,025 | 1,023 |
| Control | 64 | 12 | 649 | 632 | 632 | 631 |
| Control | 128 | 4 | 324 | 322 | 322 | 321 |

Six coefficients gave 1,401 endpoint hits, five more than the adaptive setting (10 gained and five lost). The difference came from the 64-increment scans. Adaptive recovered six more intermediate positions. With 24 coefficients we observed 1,394 endpoint and 1,746 intermediate hits. These are small, criterion-dependent differences in a development collection. The scan lengths also differ in their mix of proteins and protocols.

Endpoint counts and shift correlations can favor different choices. With six coefficients the ¹⁵N displacement correlation on the 1,456 endpoints assigned by both fits fell from 0.851 to 0.840, despite the gain in hits. On the 1,454 assignments shared with the 24-coefficient model, it changed from 0.850 to 0.851. These correlations use the per-fit names.

### Do the extra coefficients help between annotated points?

The measured columns below pool position hits and summarize hidden signal on changing scans. The change in $Q$ is the median paired difference from the adaptive fit. The last three columns use simulated variable-height paths. Both F1 columns evaluate the same curved fit against different true geometries. Joint recall uses curved truth.

| K per axis | Endpoints | Intermediate | Median Q | ΔQ (pp) | Linear truth F1 | Curved truth F1 | Joint recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 1,401 | 1,752 | 97.745% | −0.104 | 0.959 | 0.800 | 62.6% |
| Adaptive | 1,396 | 1,758 | 97.851% | — | 0.953 | 0.829 | 71.6% |
| 24 | 1,394 | 1,746 | 97.865% | +0.030 | 0.952 | 0.817 | 71.2% |

Relative to the adaptive model, six coefficients reduced $Q$ on 21 of 24 scans and 24 coefficients improved it on 21. The differences in hidden signal were small. The 24-coefficient model recovered 39 fewer whole simulated curved paths than the adaptive model, even though its measured signal score was higher.

**Heating and cooling cycles were particularly sensitive to the coarser basis.** On simulated curved paths with changing height, six coefficients recovered 1,952 joint hits, versus 2,233 with the adaptive basis. Of the 281 fewer hits, 250 came from cycles (526 versus 776 of 1,040). The corresponding gaps were 29 on exponential heating and two on linear ramps. With 24 coefficients, the cycle count reached 781. Each schedule includes eight layouts with four observation variants each. These comparisons describe the chosen simulations.

The adaptive basis remains the default. It recovered the most intermediate annotations and the highest F1 on curved truth in this comparison. Six coefficients suited straight truth, while the largest basis gave the highest median $Q$. An independent collection would be needed to select a resolution for a new experiment. [Notebook 05](../notebooks/05_component_ablations.ipynb) separates the ability to represent a known path from the harder problem of estimating it from a noisy spectrum.

## Run the inference comparisons

From the repository root, use the [installation instructions](usage.md#install). Planning uses only the standard library. Inference requires CPU PyTorch and the original detector and temporal weights. Measured scoring requires the local FT1 files and lists. The signal study uses the scans without any lists. The simulation makes its own spectra and truth.

```bash
uv run --locked python -m ablations plan

for dataset in measured synthetic signal
do
  uv run --locked python -m ablations run --dataset "$dataset" \
    --study optimization --study detector --study temporal --study points \
    --workers 4 --out "runs/study/$dataset"
  uv run --locked python -m ablations summarize "runs/study/$dataset" \
    --out runs/study/tables
done
```

Choose a single `--study` to run only the pairs you need. The default is `optimization`. For the published runs we used four workers on the measured dataset and three each on synthetic and signal. Each worker uses one numerical thread. The [full reproduction commands](evaluation.md#reproduce-the-analysis) also build the main PDF.

- Under `runs/study/<dataset>/`, `study.json` records the interventions, model options, code, input and checkpoint digests. Each model gets one directory. For measured scans, `raw/`, `paired/` and `evaluation/` remain separate. For synthetic and signal runs, `scores.csv` holds the individual outcomes. To inspect an output with the viewer, choose a separate directory outside the recorded model outputs.
- If interrupted, repeat the same run command with `--resume`. The runner compares the study record and verifies each completed model against its `completed.json`. It repeats an unfinished model from the beginning. Changed settings or evidence require a new directory.
- Under `runs/study/tables/`, each summary has a dataset prefix. Use a separate table directory for each selection of studies or replicate so later summaries preserve earlier results. The checked-in versions under `docs/results/ablations/` support the [worked example](../notebooks/05_component_ablations.ipynb) without the original acquisitions. [Column definitions](results/README.md#component-studies) explain the units.

## Prepare the training comparisons

The [training guide](training.md#feature-and-network-size-studies) describes the feature groups and widths. New matched jobs explicitly use `--simulation calibrated` for every variant. The command below **only prepares** source archives and launch commands.

```bash
uv run --locked python -m ablations prepare --study features --study size \
    --replicate 0 --out runs/study/training-0
```

In `runs/study/training-0/`, `launches.csv` contains seven distinct commands. Each calibrated job directory contains `source.zip`, `calibration.toml` and `run.py` for inspection. Running a command from the CSV invokes the root `train.py` through the Colab CLI and can consume compute units. The six fitted configurations share seven jobs. A separate [retraining study](retraining.md) compares the full-width calibrated networks with the earlier checkpoints.

| Network | Jobs | Shared design |
| --- | --- | --- |
| Detector | Full 64, three feature omissions at 64, full 32 | Linear simulated paths, variable height, 8,000 updates, batch 32 |
| Temporal | Width 64 and width 32 | Curved simulated paths, variable height, 8,000 updates, batch 96 |

`matched` uses the freshly trained full-width pair. For each feature change or detector width change, share the temporal checkpoint. For the temporal width comparison, share the detector checkpoint. Each replicate $r$ uses detector seed $15021+100r$ and temporal seed $29451+100r$. Validation uses the next seed and testing the following seed. Repeat the comparisons across training seeds before interpreting a small difference. Keep the existing checkpoints out of the matched retraining comparisons because the simulator has changed.

After all requested Colab jobs finish, run the matched evaluation from the project root. Repeat for `synthetic` and `signal` with separate output directories.

```bash
uv run --locked python -m ablations run --dataset measured \
    --study features --study size --replicate 0 \
    --trained runs/study/training-0 --out runs/study/retrained-0/measured --workers 4
uv run --locked python -m ablations summarize runs/study/retrained-0/measured \
    --out runs/study/retrained-0/tables
```

A missing checkpoint, different training settings or mismatched checksums block that run. **No accuracy results are available yet for feature removal or width.** The current study only verifies the preparation, model shape, mask behavior and the ability to save and reload these configurations.

## Add a comparison

In `ablations/design.py`, use `dataclasses.replace` on the closest existing `Fit`, give it a stable model name and add a before/after pair to `STUDIES`. For example, a further position resolution can use `replace(CURVED, position_points=12)` and a comparison with `curved`. Preview it with `uv run --locked python -m ablations plan --study points`. The design check rejects pairs with more than one changed factor. Use a fresh run directory and keep the original benchmark fixed.

A genuinely new factor also needs a field on `Fit`, a prediction or training argument, validation in the relevant worker and a check of its saved settings in `ablations/summary.py` or `ablations/measured.py`. If a change affects a checkpoint, define the matching Colab job in `ablations/training.py`. For new nonlinear paths, change the generating model independently of the motion schedule. Set aside new measured acquisitions before using any of their outcomes to select a preferred configuration.
