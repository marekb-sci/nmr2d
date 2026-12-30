# Evaluation on measured and simulated acquisitions

**Both geometries benefited from variable peak heights.** On changing-temperature scans the gain was 69 additional endpoints for straight paths and 71 for curved paths, out of 1,509 eligible comparisons. With variable heights, the two fits differed by three endpoint hits. The full-path simulations and withheld signal tests below address questions the stable lists cannot answer.

[Main results PDF](main-results.pdf) · [Method and definitions](method.md) · [Ablations](ablations.md) · [All tables](results/README.md) · [Reproduce the counts interactively](../notebooks/03_evaluating_the_models.ipynb)

## Design

For the later comparison of weights trained on different generators, see [retraining on calibrated spectra](retraining.md). The tables on this page refer to the original weights. See the [starting-list evaluation](initial-assignments.md) for a replay of the synthetic benchmarks and a check of the prediction commands.

The root catalogs contain 40 distinct HSQC acquisitions. The GB3 and PDZ collection contributes 19 changing-temperature acquisitions and 10 stable controls. A second collection contributes five GB1 heating acquisitions and six controls. The 24 changing-temperature acquisitions comprise 16 exponential rises, five linear ramps and three heating and cooling cycles. These counts describe the **heating schedule**, independently of the modeled path shape.

The primary comparison refit every acquisition in four ways. Those fits used the same existing synthetic-trained detector. Curved fits also used the existing temporal network and spline refinement. Linear fits constrained both coordinates to a line in the common motion fraction. Each fit either enforced one height per peak or allowed a peak-specific height profile. This compares the complete fitting procedures with fixed checkpoints. The new training switches were not used to train four new sets of weights. Two additional variable-height fits used analytical peak search without either checkpoint.

We used the catalog profile families, automatic quadrature selection, the audited GB1 carrier convention, a 5.8–11.5 ppm ¹H band, no minimum bend and a final detector score strictly greater than 0.5. Internal proposal passes differ between the linear and curved pipelines. The initial neural thresholds for these checkpoints are 0.57 and 0.52 respectively. See [training](training.md) and [input hashes](results/inputs.csv).

For each run, fitting read the FT1 without lists. Pairing used only the starting list. Evaluation compared each frozen assignment with a later label of the same name. A hit required both $|\Delta H|\leq0.020$ ppm and $|\Delta N|\leq0.150$ ppm **at the target**. Eligible unmatched labels counted as misses. The same source and reference digests and the same eligible label sets were checked across settings.

The collection was inspected during method development. Holding a later list out of assignment prevents one form of information leakage. It does not create an independent, blinded test cohort. Residues and reference lists recur across acquisitions. Counts are descriptive and each label–scan–target comparison carries equal weight.

## Results against stable lists

| Position model | Height | Changing endpoints, 1,509 eligible | Intermediate, 1,913 eligible | Stable controls, 973 eligible |
| --- | --- | ---: | ---: | ---: |
| Linear | Constant | 1,330 (88.14%) | 1,677 (87.66%) | 950 (97.64%) |
| Linear | Variable | **1,399 (92.71%)** | 1,754 (91.69%) | 953 (97.94%) |
| Curved | Constant | 1,325 (87.81%) | 1,656 (86.57%) | 947 (97.33%) |
| Curved | Variable | 1,396 (92.51%) | **1,758 (91.90%)** | **954 (98.05%)** |

The 30 intermediate lists come from 14 changing GB3 and PDZ scans. We evaluated each at the first ascending crossing of its nominal temperature fraction. There is no independently calibrated sample temperature at every increment. On a cycle the endpoint is the end of heating, before cooling. Stable controls compare the final increment with the list already used at the start. Their high agreement describes consistency and should be interpreted separately.

### What changes on the same labels?

Each row below compares the first setting with the second. The last column gives the number of acquisitions in which the first setting had more, equal or fewer endpoint hits. [Paired counts](results/contrasts.csv) are also available for intermediate lists and controls.

| Endpoint comparison | Only first passes | Only second passes | Net gain | Scans, more / equal / fewer |
| --- | ---: | ---: | ---: | ---: |
| Linear, variable vs constant | 97 | 28 | +69 | 18 / 3 / 3 |
| Curved, variable vs constant | 98 | 27 | +71 | 16 / 4 / 4 |
| Variable height, curved vs linear | 15 | 18 | −3 | 4 / 15 / 5 |

Removing each acquisition in turn leaves the variable-height gain between 3.51 and 4.97 percentage points for straight paths and between 3.99 and 5.09 points for curved paths. The curved-minus-linear difference with variable height ranges from −0.42 to 0.00 points. These are sensitivity ranges, without distributional or independence assumptions.

Both variable-height models pass 1,381 endpoints and both fail 95. At intermediate temperatures, 25 labels pass only with the curved model and 21 only with the linear model. The real lists provide little evidence for choosing either geometry from position hits alone. Use the straight fit as a baseline for endpoint work. Inspect the curved fit when the intervening shape or the return leg matters.

### Where do the curved, variable-height fits miss?

Across all 40 scans this setting retained 3,935 tracks and gave 2,419 of them starting names. In the 24 changing scans there were 2,366 tracks and 1,463 starting names. Among the 1,509 eligible endpoint comparisons, 1,458 were assigned, including 42 flagged as ambiguous. Of the 113 misses, 51 had no assigned track and 62 exceeded at least one tolerance. Another two labels lacked a starting annotation, 14 lacked a target annotation and three were outside the spectral window. Those 19 exclusions are outside the denominator.

| Subset | Scans | Within / eligible | Rate |
| --- | ---: | ---: | ---: |
| GB3 | 11 | 553 / 590 | 93.73% |
| PDZ | 8 | 588 / 648 | 90.74% |
| GB1 | 5 | 255 / 271 | 94.10% |
| Exponential rise | 16 | 922 / 969 | 95.15% |
| Linear ramp | 5 | 275 / 324 | 84.88% |
| Heating and cooling | 3 | 199 / 216 | 92.13% |

The protein and schedule blocks summarize the same scans. Protocol, protein, heating range and acquisition length are confounded. The fast 64-pair PDZ ramp had the lowest agreement, **54/81**, including nine unassigned and 18 out-of-tolerance labels. The fast 128-pair PDZ ramp had 69/81. See [per-scan results](results/scans.csv).

For the same eligibility set, keeping the starting coordinates unchanged would place 113/1,509 within tolerance. Translating every starting annotation by the median predicted two-axis displacement of the curved, variable-height fit gives 767/1,509. A single common shift misses much of the peak-specific variation.

The curved constant-height model retained 3,253 tracks on changing scans, compared with 2,366 for variable height. It also produced 313 ambiguous assigned endpoints, compared with 42. A mismatched height constraint can lead to additional fitted components. Incomplete reference lists prevent identifying all extra components as false detections.

### Absolute positions and displacements measure different errors

| Variable-height fit | Assigned | Median absolute endpoint error, ¹H / ¹⁵N (ppm) | Displacement MAE, ¹H / ¹⁵N (Hz) | Displacement Pearson r, ¹H / ¹⁵N |
| --- | ---: | ---: | ---: | ---: |
| Linear | 1,457 | 0.00222 / 0.00962 | 3.88 / 2.72 | 0.972 / 0.866 |
| Curved | 1,458 | 0.00299 / 0.01145 | 4.06 / 2.99 | 0.975 / 0.850 |

Continuous errors use the respective assigned subsets. A displacement depends on both endpoints. For GB3 D22N-H in `GB3/GB3_unstable_25_to_37.7`, the curved fit estimates ¹⁵N from 115.342 to 115.609 ppm. The stable lists give 115.432 and 115.564 ppm. The hot position passes the tolerance while the displacement is overestimated. This example was selected to illustrate the weak early nitrogen constraint. The [fitted series](results/example.csv) and [four stable positions](results/example-lists.csv) allow inspection of both fits.

### How much does joint signal fitting help?

The [optimization study](ablations.md#how-much-does-physics-based-optimization-add) compares direct neural predictions with two levels of fitting. On the 1,509 changing endpoints the full procedure gained 35 hits for straight paths (49 gained, 14 lost) and 31 for curved paths (53 gained, 22 lost). Holding the original candidates and assigned names fixed yielded −2 and +1. Allowing a new pairing from the same starting list after fitting those candidates yielded +19 and +4. The full procedure also changes the candidate set. Pages 7–8 of the [PDF](main-results.pdf) compare these results with withheld signal and known paths.

### What if no neural checkpoints are available?

With `--physics`, initial candidates come from a coherent search of the measured signal. We fit both geometries with variable height, the same catalog and the same annotation and scoring rules. An analytical fit has no neural score filter. The [per-scan baseline results](results/analytical.csv) have the same columns and eligibility sets as the primary experiment.

| Analytical fit | Changing endpoints | Intermediate | Stable controls |
| --- | ---: | ---: | ---: |
| Linear | 1,365 / 1,509 (90.46%) | 1,699 / 1,913 (88.81%) | 938 / 973 (96.40%) |
| Curved | 1,251 / 1,509 (82.90%) | 1,575 / 1,913 (82.33%) | 868 / 973 (89.21%) |

With no checkpoints, start with the **linear, variable-height** setting. Compared with the corresponding neural fit it missed 34 more endpoints. The analytical curved fit missed 145 more endpoints than its neural counterpart. Of that difference, 120 came from unassigned labels (171 versus 51). These comparisons include both candidate selection and refinement. With the temporal model disabled in both curved runs, switching the detection procedure alone produced a gain of 142 hits. Adding the temporal model accounted for a further three. The [ablation guide](ablations.md) reports all three settings.

### How consistent are shifts for the same nominal temperature interval?

Three intervals were measured more than once for the same protein. We kept only labels that were eligible and assigned in every acquisition of the interval under all four primary fits. For each label we calculated the median absolute deviation from its own median displacement across scans, separately for ¹H and ¹⁵N. The table shows the median of those deviations across labels in Hz. With two scans this statistic is half the absolute difference.

| Protein and interval | Scans | Labels kept / eligible | Linear, variable ¹H / ¹⁵N | Curved, variable ¹H / ¹⁵N |
| --- | ---: | ---: | ---: | ---: |
| GB3, 25–45 °C | 2 | 41 / 54 | 0.13 / 0.32 | 0.44 / 0.47 |
| GB3, 25–37.7 °C | 5 | 46 / 54 | 1.78 / 0.68 | 1.94 / 0.77 |
| PDZ, 25–37.7 °C | 5 | 58 / 81 | 1.21 / 1.08 | 1.67 / 1.46 |

The linear, variable-height fits gave smaller spreads for these comparisons. The [dispersion table](results/dispersion.csv) includes both height settings. This calculation excludes peaks that are difficult to name consistently. These scans differ in heating protocol or acquisition length, so the spreads include protocol effects. Agreement across scans alone cannot establish that the estimates are accurate.

## Controlled changes to measured GB1 rows

These two checks use the six stable GB1 controls and the five GB1 heating scans. Both apply the same neural score cutoff and starting assignment rule as the primary experiment. Each check deliberately modifies the measured signal. Neither adds new independent acquisitions.

### Can the fit recover a known change in gain?

For each heating scan we multiplied both quadrature components of each row by a smooth gain $w_j = 1 - 0.5\sin^2(\pi j/(J-1))$, for $j=0,\ldots,J-1$. The gain starts and ends at one and dips to approximately one half in the middle. It scales all lines and receiver noise in that row. We refit the altered scan from scratch, supplied the same starting list and compared the two fits by label.

For each originally assigned name, the new positions must stay within both tolerances of the original estimates at **every** increment. The height check requires RMS error at most 10% of the mean expected height, where the expected series is the original fitted height multiplied by $w_j$. Missing names count as failures. The same label can appear in more than one scan.

| Fit | Original names | Assigned again | Positions within tolerance | Both positions and height |
| --- | ---: | ---: | ---: | ---: |
| Linear, constant | 269 | 259 | 246 | 0 |
| Linear, variable | 266 | 262 | 259 | **258** |
| Curved, constant | 268 | 252 | 233 | 0 |
| Curved, variable | 266 | 264 | 263 | **259** |

Both variable-height fits followed the imposed dip for almost all originally named tracks. A single fitted height cannot follow this large change. The test measures response to scaling, and any bias in the original heights may persist in both fits. See [per-scan gain recovery](results/gain-recovery.csv).

### Can a track stay near the correct reference on a temperature plateau?

We combined corresponding increments of the six stable acquisitions. For each of the ten contiguous intervals with at least three controls, we divided the 64 increments as evenly as possible among successive temperatures. Row $j$ was taken from row $j$ of one noise-normalized control, preserving the delay and both quadratures. We supplied the known step schedule. Only the list at the first plateau assigned tracks.

The [20 interior plateaus per fit](results/stepped-controls.csv) yielded 1,112 eligible label–plateau comparisons. A hit required agreement with the stable list throughout that plateau. Linear fits gave 1,051 hits with constant height and 1,047 with variable height. Curved fits gave 1,039 and 1,048 respectively. All four settings achieved similar counts on these constructed scans. Reuse of the same stable acquisitions and the known schedule limit the interpretation of this check.

## Full trajectories with known truth

We simulated **384 complete acquisitions** using the independent Voigt renderer in `benchmarks/trajectories.py`. This implementation differs from the patch and moving-window generators used for training. Each truth combination has 96 scans and 3,120 true paths. Within a combination we crossed three heating profiles, 64 or 128 pairs, sparse or crowded layouts, two layout seeds per design, full or gapped sampling and delays of zero or half a dwell. The 24 base seeds run from 55780 to 55803. Paired variants reuse the layout, noise, mean heights and omission pattern where applicable.

The sparse scans have 15 separated lines. The crowded scans have 50 lines with close neighbors and crossings. A gapped scan loses one contiguous block and additional scattered pairs. Both position coordinates can depart from the straight path through smooth terms in temperature fraction and acquisition order. Variable envelopes include decay, growth, dips with recovery and transient gains. The benchmark provides the profile family to the fit, while the actual heating parameters are inferred from the simulated data. It does not supply the true path.

A whole-path hit requires a single one-to-one pairing to satisfy **both position tolerances at every increment**, including missing observations. Current runs fix identities from [the two starting coordinates](method.md#pairing) before testing the paths. The original matrix below and the original PDF used the whole path to maximize the number of hits. [Notebook 03](../notebooks/03_evaluating_the_models.ipynb) compares both rules. See the [new comparison](initial-assignments.md) and [full matrix](results/start-only/matrix.csv) for the frozen assignments.

The score is $F_1=2H/(T+P)$, where $H$ is the number of hits, $T$ the number of true paths and $P$ the number of retained predictions. It penalizes missed peaks and additional detections. Experimental endpoint agreement uses a different denominator and cannot be compared directly to this F1.

| Simulated truth | Linear, constant fit | Linear, variable fit | Curved, constant fit | Curved, variable fit |
| --- | ---: | ---: | ---: | ---: |
| Linear, constant | **0.998** | 0.995 | 0.996 | 0.992 |
| Linear, variable | 0.776 | 0.935 | 0.740 | **0.953** |
| Curved, constant | 0.662 | 0.635 | **0.911** | 0.889 |
| Curved, variable | 0.571 | 0.574 | 0.653 | **0.829** |

All four columns use the fixed detector. The curved columns include the temporal network. Two additional fits use the curved signal model without that network, one per height constraint. The [full matrix](results/synthetic.csv) and [individual simulations](results/synthetic-scans.csv) include these comparisons.

- **Curved paths with varying height.** The linear variable-height fit recovered 1,901 of 3,120 complete paths among 3,498 predictions. Spline refinement recovered 2,463 among 3,010, giving F1 of 0.804. Adding temporal initialization and regularization recovered 2,540 among 3,008, giving F1 of 0.829. The larger gain came from allowing the signal fit to bend.
- **Height accuracy.** Joint recall requires a position hit and height RMS error at most 10% of the true mean height, divided by all true paths. For curved variable truth it rose from 611/3,120 (19.6%) for the linear variable-height fit to 2,233/3,120 (71.6%) for the temporal curved variable-height fit. No constant-height fit met this joint criterion for the simulated variable envelopes. The envelopes in this challenge were deliberately pronounced.
- **Crowding and gaps.** On curved variable truth, F1 for the curved variable-height fit was 0.919 on sparse layouts and 0.801 on crowded layouts. It was 0.831 with all observations and 0.826 with the simulated gaps. Other omission patterns or peak densities may behave differently.
- **When the simpler model works.** With straight paths and constant heights the corresponding linear, constant fit reached 0.998. The best setting for synthetic truth depends on the generating process. With variable height even straight truth favored the more flexible complete pipeline. Differences also reflect the parameterization of height and the detection passes.

The benchmark covers specified perturbations and reuses layouts across conditions. It establishes recovery under the simulation assumptions. It cannot determine which experimental peaks are truly curved.

## Interpolation against measured complex signal

We hid entire quadrature pairs in the FT1 data for each of the 40 scans. Five folds and four fitting choices produced **800 fresh fits**. Within successive blocks of five observed increments, a seeded permutation (seed 42) assigns each increment to one fold. Every observed pair is withheld once, including 2,176 pairs in changing scans and 1,280 in controls per fit setting. Originally missing pairs never serve as test targets.

The quadrature convention, spectral window, carrier labels and receiver noise scale are fixed when reading the FT1. After masking, each refit estimates the heating parameters, phase and gain correction, detections, positions and heights using only the remaining pairs. We sum the contributions of retained tracks with score above 0.5, reverse the fitted phase and gain correction, and compare the complex prediction to the omitted signal. No reference lists or starting assignments enter this test.

For each scan we report the fraction of uncentered signal energy explained,

$$
Q = 1 - \frac{\sum_{f}\sum_{j\in M_f,x}
  |Y_j(x)-\widehat Y^{(-f)}_j(x)|^2}
  {\sum_{f}\sum_{j\in M_f,x}|Y_j(x)|^2}.
$$

Here $M_f$ is the set of omitted pairs in fold $f$, and $x$ runs over the fitted proton band. First sum the errors and energies over all five folds of a scan. The table then takes the median across scans so that strong acquisitions cannot dominate the summary.

| Position model | Height | Changing scans, median Q | Stable controls, median Q |
| --- | --- | ---: | ---: |
| Linear | Constant | 95.06% | 97.18% |
| Linear | Variable | 97.32% | 98.26% |
| Curved | Constant | 95.80% | 97.51% |
| Curved | Variable | **97.85%** | **98.52%** |

Allowing variable height improved Q on 23/24 changing scans for linear fits and on 24/24 for curved fits. With variable height the curved fit improved Q on 23/24 changing scans, with a median paired gain of 0.515 percentage points. The fast 64-pair PDZ ramp was the exception, at 80.82% for curved and 80.86% for linear. The [fold-level data](results/signal-folds.csv) and [per-scan scores](results/signal.csv) include controls.

Within a scan, large signals contribute more to Q than weak peaks. The comparison tests interpolation of signal under the same acquisition protocol. A good score cannot confirm a molecular assignment or establish that a specific bend is real. The curved model also has more flexible heights and different detection passes. Its signal advantage cannot be attributed entirely to geometry.

## Practical conclusions

1. **Allow height to vary for the measured scans.** Both endpoint agreement and withheld signal improve. A constant constraint is a useful control and can be preferable on genuinely constant synthetic data.
2. **Compare curved and straight paths when the interior matters.** The curved fit recovers many more known curved paths and improves within-scan interpolation. The simpler fit is competitive at the measured endpoints. Neither model establishes the trajectory between sparse stable lists on its own.
3. **Inspect low-height intervals, early ¹⁵N positions, overlaps and fast ramps.** Avoid treating a visible bend, a high detector score or an unassigned track as evidence of a particular molecular mechanism.
4. **For future comparisons**, reserve new acquisitions before model selection, measure the temperature schedule independently, vary the training distribution separately from inference settings and include repeated training seeds. The present analysis does not measure transfer to unseen proteins or instruments.

## Reproduce the analysis

From the repository root, the last command alone rebuilds the PDF using the distributed CSV tables and the base locked environment. Running the preceding steps also requires the local experimental acquisitions, reference lists, the original detector and temporal weights and CPU PyTorch described in [usage](usage.md). The measured, synthetic and signal evaluations are independent and can be run separately.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked python -m benchmarks.experimental --out runs/reproduction --workers 4
uv run --locked python -m benchmarks.gb1_checks --out runs/reproduction/gb1-checks --workers 4
uv run --locked python -m benchmarks.synthetic --out runs/reproduction/synthetic --workers 4
uv run --locked python -m benchmarks.holdout --out runs/reproduction/holdout --workers 4
uv run --locked python -m benchmarks.tables runs/reproduction --out runs/reproduction/tables
for dataset in measured synthetic signal
do
  uv run --locked python -m ablations run --dataset "$dataset" \
    --study optimization --study detector --study temporal --study points \
    --out "runs/reproduction/ablations/$dataset" --workers 4
  uv run --locked python -m ablations summarize "runs/reproduction/ablations/$dataset" \
    --out runs/reproduction/tables/ablations
done
uv run --locked python -m benchmarks.report --tables runs/reproduction/tables --out runs/reproduction/main-results.pdf

# Rebuild the main PDF directly from docs/results/
uv run --locked python -m benchmarks.report
```

The measured workflow invokes the same project-root scripts shown in [usage](usage.md). Under `runs/reproduction/`, each of `linear-constant/`, `linear-variable/`, `curved-constant/`, `curved-variable/`, `physics-linear-variable/` and `physics-curved-variable/` contains `raw/`, `paired/` and `evaluation/`. The latter includes the label-level comparisons, including exclusions. To run just the two analytical baselines, pass `--physics-only` to `benchmarks.experimental`. For a particular fit, run the viewer separately.

```bash
uv run --locked python view.py runs/reproduction/curved-variable/paired \
    --catalog-lists --out runs/reproduction/curved-variable/viewer
```

Use a fresh output directory for changed inputs or code. For an interrupted synthetic run, append `--resume` to the same command. It verifies the checkpoint hashes and completed design rows. For an interrupted signal run, repeating the command reuses complete five-fold groups with matching input hashes and settings. The aggregation step checks matching conditions, source and list digests, eligibility, tolerance outcomes and per-fold signal energies. The [data dictionary](results/README.md) describes the output columns.

### Additional diagnostics

The optional commands below audit the GB1 transforms, test detector proposals and refinement on isolated, crowded and weak spectra, change the omission pattern, and compare known and inferred heating schedules. These diagnostics examine all internal detections before the final score filter. Their counts are separate from the published comparison. Run them from the repository root.

```bash
uv run --locked python -m benchmarks.acquisitions --out runs/reproduction/diagnostics/acquisitions.csv
uv run --locked python -m benchmarks.endpoints --weights learning/detector.npz \
    --out runs/reproduction/diagnostics/benchmark.csv
uv run --locked python -m benchmarks.endpoints --weights learning/detector.npz --study-gaps \
    --out runs/reproduction/diagnostics/gaps.csv
uv run --locked python -m benchmarks.heating --out runs/reproduction/diagnostics/heating.csv
uv run --locked python -m benchmarks.heating --summary runs/reproduction/diagnostics/heating.csv
```
