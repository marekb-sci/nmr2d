# Retraining on calibrated HSQC spectra

The original training comparison used both endpoints for detector matching and the whole path for simulated trajectory matching. Measured assignments already used the starting list alone. For the current rule and a replay with fixed identities, see [starting-list evaluation](initial-assignments.md).

**Keep the previous checkpoints as the default for full curved fits.** On the same 40 measurements, the two newly trained networks recovered one fewer heating endpoint and 14 fewer intermediate positions. They reduced mean shift errors on the labels both fits assigned. The clearest gains came before joint signal fitting and on synthetic examples drawn from the calibrated distribution.

The [calibration change](backlog/separate-simulation-calibration.md) reproduced the generator from `61cd31b`. The **previous weights** in `learning/` and `learning/temporal/` predate that generator. We trained the **calibrated weights** from scratch using [nmr_learning/calibrations/v1.toml](../nmr_learning/calibrations/v1.toml). The comparison measures the combined effect of changing the training examples and retraining. Moving the coefficients into TOML preserved the simulated spectra.

[Scan changes](results/retraining/scan-changes.png) · [Tables and column definitions](results/README.md#retraining-on-calibrated-spectra) · [Training conditions](#training-conditions) · [Run the new weights](#reproduce-the-comparison)

The [follow-up experiments](improvement.md) repeat detector training with three seeds and separate the contributions of sampling, network averaging and the fitted signal model. The results here refer to the first pair of `hsqc-v1` checkpoints with the original inference settings.

## What changed on experimental spectra?

Each fit started with the same FT1. Starting lists supplied names after fitting. A position counts as recovered if it falls within **0.020 ppm in ¹H and 0.150 ppm in ¹⁵N** of the reference. Unassigned eligible labels count as misses. On a cycle, the endpoint is the end of heating. The two fits use curved trajectories and variable heights.

| Target | Eligible | Previous | Calibrated | Hits gained / lost | Scans better / tied / worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heating endpoint | 1,509 | 1,396 (92.51%) | 1,395 (92.45%) | 18 / 19 | 8 / 7 / 9 |
| Intermediate temperatures | 1,913 | 1,758 (91.90%) | 1,744 (91.17%) | 23 / 37 | 3 / 5 / 6 |
| Stable controls | 973 | 954 (98.05%) | 955 (98.15%) | 5 / 4 | 4 / 9 / 3 |

Across all 40 scans, retained tracks rose from 3,935 to 4,340. Starting names went from 2,419 to 2,417. With incomplete reference lists, the remaining tracks have unknown identities. At the endpoint the new fit left five more labels unmatched (51 → 56) and put four fewer assigned labels outside tolerance (62 → 58). The largest single loss came on the 64-pair GB3 cycle from 25 to 37.7 °C and back. Four previously recovered labels lost their starting assignments, accounting for four endpoint and eight intermediate misses.

The [calibration study's split](simulation.md) matters. The 13 changing development scans gained ten endpoints (733 → 743 of 807). On the **11 changing internal check scans**, recovery fell from **663 to 652 of 702**. Four scans tied and seven lost hits. The six check scans with intermediate lists fell from 791 to 768 of 835. This split shares proteins and protocols with development. The acquisition counts are small and individual labels recur.

Across all changing scans, leaving out any one acquisition puts the endpoint difference between −0.28 and +0.21 percentage points. The intermediate difference stays negative, between −1.29 and −0.33 points. See the [paired totals](results/retraining/measured.csv) and [individual scans](results/retraining/measured-scans.csv).

### Did the predicted shifts become more accurate?

The table compares displacements on the same assigned labels, including misses outside tolerance. For each measure the previous fit appears first. Lower mean absolute error (MAE) and higher Pearson correlation are preferable.

| Target | Shared assignments | ¹H MAE (Hz) | ¹⁵N MAE (Hz) | ¹H Pearson r | ¹⁵N Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: |
| Endpoint | 1,441 | 4.016 → 3.973 | 2.930 → 2.846 | 0.9753 → 0.9744 | 0.8547 → 0.8491 |
| Intermediate | 1,794 | 3.167 → 3.123 | 2.264 → 2.108 | 0.9679 → 0.9669 | 0.8557 → 0.8556 |
| Control | 954 | 1.241 → 1.152 | 1.033 → 0.980 | Undefined | Undefined |

Mean errors fell on both axes. Correlations did not improve. On the internal check endpoints the ¹⁵N correlation fell from 0.891 to 0.858 even though MAE fell by 0.007 Hz. The controls have zero reference displacement and reuse the starting list.

### Could the new pair reconstruct missing observations better?

We hid each observed quadrature pair once, in five separate refits per scan. Accuracy here is the fraction of withheld complex signal energy explained. Positive changes favor the calibrated pair. The median change compares each acquisition with itself before taking the median.

| Full curved fit | Median explained, previous | Median explained, calibrated | Median paired change | Improved / worse |
| --- | ---: | ---: | ---: | ---: |
| 24 changing scans | 97.851% | 97.838% | −0.105 percentage points | 7 / 17 |
| 16 controls | 98.517% | 98.501% | −0.054 percentage points | 4 / 12 |

On the fast 64- and 128-pair PDZ ramps, explained energy fell by **3.46 and 6.08 percentage points**. On all other changing scans, the absolute change stayed below 0.40 points. The [scan table](results/retraining/signal-scans.csv) includes both component swaps. With the previous temporal network fixed, changing the detector cost a median 0.095 points. With the previous detector fixed, changing the temporal network cost 0.002 points.

![Changes in recovered endpoints, proton and nitrogen shift errors and withheld-signal accuracy on each changing acquisition. Teal bars to the right favor the calibrated weights.](results/retraining/scan-changes.png)

The dot after the pair count identifies an internal check acquisition. “Exp.” denotes an exponential rise. The last column labels the two largest changes explicitly to preserve the scale for the other 22 scans.

### Which network accounts for the change?

| Detector | Temporal correction | Endpoint hits | Intermediate hits | Control hits |
| --- | --- | ---: | ---: | ---: |
| Previous | Previous | 1,396 | 1,758 | 954 |
| Calibrated | Previous | 1,396 | 1,746 | 955 |
| Previous | Calibrated | 1,396 | 1,757 | 954 |
| Calibrated | Calibrated | 1,395 | 1,744 | 955 |

Replacing the detector accounts for most of the change in intermediate hits. With the previous detector, replacing the temporal network changed just four endpoint outcomes (two gains and two losses). With the calibrated detector, the temporal swap changed three (one gain and two losses). These are comparisons of particular checkpoints, with one seed per network.

The **direct curved predictions** tell a different story. Before joint fitting, retraining improved endpoints from 1,365 to 1,380, intermediate positions from 1,672 to 1,702 and controls from 944 to 956. On the 1,410 common endpoint assignments, ¹⁵N MAE improved from 3.479 to 2.775 Hz and correlation from 0.786 to 0.842. Proton MAE rose from 3.926 to 3.997 Hz. Moving from direct predictions to the full pipeline added 31 endpoint hits with the older weights and 15 with the new weights. That step also changes the candidate set and starting assignments. The [fixed-candidate experiments](ablations.md) explain why this difference cannot be attributed to the optimizer alone.

For direct predictions, the median withheld signal explained on changing scans fell from 86.91% to 85.45%. Nine scans improved and 15 worsened, with a median paired change of −0.676 percentage points. The fast 128-pair PDZ ramp lost 11.30 points. All three methods therefore show a weakness on the masked fast ramps, even when the new weights improve recovery on the complete inputs.

## What changed when only the detector was replaced?

With the earlier temporal network fixed, curved fits gained 19 endpoints and lost 19. The unchanged total of **1,396 / 1,509** hides different outcomes on 17 of 24 acquisitions. Eight scans gained hits and nine lost hits. On the 11 changing internal check scans, the score fell from 663 to 654 of 702. Intermediate hits fell from 1,758 to 1,746 of 1,913. Across all 40 scans, the retained track count rose from 3,935 to 4,341 while the number with a starting name changed from 2,419 to 2,418. Incomplete lists leave the identity of the extra tracks uncertain.

The strict linear fit uses the detector without the temporal network. Endpoint hits increased from **1,399 to 1,404**, intermediate hits from 1,754 to 1,757 and control hits from 953 to 954. The five additional endpoints comprise 17 gains and 12 losses. Seven scans improved, 15 tied and two worsened. On the 1,449 common endpoint assignments, ¹H / ¹⁵N mean absolute errors fell from 3.850 / 2.690 to 3.843 / 2.671 Hz. Pearson correlations also fell slightly, from 0.973 / 0.870 to 0.971 / 0.866. Linear fitting used the selected validation thresholds, 0.57 for the previous detector and 0.47 for the calibrated detector.

For the linear fit, [withheld-signal accuracy](results/retraining/signal.csv) improved on 13 of the 24 changing scans. The median paired gain was 0.012 percentage points. The separate medians were 97.324% and 97.175%. The two fast PDZ ramps lost 3.19 and 5.10 points. On the 11 changing check scans the endpoint gain was one hit (662 → 663 of 702). The new detector is worth comparing for linear endpoint work, with particular care on fast ramps.

### Why the two fast PDZ ramps deserve attention

Holding the previous temporal network fixed, the largest decreases in withheld-signal accuracy occurred on the two fast PDZ ramps from 25 to 37.7 °C. Both lost accuracy in **every fold**. The first detector pass uses a fixed score cutoff of 0.52. Later residual fitting can add lower-scoring peaks. The standard output keeps only scores strictly above 0.5. We repeated the signal calculation with every fitted track, leaving the fit unchanged.

| PDZ ramp | Detector | Initial proposals, complete scan | Initial proposals, mean per masked fit | Mean tracks retained / fitted | Signal explained | With all fitted tracks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 64 pairs | Previous | 99 | 80.8 | 86.8 / 104.0 | 80.82% | 84.01% |
| 64 pairs | Calibrated | 104 | 67.2 | 73.4 / 94.8 | 77.28% | 83.33% |
| 128 pairs | Previous | 119 | 99.8 | 100.4 / 104.4 | 82.25% | 82.89% |
| 128 pairs | Calibrated | 113 | 70.8 | 75.6 / 93.6 | 76.22% | 81.63% |

Two effects are visible. Withholding rows reduced first-pass candidate counts more for the calibrated detector. The final score filter then discarded more of the fitted signal. On the 128-pair scan the deficit shrank from 6.03 to 1.26 percentage points when we retained all fitted tracks. The 7.5–8.5 ppm band accounted for 4.53 points of the original 6.03-point loss. A band of proton frequencies can contain overlapping signals from several kinds of peak.

This is a **post hoc diagnostic**. These two examples motivated the [filter check over all 40 scans](results/retraining/detector-filter.csv). Using all fitted tracks improved withheld-signal accuracy on 35 scans with the calibrated detector and 31 with the previous one. Even on the other 22 changing scans, the median paired difference between detectors narrowed from −0.090 to −0.026 percentage points. Keeping every fitted peak can improve signal reconstruction while introducing spurious or ambiguous assignments. The main comparison keeps the original prediction settings.

### What to test next

The detector saw fewer missing rows during calibrated training. In the archived `5c74602` version, `nmr_learning/synthetic.py` selected 25% of examples for independent 20% row dropout. That is 5% of all rows in expectation. The calibrated policy selects 10% of acquisitions and masks 6 scattered pairs plus a 4-pair block at length 64, or 12 plus 8 at length 128. Allowing for overlap, that removes about **1.50%** of rows overall. The five-fold experimental test withholds about 20% in every fit, distributed across the acquisition.

This difference suggests a controlled experiment. Vary only `training.gap_probability` in a copy of [nmr_learning/calibrations/v1.toml](../nmr_learning/calibrations/v1.toml), keeping the population distribution, detector architecture and temporal weights fixed. A different pattern of missing rows would be a separate change to [nmr_learning/stream.py](../nmr_learning/stream.py). Compare complete-scan recall and masked signal together, repeat training seeds and reserve new measurements for confirmation. The present results do not isolate a causal effect of masking.

## How well did the full model recover simulated trajectories?

### New acquisitions from the calibrated simulator

We simulated two new peak populations for each of the 40 protocols and tested each with and without missing observations. A hit requires both coordinates to stay inside tolerance at every increment. Joint recall also requires relative height RMS error at most 10% and counts undetected peaks as misses.

| Observations | Weights | Hits / true paths | Precision | Recall | F1 | Joint recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Complete | Previous | 7,012 / 8,386 | 95.26% | 83.62% | 0.8906 | 61.82% |
| Complete | Calibrated | 7,223 / 8,386 | 94.94% | 86.13% | 0.9032 | 62.56% |
| With gaps | Previous | 6,477 / 8,386 | 94.76% | 77.24% | 0.8511 | 57.02% |
| With gaps | Calibrated | 6,472 / 8,386 | 95.08% | 77.18% | 0.8520 | 57.75% |

The calibrated pair recovered **211 additional paths** in complete scans. F1 improved on 51 of 80 acquisitions, tied on 11 and fell on 18. With gaps, the new pair recovered five fewer paths, and its slightly higher precision gave a small increase in pooled F1. F1 improved on 32, tied on 11 and fell on 37. The median per-scan change with gaps was zero. In [the protein breakdown](results/retraining/full.csv), complete-scan F1 increased for each protein. With gaps it fell for GB1 from 0.9208 to 0.9177.

On the complete inputs, replacing only the detector gained 214 whole paths. Replacing only the temporal weights gained 11. The [four-way comparison](results/retraining/full-scans.csv) uses the same signal and truth for every set of weights. The effects of the two changes need not add.

### Independent Voigt mixtures

The [independent renderer](../benchmarks/trajectories.py) allows large, time-dependent bends, including differences between heating and cooling at the same temperature. It varies line shape and deliberately includes overlapping peaks and transient gains. The calibrated simulator generates shifts from temperature and uses the same path on heating and cooling. These two tests therefore probe different assumptions.

Each row covers 96 scans with 3,120 true paths. We used the full curved predictor with variable heights in every row. The first columns describe the true simulated motion and height. The arrow shows the change from previous to calibrated weights.

| True trajectory | True height | Whole-path F1 | Joint recall |
| --- | --- | ---: | ---: |
| Linear | Constant | 0.9924 → 0.9900 | 97.05% → 96.15% |
| Linear | Variable | 0.9533 → 0.9612 | 89.84% → 90.99% |
| Curved | Constant | 0.8886 → 0.8729 | 80.35% → 78.78% |
| Curved | Variable | 0.8290 → 0.8080 | 71.57% → 70.00% |

With curved motion and variable heights, the calibrated pair recovered **2,495 paths versus 2,540 previously**. Precision fell from 84.44% to 81.64% and recall from 81.41% to 79.97%. F1 fell on complete scans (0.8315 → 0.8133) and on scans with gaps (0.8263 → 0.8020). Differences in missing data alone cannot explain this result.

The calibrated detector paired with the previous temporal network recovered 2,577 paths (F1 0.8340). The previous detector paired with the calibrated temporal network recovered 2,453 paths (F1 0.8005). Here replacing the temporal network accounted for most of the decline, while changing the detector helped. See the [paired conditions](results/retraining/synthetic.csv) and [individual mixtures](results/retraining/synthetic-scans.csv).

## What did the networks learn?

### Tests on identical crops and windows

Each row uses the same inputs for both generations of checkpoints. The detector must place both cold and hot positions correctly. The temporal network is given a candidate and must keep it within tolerance throughout the trajectory. The arrow shows the change from previous to calibrated weights.

| CPU test distribution | Detector F1 at selected thresholds | Detector F1 at fixed 0.52 | Temporal whole-path success | Median relative height RMS error |
| --- | ---: | ---: | ---: | ---: |
| Original archived training code | 0.8734 → 0.7852 | 0.8729 → 0.7893 | 91.19% → 73.36% | 5.83% → 21.19% |
| Current legacy option | 0.8668 → 0.7929 | 0.8671 → 0.7928 | 89.09% → 66.85% | 5.85% → 22.37% |
| Calibrated | 0.8410 → 0.8773 | 0.8464 → 0.8756 | 98.78% → 99.51% | 6.13% → 4.48% |

On the calibrated crops, detector recall rose from 75.45% to 81.60% at nearly unchanged precision (94.99% → 94.86%). The new checkpoints also lost accuracy on both older distributions. This pattern persists at the same detection threshold. The [paired CPU scores](results/retraining/networks.csv) show specialization to the training distribution. CPU and CUDA random number generators can produce different examples from the same seed. Compare weights **within each row**.

### Corrections to actual first fits

The [first-fit comparison](#temporal-corrections-after-the-first-fit) uses 160 complete simulated spectra containing 16,772 peaks. With the previous detector, 14,343 candidates matched a starting position. Removing 351 ambiguous matches and 62 excessive path errors left 13,930 windows. The calibrated detector yielded 14,893 matches, 351 ambiguous matches and 57 excessive errors, leaving 14,485 windows.

| Detector | Temporal correction | Whole path correct | Path and height correct | Median ¹⁵N RMS error (ppm) | Median relative height RMS error |
| --- | --- | ---: | ---: | ---: | ---: |
| Previous | None | 97.84% | 12.98% | 0.01025 | 20.10% |
| Previous | Previous | 97.26% | 72.88% | 0.01142 | 6.07% |
| Previous | Calibrated | 98.01% | 85.16% | 0.00819 | 4.39% |
| Calibrated | None | 97.31% | 12.59% | 0.01063 | 20.45% |
| Calibrated | Previous | 96.72% | 70.86% | 0.01180 | 6.26% |
| Calibrated | Calibrated | 97.47% | 82.91% | 0.00818 | 4.43% |

For either detector, changing just the temporal network improved joint success by about 12 percentage points. The constant height from the first fit was a poor estimate of the full profile. These rates are conditional on finding an unambiguous candidate. They exclude missed peaks. Joint success requires relative height RMS error ≤10% in addition to the position tolerances. The [error summaries](results/retraining/proposals.csv) take the median over peaks within each scan, then the median across scans.

## Design and verification

The primary comparison uses the full curved predictor with variable peak heights. It changes both networks. Crossing the old and new weights separates the detector's contribution from that of the temporal correction. Two secondary comparisons use direct curved predictions before joint signal fitting and a strict linear fit that uses the detector alone. There is one training seed per network. Small differences could depend on that seed.

### Training conditions

Both generations used a Tesla T4 through Colab. The jobs used the same batch sizes, training seeds, parameter counts and update budget, with 64 hidden channels, AdamW, mixed precision and a cosine learning-rate schedule after warmup. Each step draws a fresh batch. Steps alternate between 64 and 128 quadrature pairs.

| Training choice | Detector | Temporal correction |
| --- | ---: | ---: |
| Physical target in the calibrated stream | Linear, variable height | Curved, variable height |
| Trainable parameters | 375,558 | 226,307 |
| Updates × batch size | 8,000 × 32 | 8,000 × 96 |
| Examples drawn during optimization | 256,000 crops | 768,000 windows |
| Training / validation / test seed | 15021 / 15022 / 15023 | 29451 / 29452 / 29453 |
| Selection every 500 steps | Highest simultaneous cold and hot F1 | Lowest scaled trajectory and height loss |

Examples share acquisitions within a batch. Their counts describe the training budget. The [sampling rules](spectrum-generation.md#how-training-examples-differ) describe those dependencies. There are no measured arrays, reference lists, pretrained weights or evaluation examples in the calibrated training packages.

The [training records](results/retraining/manifest.json) identify PyTorch 2.14.1+cu130 and NumPy 2.4.6 in all four runs. On the T4, total elapsed worker time for the two jobs increased from **6 min 24 s to 43 min 46 s**. This includes generating examples, validation and testing. It excludes VM allocation and transfer. The networks have the same size, but the calibrated training streams generate shared acquisitions, process direct lines and simulate structured backgrounds.

| Worker result | Previous | Calibrated |
| --- | ---: | ---: |
| Detector checkpoint step / threshold | 8,000 / 0.57 | 7,500 / 0.47 |
| Detector time | 183 s | 1,327 s |
| Detector test F1 on its own distribution | 0.8818 | 0.8773 |
| True peaks in 1,024 detector test crops | 3,808 | 5,902 |
| Temporal checkpoint step | 7,500 | 7,000 |
| Temporal time | 202 s | 1,299 s |
| Temporal whole-path success on its own distribution | 90.94% | 99.51% |

These are individual training records. The test generators, peak counts and error distributions differ. The paired replays hold test examples fixed. The [detector history](results/retraining/detector-history.csv) and [temporal history](results/retraining/temporal-history.csv) contain all validation checkpoints.

### Experimental protocol

We repeated [the original evaluation](evaluation.md#design) on the same 40 measurements. We used the catalog profiles, automatic quadrature selection, the common GB1 carrier convention, a 5.8–11.5 ppm proton band and a final score strictly above 0.5. Both full curved fits use the same initial detection threshold of 0.52 and residual threshold of 0.15. Linear fits use each checkpoint's validation threshold for the first pass.

- **Position recall.** Fitting sees only the FT1 and protocol. A starting list assigns track names. Only then are later lists consulted. A hit needs errors ≤0.020 ppm in ¹H and ≤0.150 ppm in ¹⁵N at the target. An unassigned eligible label counts as a miss. Endpoint, intermediate and stable control results are separate. The intermediate references cover 30 lists on 14 acquisitions.
- **Shift accuracy.** Compare predicted and reference displacements in Hz. For paired mean absolute error and Pearson correlation, keep only labels assigned in both predictions, including those outside hit tolerance. The [per-fit table](results/retraining/groups.csv) also gives the original metrics on each fit's own assignments. At a control's zero reference displacement, correlation is undefined.
- **Signal reconstruction.** Hide one of five disjoint groups of observed quadrature pairs, refit from the remaining data and predict the withheld complex signal from retained tracks. Every observed pair is withheld once. Compute `1 − sum(squared error) / sum(signal energy)` over all five folds of a scan and give each scan equal weight in the median. The median of paired differences can differ from the difference of medians.
- **Checks.** All source and reference identities, eligible labels, initial grids and hidden signal energies must agree. Rerunning the previous weights reproduced all 36 published rows of [linear and curved variable-height results](results/groups.csv), all 600 [signal folds for the linear, full curved and direct curved fits](results/ablations/signal-folds.csv) and all 384 [independent synthetic scores](results/synthetic-scans.csv) for the full curved fit.

The [simulation study](simulation.md) used the same proteins and instruments. Its 19 internal check acquisitions include 11 changing scans and eight controls. Recurrent labels, starting lists and temperatures make individual hits dependent. Omitting one acquisition at a time tests sensitivity to particular scans. It gives no confidence interval for new proteins or training seeds.

### Synthetic protocol

We used three kinds of synthetic test. They answer different questions.

1. **Network inputs.** Compare both sets of weights on identical CPU tensors for each distribution. The archived test restores the eight modules in the original `learning/temporal/SOURCES.sha256` inventory from Git revision `5c74602` and verifies every digest. The current `legacy` option is a separate stress test. Its random draw order and bend sampling have changed. The calibrated stream uses the same snapshot as training with separate test seeds. Each test covers 1,024 detector crops and 4,096 temporal windows. The temporal success fraction requires both position tolerances at every increment, conditional on being supplied a candidate.
2. **Full calibrated acquisitions.** Generate two independent populations per protocol with seeds 7241000–7241079. Repeat each with synthetic gaps and include every peak, even weak and unlisted ones. The full finite FID renderer uses the same population model as training. No measured list or spectrum is supplied. The network receives the cropped, normalized FT1. This test measures behavior within the simulation model.
3. **Independent Voigt stress test.** Repeat the [384 published mixtures](evaluation.md) with 96 scans in each combination of linear or curved motion and constant or variable height. This renderer has a different line and noise model. The pipeline always uses curved positions and variable heights.

For both full-scan tests, match predicted and true tracks one to one. Both coordinates must pass at **every increment**, including missing rows. F1 combines precision and recall using pooled counts. Joint recall also requires height RMS error at most 10% of the true mean height, divided by all true paths. These scores are stricter than a measured endpoint hit.

### Temporal corrections after the first fit

The [training-window audit](simulation.md#reproduce-the-comparisons) provides a second way to test each temporal network. Repeat its four complete synthetic acquisitions per protocol with each detector, run the first signal fit and subtract the fitted neighbors. Freeze the resulting 39-channel windows. Within each detector compare both temporal networks using exactly the same candidates and targets. This differs from the direct neural predictor, which reads the original signal, and from the training proxy, which approximates errors in the first fit.

The initial assignment uses the first position and discards ambiguous matches. A guard also excludes coarse paths exceeding either 0.020 ppm ¹H or 0.150 ppm ¹⁵N RMS error. Report those exclusions separately. The comparison is conditional on a successful match and can favor easier peaks. Two detectors may select different subsets. The 160 window-audit acquisitions use different seeds from the full-scan test and have already been used to check simulator realism.

## Reproduce the comparison

Run from the project root with the [local evaluation dependencies](usage.md), `data/`, the original `learning/` checkpoints and their inventories, and the project Git history. Use fresh output directories. The two training commands request real Colab GPUs and consume compute. The [training guide](training.md) also explains offline preparation.

```bash
uv run --locked python train.py --network detector --gpu T4 \
  --simulation calibrated --calibration nmr_learning/calibrations/v1.toml \
  --trajectory linear --amplitude variable --steps 8000 --width 64 \
  --batch-size 32 --seed 15021 --features full --out runs/training/hsqc-v1/detector

uv run --locked python train.py --network temporal --gpu T4 \
  --simulation calibrated --calibration nmr_learning/calibrations/v1.toml \
  --trajectory curved --amplitude variable --steps 8000 --width 64 \
  --batch-size 96 --seed 29451 --out runs/training/hsqc-v1/temporal
```

If the trained checkpoints are already present, start here. The evaluation commands use local CPU inference. Choose a worker count suitable for the machine. To reproduce a subset, select `--model` and `--dataset` in `benchmarks/retraining.py`. The report requires all combinations in the design.

```bash
uv run --locked python -m benchmarks.retraining --workers 8 \
  --out runs/retraining/matched
uv run --locked python -m benchmarks.retraining_signal --workers 8 \
  --root runs/retraining/matched

uv run --locked python -m benchmarks.windows --workers 6 --repeats 4 --cache \
  --weights learning/detector.npz --out runs/retraining/matched/windows/previous
uv run --locked python -m benchmarks.windows --workers 6 --repeats 4 --cache \
  --weights runs/training/hsqc-v1/detector/detector.npz \
  --out runs/retraining/matched/windows/calibrated

uv run --locked python -m benchmarks.retraining_report \
  --root runs/retraining/matched --windows runs/retraining/matched/windows \
  --filter-check runs/retraining/matched/filter --out runs/retraining/tables
uv run --locked python -m benchmarks.retraining_figure \
  --tables runs/retraining/tables --out runs/retraining/tables/scan-changes.png
```

To use the new checkpoints on an acquisition, supply both paths explicitly. This example predicts all measurements in the two catalogs.

```bash
uv run --locked python predict.py --catalog experiments.csv --catalog gb1.csv \
  --trajectory curved --amplitude variable --workers 8 \
  --weights runs/training/hsqc-v1/detector/detector.npz \
  --trajectory-weights runs/training/hsqc-v1/temporal/trajectory.npz \
  --out runs/calibrated-predictions/raw
```

The [usage guide](usage.md) also gives the build command for the single-file CPU predictor `dist/predict-hsqc-v1.pyz`. The original `dist/predict.pyz`, `learning/detector.npz` and `learning/temporal/trajectory.npz` remain available for the earlier workflow.

On the fast 128-pair PDZ ramp, the portable build and the local predictor produced the same 108 tracks and identical positions, heights and scores in all 13,824 rows with two CPU threads. Against the single-threaded benchmark the largest differences were below 0.0000003 ppm in position and 0.000005 noise units in height. Use the same thread settings for exact numerical comparisons.
