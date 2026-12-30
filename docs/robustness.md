# Improving HSQC trajectories after retraining

[Compare all eight settings by scan or simulation](results/improvement/comparison.html) · [Experiment log](improvement.md) · [Reproduce the study](improvement-reproduction.md)

**The clearest improvements are in shift accuracy and prediction of withheld signal.** On the 11 reserved heating scans, the candidate explained more withheld signal on every scan and reduced paired errors for both nuclei. It recovered three more endpoints and the same number of intermediate positions. On eight reserved controls it recovered two fewer positions.

Keep the original predictor as the default. For a second fit, the revised fit with original weights gives most of the measured improvement at close to the original CPU cost. Use the averaged detector when interpolation across missing rows or accuracy on strongly curved paths justifies the extra computation. Review changes in starting assignments, especially on the GB1 controls.

## Run the candidate

The opt-in app is `dist/predict-hsqc-robust.pyz` in the working copy. From the project root, this example uses the local 64-pair fast PDZ ramp and writes to a new directory in `runs/`.

```bash
uv run --locked python -I dist/predict-hsqc-robust.pyz \
  data/ETH/PDZ_VT/linear_25_to_37.7_N64_fast/test.ft1 \
  --profile linear --out runs/robust-pdz --frames 0,32,63
```

Use the known schedule when available. Omit `--profile` to infer it. The example uses no lists. See [the export guide](handoff.md) for interpreting the files in `runs/robust-pdz/`. The [reproduction guide](improvement-reproduction.md) covers training, rebuilding the app and rerunning the tests. The original weights in `learning/` and `learning/temporal/` and both earlier apps in `dist/` remain available.

The candidate, `balanced46-d:score30`, combines three choices.

1. Average the **detector logits** of the original model and the model trained on `hsqc-v1`. Each contributes half. Retain the original temporal network. The detector now has two independent sets of 64 channels.
2. Start the peak search at 0.46 and the residual search at 0.15. Gently favor a common temperature dependence with scales of 0.002 ppm for ¹H and 0.0075 ppm for ¹⁵N. Weaken this preference when residuals suggest curvature. Fit small changes in the direct-axis line profile at a scale of 0.06 times peak height.
3. Keep tracks with a final score **strictly above 0.30**. The app's `--standard-fit` switch keeps the weights and restores the ordinary fit and 0.50 reporting cutoff.

These settings came from the [development experiments](improvement.md). The simulator still uses its separate [numerical calibration](backlog/separate-simulation-calibration.md). Changing the fit does not change how a spectrum is generated.

To try the same revised fit with the **original weights**, replace the app path in the command above with `dist/predict-hsqc-fit.pyz` and choose a different output directory. Both apps support `--standard-fit`. Together the four combinations reproduce the detector and inference comparison below.

| App in `dist/` | Default | With `--standard-fit` |
| --- | --- | --- |
| `predict-hsqc-fit.pyz` | Original detector, revised fit | Original detector, original fit |
| `predict-hsqc-robust.pyz` | Average detector, revised fit | Average detector, original fit |

## What was held back

We used 21 acquisitions to develop the methods. We [fixed the recipes](results/improvement/frozen.csv) in commit `f71abb5` before running the comparisons on the other 19 acquisitions. Both sets contain GB1, GB3 and PDZ and reuse some reference lists. Earlier work included all 40 scans. This is an **internal replication on known proteins**. On the reserved subset, rerunning each of the two historical baselines reproduced all 2,020 eligible comparisons and all 95 withheld folds from the [original retraining study](retraining.md).

The predictor saw the FT1 signal and protocol. A separate step named tracks from the starting list. We counted a hit only when both target errors were within 0.020 ppm for ¹H and 0.150 ppm for ¹⁵N. Eligible labels without a starting match count as misses. For intermediate lists the comparison uses the estimated heating coordinate. See the [evaluation protocol](evaluation.md) for details.

| Acquisitions | Endpoints, original → candidate | Intermediate, original → candidate | Controls, original → candidate | Median ΔQ, heating |
| --- | ---: | ---: | ---: | ---: |
| [Reserved, 11 heating + 8 controls](results/improvement/check/positions.csv) | 663 → **666** / 702 | 791 → **791** / 835 | 475 → **473** / 483 | +0.275 pp |
| [Development, 13 + 8](results/improvement/development/positions.csv) | 733 → 745 / 807 | 967 → 987 / 1,078 | 479 → 480 / 490 | +0.130 pp |
| [Combined, 24 + 16](results/improvement/both/positions.csv) | 1,396 → 1,411 / 1,509 | 1,758 → 1,778 / 1,913 | 954 → 953 / 973 | +0.215 pp |

On [reserved scans](results/improvement/check/changes.csv) the candidate gained eight endpoint hits and lost five. The net increase came from PDZ. At intermediate positions it gained eight and lost eight. All eight gains were on labels that previously lacked a starting match. The full increase of 20 intermediate hits came from development. The losses on reserved controls were both in the stable GB1 scan at 40 °C. Both original matches had ambiguity flags. K6H-N lost its starting match and the new K33H-N assignment missed ¹⁵N by 0.398 ppm. To review each changed target, filter the [combined table](results/improvement/both/changes.csv) to `after = balanced46-d:score30`.

**Q** is the fraction of omitted complex signal energy explained. We refit from scratch for each of five interleaved masks, sum squared errors and energies within a scan, then take the median of paired differences in percentage points. Q improved by 0.119 to 0.668 points on the [11 reserved heating scans](results/improvement/check/signal.csv). It improved on [24 of 24 heating scans and 15 of 16 controls](results/improvement/both/signal.csv) overall. The one loss was 0.149 points on the same GB1 control.

![Paired changes on each heating scan. Rightward bars show gains and bullets identify reserved scans.](results/improvement/scan-changes.png)

## What happens when consecutive observations are missing?

We removed pairs of rows from copies of each **raw FT1** and repeated preprocessing, schedule estimation, detection and fitting for each fold. The first test masked every fifth observed pair. The second divided the observed pairs into five consecutive groups and removed each group in turn. We used the original acquisition grid and scored the missing pairs in instrument units. This is a stress test of incomplete acquisitions.

| Acquisitions | Missing pattern | Median Q, original | Median Q, candidate | Median paired gain | Scans improved |
| --- | --- | ---: | ---: | ---: | ---: |
| [Reserved heating](results/improvement/raw-check/summary.csv) | Interleaved | 97.84% | 98.03% | +0.275 pp | 11 / 11 |
| Reserved heating | Block | 62.20% | 66.67% | +8.09 pp | 11 / 11 |
| Reserved controls | Block | 79.39% | 93.08% | +13.78 pp | 8 / 8 |
| [All heating](results/improvement/raw-both/summary.csv) | Interleaved | 97.85% | 98.22% | +0.215 pp | 24 / 24 |
| All heating | Block | 61.13% | 76.82% | +12.95 pp | 24 / 24 |
| All controls | Block | 80.66% | 92.70% | +12.92 pp | 16 / 16 |

These gains include all five folds in each scan. **The advantage was concentrated in gaps inside a scan.** Here each [missing fifth on the 11 reserved heating scans](results/improvement/raw-check/blocks.csv) is scored separately.

| Missing fifth | Median Q, original | Median Q, candidate | Median paired gain | Scans improved |
| --- | ---: | ---: | ---: | ---: |
| First | 50.90% | 49.27% | +1.45 pp | 6 / 11 |
| Second | 46.89% | 90.87% | +37.18 pp | 11 / 11 |
| Middle | 72.69% | 95.30% | +18.19 pp | 11 / 11 |
| Fourth | 89.26% | 92.87% | +0.97 pp | 10 / 11 |
| Last | 77.55% | 74.92% | −0.25 pp | 5 / 11 |

Pooling the errors and energies of the three interior folds within each scan, median Q rose from 67.18% to 92.17%. The median paired gain was +21.11 points, with a central 95% range of +17.90 to +24.12 points over 10,000 resamples of scans within each protein. The corresponding ranges included losses at either end, from −4.61 to +13.16 for the first fifth and −3.43 to +1.86 for the last.

The two absolute medians can come from different scans. The paired column compares each scan to itself. For the [worst first fifth overall](results/improvement/raw-both/blocks.csv), a 64-pair GB3 scan from 25 to 45 °C, the candidate scored **−24.70%**. Predicting zero throughout that missing section would have given a smaller squared error. Preserve the beginning and end of the scan when possible.

Quadrature selection agreed with the original on all 400 masked files, including those with ambiguity warnings. Three PDZ scans had too little apparent motion to estimate an exponential schedule with the first fifth missing. These were the development scan `30_unstable` and reserved scans `35_unstable` and `25_to_35_unstable` under `data/ETH/PDZ_VT/`. In this test, both methods retried automatic selection, which returned a linear schedule. We kept [all affected folds](results/improvement/raw-both/folds.csv) in the scores. That fallback is specific to the test.

## Shift accuracy on shared assignments

Both methods must name the same reference for its displacement to enter this table. The numbers of such assignments therefore differ from the hit counts above. Each shift error is the absolute error in **displacement** from the start, in Hz. The correlations are Pearson r.

| Target | Shared | ¹H MAE | ¹⁵N MAE | ¹H r | ¹⁵N r |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reserved endpoints | 684 | 4.308 → 4.116 | 2.681 → 2.527 | 0.9777 → 0.9787 | 0.8933 → 0.9017 |
| Reserved intermediate | 809 | 3.308 → 3.043 | 2.004 → 1.639 | 0.9694 → 0.9732 | 0.8933 → 0.9264 |
| Combined endpoints | 1,451 | 4.031 → 3.792 | 2.943 → 2.756 | 0.9764 → 0.9787 | 0.8569 → 0.8732 |
| Combined intermediate | 1,813 | 3.162 → 2.921 | 2.278 → 1.883 | 0.9698 → 0.9739 | 0.8572 → 0.8949 |

The [reserved](results/improvement/check/shifts.csv) and [combined](results/improvement/both/shifts.csv) results also show smaller median and 95th-percentile absolute errors on both axes at both targets. Removing each list's mean displacement still improves the reserved intermediate ¹⁵N correlation from 0.9077 to 0.9345. At [half the usual tolerances](results/improvement/check/tolerances.csv) the candidate recovered 16 more endpoints and six more intermediates on the reserved scans. The endpoint advantage changes sign at some other tolerances.

We [resampled whole scans](results/improvement/check-sampling/sensitivity.csv) 10,000 times within each protein. The central 95% ranges of reserved endpoint MAE changes were −0.265 to −0.117 Hz for ¹H and −0.216 to −0.092 Hz for ¹⁵N. The range for median ΔQ was +0.183 to +0.466 points. For the equally weighted mean of the two recalls it was −0.501 to +0.956 points. This small set supports a stronger conclusion for displacement and reconstruction than for recall. Repeated labels and shared protocols limit what these ranges can say about a new protein.

## Which change helped?

The [reserved comparison](results/improvement/check/summary.csv) separates prediction averaging from changing the search, curve fit, profile correction and retention cutoff. The following four methods use the **same original temporal network**. Changes are relative to the first row. Lower MAE and higher Q are better.

| Detector | Fit | End / 702 | Intermediate / 835 | Control / 483 | ΔMAE ¹H / ¹⁵N, Hz | Median ΔQ, pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Original | 663 | 791 | 475 | 0 / 0 | 0 |
| Average | Original | 664 | 794 | 472 | −0.041 / −0.063 | −0.044 |
| Original | Revised | 668 | 790 | 475 | −0.158 / −0.121 | +0.223 |
| Average | Revised | 666 | 791 | 473 | −0.191 / −0.155 | +0.275 |

**The revised fit accounts for most of the measured improvement.** Holding the averaged detector fixed, the [fit change](results/improvement/inference-check/sensitivity.csv) improved Q on all 11 reserved heating scans, with a median gain of 0.291 points. It reduced paired endpoint MAE by 0.149 Hz for ¹H and 0.085 Hz for ¹⁵N. The [pooled comparison](results/improvement/inference-both/sensitivity.csv) gives a median gain of 0.235 points.

With the revised fit fixed, [adding the calibrated detector](results/improvement/detector-check/sensitivity.csv) reduced endpoint MAE by a further 0.036 Hz and 0.033 Hz. These two changes were sensitive to the scans sampled. Q rose on four of 11 scans and the median change was −0.006 points. This direct comparison pairs the two fits within each scan before taking a median. Subtracting the last two medians in the table gives a different result. On [all 24 heating scans](results/improvement/detector-both/sensitivity.csv) averaging added nine endpoint and 17 intermediate hits. The reserved subset alone showed no clear extra recall benefit.

The calibrated detector contributed more to **interpolation over consecutive missing rows**. With the fit fixed, it improved [interior block Q](results/improvement/raw-detector-check/blocks.csv) on nine of 11 reserved heating scans. The median gain was +4.84 points with a central 95% resampling range of +2.82 to +6.09. Including the two edge blocks reduced that gain to +1.04 points. The two largest [losses across the full collection](results/improvement/raw-detector-both/scans.csv) were on the fast 128- and 64-pair PDZ ramps, down 10.86 and 4.20 points. These are losses against **the original detector with the revised fit**. Both results still improved on the original predictor with its original settings.

With the detector average fixed, revising the fit improved [interior block Q](results/improvement/raw-inference-check/blocks.csv) on all 11 reserved heating scans. The median paired gain was +3.44 points, with a central 95% range of +2.05 to +6.52. With [interleaved raw gaps](results/improvement/raw-inference-check/summary.csv), the same fit change improved all 11 heating scans and eight controls. It also improved [all 40 interleaved results](results/improvement/raw-inference-both/summary.csv) in the combined collection.

For comparison, replacing **both** networks with the `hsqc-v1` pair while keeping original inference recovered 652 endpoints and 768 intermediates on the reserved scans, with a median Q loss of 0.114 points. The difference between the candidate and the original predictor cannot be attributed to the simulator alone.

The lower final score threshold also matters. Raising it from 0.30 to 0.40 on the same fit removed one endpoint and two intermediate hits and left the control count unchanged. Only the 0.30 setting improved Q on all 11 reserved heating scans.

### Could easier starting assignments explain the improvement?

In an additional sensitivity check, we restricted the comparison to [exactly the same labels across all four methods](results/improvement/common/shifts.csv). All four named 683 reserved endpoints and 807 intermediate positions. We then excluded any label flagged as ambiguous by even one method. Each cell below gives mean absolute displacement error in Hz on the resulting subset.

| Reserved target | Labels | Original | Detector average alone | Revised fit alone | Both changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Endpoint ¹H | 663 | 4.181 | 4.136 | 4.033 | **3.994** |
| Endpoint ¹⁵N | 663 | 2.624 | 2.551 | 2.505 | **2.469** |
| Intermediate ¹H | 775 | 3.190 | 3.115 | 3.001 | **2.923** |
| Intermediate ¹⁵N | 775 | 1.939 | 1.868 | 1.623 | **1.587** |

The improvement persisted under this restriction. All four methods started with the same labels in the table, but their fitted tracks can differ. The flag only checks for nearby alternatives at the start. The primary recall analysis retains all eligible labels, including ambiguous matches and misses.

### Other training strategies

The [fixed secondary comparisons](results/improvement/check/summary.csv) test different ways of training the two networks. The first three count columns below use only the reserved scans. The last two columns use a separate set of [96 curved Voigt mixtures with variable heights](results/improvement/check/synthetic.csv).

| Method | End / 702 | Intermediate / 835 | Control / 483 | Median ΔQ, pp | Voigt F1 | Voigt precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 663 | 791 | 475 | 0 | 83.52% | 84.98% |
| Candidate | 666 | 791 | 473 | +0.275 | 87.71% | 87.25% |
| Rebuilt with current training code | 666 | 792 | 471 | +0.223 | 88.38% | 88.04% |
| PDZ-weighted detector with revised fit | 666 | 788 | 470 | +0.314 | 85.42% | 83.50% |
| Mixed training, original fit | 662 | 781 | 471 | +0.120 | 85.73% | 85.50% |

The rebuilt version (`recreated-fit:score30`) uses a newly trained legacy detector and temporal network in place of the two historical checkpoints. It closely reproduced the candidate's hit counts. On [all measured scans](results/improvement/both/summary.csv) it retained 1,411 endpoint and 1,779 intermediate hits, with two fewer controls than the candidate. It is the most useful comparison for anyone starting without the historical weights.

The PDZ-weighted detector improved Q most on the reserved scans. For [consecutive raw gaps](results/improvement/raw-check/summary.csv) it gained 19.86 points across the five folds compared with the candidate's 8.09. It also lost five control hits against the original and produced 539 unmatched predictions on the curved Voigt test compared with 402 for the candidate. The [repeated development tests](improvement.md#weighting-pdz-more-heavily) found large ¹⁵N errors on a different training seed. Mixed training had the highest F1 on simulated gaps at 86.07%, yet lost ten intermediate hits on reserved measurements. These results explain why a gain on a single test is insufficient evidence for a new default.

## What the extra tracks mean

On the [reserved scans](results/improvement/check/coverage.csv) the candidate exported 1,961 tracks, up from 1,874. Starting-list matches changed from 1,164 to 1,163. On [all 40 scans](results/improvement/both/coverage.csv) the count rose from 3,935 to 4,158. Just seven more tracks received a starting name. That leaves **216 extra unnamed tracks** across the collection, a cost for manual review. A real peak can be absent from an experimental list. We use simulations with known paths to quantify false detections.

## Full trajectories on fresh simulations

The simulation tables in this study used the entire trajectory to choose partners. The [starting-list replay](initial-assignments.md) freezes identities before testing the trajectories and reports recall of the incomplete lists separately. Measured-data evaluation already used the starting list alone.

The [simulation table](results/improvement/check/synthetic.csv) counts a path only if a one-to-one match meets both position tolerances at **every** increment, including missing observations. Precision divides by reported paths. Recall divides by true paths. F1 is their harmonic mean. The last column also requires the height criterion for a true path to count as recovered. All entries are percentages. Arrows compare the original predictor with the candidate.

| Test | Cases | F1 | Precision | Recall | Position and height recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibrated FID, complete | 120 | 88.37 → **89.62** | 95.07 → 95.15 | 82.55 → 84.70 | 60.59 → 61.34 |
| Calibrated FID, simulated gaps | 120 | 84.51 → **85.65** | 94.43 → 95.03 | 76.48 → 77.96 | 55.47 → 56.71 |
| Calibrated FID, interleaved fifth | 120 | 85.56 → **86.09** | 94.74 → 95.30 | 78.00 → 78.50 | 57.26 → 57.79 |
| Voigt, curved, variable height | 96 | 83.52 → **87.71** | 84.98 → 87.25 | 82.12 → 88.17 | 74.87 → 80.71 |
| Voigt, curved, constant height | 96 | 88.05 → **89.76** | 87.11 → 88.78 | 89.01 → 90.77 | 80.83 → 83.30 |
| Voigt, linear, variable height | 96 | 95.00 → **96.76** | 96.50 → 97.28 | 93.56 → 96.25 | 89.68 → 92.37 |
| Voigt, linear, constant height | 96 | 98.77 → **98.90** | 99.61 → 99.61 | 97.95 → 98.21 | 95.35 → 95.32 |

These are 744 fits per method. The three calibrated versions share underlying populations and the Voigt cases share base layouts. We [resampled](results/improvement/check-sampling/sensitivity.csv) 40 protocols and 24 layouts, respectively. Six of seven F1 changes had central 95% ranges strictly above zero. The exception was the near-saturated linear, constant-height test. The largest gain was +4.19 points for curved motion and variable height, with a range from +2.33 to +6.31. On calibrated spectra, recovery of the complete height series remains much harder than recovery of positions.

### Separating training from inference on complete paths

The measured comparison favored the revised fit. In simulations the balance between the two changes depended on which observations were missing. The table shows F1 changes in percentage points with the middle 95% of paired resamples in parentheses.

| Test | [Add the calibrated detector, keep the revised fit](results/improvement/detector-check/sensitivity.csv) | [Revise the fit, keep the detector average](results/improvement/inference-check/sensitivity.csv) |
| --- | ---: | ---: |
| Complete | +0.91 (+0.58 to +1.28) | +0.57 (+0.29 to +0.92) |
| Simulated gaps | +0.31 (−0.01 to +0.61) | +0.82 (+0.53 to +1.15) |
| Interleaved fifth | −0.03 (−0.27 to +0.19) | +0.69 (+0.38 to +1.06) |
| Curved Voigt, variable height | +3.03 (+1.56 to +4.64) | +1.62 (+0.75 to +2.53) |

Both comparisons end at the same candidate and start from different baselines, so their gains cannot be added. The detector average helped most clearly on complete calibrated paths and on strongly curved Voigt mixtures. For an interleaved missing fifth, the revised fit made the clearer difference.

### Starting from measured populations

We also generated 72 new synthetic populations, three per changing-temperature protocol. Each population was rendered once freely, once with starting coordinates from the corresponding measured list, and once with both that list and a separate stationary FT1 for conditioning. Only the simulator received this starting information. The predictor received the rendered signal and the protocol. The same 7,749 true paths contribute to each condition.

| [Information used to generate the FT1](results/improvement/conditioned/synthetic.csv) | Original F1 | Candidate F1 | Paired gain in points | [Central 95% range](results/improvement/conditioned-sampling/sensitivity.csv) |
| --- | ---: | ---: | ---: | ---: |
| Protocol only | 85.74% | 87.13% | +1.39 | +0.84 to +1.94 |
| Starting list | 86.53% | 87.71% | +1.18 | +0.63 to +1.75 |
| Starting list and stationary FT1 | 87.54% | 88.75% | +1.21 | +0.71 to +1.72 |

The advantage persisted as the simulated peak population came closer to a particular measured sample. Conditioning also made this collection easier for both predictors. These are sensitivity tests on known proteins, with the resampling grouped by the 24 source protocols.

For the simulations based on both a list and a stationary FT1, adding the calibrated detector with the [revised fit fixed](results/improvement/detector-check/sensitivity.csv) improved F1 by +0.78 points (+0.33 to +1.27). Revising the fit with the [averaged detector fixed](results/improvement/inference-check/sensitivity.csv) improved F1 by +0.71 points (+0.35 to +1.13).

## Controlled changes to measured GB1 rows

We assembled ten scans from six stable GB1 measurements. Each increment used the corresponding row of one measured spectrum, with the source temperature changing in steps. We supplied the known temperature fraction. A hit on an interior plateau required both positions to remain within tolerance at **every** increment. In a separate check we applied a smooth gain dip of up to 50% to the five changing GB1 scans and refit each from scratch. Success required a repeated match, both positions within tolerance throughout and height RMS error at most 10% of the expected mean.

| Method | [Plateau hits / 1,112](results/improvement/gb1/stepped-controls.csv) | [Position and height hits / originally named](results/improvement/gb1/gain-recovery.csv) |
| --- | ---: | ---: |
| Original | 1,048 | 259 / 266 |
| Calibrated pair | 1,048 | 259 / 266 |
| Detector average alone | 1,050 | 260 / 265 |
| Revised fit and cutoff alone | 1,049 | 257 / 265 |
| **Candidate** | **1,051** | **258 / 265** |
| Rebuilt with current training code | 1,055 | 257 / 265 |
| PDZ-weighted detector with revised fit | 1,037 | 256 / 265 |
| Mixed training, original fit | 1,050 | 260 / 266 |

The candidate recovered three more plateau positions. Its gain recovery rate was essentially unchanged at 97.4%. In this test the reference is the method's own first fit multiplied by the known gain. The check measures consistency under a controlled perturbation. Neither this test nor the constructed plateaus supply new independent acquisitions.

## Does the packaged app reproduce the benchmark?

Yes, in the locked local environment. We ran every original FT1 through each isolated app twice, with and without `--standard-fit`. We provided no lists or schedule hints. In all 160 replays the app chose the catalog profile. Track IDs and every exported position and height matched the corresponding saved fits exactly.

| App in `dist/` | Fit | Tracks | Position and height samples |
| --- | --- | ---: | ---: |
| [`predict-hsqc-fit.pyz`](results/improvement/portable-original/portable.csv) | Standard | 3,935 | 362,752 |
| [`predict-hsqc-fit.pyz`](results/improvement/portable-fit/portable.csv) | Revised | 4,024 | 370,432 |
| [`predict-hsqc-robust.pyz`](results/improvement/portable-average/portable.csv) | Standard | 4,048 | 373,568 |
| [`predict-hsqc-robust.pyz`](results/improvement/portable/portable.csv) | Revised | 4,158 | 384,192 |
| **Total** | | **16,165** | **1,490,944** |

An initial replay exposed a maximum ¹⁵N difference of 0.0000094 ppm on the 128-pair GB3 exponential scan to 37.7 °C. Running the same calculation with one CPU thread instead of two eliminated the difference. We aligned `nmr_viewer/handoff.py` with `predict.py` and the benchmark workers and repeated the full test. This also sets one thread per process for new batch exports. The test kept the original comparison tolerances. It does not imply bitwise agreement across different libraries or processors.

In a separate run with optional reconstruction enabled, all 7,104 positions and heights from the PDZ example above also matched. For each app, two builds produced the same bytes. At revision `3c641d2` the SHA-256 digests were `aa200a664130344abd6d9b0cef2fc159c0294e380708c2c6d6e55c4b9e06631e` for `dist/predict-hsqc-robust.pyz` and `8d9a7eaa9c370869b4585b8c979b26da789bd6101472ada6d050e5334501a9a6` for `dist/predict-hsqc-fit.pyz`. New builds include [starting-list prediction](initial-assignments.md) and have different digests.

## CPU cost

We timed the four configurations twice on all 40 scans, reversing the fit order on the [second pass](results/improvement/runtime-reverse/runtime.csv). Each of the 320 unfiltered outputs matched its saved file byte for byte. We ran ten processes with one thread each on an Intel Core i7-12700K. The times include fitting and writing the unfiltered result. They exclude loading the FT1, starting the viewer and rendering plots.

| Detector | Fit | 64 pairs, 26 scans | 128 pairs, 14 scans | Paired CPU time relative to original |
| --- | --- | ---: | ---: | ---: |
| Original | Original | 4.30 s | 11.95 s | 1.00× |
| Original | Revised | 4.31 s | 11.71 s | 1.02× |
| Average | Original | 10.19 s | 23.41 s | 2.36× |
| Average | Revised | 10.23 s | 23.44 s | 2.29× |

We averaged the [first](results/improvement/runtime/runtime.csv) and second CPU times for each method and scan. The middle columns give medians within each acquisition length. The final column gives the median of within-scan ratios across all 40. The candidate cost 2.37× and 2.28× the original in the two passes separately. The [timing procedure](improvement-reproduction.md#measure-cpu-cost-on-the-same-inputs) allows weights to stay in memory, so a one-off command can have additional startup costs.

## Training and verification

The [training inventory](results/improvement/recipes/training.csv) contains **32 new Colab T4 runs** and the two earlier `hsqc-v1` baselines. The new runs trained 27 detectors and five temporal networks over 264,000 updates with 11,008,000 simulated training examples across all batches. Their recorded training and evaluation times sum to 9.69 GPU hours, excluding allocation and data transfer. The Colab CLI reported no active sessions after the last training.

The [reproduction guide](improvement-reproduction.md) identifies which four jobs used the earlier worker source and explains recovery of an interrupted local monitor. All 34 launchers were rebuilt byte for byte. Each archived source member, calibration, selected checkpoint and final training step was verified. The [prediction averages](results/improvement/recipes/averages.csv) and [fit arguments](results/improvement/recipes/methods.csv) connect the training jobs to the reported methods. The detailed runs are local in `runs/improvement/`, with the original calibrated pair in `runs/training/hsqc-v1/`.

The inventory covers 98 configurations, including 16 combinations of network outputs. Across 441 evaluation tasks we recorded 2,189 fits of complete measurements, 10,315 refits with interleaved gaps after preprocessing, 5,300 refits masked before preprocessing and 25,008 fits of synthetic spectra. This totals **42,812 fits**. It counts each fit once, even when several score cutoffs used it. Acquisitions recur across settings, masks and resampling analyses. The measured evidence still comes from 40 scans on three proteins. The separate GB1 perturbations, reproducibility checks and portable replays are outside this count.

We regenerated 41 result and inventory tables from the saved runs. All matched byte for byte. We also repeated the primary resampling analysis with **100,000 draws** for the [reserved and simulated results](results/improvement/draws-check/sensitivity.csv) and [combined measurements](results/improvement/draws-both/sensitivity.csv). Of 50 ranges, just one changed whether it included zero. For precision on linear Voigt paths with varying height, the lower limit moved from −0.0066 to +0.0052 percentage points. Treat this borderline change as inconclusive. The conclusions for measured recall, displacement, Q and all simulated F1 comparisons held.
