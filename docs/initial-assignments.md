# Follow assigned peaks from the starting condition

**Which residues moved most?** Start with one changing-temperature FT1 and the assigned SPARKY list from the initial condition. In the project root, run

```bash
uv run --locked python predict.py data/ETH/GB3_VT/GB3_unstable_25_to_37.7/test.ft1 \
    --profile exponential --start-list data/ETH/GB3_VT/listy/25_stable_assigned.list \
    --out runs/gb3/paired
uv run --locked python view.py runs/gb3/paired --out runs/gb3/viewer
```

In `runs/gb3/paired/`, open **`shifts.csv`** for the ranked names and **`assignments.csv`** for misses and ambiguous matches. In `runs/gb3/viewer/` open `index.html` to inspect curves. The default fit named 51 of 54 in-window peaks on this scan. D22N-H led the list with a fitted change of +80.64 Hz in ¹H and +16.25 Hz in ¹⁵N, a combined 82.26 Hz. Of the 51 named tracks, 48 agreed with the independent hot reference. The other three stay in the output.

If you have no list, omit `--start-list`. You can [name the fitted tracks later](usage.md#2-pair-once-at-the-start). The [portable predictor](handoff.md) also accepts one starting list. The [example in the project root](../README.md#run-the-example) works without experimental data or weights.

## When a name is decided

1. **Fit the signal.** All observed complex rows contribute to estimating the trajectories, including the first position of each peak. A missing first increment has a fitted estimate. Keep the requested detection and quality cutoffs. The list supplies no constraints to the optimizer.
2. **Assign once.** Compare only the two coordinates at increment zero with each in-window starting annotation. The [one-to-one matcher](method.md#pairing) uses an ellipse with radii 0.035 ppm in ¹H and 0.25 ppm in ¹⁵N. It maximizes the number of admitted pairs and then minimizes total scaled distance. A close alternative sets `ambiguous`. Exact ties can depend on input order.
3. **Carry the identity forward.** A crossing, a weak interval or a more attractive later match cannot change the name. Unmatched annotations stay visible in the audit. Unnamed detections remain in `trajectories.csv` and contribute to reconstruction. A starting list can cover only part of the spectrum.
4. **Rank the shifts.** Take each fitted hot position minus its fitted start. Multiply each component in ppm by its own observation frequency in MHz. The Euclidean length in Hz is `shift_hz`. It depends on the field. Both signed components are also available. For a heating and cooling cycle the hot point is at peak heating. `max_shift_hz` is the largest excursion anywhere along the fitted path, including cooling and inferred increments.
5. **Optionally evaluate.** Join each later list by label to the frozen track. A missing later annotation leaves the prediction intact. A starting label with a usable target but no track counts as a miss. Each tested position must be within **0.020 ppm in ¹H and 0.150 ppm in ¹⁵N**. A large miss stays in the error statistics for assigned pairs.

## What changed

| Workflow | Earlier behavior | Current behavior |
| --- | --- | --- |
| Measured scans via `pair.py` and `evaluate.py` in the project root | Used the starting list alone | Same assignments. `predict.py` can now produce them in one step. |
| Portable prediction in `dist/` | Compared two lists using both endpoints | One starting list is sufficient. A later list only checks the fixed names. |
| Full simulated trajectories | Used the entire path to maximize the number of successful pairs | Assign at the start, then check every increment, including gaps. |
| Detector validation and threshold selection | Used both ends to select pairs | Select by start, test both ends on those pairs. |
| Held-out refits | Used both ends to match tracks across fits | Compare refits by their starts. Signal errors are independent of naming. |

The assignment change leaves the fitted signal, simulation calibration and learned weights unchanged. Future detector training can select a different threshold or checkpoint under the new validation rule. The optional [retrospective gallery](viewer.md) remains available for diagnosing the effect of using later information. Its matches never enter prediction or evaluation.

## Measured scans

We repeated prediction with `--catalog-start-lists` on the same 40 measurements, using the default fit and the [revised fit with the averaged detector](robustness.md). For the default fit, all 40 assignment tables and all 40 trajectory tables matched the previous two-step run byte for byte. The three evaluation tables also matched. These scans reuse proteins, lists and acquisition conditions. They are an internal comparison.

| Outcome | Default | Revised |
| --- | ---: | ---: |
| In-window starting labels named on 24 changing scans | 1,463 / 1,518 | 1,468 / 1,518 |
| Assigned labels with an eligible hot target | 1,458 / 1,509 | 1,463 / 1,509 |
| Within tolerance at the hot point | 1,396 / 1,509 | 1,411 / 1,509 |
| Within tolerance at intermediate temperatures | 1,758 / 1,913 | 1,778 / 1,913 |
| Within tolerance on 16 stable controls | 954 / 973 | 953 / 973 |
| Median within-scan Spearman correlation of shift magnitudes | 0.942 | 0.955 |
| Reference top-ten names also in the predicted top ten | 197 / 240 | 199 / 240 |
| Reference top-ten names missed at the start | 12 / 240 | 13 / 240 |

**Check ambiguous names first.** For the default fit 26 of 42 flagged pairs passed the hot-point test, compared with 1,370 of 1,416 unflagged pairs. For the revised fit these counts were 31 of 40 and 1,380 of 1,423. Agreement at one temperature cannot establish molecular identity through a crossing.

The [measured totals](results/start-only/measured.csv) report displacement errors over all eligible assignments of each fit. On the **1,451 hot labels assigned by both fits**, the mean absolute errors were 4.03 and 3.79 Hz in ¹H and 2.94 and 2.76 Hz in ¹⁵N, respectively. Using the shared labels reproduces the [earlier paired comparison](results/improvement/both/positions.csv) at the hot point, intermediate temperatures and stable controls.

**The ranking test keeps the original prediction order.** Take the first ten rows of the exported ranking before checking which labels have targets. Compare their names with the ten largest reference displacements among all eligible labels, including misses. A prediction with no target still occupies a place. Spearman correlation uses all assigned eligible labels, including errors outside tolerance. Stable controls have zero reference movement and are excluded from both rank statistics.

| Protein | Changing scans | Default top-ten overlap | Revised top-ten overlap |
| --- | ---: | ---: | ---: |
| GB3 | 11 | 99 / 110 | 99 / 110 |
| PDZ | 8 | 59 / 80 | 62 / 80 |
| GB1 | 5 | 39 / 50 | 38 / 50 |

**Effect of using the hot list to choose names.** On the same default tracks the previous two-endpoint comparison found 1,425 pairs. Starting assignments gave 1,458 pairs with eligible targets. Among 1,423 shared labels, 17 switched track. Only the starting rule included 35 labels and only the retrospective rule included two. The older comparison also used a different distance gate, so this measures the combined effect of those choices.

See the [measured totals](results/start-only/measured.csv), [per-scan rankings](results/start-only/rankings.csv) and [gallery comparison](results/start-only/gallery.csv) in `docs/results/start-only/`.

## Detector evaluation on the original test inputs

We re-evaluated the previous detector and the detector trained on the calibrated generator. The latter is the individual calibrated network from the [retraining study](retraining.md), before any averaging or signal fitting. We kept each saved threshold, 0.57 and 0.47 respectively. These thresholds apply to proposal evaluation. The full predictor has separate retention settings.

Each row covers 1,024 held-out spectra per detector. The values show detector F1 before and after the rule change. Partners are now chosen from the initial positions, then both endpoints must pass the position tolerances.

| Input distribution | Previous detector | Calibrated detector |
| --- | ---: | ---: |
| Archived training simulator | 0.8734 → 0.8709 | 0.7852 → 0.7813 |
| Legacy stress distribution | 0.8668 → 0.8636 | 0.7929 → 0.7884 |
| Calibrated generator | 0.8410 → 0.8374 | 0.8773 → 0.8757 |

The relative ordering stayed the same in all three tests. The [new scores](results/start-only/networks.csv) and [original scores](results/retraining/networks.csv) have identical input hashes, numbers of detections and temporal-network metrics. No checkpoint was retrained or reselected.
