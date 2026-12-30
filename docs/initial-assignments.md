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

The revised fit increased rank correlation on 20 of the 24 scans. Its top-ten overlap increased on four scans, stayed the same on 17 and decreased on three. The two additional top-ten hits across the collection are a small difference.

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

## Whole trajectories in simulation

We took the same simulated cases used in the [follow-up study](robustness.md) and scored the same predictor settings. We checked every case's seed, condition, signal and truth fingerprint, number of true paths, and number of retained predictions against the original run. The numerical calibration is identical. The standalone generator's source digest changed because it includes the entire `nmr_tracks/pairing.py` file for its SPARKY list reader. The generated inputs themselves matched.

We report two different questions.

- **All peaks.** Give the matcher every true starting position. A full-path hit requires both coordinates to pass at every increment. F1 is twice the number of hits divided by true plus predicted tracks. The old rule maximized the number of hits using all increments. The new rule can lose hits when nearby starts lead to different identities. The joint position-and-height score also requires a height RMS error at most 10% of the mean true height.
- **Listed peaks.** Start a separate assignment with just the in-window entries from the generated `start.list`, using its eight decimal places. An unlisted true peak cannot take a track before a listed peak gets a chance. Initial coverage counts assigned entries. Path recall counts entries that pass at every increment. Both divide by the number listed, including misses. An unnamed prediction incurs no penalty here. These simulated lists use the true first positions and omit peaks. Measured starting lists can have additional errors.

For example, the following scan has a heating and cooling cycle with ten missing observations. Run the commands from the project root.

```bash
uv run --locked python -m benchmarks.generate --like PDZ/PDZ_unstable_25_to_37.7_to_25_N64 \
    --seed 8262045 --missing --out runs/start-cycle/input
uv run --locked python predict.py runs/start-cycle/input/test.ft1 --profile cycle \
    --start-list runs/start-cycle/input/start.list --out runs/start-cycle/paired
```

In `runs/start-cycle/paired/` the default fit retained 106 tracks and named 77 of 82 listed peaks. Comparing their saved positions directly with `truth.csv` in `runs/start-cycle/input/` confirmed 75 complete paths. The benchmark obtained the same counts. With all 131 true starting positions, 104 complete paths passed.

For each fit the arrow shows whole-path F1 from the archived matching rule to the current starting rule. The last two columns give complete-path hits among visible starting labels. The independent Voigt renderer provides a complete list, marked **All**. See [the full table](results/start-only/simulations.csv) for initial coverage, recall and height results.

| Simulated case | Scans | Default F1 | Revised F1 | Listed paths, default | Listed paths, revised |
| --- | ---: | ---: | ---: | ---: | ---: |
| All increments | 120 | 88.37% → 88.06% | 89.62% → 89.32% | 7,057 / 7,554 | 7,118 / 7,554 |
| Scattered and contiguous gaps | 120 | 84.51% → 84.13% | 85.65% → 85.39% | 6,827 / 7,554 | 6,945 / 7,554 |
| One masked fold | 120 | 85.56% → 85.17% | 86.09% → 85.66% | 6,937 / 7,554 | 6,962 / 7,554 |
| Fresh unconditioned population | 72 | 85.74% → 85.36% | 87.13% → 86.80% | 4,262 / 4,590 | 4,323 / 4,590 |
| Conditioned on a stable list | 72 | 86.53% → 86.25% | 87.71% → 87.46% | 4,230 / 4,554 | 4,275 / 4,554 |
| Conditioned on a stable list and FT1 | 72 | 87.54% → 87.30% | 88.75% → 88.49% | 4,263 / 4,554 | 4,305 / 4,554 |
| Voigt, linear with constant height | 96 | 98.77% → 98.67% | 98.90% → 98.84% | All | All |
| Voigt, linear with varying height | 96 | 95.00% → 94.84% | 96.76% → 96.57% | All | All |
| Voigt, curved with constant height | 96 | 88.05% → 87.63% | 89.76% → 89.57% | All | All |
| Voigt, curved with varying height | 96 | 83.52% → 83.13% | 87.71% → 87.20% | All | All |

The first three rows use the same 120 underlying populations with different masks. The next three use 72 changing-temperature cases with alternative starting populations. There the stable list or stable FT1 affects **generation**. Assignment still uses the simulated positions at the first increment. Those may differ from the nominal stable positions if the sample has already begun to heat. The last four rows use 384 independent-renderer cases with a different seed series from the six-fit matrix. These paired tests comprise 960 cases per predictor.

### Six fits on the original Voigt benchmark

We repeated all 2,304 fits on the original 384 cases. Every true and predicted count agreed with the archived per-scan tables. Fixing identities at the start reduced whole-path hits in 337 fits. Across the six settings this removed 435 credited paths. Each underlying case is fitted six times.

Here the truth has curved paths and variable heights. Each fit also allows variable heights. The 96 cases contain 3,120 true paths.

| Fit | Earlier F1 | Starting-only F1 | Assigned at start | Complete hits |
| --- | ---: | ---: | ---: | ---: |
| Linear | 0.574 | 0.565 | 2,616 | 1,871 |
| Curved, signal fit | 0.804 | 0.799 | 2,761 | 2,450 |
| Curved, temporal initialization | 0.829 | 0.824 | 2,773 | 2,526 |

[Notebook 03](../notebooks/03_evaluating_the_models.ipynb) reconstructs the scores from [individual scans](results/start-only/matrix-scans.csv). The [complete matrix](results/start-only/matrix.csv) also includes fixed heights, straight trajectories and the other simulated height profiles.

## Reproduce the comparisons

Use the project root and a fresh destination. Install the [inference dependencies](usage.md#install) and provide the catalogs, the measured data under `data/`, the original weights in `learning/` and the [averaged detector](improvement-reproduction.md) in `runs/improvement/blends/balanced/detector/`. The following Bash commands keep the predictor inputs separate from evaluation.

```bash
root=runs/start-replay
detector=runs/improvement/blends/balanced/detector/detector.npz
fit=(--residual-threshold 0.15 --departure-ppm 0.002 0.0075
     --adaptive-departure --line-correction 0.06)
for method in previous balanced46-d
do
    predict_args=()
    sim_args=()
    if [[ $method == balanced46-d ]]
    then
        predict_args=(--weights "$detector" --confidence 0.3 --score-threshold 0.46 "${fit[@]}")
        sim_args=(--detector "$detector" --threshold 0.46 "${fit[@]}")
    fi
    run=$root/$method
    uv run --locked python predict.py --catalog experiments.csv --catalog gb1.csv \
        --catalog-start-lists --workers 4 "${predict_args[@]}" --out "$run/paired"
    uv run --locked python evaluate.py "$run/paired" --out "$run/evaluation"
    uv run --locked python -m benchmarks.shift_ranking "$run/paired" \
        "$run/evaluation" --top 10 --out "$run/ranks"
    for study in confirm voigt anchored
    do
        uv run --locked python -m benchmarks.robustness.simulate --root "$root" \
            --name "$method" --study "$study" --workers 4 "${sim_args[@]}"
    done
done
```

Under `runs/start-replay/<method>/` use `evaluation/groups.csv` with `group=all` and `ranks/rankings.csv`. Under `runs/start-replay/simulation/<method>/<study>/` use `pooled.csv`, selecting `standard` for `previous` and `score30` for `balanced46-d`. Per-scan calculations are in `scores.csv`. The [gallery command](viewer.md#compare-maps-and-displacement-errors) reproduces the separate comparison with retrospective pairing.

To rerun the six-fit matrix and the detector checks, use the commands below. The detector check also needs the calibrated checkpoints under `runs/training/hsqc-v1/` and the historical source revision in Git. These commands evaluate the saved networks on a CPU.

```bash
uv run --locked python -m benchmarks.synthetic --workers 4 --out runs/start-replay/matrix
uv run --locked python -m benchmarks.retraining --dataset networks \
    --model previous --model calibrated --out runs/start-replay/retraining
```

Compare `summary.csv` and `scans.csv` in `runs/start-replay/matrix/` with the original tables in `docs/results/`. In `runs/start-replay/retraining/networks/<model>/`, compare `scores.csv` with `networks.csv` in `docs/results/retraining/`. Use revision `3c641d2` to rerun the archived scoring rule. Keep its outputs separate.
