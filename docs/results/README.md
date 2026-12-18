# Published data tables

All paths in this guide are relative to `docs/results/`. Numerical tables are comma-separated UTF-8 text with headers and decimal points. The component studies also include JSON manifests. Empty cells indicate missing, inapplicable or undefined quantities. Raw spectra and trained weights are excluded. [Evaluation](../evaluation.md) gives the reproduction commands and interpretation.

## Measured acquisitions

| File | Unit of one row | Contents |
| --- | --- | --- |
| [inputs.csv](inputs.csv) | One of 40 scans | `experiment`, FT1 `sha256`, quadrature mode, profile, number of pairs, observation frequencies, hot index and checkpoint digests. The temporal digest refers to the curved fits. |
| [scans.csv](scans.csv) | One scan and target list for one fit | 280 rows from 70 comparisons of lists × four fits. Includes the nominal temperatures, target fraction and increment when exact, settings, counts, errors and reference digests. |
| [analytical.csv](analytical.csv) | One scan and target list for a checkpoint-free fit | 140 rows for the same 70 combinations with two analytical, variable-height models. Neural score thresholds are blank. |
| [dispersion.csv](dispersion.csv) | One repeated protein and temperature interval per primary model | Across-scan variation of fitted displacements for the same labels under all four primary fits. |
| [groups.csv](groups.csv) | One fit, target class and group | Counts and statistics pooled from eligible labels. Separate totals for `all`, protein and profile. These are overlapping summaries. |
| [contrasts.csv](contrasts.csv) | A paired comparison of two fits for one target class | Shared and discordant outcomes on identical labels, along with counts of scans favoring each setting. |
| [example.csv](example.csv) | One sample of one D22N-H fit | Positions, height in noise units, increment, measured status and motion fraction for the linear and curved variable-height GB3 example. |
| [example-lists.csv](example-lists.csv) | One reference position for that peak | Four stable temperatures in °C, nominal fractions and two reference coordinates in ppm. |

### Interpreting the measured columns

- `trajectory` and `amplitude` describe fitting settings. `profile` describes the acquisition schedule. `method` identifies the actual estimator implementation. `confidence` is the strict post-fit neural score cutoff.
- The target class is `endpoint`, `intermediate` or `control`. A control reuses the starting list at the final increment. For an interpolated target, `increment` is empty and `fraction` identifies the evaluation position on the heating leg.
- `tracks` counts retained detections. `named` counts tracks paired with a starting label, even if the target list lacks the label. These numbers repeat for multiple target lists. In a group they are counted once per scan.
- `eligible = assigned + unmatched`. `assigned = within + outside_tolerance`. `rate = within / eligible`. `ambiguous` is a subset of assigned, eligible labels. `missing_start`, `missing_target` and `outside_window` are exclusions.
- `unchanged_within` and `common_within` count hits from using the starting list unchanged or translating it by the componentwise median predicted shift of all retained tracks.
- `h_mae_hz` and `n_mae_hz` refer to **displacements**. `h_pearson_r` and `n_pearson_r` compare predicted and reference displacements. The `median_abs_*_ppm` columns measure target position error unless the field contains `change`. These quantities use the assigned subset.
- In `contrasts.csv`, `first_only` and `second_only` are hits unique to each setting. `both` and `neither` complete the partition. `scans_won`, `scans_tied` and `scans_lost` compare the first fit with the second by the number of hits in each acquisition.
- `min_leave_one_out` and `max_leave_one_out` give the range of pooled hit-rate differences (first minus second) when each contributing scan and all its lists are omitted in turn. Multiply by 100 for percentage points. Use this range to assess sensitivity to individual scans. It has no confidence level.
- In `dispersion.csv`, `complete` counts labels with an assigned track in every scan and every primary model for this interval. `h_median_mad_hz` and `n_median_mad_hz` give the median across those labels of the median absolute deviation of each label's displacement across scans.

## Perturbed GB1 acquisitions

| File | Unit | Contents |
| --- | --- | --- |
| [gain-recovery.csv](gain-recovery.csv) | One GB1 heating scan and fit | Five scans × four fits before and after a gain dip. Counts are conditional on an original starting name. `rematched` counts those also named after refitting. `positions_within` requires both positions to agree at every increment. `positions_and_height_within` also requires the height response within 10% relative RMS. |
| [stepped-controls.csv](stepped-controls.csv) | One interior plateau and fit | 20 plateaus × four fits. `first_increment` and `last_increment` are inclusive. `within_all_increments` counts tracks inside tolerance throughout the plateau. Median position RMS errors use assigned labels and are in ppm. |

The gain comparison uses the original fitted height times the known gain as the expected profile. `median_relative_height_rms` takes the median across names assigned in both runs of RMS height error divided by mean expected height. The plateau check uses a known schedule and assembled stable rows at matching delays. Both reuse measurements from the main comparison.

## Held-out signal

| File | Unit | Contents |
| --- | --- | --- |
| [signal-folds.csv](signal-folds.csv) | One omitted subset | 800 rows for 40 scans, four fits and five folds. `withheld` counts omitted quadrature pairs and `tracks` counts retained refit tracks. |
| [signal.csv](signal.csv) | One scan and fit | 160 rows with the number of originally observed pairs, total observed energy, total squared prediction error and explained fraction. |

`energy` and `error` sum squared complex magnitudes over the cropped ¹H band at held-out increments in noise-scaled units. Each originally observed increment appears in just one test fold. The per-scan score is `explained = 1 − error / energy`, using uncentered signal energy. The reported medians give each scan equal weight.

## Simulated scans

| File | Unit | Contents |
| --- | --- | --- |
| [synthetic-scans.csv](synthetic-scans.csv) | One simulated scan and fit | 2,304 rows from 384 simulations × six inference settings. The input is identified by `profile`, `n`, `seed`, `crowded`, `curved`, `missing`, `delay` and `amplitude`. |
| [synthetic.csv](synthetic.csv) | One truth and fit combination | 24 rows. `trajectory` and `amplitude` describe truth. `fit` and `fit_amplitude` describe inference. Each row pools 96 scans with 3,120 true paths. |

`linear` fits endpoints, `spline` adds flexible signal refinement and `temporal` also uses the temporal network. All three use a common neural detector. `true` and `predicted` count paths. `hits` counts valid one-to-one matches across all increments. `height_hits` also requires height RMS error at most 10% of mean true height.

- `precision = hits / predicted` and `recall = hits / true`.
- `f1 = 2 × hits / (true + predicted)`.
- `joint_recall = height_hits / true`.

A scan row here describes a specific synthetic condition. Reusing the same seed across geometry, height, missingness and delay creates paired examples. These rows are not independent biological replicates.

## Component studies

The tables under `docs/results/ablations/` describe the [component studies](../ablations.md). All outcomes are paired. `study` names the family, `factor` identifies the changed setting and `before` and `after` are the model IDs in [the study design](../../ablations/design.py). A positive change means that the second model has the higher score.

| File in `ablations/` | Unit of one row | Contents |
| --- | --- | --- |
| [measured.csv](ablations/measured.csv) | Contrast, naming rule and target class | 33 rows of paired label outcomes and displacement errors |
| [measured-scans.csv](ablations/measured-scans.csv) | Same, for one scan | 594 rows with intermediate lists pooled within each scan |
| [frozen-shifts.csv](ablations/frozen-shifts.csv) | One assigned endpoint with a frozen name | 2,852 records. Reference, direct and fitted shifts in Hz for both axes. Track IDs are local to each scan and fixed-candidate pair. |
| [signal.csv](ablations/signal.csv) | Contrast and control status | 18 rows of per-scan median Q, median paired differences and signs |
| [signal-folds.csv](ablations/signal-folds.csv) | Model, scan and fold | 2,200 held-out energies and errors from 11 × 40 × 5 separate refits |
| [synthetic.csv](ablations/synthetic.csv) | Contrast and generating condition | 36 rows of pooled counts, precision, recall, F1 and joint recall |
| [synthetic-scans.csv](ablations/synthetic-scans.csv) | Model and generating case | 4,224 rows from 11 fits on 384 simulated scans each |
| [measured-design.json](ablations/measured-design.json), [signal-design.json](ablations/signal-design.json), [synthetic-design.json](ablations/synthetic-design.json) | One evaluation dataset | Ordered comparisons, model flags, checkpoint digests, input digests and hashes of code used to generate the predictions |

- `assignments=per_fit` pairs each model with the same starting list. `frozen` uses the direct prediction’s ID-to-name mapping for both members of a fixed-candidate contrast. These two evaluations share the same fitted coordinates. They describe two scoring rules for the same observations.
- `hits_before` and `hits_after` count eligible labels within both tolerances. `gained` and `lost` are the two discordant cells of the paired hit table. `gained_from_unmatched` and `lost_to_unmatched` count the subsets involving a missing assignment. `difference_pp` equals `100 × (gained − lost) / eligible`.
- `assigned_both` counts eligible labels with a track under both settings. The `h_mae_*_hz` and `n_mae_*_hz` values are mean absolute errors of predicted displacements on this common subset. `h_pearson_r_*` and `n_pearson_r_*` compare each prediction with the reference displacement on that subset. Correlation is blank for zero-variance shifts and samples smaller than two. When the two fits are paired independently, the underlying tracks can differ.
- In the measured and signal summaries, `won`, `tied` and `lost_scans` count scans by the sign of the paired change in hits or Q respectively. `min_leave_one_out_pp` and `max_leave_one_out_pp` bound the pooled hit-rate change when omitting one acquisition at a time, including all its target lists.
- `median_difference_pp` is the median of `100 × (Q_after − Q_before)` over scans after pooling hidden samples from the five folds of each scan. `difference_f1` is in F1 units from −1 to +1. `difference_joint_pp` is a difference in joint recall in percentage points.
- The model ID `curved-spline` uses the detector without the temporal network. `curved` adds the temporal network. These correspond to `spline` and `temporal` with variable fitted height in the larger geometry and amplitude benchmark. `curved-k6` and `curved-k24` change the number of cubic coefficients for **each** position axis.
