# Published data tables

All paths in this guide are relative to `docs/results/`. Numerical tables are comma-separated UTF-8 text with headers and decimal points. The component studies also include JSON manifests. Empty cells indicate missing, inapplicable or undefined quantities. Raw spectra and trained weights are excluded. [Evaluation](../evaluation.md) gives the reproduction commands and interpretation.

## Starting assignments

These tables in `docs/results/start-only/` accompany the [starting-list evaluation](../initial-assignments.md). `previous` is the default fit. `balanced46-d:score30` uses the revised fit, averaged detector and a final score cutoff of 0.30.

| File | One row | Contents |
| --- | --- | --- |
| [start-only/measured.csv](start-only/measured.csv) | One fit and target class | Measured totals, with the same definitions as `groups.csv` below. |
| [start-only/rankings.csv](start-only/rankings.csv) | One fit on a changing scan | In-window starting labels, named tracks and ambiguity flags. `compared` counts assigned eligible labels. `spearman_r` compares their fitted and reference displacement magnitudes in Hz. `top_overlap` counts labels appearing in both top-`k` sets. `top_missed_at_start` counts reference leaders with no track and `top_without_target` counts predicted leaders with no eligible target. |
| [start-only/gallery.csv](start-only/gallery.csv) | One changing scan with the default fit | Numbers of matched labels under both gallery rules. `changed_track` counts different IDs among the `shared` labels. The retrospective counts are for comparison only. |
| [start-only/networks.csv](start-only/networks.csv) | One detector and test distribution | Detector scores using starting coordinates for matching. Same definitions and inputs as [retraining/networks.csv](retraining/networks.csv). The temporal network is evaluated on individual peaks and needs no matching. |
| [start-only/simulations.csv](start-only/simulations.csv) | One fit and simulation condition | `assigned` counts pairs from all initial positions. `hits` counts paths passing at every increment. `prior_hits` and `prior_f1` reproduce the archived matching rule. `listed`, `listed_assigned` and `listed_hits` refer to the separate assignment using only visible starting labels. `listed_coverage` and `listed_recall` divide the latter two counts by `listed`. |
| [start-only/matrix-scans.csv](start-only/matrix-scans.csv) | One Voigt case and fit | The 2,304 scan-level fits of the original six-fit comparison with identities fixed at increment zero. The initial reference list covers all peaks. |
| [start-only/matrix.csv](start-only/matrix.csv) | One truth and fit combination | The 24 pooled results rebuilt from `matrix-scans.csv`. Use the same truth and fit fields as in the original [simulated scan tables](#simulated-scans). |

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

The original `synthetic-scans.csv` and `synthetic.csv` in `docs/results/` used whole-path matching. The [starting-list evaluation](../initial-assignments.md) reports the new scores separately.

| File | Unit | Contents |
| --- | --- | --- |
| [synthetic-scans.csv](synthetic-scans.csv) | One simulated scan and fit | 2,304 rows from 384 simulations × six inference settings. The input is identified by `profile`, `n`, `seed`, `crowded`, `curved`, `missing`, `delay` and `amplitude`. |
| [synthetic.csv](synthetic.csv) | One truth and fit combination | 24 rows. `trajectory` and `amplitude` describe truth. `fit` and `fit_amplitude` describe inference. Each row pools 96 scans with 3,120 true paths. |

`linear` fits endpoints, `spline` adds flexible signal refinement and `temporal` also uses the temporal network. All three use a common neural detector. `true` and `predicted` count paths. `hits` counts valid one-to-one matches across all increments. `height_hits` also requires height RMS error at most 10% of mean true height.

- `precision = hits / predicted` and `recall = hits / true`.
- `f1 = 2 × hits / (true + predicted)`.
- `joint_recall = height_hits / true`.

A scan row here describes a specific synthetic condition. Reusing the same seed across geometry, height, missingness and delay creates paired examples. These rows are not independent biological replicates.

## Retraining on calibrated spectra

The [retraining study](../retraining.md) uses the files in `docs/results/retraining/`. The primary models are `previous` and `calibrated`. For `new-detector` or `new-temporal` only the named component changes. These four use full curved fitting and variable heights. The suffix `-linear` selects the detector with a strict linear fit and `-direct` selects the curved neural predictions before joint fitting.

| File | Unit of one row | Contents |
| --- | --- | --- |
| [manifest.json](retraining/manifest.json) | One study | Settings, seeds, timings, worker metrics, software versions, calibration and source digests, checkpoints and input file hashes. |
| [detector-history.csv](retraining/detector-history.csv) and [temporal-history.csv](retraining/temporal-history.csv) | One validation step per run | Training loss, learning rate, elapsed seconds and validation scores. Compare training curves within their respective input distributions. |
| [groups.csv](retraining/groups.csv) | One model and target group | As in [the original groups](groups.csv). Includes shift errors and correlations on all assignments for that fit. |
| [measured.csv](retraining/measured.csv) | One comparison, target and subset | Changes in hits, gained and lost labels, common-assignment shift statistics, counts of scans won, tied or lost and sensitivity to omitting a scan. The `all` subset includes both `development` and `check`. |
| [measured-scans.csv](retraining/measured-scans.csv) | One acquisition and target in a comparison | Intermediate lists are pooled within the acquisition. Each score is computed using the same eligible labels for the two fits. See [the paired comparison figure](retraining/scan-changes.png). |
| [signal-folds.csv](retraining/signal-folds.csv) and [signal-scans.csv](retraining/signal-scans.csv) | One withheld subset or scan | Independent refits and uncentered explained signal fractions. In the scan table `difference_pp` compares both calibrated weights with both previous weights. |
| [signal.csv](retraining/signal.csv) | One comparison and control status | Median fractions, paired median change in percentage points and numbers of scans won, tied or lost. |
| [detector-filter.csv](retraining/detector-filter.csv) | One withheld fold for one detector | Retrospective comparison on all 40 scans with the previous temporal weights fixed. Initial proposals on the complete and masked inputs, all fitted peaks, retained tracks, target energy and squared error. `all_error` includes every fitted track. Three proton bands partition the standard filtered error. |
| [networks.csv](retraining/networks.csv) | One set of weights and input distribution | Results before the full-scan pipeline on identical CPU inputs. `inputs` hashes projected detector and temporal tensors. `f1` uses the checkpoint's threshold. `fixed_threshold_f1` uses 0.52. |
| [proposal-scans.csv](retraining/proposal-scans.csv) and [proposals.csv](retraining/proposals.csv) | One first fit and correction method, or one pooled method | Fixed candidate windows after fitting neighbors. `coarse` uses the uncorrected position and constant reference scale. `complete` and `joint` pool whole-path and joint position and height successes among `kept` candidates. RMS fields use the median across tracks within each scan, then the median across scans. `n_first_ppm` and `n_last_ppm` use the first and last quarters. |
| [full-scans.csv](retraining/full-scans.csv) and [full.csv](retraining/full.csv) | One simulated scan or pooled group | Full calibrated FIDs with and without gaps, including unlisted peaks. `inputs` hashes the cropped signal, trajectories and heights. Group summaries overlap. |
| [synthetic-scans.csv](retraining/synthetic-scans.csv) and [synthetic.csv](retraining/synthetic.csv) | One independent Voigt mixture or paired condition | Path and height counts, pooled F1 and joint recall. The four truth conditions share layout seeds. |

Tables use fractions unless a column ends in `_pp`, meaning percentage points. A higher F1, recall or explained fraction favors the model. A lower error favors it. A blank Pearson correlation occurs for zero-variance shifts.

## Calibration regression checks

The [calibration guide](../backlog/separate-simulation-calibration.md#verification) explains the replay. The tables in `docs/results/calibration/` were generated against the simulator from `61cd31b` before moving the parameters. Each SHA-256 represents a complete output or a group of results.

| File | Unit of one row | Contents |
| --- | --- | --- |
| [acquisitions.csv](calibration/acquisitions.csv) | One of 40 catalog acquisitions or two reference examples | Seed and digests of the original metadata fields, truth, lists, raw FT1 and FT2, normalized and clean signals, masked signal with mask, and random generator state. |
| [batches.csv](calibration/batches.csv) | One CPU training batch | Stream, seed, forced gap policy, length, entire batch and final NumPy state. |
| [versions.json](calibration/versions.json) | One environment | Python, NumPy, SciPy and CPU PyTorch versions used to generate the hashes. |

## Calibrated simulation

The [simulation guide](../simulation.md) describes the acquisition model, experimental inputs, assumptions and reproduction commands. All files for this comparison are under `docs/results/simulation/`. These results evaluate signal realism and training inputs separately from the original fitted-trajectory benchmark above.

| File in `simulation/` | Unit of one row | Contents |
| --- | --- | --- |
| [scans.csv](simulation/scans.csv) | One spectrum | 40 measurements and 3,200 simulations. One measurement and 16 paired seeds for each of five variants per protocol. |
| [fidelity.csv](simulation/fidelity.csv) | One descriptor and split | Medians, mean absolute errors, continuous ranked probability scores and interval coverage counts. |
| [conditioned-scans.csv](simulation/conditioned-scans.csv) | One additional simulation | 384 acquisitions using a stable FT1 and its list, with the same seeds as the 24 changing scans in `scans.csv`. |
| [conditioned.csv](simulation/conditioned.csv) | One descriptor and split | Comparisons on changing scans only, from the two scan tables. The starting spectrum and measured target are separate acquisitions. |
| [background-scans.csv](simulation/background-scans.csv) | One spectrum | 40 measurements and 1,280 paired draws with and without the early solvent signal. |
| [background.csv](simulation/background.csv) | One secondary metric and split | Effect of the early solvent signal on regions outside the amide window. |
| [lines.csv](simulation/lines.csv) | One isolated control window | Squared singular-value fraction, late/early amplitude ratio, held-column relative errors and parameters from full profiles. The index is zero-based in the input list. |
| [positions.csv](simulation/positions.csv) | One protein and source | Correlation, median and standard deviation of apparent slopes in ppb/K, absolute chord departures in ppb. |
| [heights.csv](simulation/heights.csv) | One protein and source | Median of track means in noise units, last/first quarter height-ratio quantiles and growth fraction for named peaks in changing scans. Simulated means precede scan-wide noise normalization. |
| [methanol.csv](simulation/methanol.csv) | One time interval | Fit to the time course of methanol peak separation in the 45–50 °C Varian calibration. |
| [window-scans.csv](simulation/window-scans.csv) | One set of windows | 40 sets from measurements and 640 sets from four seeds and four synthetic input constructions per acquisition. |
| [windows.csv](simulation/windows.csv) | One window statistic and split | Source medians and mean absolute errors against the measured window summaries. |
| [matching.csv](simulation/matching.csv) | One synthetic detector run | Candidate matching and exclusion counts, median coarse errors and normalized times of half rise. [detector.sha256](simulation/detector.sha256) identifies the frozen checkpoint. |

In the full-scan tables, `legacy` is the 50-peak stress simulator. `initial` uses the processed lines and population priors. `no_transient` adds brightness-dependent loss. `calibrated` adds the early solvent signal and is the default. `anchored` additionally uses the stable starting list. `improved_scans` counts acquisitions with lower mean absolute error for calibrated than legacy, or than `no_transient` in the secondary background table. `anchored_improved_scans` compares anchored against calibrated. `min_leave_one_out_gain` and `max_leave_one_out_gain` give the range of baseline minus calibrated mean absolute error after omitting each acquisition with all its draws in turn. The check split has 19 acquisitions and the development split has 21. Calibration used information from these collections, including the prior audit.

In `conditioned.csv`, `conditioned` additionally uses the stationary FT1 at the nominal starting temperature. Here `improved_scans` and both leave-one-out gains compare the stable FT1 plus list against the list alone. The comparison covers 13 development and 11 check acquisitions. Each of the 16 controls is excluded as a target to avoid conditioning on the measurement being evaluated.

- `noise_lag*` and `signal_lag*` are real parts of centered complex correlations along ¹H. `*_rows` compares adjacent pairs. `noise_q999` and `amplitude_q*` are magnitude quantiles in noise units.
- `rms` describes the complex signal. `late_early` compares median pair RMS in the last and first quarters. `first_pair` compares the first pair to the median of the next four. `effective_rank` is the reciprocal sum of squared normalized singular-value energies.
- `negative_power` and `ft2_top_1pct` are power fractions in negative and top-percentile signed plane values. `motion_ppb` uses median envelope shift in the final three pairs or five central pairs for a cycle.
- `power_h_hz`, `power_n_hz` and `power_sliced_hz` measure distance to the measured power map along H, N and twelve directions respectively. The observed self-distance is zero. These paired distances have no predictive score or coverage field.
- `*_covered` counts measurements inside the simulated 10th–90th percentile interval. `*_crps` averages the absolute error of the draws minus half their mean pairwise absolute difference.
- In the background tables, `first_rms` and `second_rms` summarize absolute signal levels outside the amide region. The corresponding `*_difference` values are the RMS of the complex differences from the measurement. `low_q999` and `high_q999` use the −1.5 to −0.5 ppm and 11.5 to 12.5 ppm bands respectively.

For windows, `legacy` and `calibrated` are online streams, `listed` restricts online examples to named matches and `fitted` uses those same synthetic peaks after the frozen detector and first signal fit. `scale` is in noise units. `center` is the scale-normalized center RMS. `edge`, `shoulder` and `imaginary` are RMS values relative to the center, measured at the outer two columns on each side, ±2 columns, and the imaginary center channel respectively. `edge_lag1` is adjacent-column coherence near the edges. `gapped` is the fraction with missing pairs. The matching table uses direct pixels, N ppm and absolute log scale error.

The [FT1 comparison](simulation/ft1.png), [signed FT2 comparison](simulation/ft2.png) and [across-scan diagnostics](simulation/diagnostics.png) use common scales within each comparison. The [solvent region comparison](simulation/solvent.png) uses separate vertical scales for the three collections.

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

## Repeated training, robustness and fit settings

In `docs/results/improvement/`, each subdirectory reports one comparison in the [follow-up study](../improvement.md). The working copy under `runs/improvement/` holds the full per-scan fits, simulated counts, checksums and training artifacts. Method names denote a pair of checkpoints and one fixed fit. A suffix such as `:score30` means that tracks with final score strictly above 0.30 were retained after that fit. With no suffix the cutoff is 0.50. The suffix does not specify the initial detector threshold.

- `summary.csv` for measured fits gives endpoint, intermediate and control **counts**. `recall_gain_pp` gives equal weight to the two moving recall percentages. The displacement changes in Hz and Pearson correlation use only endpoint assignments shared by each pair of methods. `signal_gain_pp` is the median change in held-out energy explained over changing scans. `won` counts scans with a positive change. `control_gain_pp` is the separate control median. The columns ending in `without_one_pp` vary the set by leaving out one complete changing acquisition.
- The `pdz-average/` comparison uses `--positions-only`. Its measured summaries omit the reconstruction and leave-one-out columns. Simulated trajectories are scored as usual.
- `positions.csv` gives the eligible denominator, transitions between hits and misses, paired coverage and absolute metrics by target. `scans.csv` and `signal.csv`, where present, break these down by acquisition. In `signal.csv`, one corresponds to 100% of withheld energy explained. A negative fraction is possible when the squared residual exceeds the withheld energy.
- `coverage.csv` counts the retained tracks on each unmasked acquisition once. `named` matched the starting list and `unnamed` had no accepted match. Missing names can reflect incomplete lists. `eligible` counts labels available for endpoint or control scoring. `assigned` counts the eligible labels that could be named. `ambiguous` and `within` count, respectively, assigned labels with a nearby alternative starting match and assigned labels meeting both target tolerances. The two subsets can overlap.
- `changes.csv` lists each target that crossed the hit threshold. Filter `after` by method to see its gains and losses against the original. Errors `err_h` and `err_n` are signed differences between predicted and reference target positions in ppm. Track numbers belong to a single scan and fit. An unmatched label has empty track, ambiguity and error fields.
- [common/shifts.csv](improvement/common/shifts.csv) compares four fits on the same assignments. `matched` requires all four methods to name a track for the label. `unflagged` additionally excludes any label with an ambiguous match in at least one method. All errors are in displacement Hz.
- With `--details`, `tolerances.csv` rescales both target tolerances by the listed factor, holding the original starting assignments fixed. Scale 1 gives the primary counts. Every eligible unassigned label remains a miss. `shifts.csv` compares absolute displacement errors in Hz, including the median and 95th percentile, on shared assignments. For `centered_r` subtract the mean within each acquisition and target temperature separately from the predicted and reference displacements, then correlate the pooled deviations. All reported errors use the original displacements. The centered correlation measures variation among sites after removing list means.
- `synthetic.csv` counts one-to-one matches meeting both position tolerances at **every** increment. `height_hits` also requires height RMS error at most 10% of the true mean height. Precision, recall, F1 and `joint_recall` are fractions based on pooled counts. `unmatched` counts predicted tracks that fail the whole-path criterion. The last three columns count comparisons of per-acquisition F1.
- In the raw masking comparisons `summary.csv` gives Q in percent and paired differences in percentage points, separately for changing and constant scans. `scans.csv` lists raw Q fractions and `standard_current` from the standard interleaved comparison on processed input. `fallback_folds` records when fitting had to infer a simpler schedule. A blank entry means no fallback.
- In the raw confirmation results `blocks.csv` repeats the comparison for each contiguous fifth in isolation, using the energy of that fifth alone. Folds 1 and 5 require extrapolation from one side. Section `interior` pools the energies and errors from folds 2 through 4 within each scan. Section `all` uses all five. `p025_gain_pp` and `p975_gain_pp` bound the middle 95% of median paired changes from 10,000 resamples of scans within each protein. `worst_pct` and `worst_scan` identify the lowest absolute Q in each row. `fallback` is the number of fits where the requested transient could not be estimated from the remaining observations.
- [raw-both/folds.csv](improvement/raw-both/folds.csv) gives each fit's retained track count, noise ratio, quadrature choice, schedule and withheld signal energy and squared error in instrument units. `first` and `last` are zero-based pair indices. The interleaved pattern withholds only selected pairs between these indices. To recover scan Q, group by method, pattern and experiment and compute `1 − sum(error) / sum(energy)` across all five folds.
- `sensitivity.csv` gives the original paired estimate and the 2.5th and 97.5th percentiles across 10,000 resamples. The repeat checks in `draws-check/` and `draws-both/` use 100,000. `units` counts acquisitions or groups of related simulated scans. `samples` counts resamples for which the statistic was defined. The intervals measure sensitivity within the same sample and protocol collection.
- `frozen.csv` records the selected methods, both checkpoint hashes, fit arguments and strict final score cutoffs. In `recipes/`, `training.csv` lists the Colab jobs, `averages.csv` the combinations of trained networks and `methods.csv` the inference settings and evaluation tasks for each fit.
- In the four `portable.csv` tables, `automatic` is the motion profile chosen by the packaged program from the FT1 input. `profile` is the catalog profile used to check the numerical export. Each maximum discrepancy is over all exported increments and tracks in that acquisition. The folders `portable/` and `portable-fit/` use the averaged and original detectors with the revised fit. The folders `portable-average/` and `portable-original/` repeat those checks with standard inference.
- In `runtime/` and `runtime-reverse/`, `runtime.csv` records single-thread process CPU seconds per complete fit including the unfiltered output file. `order` counts from one within a scan. `output_sha256` must match the archived fit before score thresholding. See the [timing procedure](../improvement-reproduction.md#measure-cpu-cost-on-the-same-inputs).
- In `gb1/`, `stepped-controls.csv` and `gain-recovery.csv` repeat the measured GB1 tests for the listed methods. Counts in the first table treat a plateau as one observation per eligible label. In the second table `named` is the denominator before applying the known gain change. It can vary with the detector.

Throughout these tables a change is the second value minus the first. Lower MAE and higher recall, correlation, Q and F1 are favorable. Columns ending in `_pp` express differences in percentage points.
