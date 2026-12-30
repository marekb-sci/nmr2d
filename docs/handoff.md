# Reading the ¹H–¹⁵N HSQC trajectory results

This guide covers the optional combined export with spectral reconstructions. When two lists are provided, both influence the display labels. Use the separate starting-list pairing and evaluation workflow for prospective accuracy estimates.

Each acquisition gives a set of **peak tracks**. One track follows a fitted resonance through the indirect increments of one HSQC. At every increment the fit estimates its ¹H position, ¹⁵N position and apparent height. The input is a single acquisition with ¹H already Fourier transformed and ¹⁵N still in the time domain.

**Unassigned peaks are included.** The program fits the curves before using any reference lists. A blank assignment means the track has no accepted reference match. It still has a trajectory, a height series and a place in the reconstruction.

## Start here

1. Extract the whole ZIP before opening files. Keep the directory structure intact. No Python installation, network connection or NMR processing software is needed to inspect the plots.
2. Open `index.html` at the top level in a browser. Choose a scan and select a peak on the map or in the track menu. Use **Peak detail** to zoom, then move the increment slider. The ¹H heatmap shows the measured signal magnitude. The ¹⁵N trace comes from fitting the indirect phase.
3. For a quick comparison, open `comparison.pdf` at the top level, or open `keypoints.png` and `shifts.png` inside a scan directory. Use **Largest bends first** in the viewer to inspect curved paths.
4. For numerical analysis, find the scan in `summary.csv`. Within that scan, select one `track` in `trajectories.csv` and sort by `increment`. Keep the blank assignments when counting peaks.

**Example from the three-protein collection.** In `GB3/GB3_unstable_25_to_37.7/`, follow N35N-H in `trajectories.csv` at increment 11. In `keypoints/`, `t011.ft2` and `t011.list` show the corresponding model spectrum and fitted positions. The suffix is the acquisition index. It does not specify the temperature.

## Where the files are

In a versioned delivery, `HSQC_YYYYMMDDTHHMMSSZ/` identifies the start of the export in UTC. The top-level directory contains the following files. A single-scan delivery may consist of just the scan directory described below.

| Top-level file | Use |
| --- | --- |
| `README.md` | This guide. When present, `README.html` is the same guide formatted for a browser. |
| `index.html` | Offline viewer for all acquisitions. |
| `summary.csv` | One row per acquisition, including links expressed as relative paths. |
| `trajectories.csv.gz` | Gzip-compressed table of all retained tracks and increments in all scans. Decompress once to read it as CSV. |
| `comparison.pdf` | One page per scan comparing measured and reconstructed spectra at equal contour levels. The detail panel follows one peak through selected snapshots. |
| `comparison.csv` | Page index, source names, intensity correlations and selected tracks for the PDF. |

The directories `GB1/`, `GB3/` and `PDZ/` each contain one subdirectory per acquisition, including stable controls. A directory name ending in `.fid` here identifies the source scan. Its contents are results. Original acquisition files and processing scripts stay with the source project.

| File inside a scan directory | Use |
| --- | --- |
| `README.md`, `index.html` | Guide and interactive viewer for a recipient of a single scan. The guide is named `HSQC-README.md` if a different README already exists. |
| `keypoints.png` | Measured spectral contours with all retained fitted paths. With reference lists, the panels show reference endpoints, predictions and their overlay. |
| `shifts.png`, `references.csv` | Shift scatter plots and the reference-matching table. Both require two reference lists. |
| `trajectories.csv` | All retained tracks at all increments, including unassigned tracks and estimates across gaps. |
| `reconstructed.ft2` | NMRPipe spectrum calculated from the fitted time-varying acquisition. |
| `frames.csv` | Index of all increments, peak lists and available static spectra. |
| `keypoints/tNNN.ft2` | Model HSQC with peak parameters frozen at increment NNN. Only selected increments have a spectrum by default. |
| `keypoints/tNNN.list` | Sparky peak positions for every retained track at increment NNN. There is a list for every increment. |

The FT2 files, frame index and Sparky lists are produced when reconstruction is enabled. The comparison PDF and its table also require the original processed spectra. The three-protein handoff includes these outputs.

If you also run the predictor, use a fresh directory for each export. A rerun without lists removes an unchanged `shifts.png` and `references.csv` pair produced by the preceding run. If it cannot verify that pair, it leaves the files in place and issues a warning. Use `frames.csv` to identify the snapshots belonging to the current run.

## Interpreting positions, heights and time

The detector and temporal networks were trained on synthetic spectra. A joint fit to the measured complex signal refines smooth curves for each peak. A fitted track can remain nearly straight. Its height can fall, rise or recover. Relaxation during indirect evolution contributes to this height, so a change alone does not establish a concentration change.

For comparison runs, `--score-threshold` sets the initial and residual detection cutoffs. Use `--residual-threshold` to set a separate cutoff for the residual search. The final `--confidence` filter selects the reported tracks after refinement. The optional `--departure-ppm H N` scales regulate how far each trajectory can bend away from a straight line in the inferred motion fraction. Zero disables this extra penalty on one axis. A smaller positive value favors straighter paths. Such a preference can conceal genuine curvature, so record the settings when comparing runs.

Use `--adaptive-departure` together with `--departure-ppm` to weaken this preference when the initial fit leaves coherent motion unexplained. This decision uses the observed signal alone. A close overlap or incorrect line shape can also trigger it.

The optional `--line-correction 0.06` fits a small direct-axis profile adjustment on each side of the fitted center. The value controls its scale as a fraction of peak height. The fitted acquisition includes this correction. The idealized static snapshots omit it. The reported center and height trajectories stay fixed.

Some portable predictors carry fit settings chosen for their bundled weights. Run the package with `--help` to see any such defaults. Explicit command-line settings take precedence. Use `--standard-fit` to ignore all bundled settings while keeping the same two checkpoints. You can still supply individual overrides with this switch. The exported viewer records the active settings with the scan.

- One **increment** is one complex indirect quadrature pair. Index 0 is the first pair. A scan of 128 pairs ends at index 127.
- **Hot** means the end of heating. For a heating and cooling cycle this is the turning point. Use the last increment for the return position. For a stable control, the second endpoint is the last increment and the same reference list is used twice.
- **Time and temperature** require care. The delay t₁ is an evolution time within the pulse sequence. Elapsed laboratory time depends on the scan schedule. The inferred motion fraction is a relative coordinate. Converting it to sample temperature requires independent calibration.
- The default fitted ¹H band is 5.8–11.5 ppm. The supplied GB1 acquisitions use common carrier labels of 4.773 ppm for ¹H and 117.897 ppm for ¹⁵N. Positions retain any common reference drift during acquisition.
- Treat early ¹⁵N positions, low-height intervals, gaps and unresolved overlaps cautiously. At t₁ = 0 the phase cannot constrain the instantaneous ¹⁵N frequency. Neighboring observations and the model then carry more weight. A visible bend can also arise from noise or overlap.
- In the viewer, **Review flags** selects tracks with a weak signal, a fitted proton width near an allowed limit, or possible ¹⁵N aliasing at a spectral boundary. Flagged tracks remain in the tables.

## Reading the quick views

**GT** denotes positions from assigned stable reference peak lists at the two endpoints. These lists can be incomplete. Their connectors show which two positions belong together. Only the fitted trajectories provide intermediate estimates.

In `keypoints.png`, gray contours come from the measured acquisition. The horizontal axis is ¹H and the vertical axis is ¹⁵N, both in ppm. Circles mark the start, squares mark the hot point or end, and diamonds mark the final position after cooling. Solid green and black connectors show matched and unmatched GT pairs. Dashed purple and red paths show matched and unmatched predictions. Without lists, all predicted paths are teal. An unmatched prediction may represent a real peak absent from the lists.

For matching, a label must occur in both lists and both positions must be inside the spectral window. The program pairs references and predictions one-to-one. The distance at each endpoint is the Euclidean separation in full FT2 grid pixels after scaling each nucleus by its own ppm per pixel. A match requires √((d_start² + d_hot²) / 2) ≤ 4 pixels. A match is a proposed assignment, and both endpoints influenced its selection.

In `shifts.png`, each point is one **matched pair**. The x-axis gives the reference displacement and the y-axis gives the fitted displacement. For each nucleus the signed displacement in Hz is (hot ppm − start ppm) × observation frequency in MHz. Positive shifts go toward higher ppm. The dashed line marks equality. MAE is the mean absolute difference in Hz. Pearson r measures linear association and can be high despite a systematic offset. It is undefined with fewer than two pairs or a constant axis, including zero GT shifts in stable controls.

The correlations in `comparison.pdf` compare **spectral intensities**. Agreement of reconstructed and original spectra cannot establish the accuracy of every intermediate position. For illustration, the PDF selects the largest bend among assigned peaks in the upper half by median apparent height.

## CSV column guide

Tables use UTF-8, commas and decimal points. Empty cells indicate missing, inapplicable or undefined values. Boolean values are True or False. Paths in `summary.csv` are relative to the top level. Paths in `frames.csv` are relative to that scan directory.

### `trajectories.csv`

Each row represents one track at one increment. In the combined `trajectories.csv.gz`, the additional first column `experiment` is the scan directory listed in `summary.csv`. The unique key there is (`experiment`, `track`, `increment`). A track number can refer to a different peak in a different acquisition.

| Column | Meaning |
| --- | --- |
| `track` | Positive integer identifying a peak within this scan. Numbers can skip after filtering. |
| `assignment` | Label from the paired reference lists, blank for unassigned peaks. The original label spelling is preserved. |
| `neural_score` | Detector confidence score for the track, on a 0–1 scale. It does not quantify the uncertainty of individual positions. |
| `bend_rms_hz` | RMS perpendicular distance in Hz from all fitted positions to their best straight line in the two-nucleus frequency plane. Speed changes alone do not bend a straight path. |
| `increment` | Zero-based quadrature pair index in acquisition order. |
| `measured` | True if the pair contains observed data. For an all-zero gap the model still supplies positions and height. |
| `t1_s` | Indirect evolution delay in seconds, including the applicable half-dwell offset. |
| `fraction` | Common motion coordinate from 0 to 1. It decreases on cooling. Stable controls use a linear acquisition coordinate. |
| `h_ppm` | Fitted ¹H chemical shift in ppm at this increment. |
| `n_ppm` | Fitted ¹⁵N chemical shift in ppm at this increment. |
| `height_noise_units` | Fitted direct line-center amplitude in units of the estimated receiver noise for this scan. This is distinct from an integrated FT2 peak volume. |

### `references.csv`

One row per distinct named label in either list. Unassigned input entries written as `?-?` are ignored for matching. Only matched rows have a track number, RMS distance and the four displacements plotted in `shifts.png`.

| Column | Meaning |
| --- | --- |
| `assignment` | Original reference label. |
| `status` | `matched` or `unmatched` for eligible pairs. `missing_start` or `missing_target` means the label is absent from the respective list. `outside_window` means one or both positions fall outside the fit window. |
| `track` | Matched peak number in this scan's `trajectories.csv`. |
| `ref_h_start` | Starting reference ¹H position in ppm. |
| `ref_n_start` | Starting reference ¹⁵N position in ppm. |
| `ref_h` | Hot or end reference ¹H position in ppm. |
| `ref_n` | Hot or end reference ¹⁵N position in ppm. |
| `rms_pixels` | Two-endpoint RMS separation in FT2 grid pixels, as defined above. |
| `gt_n_hz` | Signed reference ¹⁵N displacement in Hz. |
| `predicted_n_hz` | Signed fitted ¹⁵N displacement in Hz. |
| `gt_h_hz` | Signed reference ¹H displacement in Hz. |
| `predicted_h_hz` | Signed fitted ¹H displacement in Hz. |

### `frames.csv`

| Column | Meaning |
| --- | --- |
| `increment` | Zero-based quadrature pair index, shared by every peak in the scan. |
| `measured` | Whether this pair contains observed signal. |
| `t1_s` | Indirect evolution delay in seconds. |
| `fraction` | Common motion coordinate at this increment. |
| `hot` | True at the increment used for the second endpoint. |
| `peak_list` | Relative path to the fitted Sparky peak list at this increment. |
| `ft2` | Relative path to the static FT2 snapshot. Blank when only a peak list was saved. |

### `summary.csv`

One row per acquisition. The final five columns are present in batches with reconstruction. To count unassigned predictions, subtract `matched` from `tracks`. To count missed eligible references, subtract `matched` from `eligible`.

| Column | Meaning |
| --- | --- |
| `experiment` | Unique acquisition identifier and relative directory, including the protein name. |
| `control` | True for a stable-temperature acquisition. |
| `start_c` | Nominal starting temperature in °C from the experiment catalog. |
| `hot_c` | Nominal highest temperature in °C. Equal to `start_c` for a control. |
| `profile` | Common motion model inferred from proton envelopes. `linear` includes stable or weak motion, `exponential` describes a heating transient, and `cycle` includes cooling. Each peak can deviate from this common motion. |
| `mode` | Indirect quadrature and phase convention used to read the FT1 data. `states` denotes States-TPPI, `echo` denotes Echo-AntiEcho and `rance-kay` denotes Rance-Kay. |
| `h_mhz` | ¹H observation frequency in MHz. |
| `n_mhz` | ¹⁵N observation frequency in MHz. |
| `confidence` | Strict lower cutoff on `neural_score`. The standard fit retains scores greater than 0.5. Check the selected package for any override. |
| `min_bend_hz` | Inclusive lower cutoff on `bend_rms_hz`. Zero retains all shapes. |
| `pairs` | Number of complex indirect increments including gaps. Each retained track has this many rows. |
| `measured` | Count of increments with measured data. In the per-increment tables this name denotes a Boolean. |
| `hot_increment` | Index of the second endpoint. In a cycle this precedes the final increment. |
| `tracks` | All retained fitted peak tracks after score and bend filtering, including unassigned tracks. |
| `lists` | True when a pair of reference lists was supplied. |
| `matched` | Number of fitted tracks given a reference assignment. |
| `eligible` | Number of labels present in both lists with both endpoints in the spectral window. With no lists both reference counts are zero. |
| `n_mae_hz` | MAE of the matched ¹⁵N displacements in Hz. |
| `n_pearson_r` | Pearson r of reference versus fitted ¹⁵N displacements. |
| `h_mae_hz` | MAE of the matched ¹H displacements in Hz. |
| `h_pearson_r` | Pearson r of reference versus fitted ¹H displacements. |
| `viewer` | Path to the offline viewer for this scan. |
| `csv` | Path to the complete per-scan trajectory table. |
| `keypoints_png` | Path to the contour map and fitted paths. |
| `shifts_png` | Path to the two shift scatter plots, blank without reference lists. |
| `references` | Path to the reference-matching table, blank without reference lists. |
| `fitted_energy` | Fraction of measured complex signal energy explained by the retained tracks in the fitted band. Calculated as 1 − residual sum of squared magnitudes / measured sum of squared magnitudes. |
| `ft2_r` | Pearson r of measured versus fitted pixel intensities within the fitted band, using the same indirect transform on both signals. |
| `snapshots` | Number of static FT2 snapshots, excluding the moving acquisition. |
| `ft2` | Path to the reconstructed moving acquisition. |
| `frames` | Path to the scan's frame index. |

### `comparison.csv`

| Column | Meaning |
| --- | --- |
| `page` | Page number in `comparison.pdf`, starting at 1. |
| `experiment` | Acquisition identifier used in `summary.csv`. |
| `reference` | Source-project path of the original processed FT2 used for the measured panel. This records provenance and is external to the handoff. |
| `fitted` | Path to the reconstructed FT2 relative to the top level. |
| `reference_r` | Pearson r of fitted intensities versus the supplied processed FT2 in the fitted band. Original first-point or half-dwell processing can differ from the uniform transform used for `ft2_r`. |
| `example_track` | Track number shown in the detail panel of that PDF page. |
| `assignment` | Original reference label for the example track, if matched. |
| `bend_rms_hz` | Geometric bend of the example trajectory in Hz. |
| `frames` | Space-separated snapshot stems in the scan's `keypoints/` directory, for example `t000 t011 t127`. |

## Opening the reconstructed spectra

Both kinds of FT2 are real, two-dimensional NMRPipe spectra with ¹H columns and ¹⁵N rows. The proton grid comes from the input. Signal outside the fitted band is zero. The indirect transform uses a cosine window, half first point and zero filling to at least 1,024 rows.

- `reconstructed.ft2` models the entire acquisition. It includes fitted motion, phase, line shapes and height changes during indirect evolution.
- `keypoints/tNNN.ft2` simulates a static HSQC at a chosen increment. It fixes the positions, direct linewidths and apparent heights, removes residual phase and skew, and uses the indirect window to set the ¹⁵N line shape. It is a model snapshot. No separate 2D spectrum was measured at that instant.
- The default snapshots cover the start, acquisition quarters, hot point, end and the nearest increments to 25%, 50% and 75% of each motion leg. Overlapping choices share a file. The frame index gives the exact selection.

In a scan's `keypoints/` directory, pair files with the same stem. For example, with Sparky's converter installed, run `pipe2ucsf t011.ft2 t011.ucsf`. Open the resulting spectrum and use **Read Peaks** (`rp`) with `t011.list`. See the [Sparky file guide](https://www.cgl.ucsf.edu/home/sparky/manual/files.html) and [peak list guide](https://www.cgl.ucsf.edu/home/sparky/manual/extensions.html).

| Sparky field | Meaning |
| --- | --- |
| `Assignment` | Nitrogen-first atom label. Unassigned or unrecognized labels appear as `?-?`. |
| `w1` | Fitted ¹⁵N position in ppm. |
| `w2` | Fitted ¹H position in ppm. |
| `Note` | `track=N` links the position to the same scan's trajectory table. When a label was reordered or could not be interpreted, `source=` records the original text. |

Use the track number to follow peaks across the lists, including unnamed peaks. A listed position is the fitted center of a component. Overlapping components can move the maximum of the summed spectrum away from that center.
