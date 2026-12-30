# Peak trajectories from a single variable-temperature HSQC

## What is observed

The acquisition is a sequence of complex ¹H lines. The direct ¹H dimension has been Fourier transformed. The indirect ¹⁵N dimension is still sampled in evolution time. Let $j=0,\ldots,J-1$ index the quadrature pairs and $x$ the direct-frequency pixel. We estimate a position $q_{pj}=(H_{pj},N_{pj})$ in ppm and an apparent height $a_{pj}$ for each resonance $p$ at each $j$.

The acquisition index, elapsed laboratory time, indirect evolution delay and temperature describe different quantities. For the supported grids, $t_{1j}=(j+d)/\mathrm{SW}_N$, where $d$ is the delay in dwells and the spectral width is in Hz. Experimental scheduling determines *when* the sample was interrogated. A change in the sample between increments changes both the direct line and the indirect phase.

The [reader](../nmr_tracks/spectrum.py) decodes interleaved rows, accounts for quadrature convention and uses the header for spectral widths and observation frequencies. It estimates the noise of one real quadrature from the median complex magnitude divided by $\sqrt{2\log 2}$, preferentially outside the amide and solvent region. The fitted ¹H band defaults to 5.8–11.5 ppm. A spectrum-wide correction balances quadrature gain and residual dispersion. Entirely zero rows have zero fitting weight.

## Common heating coordinate

The [schedule estimator](../nmr_tracks/temperature.py) uses the moving ¹H magnitude pattern, before any peak is named. It compresses the magnitude, removes a broad background and estimates shifts by cross-correlation between nearby observed rows. The lag around the largest correlation receives a subpixel correction. Robust least squares combines the local shifts into a common displacement trace. Missing rows are interpolated for this schedule estimate only.

Use $s_j=j/(J-1)$ for normalized acquisition order and $g_j$ for dimensionless motion fraction. A linear ramp uses $g_j=s_j$. For heating with a lag $\ell$, time constant $\tau$ and exponent $\beta$, the rise function is

$$
R(s;\tau,\beta,\ell) =
1-\exp\left[-\left(\frac{\max(s-\ell,0)}{\tau}\right)^\beta\right].
$$

For a cycle the rise is multiplied by a separate cooling factor $1-R(s;\tau_c,\beta_c,\ell_c)$. Each curve is normalized to unit maximum and a scale and offset relate it to measured displacement. The `auto` option starts with a linear ramp and accepts a more complex schedule only with substantial residual reduction. The comparison on the current catalog uses the specified profile family. It estimates the parameters of exponential and cycle profiles from each scan.

**A nonlinear heating schedule can still produce a straight peak path.** A constant slope of chemical shift versus $g$ gives a straight line in the ¹H–¹⁵N plane even when the peak moves rapidly at the beginning. A cycle then retraces the line. The [first notebook](../notebooks/01_motion_and_height.ipynb) illustrates this distinction.

The common fraction estimates collective motion, which can include reference drift. It does not measure absolute temperature. When a calibrated fraction vector is available, the Python [estimator](../nmr_tracks/estimator.py) accepts it via `estimate(spectrum, fraction=g, ...)`. A stable control uses a linear acquisition coordinate so that apparent drift remains measurable.

## Signal model and refinement

A model of the complex line at increment $j$ is

$$
\widehat Y_j(x) =
\sum_p a_{pj}\,L_p\!\left(\frac{x-x_{pj}}{w_{pj}}\right)
\exp\!\left\{i\left[\phi_p+2\pi\,t_{1j}\,\nu_{pj}\right]\right\},
\qquad \nu_{pj}=(N_{pj}-N_{\rm carrier}) f_N .
$$

Here $x_{pj}$ is the direct pixel corresponding to $H_{pj}$, $w_{pj}$ is a fitted width, $f_N$ is the ¹⁵N observation frequency in MHz and $\nu_{pj}$ is in Hz. The offset $\phi_p$ absorbs a small residual phase. The [line shape](../nmr_tracks/fit.py) combines Lorentzian and Gaussian terms with a skew parameter $b$ and mixing fraction $\eta$,

$$
L(z) = \frac{1-\eta+bz}{1+z^2} + \eta\exp(-\log(2)z^2).
$$

The fitted amplitude is the value at the line center in units of receiver noise. Relaxation during $t_1$, receiver and processing effects, exchange and line overlap all influence this observable. Converting it to concentration would require additional information.

### Initialization

The analytical path searches for coherent peaks in the mixed-domain signal. Alternatively, a convolutional detector proposes cold and hot positions, height and a score. A shared fit refines these proposals against the complex observations. Neighboring model contributions are subtracted before updating a peak. Further searches of the residual can recover overlooked peaks. The detector score cutoff in the published comparison is applied **after** joint refinement, so below-cutoff components can still help explain overlap during the fit.

For the neural curved model, a [temporal convolutional network](../nmr_tracks/neural.py) samples 17 interpolated proton values around each coarse path at every increment. After subtracting modeled neighbors and removing the expected nitrogen rotation, it predicts local corrections in ¹H, ¹⁵N and log height. These outputs initialize the curve fit and help regularize ¹⁵N when phase information is weak. The analytical curved model can fit splines without neural initialization.

A controlled [optimization comparison](ablations.md#how-much-does-physics-based-optimization-add) keeps the neural proposals in their original order, fits them against the signal and disables the additional searches and removal steps. Replaying the original assignment table on these fitted IDs separates changes in positions from changes in naming. The analytical and learned detectors can also be compared with the same spline solver by disabling the temporal network.

### Detector projections

The [projection code](../nmr_learning/features.py) converts complex lines into real-valued channels for the detector. Let $\theta_j=2\pi(j+d)/J$ be the phase per native indirect frequency bin. An observed row has weight $w_j=\exp(-j/J)$, with the first weight divided by four. Missing rows have weight zero. These weights apply to feature extraction. The signal optimizer uses its own weights.

We choose different reference locations along the common motion coordinate for the two nuclei,

$$
g_H=\frac{\sum_j w_jg_j}{\sum_j w_j},\qquad
g_N=\frac{\sum_j w_j\theta_j^2g_j}{\sum_j w_j\theta_j^2}.
$$

Later increments contribute more to $g_N$ because their phases are more sensitive to frequency. Write $h_j=g_j-g_H$ and $v_j=\theta_j(g_j-g_N)$. For each of seven trial proton displacements $D$ in pixels, sample $Y_j(x+h_j D)$ by linear interpolation, using zero outside the measured band. The trial displacements equal the common displacement plus $-12,-8,-4,0,4,8,12$ pixels.

For frequency $f$ in native bins, sampled at half-bin spacing, form five normalized complex projections,

$$
P_{D,b}(f,x)=
\frac{\sum_j w_j b_j\,Y_j(x+h_jD)\exp(-if\theta_j)}
{\max(10^{-4},\sum_j |w_j b_j|)},
\qquad b_j\in\{1,h_j,v_j,\exp(i\delta v_j),\exp(-i\delta v_j)\}.
$$

The first projection is the shifted spectrum. The signed moments $h_j$ and $v_j$ expose residual motion. The last two phase factors probe opposite nitrogen motions. Their spacing is $\delta=\min(0.55/\Delta_N,\,2.2/\max(0.01,\max_j|v_j|))$, where $\Delta_N$ is the native nitrogen bin size in ppm.

The detector receives the real and imaginary parts separately after applying $\operatorname{asinh}(z)/3$ to each real value. This gives $7\times5\times2=70$ signal channels. Ten constant planes carry the two reference fractions, scaled common displacement, nitrogen bin size, phase leverage, probe spacing, delay, observed fraction and the two mean absolute moments. The [feature studies](training.md#feature-and-network-size-studies) mask one group at a time in both training and prediction. [Notebook 04](../notebooks/04_training_inputs.ipynb) shows the channel ordering.

### Geometry and amplitude

The two controls for prediction are independent. `--trajectory linear` sets

$$
q_{pj}=(1-g_j)q_{p0}+g_j q_{p,\mathrm{hot}}.
$$

With `--trajectory curved` each component of the initial straight path receives its own correction,

$$
q_{pj} = (1-g_j)q_{p0}^{(0)}+g_jq_{p,\mathrm{hot}}^{(0)}
+\sum_{k=1}^{K}c_{pk} B_k(u_j),
\qquad
u_j=\frac{s_j+0.6\sum_{m=1}^{j}|g_m-g_{m-1}|}
{1+0.6\sum_{m=1}^{J-1}|g_m-g_{m-1}|}.
$$

The clamped cubic B-splines allow the endpoints themselves to move. The coordinate $u$ gives rapid changes more resolution while keeping heating and cooling samples distinct. Smoothness is enforced by penalties on coefficient magnitudes and second differences. The [curve optimizer](../nmr_tracks/curves.py) alternates local, regularized Gauss–Newton updates against the shared residual. It downweights the first pair and constrains poorly resolved positions more strongly.

The optional `--departure-ppm H N` setting penalizes the part of each fitted path that cannot be explained by a straight line in the estimated motion fraction. Each axis has a separate scale in ppm. Zero disables the extra penalty on that axis. See the [projection and scales](improvement.md#what-the-extra-fit-penalty-does) for the calculation. By default neither axis uses this penalty.

The `--score-threshold` override selects the cutoff for the initial and residual searches. Use `--residual-threshold` to give the residual search its own cutoff. For instance, `--score-threshold 0.40 --residual-threshold 0.15` lowers only the initial cutoff of the curved predictor. The separate companion search keeps a lower limit of 0.8. The `--confidence` cutoff acts on the final list after joint optimization. These settings and the departure scales can be passed to the project-root `predict.py` and the portable CPU predictor.

The [optional direct-axis correction](improvement.md#profile-correction-and-signal-prediction) fits small residuals at offsets from the moving center with the trajectories held fixed. This is a separate reconstruction step specified by `--line-correction`. It leaves detection scores, positions and line-center heights untouched. Use `--adaptive-departure` together with the departure scales to weaken the positional penalty when the initial fit leaves coherent motion unexplained.

| Fit | `--amplitude constant` | `--amplitude variable` |
| --- | --- | --- |
| Linear positions | One nonnegative height per peak | Smooth common signal envelope times six peak-specific piecewise linear coefficients |
| Curved positions | One nonnegative height in both fitting stages | The same initial envelope fit, followed by separate nonnegative cubic splines over acquisition order |

By default $K=\max(6,\mathrm{round}(J/9)+3)$ per position coordinate. For 64 and 128 pairs this gives 10 and 17 position coefficients per nucleus. `--position-points K` overrides that count for **each** of ¹H and ¹⁵N while preserving all $J$ samples. The separate variable-height basis uses $\max(6,\mathrm{round}(J/6)+3)$ coefficients, giving 14 and 24. The [component studies](ablations.md) compare 6, adaptive and 24 position coefficients and explain how changing the knot spacing also affects regularization.

The constant model constrains **height**, while the width can still vary. Remaining discrepancies can therefore affect the number of detected components. The two neural geometry settings also differ in initialization and detection passes. Their comparison measures the complete pipelines. A spline-only comparison in the synthetic experiment helps separate the contribution of the temporal network.

### Geometric bend

For each retained path, convert both coordinate columns to Hz using their respective observation frequencies and subtract their means. If the smaller singular value of the resulting $J\times2$ matrix is $\sigma_2$, the reported bend is $\sigma_2/\sqrt{J}$ Hz. It is the RMS perpendicular distance to the best straight line. The measure depends on the sampled points and is insensitive to their order. A strongly nonlinear time trace along one straight line has zero geometric bend. The value alone gives no statistical evidence of curvature.

## Pairing

The [pairing step](../nmr_tracks/pairing.py) can run directly after fitting in `predict.py --start-list FILE` or on previously saved raw predictions with `pair.py`. The portable predictor uses the same step. The fit estimates every position from the measured acquisition. Only in-window starting annotations and positions predicted at increment zero enter the distance matrix. Even when the first row is missing, its fitted position is used. For a label $i$ and track $p$,

$$
d_{ip}^2 =
\left(\frac{H_{p0}-H_i}{0.035}\right)^2+
\left(\frac{N_{p0}-N_i}{0.25}\right)^2 .
$$

Units are ppm. Valid pairs have $d_{ip}\leq1$. A linear assignment with dummy columns first maximizes the number of valid one-to-one pairs and then minimizes total distance. An accepted pair is marked ambiguous if another candidate for the label or the track has distance at most $\min(1,d_{ip}+0.25)$. Ambiguous pairs remain in the comparison. Unassigned tracks and unpaired annotations are both preserved. Pairing never shifts a fitted point onto the annotation.

The [shared matcher](../nmr_learning/matching.py) receives only the two starting coordinates per peak. A tie can depend on list and candidate order. A later reference cannot break a tie, restore a missed label or rename a track. The ranked [shift table](handoff.md#shiftscsv) uses the fitted start as its origin and reports signed changes on each axis as well as a magnitude in Hz. A name with no later reference still appears there.

With a supplied temperature record, increment zero can already be warmer than the nominal starting temperature. In that case the fitted position at the first increment can differ from an extrapolation to the nominal temperature. Naming, the displacement calculation and comparisons with masked refits all use the fitted first increment. Check that the supplied list represents that condition closely enough for the starting gate.

## Scoring

Independent GT lists are supplied to [evaluation](../nmr_tracks/scoring.py) after assignment. A target label is joined to its saved track ID by exact label spelling. No distance minimization against the target is performed. A comparison is eligible when both lists contain the label and both reference positions are inside the fitted window. Eligible starting labels without a track count as misses.

For a matched label, $e=q_{\mathrm{pred}}-q_{\mathrm{ref}}$ at the target. A hit requires both $|e_H|\leq0.020$ ppm and $|e_N|\leq0.150$ ppm. This rectangular test differs from the starting ellipse. The hit rate divides the count of hits by **all eligible labels**, including missed assignments. Errors, MAE and correlations use assigned eligible labels. The displacement error is the target error minus the start error. Multiplication by the respective observation frequency in MHz converts a ppm difference to Hz.

For a cycle, the endpoint is the maximum of $g$. For monotone heating it is the last increment. Intermediate lists use $(T-T_0)/(T_{\rm hot}-T_0)$ and interpolate between the two adjacent predictions on the first rising crossing. An explicit increment can instead test the return leg. A stable control compares the final estimate to the same list used for pairing. Report controls separately because the list is reused.

Two reference predictors keep the starting coordinates unchanged or add the componentwise median predicted shift across all retained tracks in that scan. Both start from known annotations and use the same eligibility set. The simulation instead has known identities at every increment and can penalize extra detections using whole-path F1. See the [evaluation](evaluation.md) for all denominators.

## Identifiability and limits

- At $t_1=0$ the phase term is independent of ¹⁵N frequency. Short delays provide weak leverage. Neighboring observations, the common path and any learned prior matter most there.
- Near crossings and in crowded or low-height regions, multiple explanations can fit the complex signal. Missing pairs are estimates conditional on the fitted model.
- Common referencing shifts can resemble temperature-dependent motion. The supplied GB1 acquisitions use common carrier labels of 4.773 and 117.897 ppm for exact files listed in `nmr_tracks/gb1.sha256`. Other files use their headers unless overridden.
- Incomplete lists do not establish which unnamed tracks are genuine. A reference at a stable temperature tests agreement at that temperature under a mapping assumption. It cannot certify the continuous path, the precise sample temperature or the true height history.
