# Recovering curved peak trajectories in temperature-varying HSQC spectra

**The spline fit can recover curved trajectories without a neural network.** The temporal convolutional neural network (CNN) can also estimate a path directly. The full model combines the two. It uses the learned path to initialize a fit to the measured complex signal and to constrain the nitrogen position where the observations are weak.

## Can the model distinguish paths with identical endpoints?

The [controlled test](../tests/test_trajectories.py#L25) generates two separate 64-increment acquisitions, each containing one noisy peak. Both peaks start at (8.36658, 118.000) ppm and end at (8.46042, 118.120) ppm in (¹H, ¹⁵N) order. Their paths bend in opposite directions between those points. Both peaks fade near the middle of the scan and then recover.

At increment 32, counting from zero, straight interpolation between the true endpoints gives **118.0610 ppm for both peaks**. The true nitrogen positions differ by 0.210 ppm. The table shows the results of running each method on the same pair of simulated acquisitions.

| Method | Path A, ¹⁵N (ppm) | Path B, ¹⁵N (ppm) |
|---|---:|---:|
| Simulated truth | 117.9560 | 118.1659 |
| Analytical detection and spline fit | 117.9581 | 118.1707 |
| CNN detection and spline fit | 117.9581 | 118.1707 |
| Both CNNs directly | 117.9639 | 118.1632 |
| Both CNNs and spline fit | 117.9562 | 118.1719 |

Each method found one peak in each acquisition and recovered the direction of the bend. Seven targeted checks passed, covering distinct paths with equal endpoints, rising and falling heights, recovery after a dip, and different positions at the same temperature during heating and cooling.

## How the code fits a trajectory

1. **Find a starting path.** The [estimator](../nmr_tracks/estimator.py#L300) locates peaks by analytical search or with the detector CNN. It estimates each peak’s starting and hot coordinates and the common temperature fraction at each increment.
2. **Estimate corrections from the local signal.** When temporal weights are supplied, [the second CNN](../nmr_tracks/neural.py#L97) follows each peak through a moving window of 17 complex proton samples. It removes the expected nitrogen phase rotation and predicts a proton correction, a nitrogen correction and a relative log height at every increment. In the refined mode, the code subtracts the estimated contributions of neighbouring peaks first.
3. **Fit smooth curves.** [CurveModel](../nmr_tracks/curves.py#L41) gives each peak separate cubic B-spline coefficients for ¹H, ¹⁵N and height. The temporal prediction initializes these coefficients when available. Otherwise, positional corrections start at zero.
4. **Compare the reconstructed spectrum with the measurement.** The [Gauss–Newton update](../nmr_tracks/curves.py#L183) adjusts one peak at a time while subtracting the other peaks. Penalties limit large departures and abrupt changes of slope. The detector then checks the remaining signal for overlooked peaks.

For either nucleus, let $q_j$ be its fitted position at increment $j$ and $g_j$ the common temperature fraction. The [position model](../nmr_tracks/curves.py#L140) is

$$
q_j = (1-g_j)q_{\mathrm{start}}^{(0)} + g_j q_{\mathrm{hot}}^{(0)}
      + \sum_{k=1}^{K} c_k B_k(u_j).
$$

The first two terms describe the coarse path. The sum lets each nucleus depart from it, including at the endpoints. The spline coordinate $u_j$ advances with acquisition order and cumulative absolute temperature change. This gives rapid temperature changes more resolution and allows heating and cooling to follow different paths. Height uses a separate nonnegative spline in acquisition order.

| Complex increments | Position coefficients per nucleus | Height coefficients per peak |
|---:|---:|---:|
| 64 | 10 | 14 |
| 128 | 17 | 24 |

## How much does the temporal CNN add?

On the [96 simulated scans with curved trajectories](../learning/temporal/summary.csv), a whole-path hit required a single matched peak to stay within 0.020 ppm in ¹H and 0.150 ppm in ¹⁵N at every increment. F1 accounts for both missed peaks and extra detections.

| Mode in the [estimator](../nmr_tracks/estimator.py#L361) | Peak detection | Temporal CNN | Spline fit | Whole-path F1 |
|---|---|---|---|---:|
| <code>physics_flexible</code> | Analytical | No | Yes | Not evaluated in this benchmark |
| <code>neural_refined</code> | CNN | No | No | 0.498 |
| <code>neural_flexible</code> | CNN | No | Yes | 0.830 |
| <code>temporal</code> | CNN | Yes | No | 0.845 |
| <code>temporal_refined</code> | CNN | Yes | Yes | **0.854** |

With CNN detection and spline fitting, adding the temporal network raised whole-path F1 from 0.830 to 0.854. On the [experimental comparison](../learning/temporal/transfer_groups.csv), the corresponding intermediate reference matches rose from 1,766 to 1,768 out of 1,913. Stable reference lists provide checks at selected temperatures. They cannot establish the exact shape of every experimental path.

The earliest ¹⁵N positions warrant particular caution. At zero indirect evolution delay, the phase contains no information about that increment’s nitrogen frequency. The fit relies on neighbouring observations, smoothness and the learned estimate, when available.

## Where to inspect the results

| Saved results | Acquisitions including controls | Method |
|---|---:|---|
| [GB3 and PDZ endpoint baseline](../learning/refined/index.html) | 29 | <code>neural_refined</code> |
| [GB3 and PDZ curved trajectories](../learning/paths/index.html) | 29 | <code>temporal_refined</code> |
| [GB1 curved trajectories](../learning/gb1/index.html) | 11 | <code>temporal_refined</code> |

In the curved-trajectory viewers, compare the dotted straight path, the dashed temporal CNN prediction and the solid fitted curve. The [GB3 and PDZ table](../learning/paths/trajectories.csv.gz) and [GB1 table](../learning/gb1/trajectories.csv.gz) retain both the network predictions and the final coordinates at each increment. The [trajectory guide](../TRAJECTORIES.md#run-a-fit) gives the commands for reproducing each fit.
