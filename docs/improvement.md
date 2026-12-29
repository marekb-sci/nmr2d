# Can we improve experimental HSQC tracking after retraining?

## Experiment plan

This follow-up to the [first calibrated training comparison](retraining.md) began on 29 December 2026 at 20:30 UTC. The working window ends on 30 December at 08:30 UTC. The primary baseline is the previous detector and temporal network with the full curved fit, variable heights and a final score strictly above 0.5. The second baseline uses the two `hsqc-v1` checkpoints with exactly the same fit. Keep both sets of weights available throughout.

Three results motivate separate experiments.

1. With simulated observation gaps, the calibrated pair lost nearly all its advantage on whole paths. On the two measured fast PDZ ramps, five-fold signal reconstruction lost 3.46 and 6.08 percentage points. First vary just `training.gap_probability` from 0.10 to 1/3 and 2/3. These settings correspond to 1.50%, 5.01% and 10.03% of rows missing on average. Keep the 8,000 detector updates, architecture, seed 15021 and previous temporal network fixed. Changing the pattern of missingness is a separate experiment.
2. On the independent mixtures with strongly curved paths the previous temporal network performed better. Test whether including a wider range of motions and amplitudes in training, or combining predictions, retains the advantages of both models. Check the behavior of each network separately.
3. The previous detector and the calibrated detector both discarded some fitted signal at the final score cutoff. Compare this decision separately from the training changes. Check whether a gain in reconstruction comes at the expense of spurious tracks, assignment errors or path precision. Investigate fit errors that remain after improving detection.

## How to compare the experiments

- Use the existing [internal split](simulation.md). Develop on 13 changing scans and eight controls. Set aside the other 11 changing scans and eight controls for comparison after choosing candidates. Earlier studies used these acquisitions, which share proteins and reference lists. They cannot establish generalization to new samples.
- Keep the FT1 input, carrier conventions, initial naming, reference lists, tolerances and target definitions from [the original evaluation](evaluation.md#design). Use only observed signal in each refit. Assign names from the starting list **after** fitting. Read target coordinates only for evaluation. Count unassigned eligible labels as misses.
- Compare the two changing-temperature recalls separately and give both equal weight when summarizing position recovery. Check displacement MAE and Pearson correlation for each nucleus on shared assignments. Report controls separately. A method that improves a count by degrading the shifts needs explicit qualification.
- For reconstruction compare the fraction of withheld complex energy explained on five disjoint groups of quadrature pairs, with full refitting. Report the median of paired differences across scans and check individual losses. Use the same masks for every model. Report false detections using simulations with complete truth. An unlisted experimental track may be real.
- Favor improvements that also hold on repeated training seeds and across scan types. Compare shortlisted methods on fresh complete and gapped simulated spectra and the separate Voigt stress test. Record any trade-offs and leave the established defaults intact during development. A recommendation for replacement requires corroboration on the internal checks. Separate a training effect from changes to the predictor, including the score cutoff.

Training uses one T4 at a time through the Colab CLI. Only synthetic training code and settings are sent to Colab. Local CPU jobs do the measurement comparisons. All checkpoints, source archives, metrics and logs for this study are under `runs/improvement/` in the working copy.
