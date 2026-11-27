# PMUT prediction figures 5-9

These figures use predictions from the corrected `results/predictions/regime_cache.csv`.
No models were trained. No curves were smoothed, offset, clipped, or resampled.
The existing manuscript figures 1-4 were not recreated.

## Files

- `figures/`: each new figure in 300 dpi PNG, vector PDF and editable-text SVG.
- `PMUT_Prediction_Figures_5_to_9.pdf`: five-page vector PDF containing Figures 5-9.
- `single_panels/`: 22 individual panels on exact 11.2 × 6.7 inch canvases, each in PNG, PDF and SVG.
- `paired_panels/`: 10 stacked comparisons on exact 11.2 × 8.2 inch canvases, with equal-height panels, shared x-axes and hspace=0.16.
- `PMUT_Source_Panels_and_Paired_Comparisons.pdf`: all 22 individual panels followed by the 10 paired comparisons.
- `source/shared_style.json`: exact shared Matplotlib settings.
- `data/render_audit.json`: canvas sizes, export resolution and data-preservation checks.
- `data/prediction_data.json`: data selected from the corrected regime cache and computed model metrics.
- `data/metrics.csv`: all available model scores, plus last-measured baselines where the preceding spectrum is available.
- `data/training_and_roi.csv`: exact splits and stored ROI boundaries.
- `data/figure_manifest.json`: provenance and panel definitions.
- `source/make_figures.py`: reproducible plotting code. Requires numpy, matplotlib, pypdf and pillow. From this folder run `python source/make_figures.py`.

## Requested shared formatting

DejaVu Sans is used throughout. Default text and legends are 12 pt bold black; axis labels are 16 pt bold with 11 pt padding; ticks are 14 pt bold; titles are 17 pt medium. Model and measurement curves are 2.8 pt with rounded solid-line caps. Left and bottom spines are black, 1.1 pt; top and right spines are hidden. Major ticks point outward (5 pt length, 1 pt width); minor ticks point outward (2.5 pt length, 0.6 pt width).

Standard quantitative plots use a solid major grid on both axes, behind the data: #DDE2E6, 0.65 pt, opacity 0.8. Heatmaps use white cell boundaries and no quantitative grid. Figure, axes and export backgrounds are white. PNGs are 300 dpi; PDF and SVG retain vector linework. SVG text remains editable text (svg.fonttype=none). Path simplification is disabled. Original model selections, training lists, ROI bands and styling are preserved; plotted values and MAE annotations come from the corrected saved predictions. No averaging, smoothing or interpolation is introduced.

Legends sit above the plotting areas. Single panels use the requested 11.2 × 6.7 inch source canvas. Two-panel alternatives use the requested 11.2 × 8.2 inch source canvas, equal-height axes and hspace=0.16. Assembled four- and six-panel figures use larger canvases to accommodate the same font sizes. The original figure and panel numbering is retained, including in the alternative layouts. The supplied point sizes are source sizes; scaling a complete figure in a manuscript scales its text and strokes as well. Use the individual or paired masters when arranging the final journal layout, and check the chosen journal's final export requirements.

## Interpretation and outstanding checks

All model scores are calculated from the saved regime-aware prediction arrays, selected using the original recorded training lists. Fig. 5 compares changing prediction tasks, not a fixed-target learning curve. The frequency grid is approximately logarithmic, not uniformly spaced in MHz. Full-spectrum scores retain the export's per-sample weighting.

The lightly shaded regions are the exact per-target ROI intervals stored in the cache. The display zoom (0.38-0.56 MHz) is intentionally wider than those scoring intervals. These intervals differ from the manuscript's stated fixed bands. The stored N=2 interval (0.14439-0.99799 MHz) is unusually broad and needs verification before submission; it is retained as recorded and is not described as a validated half-power bandwidth.

Main-model metrics, residuals and baseline scores are computed from the rounded arrays in the saved cache. The data values are interpreted as volts following the manuscript. Experimental variability bands and prediction confidence intervals were not available and were not invented.

The last-measured baseline copies the measured spectrum at the largest N in the training set, without fitting. For Fig. 9 this is N=12 for target N=13, and N=15 for target N=16. Its scores establish how much the learned models improve upon local spectral persistence.

Figure 10 is a separate metric comparison. The pipeline cache also contains hybrid predictions, but those are not added to Figures 5-9. Direct SDOF/MDOF/BVD fits are not mixed into the held-out prediction comparisons.

## Suggested captions

**Figure 5.** Mean absolute error across held-out array configurations for (a,c) vector and (b,d) pointwise formulations, evaluated over (a,b) the full 0.1-2.5 MHz spectrum and (c,d) the configuration-specific ROI stored in the prediction export. A common logarithmic colour scale is used. The lower tick-label row gives the number of training configurations, and dashed outlines identify the N=3 and N=12 boundary-transfer tasks. The unusually broad stored N=2 ROI requires verification.

**Figure 6.** Full-spectrum predictions under sparse training data: (a,b) training on N=1 to predict N=2, and (c,d) training on N=1,2 to predict N=3. Vector and pointwise formulations are compared with the measured response, using matching vertical limits within each target row.

**Figure 7.** Pointwise within-regime predictions for (a,b) N=5 trained on N=3,4 and (c,d) N=11 trained on N=3-10. Full-spectrum and resonance-region views compare RF, GB and MDOF-PINN with measurements. Shading indicates the stored ROI used for evaluation; the resonance display window is wider than the scoring ROI. Panel footers report the stored full-spectrum or ROI MAE.

**Figure 8.** Pointwise prediction of N=12 from training configurations N=3-11: (a) full-spectrum response, (b) resonance-region detail, (c) signed prediction-minus-measurement residuals, and (d) full-spectrum and ROI MAE across all five available predictive models. Shaded bands indicate the stored ROI, 0.41947-0.50567 MHz. Single-mode PINN is included in the metric comparison, while spectral panels compare RF, GB, MLP and MDOF-PINN.

**Figure 9.** Pointwise prediction in the saturation regime for (a-c) N=13 trained on N=12 and (d-f) N=16 trained on N=12-15. Full-spectrum, resonance-region and residual views compare RF, GB and MDOF-PINN with a last-measured-spectrum baseline. The baseline uses the measured N=12 and N=15 spectra for targets N=13 and N=16, respectively. Shading identifies the stored evaluation ROI. Closely agreeing curves can overlap.
