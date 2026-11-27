# Figure 10: hybrid-model metric comparison

This metric-based figure compares the saved regime-aware pipeline predictions for RF, MDOF-PINN and RF-MDOF-PINN, using the Pointwise formulation for targets N=11, 12 and 16. The original engineer-supplied `Final_Metric.csv` is retained as historical source material, but is not used to render the updated panels.

No models were trained to update this figure. Metrics are recalculated from the rounded prediction arrays in `results/predictions/regime_cache.csv`; the RF entries use the corrected training-only target-scaling outputs. MAE is shown in mV and R² is computed over the full spectrum or stored ROI.

The four panels show (a) full-spectrum MAE, (b) ROI MAE, (c) full-spectrum R² and (d) ROI R². MAE is plotted on logarithmic axes, R² on matched linear axes. Labels use 0.001 mV precision for MAE and four decimal places for R². Markers are offset only to distinguish models at the same held-out target and are not joined across distinct tasks. No repeated-run uncertainty is available.

## Files and formatting

- figures/: assembled Figure 10 in 300 dpi PNG, vector PDF and editable-text SVG.
- single_panels/: four source panels, each exactly 11.2 x 6.7 inches.
- paired_panels/: MAE and R² alternatives, each exactly 11.2 x 8.2 inches, equal-height panels, shared x-axis, hspace=0.16.
- data/Final_Metric.csv: unchanged historical copy of the engineer's input; not used for this updated export.
- data/Fig10_Selected_Metrics.csv: the nine displayed model/target records, computed from the saved regime cache.
- data/Hybrid_MAE_Comparisons.csv: explicit relative-MAE comparisons. Positive reduction means the hybrid improves the named baseline; negative reduction means deterioration.
- source/make_figure10.py and source/shared_style.json: reproducible source and the shared formatting used for Figures 5-9.

DejaVu Sans is used throughout: default text and legends 12 pt bold black, axes 16 pt bold with 11 pt label padding, ticks 14 pt bold, and titles 17 pt medium. Spines, ticks, grid, white backgrounds, disabled path simplification and editable SVG text match the requested style. The assembled four-panel figure uses a larger 16.8 x 11.8 inch canvas. Point markers show the metrics without implying a continuous trajectory or reconstructing unavailable prediction curves. Scaling a whole figure in the manuscript also scales its fonts and markers; retain the source masters and check the final journal export requirements.

To regenerate, run `python source/make_figure10.py` from this folder. Requirements: numpy, matplotlib, pillow and pypdf. The script reads the saved regime cache in the repository and does not train models.

## Suggested caption

Figure 10. Pointwise prediction performance of RF, MDOF-PINN and the RF-MDOF-PINN hybrid for N=11, 12 and 16, trained on N=3-10, 3-11 and 12-15, respectively. Panels show full-spectrum and ROI MAE on logarithmic axes (a,b) and the corresponding R² scores (c,d); horizontal marker offsets distinguish models evaluated at the same target configuration.
