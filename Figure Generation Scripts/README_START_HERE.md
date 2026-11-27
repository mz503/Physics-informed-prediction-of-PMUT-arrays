# PMUT Figures 5–10

This package began with the original figure sources supplied on 17 October 2026. Figures 5–10 and their numerical annotations have since been regenerated from the saved regime-aware outputs in `results/predictions/regime_cache.csv`. No models were trained.

The original panel selections, training-task definitions, ROI bands and visual formatting were retained. Figure 10 keeps its metric-comparison layout and now uses scores recalculated from the saved pipeline arrays; the supplied `Final_Metric.csv` remains included as historical source material.

## Main figures

Open the `figures/` subfolder inside each package. All six figures are provided as 300 dpi PNG, vector PDF and editable-text SVG.

5. Overall prediction performance
6. Sparse-data prediction and the first transition
7. Within-regime prediction
8. The second regime transition (N=12)
9. Saturation and the persistence baseline
10. RF, MDOF-PINN and hybrid metric comparison

## Reproducibility

- Figures 5–9: run `python source/make_figures.py --pipeline-cache <path-to-regime_cache.csv>` from `PMUT_Prediction_Figures/`.
- Figure 10: run `python source/make_figure10.py --cache <path-to-regime_cache.csv>` from `PMUT_Figure_10/`.
- Both plotting scripts export PNG, PDF and editable SVG versions and supporting data. Neither script trains models.

Original single-panel and paired-panel alternatives, formatting settings, captions and README guidance are retained alongside the refreshed figures. Existing manuscript Figures 1–4 were not recreated.
