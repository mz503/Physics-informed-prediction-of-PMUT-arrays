#!/usr/bin/env python3
"""Build a metric-based Figure 10 from the engineer's reported scores.

This file does not reconstruct unavailable hybrid spectra or residuals.
Run: python source/make_figure10.py
Dependencies: numpy, matplotlib, pillow, pypdf.
"""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [11, 12, 16]
MODELS = ["RF", "MDOF-PINN", "RF-MDOF-PINN"]
COLORS = {"RF": "#0072B2", "MDOF-PINN": "#009E73", "RF-MDOF-PINN": "#B35C00"}
MARKERS = {"RF": "o", "MDOF-PINN": "s", "RF-MDOF-PINN": "D"}
OFFSETS = {"RF": -.24, "MDOF-PINN": 0, "RF-MDOF-PINN": .24}
PANELS = [
    ("a", "Full_MAE", "Full-spectrum MAE"),
    ("b", "ROI_MAE", "ROI MAE"),
    ("c", "Full_R2", "Full-spectrum R²"),
    ("d", "ROI_R2", "ROI R²"),
]
STEM = "Fig_10_Hybrid_Model_Metric_Comparison"
AUDIT = []


def load_data(cache_path):
    context = json.loads((ROOT / "data" / "training_context.json").read_text())
    selected = {}
    with cache_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            n = int(row["target_pmut"])
            if n not in TARGETS or row["approach"] != "Pointwise" or row["model"] not in MODELS:
                continue
            if json.loads(row["train_pmuts"]) != context[str(n)]["train"]:
                continue
            selected.setdefault((n, row["model"]), []).append(row)

    keyed = {}
    for n in TARGETS:
        expected_freqs = None
        expected_actual = None
        expected_roi = None
        for m in MODELS:
            rows = selected[(n, m)]
            rows.sort(key=lambda row: float(row["frequency_mhz"]))
            assert len(rows) == 1000
            freqs = np.asarray([float(row["frequency_mhz"]) for row in rows])
            actual = np.asarray([float(row["actual"]) for row in rows])
            predicted = np.asarray([float(row["predicted"]) for row in rows])
            roi = (float(rows[0]["fwhm_lo"]), float(rows[0]["fwhm_hi"]))
            assert len(np.unique(freqs)) == 1000
            assert all((float(row["fwhm_lo"]), float(row["fwhm_hi"])) == roi for row in rows)
            if expected_freqs is None:
                expected_freqs, expected_actual, expected_roi = freqs, actual, roi
            else:
                assert np.array_equal(freqs, expected_freqs)
                assert np.array_equal(actual, expected_actual)
                assert roi == expected_roi
            train = context[str(n)]["train"]
            assert n not in train
            if m == "RF":
                assert all(row["target_scaling"] == "training_pmuts_only_v1" for row in rows)
            roi_mask = (freqs >= roi[0]) & (freqs <= roi[1])
            error = predicted - actual
            keyed[n, "Pointwise", m] = {
                "Full_MAE": float(np.mean(np.abs(error))),
                "ROI_MAE": float(np.mean(np.abs(error[roi_mask]))),
                "Full_R2": float(1 - np.sum(error ** 2) / np.sum((actual - np.mean(actual)) ** 2)),
                "ROI_R2": float(1 - np.sum(error[roi_mask] ** 2) /
                                np.sum((actual[roi_mask] - np.mean(actual[roi_mask])) ** 2)),
                "N_train": len(train),
            }
        assert expected_roi == (context[str(n)]["fwhm_lo"], context[str(n)]["fwhm_hi"])
    assert len(keyed) == len(TARGETS) * len(MODELS)
    return keyed, context


def legend(fig):
    handles = [Line2D([], [], linestyle="none", marker=MARKERS[m],
                      color=COLORS[m], markerfacecolor="white" if m == "RF" else COLORS[m],
                      markeredgewidth=2 if m == "RF" else 1.1, markersize=8,
                      linewidth=2.8, label=m) for m in MODELS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .994),
               ncol=3, frameon=False, columnspacing=2.6, handletextpad=.5,
               prop={"family": "DejaVu Sans", "size": 12, "weight": "bold"})


def draw_panel(ax, keyed, context, panel, compact=False):
    letter, key, title = panel
    mae = key.endswith("MAE")
    ax.set_title(f"({letter})  {title}", loc="left", pad=6 if compact else 12)
    ax.set_xlabel("Held-out target configuration")
    ax.set_ylabel("MAE (mV)" if mae else "R²")
    labels = []
    for n in TARGETS:
        train = context[str(n)]["train"]
        labels.append(f"N = {n}\nTrain: {train[0]}-{train[-1]}")
    ax.set_xticks(range(3), labels)
    ax.set_xlim(-.6, 2.6)
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    if mae:
        ax.set_yscale("log")
        ax.set_ylim(.02, 12)
        ax.set_yticks([.1, 1, 10], ["0.1", "1", "10"])
        ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=range(2, 10)))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    else:
        ax.set_ylim(-.65, 1.18)
        ax.set_yticks([-.5, 0, .5, 1], ["−0.5", "0", "0.5", "1.0"])
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
        ax.axhline(0, color="black", linewidth=1.1, zorder=2)
        ax.axhline(1, color="black", linewidth=1.1, linestyle=(0, (4, 3)), zorder=2)
    for model in MODELS:
        y = np.array([float(keyed[n, "Pointwise", model][key]) for n in TARGETS])
        if mae:
            y = y * 1000
        x = np.arange(3) + OFFSETS[model]
        line, = ax.plot(x, y, linestyle="none", linewidth=2.8,
                       marker=MARKERS[model], markersize=8, color=COLORS[model],
                       markeredgewidth=2 if model == "RF" else 1.1,
                       markerfacecolor="white" if model == "RF" else COLORS[model],
                       solid_capstyle="round", zorder=4)
        assert np.array_equal(line.get_ydata(), y)
        assert not line.get_path().should_simplify
        for n, xx, yy in zip(TARGETS, x, y):
            dy = -10 if model == "MDOF-PINN" else 8
            if mae and n == 11 and model == "MDOF-PINN": dy = 14
            if key == "ROI_R2" and n == 12:
                if model == "MDOF-PINN": dy = 8
                if model == "RF-MDOF-PINN": dy = -10
            value = f"{yy:.3f}" if mae else f"{yy:.4f}"
            ax.annotate(value, (xx, yy), xytext=(0, dy), textcoords="offset points",
                        ha="center", va="bottom" if dy > 0 else "top", zorder=5,
                        bbox={"facecolor":"white", "edgecolor":"none", "pad":.6})


def save_set(fig, directory, stem, kind):
    directory.mkdir(exist_ok=True)
    fig.canvas.draw()
    w, h = fig.get_size_inches()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    assert bbox.x0 >= 0 and bbox.y0 >= 0 and bbox.x1 <= w and bbox.y1 <= h, (stem, bbox.extents)
    for ax in fig.axes:
        assert ax.xaxis.label.get_fontsize() == ax.yaxis.label.get_fontsize() == 16
        assert ax.xaxis.labelpad == ax.yaxis.labelpad == 11
        assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            assert t.get_fontsize() == 14 and t.get_fontweight() == "bold"
    with tempfile.TemporaryDirectory(prefix="pmut_fig10_") as td:
        for ext in ["png", "pdf", "svg"]:
            tmp = Path(td) / (stem + "." + ext)
            kwargs = {"dpi": 300}
            if ext == "pdf":
                kwargs["metadata"] = {"Title": stem.replace("_", " "),
                                      "Subject": "Reported PMUT metrics; original scores unchanged; no reconstructed spectra"}
            fig.savefig(tmp, **kwargs)
            assert tmp.stat().st_size > 0
            if ext == "png":
                with Image.open(tmp) as im:
                    assert im.size == (round(w * 300), round(h * 300))
                    im.verify()
            if ext == "pdf": assert len(PdfReader(tmp).pages) == 1
            shutil.copyfile(tmp, directory / tmp.name)
    AUDIT.append({"file": str((directory / stem).relative_to(ROOT)),
                  "kind": kind, "canvas_inches": [float(w), float(h)], "dpi": 300})
    plt.close(fig)


def supporting_data(keyed, context, cache_path):
    fields = ["target_N", "training_N", "formulation", "model", "Full_MAE_mV", "ROI_MAE_mV", "Full_R2", "ROI_R2"]
    with (ROOT / "data" / "Fig10_Selected_Metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f); writer.writerow(fields)
        for n in TARGETS:
            for m in MODELS:
                r = keyed[n, "Pointwise", m]
                writer.writerow([n, ";".join(map(str, context[str(n)]["train"])), "Pointwise", m,
                                 f"{1000 * float(r['Full_MAE']):.3f}", f"{1000 * float(r['ROI_MAE']):.3f}",
                                 r["Full_R2"], r["ROI_R2"]])
    with (ROOT / "data" / "Hybrid_MAE_Comparisons.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target_N", "region", "baseline", "baseline_MAE_mV", "hybrid_MAE_mV", "MAE_reduction_percent"])
        for n in TARGETS:
            for region in ["Full", "ROI"]:
                hybrid = float(keyed[n, "Pointwise", "RF-MDOF-PINN"][region + "_MAE"])
                for baseline in ["RF", "MDOF-PINN"]:
                    value = float(keyed[n, "Pointwise", baseline][region + "_MAE"])
                    writer.writerow([n, region, baseline, value * 1000, hybrid * 1000,
                                     100 * (value - hybrid) / value])
    manifest = {
        "figure": "10: metric-based alternative to the planned spectral comparison",
        "source": "results/predictions/regime_cache.csv",
        "source_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        "targets": TARGETS, "models": MODELS, "formulation": "Pointwise",
        "MAE_units": "Source V, displayed mV; same convention as Figures 5-9",
        "training_context_source": "Selected task training lists and ROI boundaries verified against the regime cache",
        "processing": "Metrics computed from saved, rounded frequency-resolved arrays; MAE multiplied by 1000 for mV. No training or spectral reconstruction.",
        "horizontal_offsets": "Categorical offsets identify models at the same target; they do not represent distinct N values.",
        "figure_scope": "Metric comparison retained from the supplied design; frequency-resolved predictions are not plotted here.",
        "uncertainty": "No repeated-run metrics, confidence intervals or uncertainty bars provided",
        "figures": AUDIT,
    }
    (ROOT / "data" / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


README = """# Figure 10: hybrid-model metric comparison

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
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path,
                        default=ROOT.parents[1] / "results" / "predictions" / "regime_cache.csv")
    args = parser.parse_args()
    cache_path = args.cache.resolve()
    style = json.loads((ROOT / "source" / "shared_style.json").read_text())
    plt.rcParams.update(style)
    keyed, context = load_data(cache_path)
    fig, axs = plt.subplots(2, 2, figsize=(16.8, 11.8))
    fig.subplots_adjust(left=.08, right=.98, top=.86, bottom=.15, wspace=.32, hspace=.62)
    for ax, panel in zip(axs.flat, PANELS): draw_panel(ax, keyed, context, panel)
    legend(fig)
    fig.text(.53, .025, "Pointwise formulation. Markers compare models within each target; training configurations are listed below N.", ha="center")
    save_set(fig, ROOT / "figures", STEM, "assembled four-panel figure")
    for panel in PANELS:
        fig, ax = plt.subplots(figsize=(11.2, 6.7))
        fig.subplots_adjust(left=.13, right=.975, top=.82, bottom=.22)
        draw_panel(ax, keyed, context, panel); legend(fig)
        save_set(fig, ROOT / "single_panels", f"Fig_10{panel[0]}_{panel[1]}", "single panel")
    for name, panels in [("MAE", PANELS[:2]), ("R2", PANELS[2:])]:
        fig, axs = plt.subplots(2, 1, figsize=(11.2, 8.2), sharex=True)
        fig.subplots_adjust(left=.13, right=.975, top=.86, bottom=.16, hspace=.16)
        for ax, panel in zip(axs, panels): draw_panel(ax, keyed, context, panel, compact=True)
        axs[0].set_xlabel(""); legend(fig)
        save_set(fig, ROOT / "paired_panels", f"Fig_10_Paired_{name}", "two equal-height panels")
    supporting_data(keyed, context, cache_path)
    (ROOT / "README.md").write_text(README)
    print("Figure 10, four single panels and two paired layouts complete.", flush=True)


if __name__ == "__main__": main()
