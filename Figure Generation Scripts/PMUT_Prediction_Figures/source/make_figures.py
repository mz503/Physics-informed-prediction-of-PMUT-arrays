#!/usr/bin/env python3
"""Reproduce PMUT Figures 5-9 with the requested shared formatting.

Run from the extracted package: python source/make_figures.py
Requirements: numpy, matplotlib, pypdf, pillow.
No training, smoothing, averaging, resampling, or prediction changes occur.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from pypdf import PdfReader, PdfWriter
from PIL import Image

MODELS = ["RF", "GB", "MLP", "PINN", "MDOF-PINN"]
COLORS = {
    "Measured": "#171717", "RF": "#0072B2", "GB": "#D55E00",
    "MLP": "#CC79A7", "PINN": "#7851A9", "MDOF-PINN": "#009E73",
    "Last measured": "#62676D",
}
LABELS = {"PINN": "Single-mode PINN"}
STYLES = {
    "Measured": "-", "RF": "-", "GB": (0, (4, 2)),
    "MLP": (0, (2, 1.5)), "PINN": (0, (5, 1.5, 1, 1.5)),
    "MDOF-PINN": "-", "Last measured": (0, (6, 2, 1, 2)),
}
STEMS = {
    5: "Fig_05_Overall_Prediction_Performance",
    6: "Fig_06_Sparse_Data_and_First_Transition",
    7: "Fig_07_Within_Regime_Prediction",
    8: "Fig_08_Second_Regime_Transition",
    9: "Fig_09_Saturation_and_Persistence_Baseline",
}
ZOOM = (0.38, 0.56)
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 12, "font.weight": "bold",
    "text.color": "black", "mathtext.fontset": "dejavusans",
    "axes.labelsize": 16, "axes.labelweight": "bold", "axes.labelcolor": "black",
    "axes.labelpad": 11, "axes.titlesize": 17, "axes.titleweight": "medium",
    "axes.titlecolor": "black", "axes.titlepad": 10,
    "xtick.labelsize": 14, "ytick.labelsize": 14,
    "xtick.color": "black", "ytick.color": "black",
    "legend.fontsize": 12, "legend.frameon": False, "legend.labelcolor": "black",
    "lines.linewidth": 2.8, "lines.solid_capstyle": "round",
    "axes.linewidth": 1.1, "axes.edgecolor": "black",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 5, "ytick.major.size": 5,
    "xtick.major.width": 1, "ytick.major.width": 1,
    "xtick.minor.size": 2.5, "ytick.minor.size": 2.5,
    "xtick.minor.width": .6, "ytick.minor.width": .6,
    "axes.axisbelow": True, "axes.grid": True,
    "axes.grid.axis": "both", "axes.grid.which": "major",
    "grid.color": "#DDE2E6", "grid.linewidth": .65, "grid.alpha": .8,
    "grid.linestyle": "-", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "savefig.edgecolor": "white", "savefig.transparent": False,
    "figure.figsize": [11.2, 6.7], "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "path.simplify": False, "agg.path.chunksize": 0,
    "axes.unicode_minus": True,
}
AUDIT = []


def label(model):
    return LABELS.get(model, model)


def configure():
    plt.rcParams.update(STYLE)


def base_axes(ax, *, residual=False, zoom=False):
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Residual (mV)" if residual else "Amplitude (V)")
    ax.set_xlim(ZOOM if zoom else (.1, 2.5))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5, min_n_ticks=4))
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))
    if zoom:
        ax.set_xticks([.40, .45, .50, .55])
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    else:
        ax.set_xticks([.1, .5, 1., 1.5, 2., 2.5])
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    if residual:
        ax.axhline(0, color="black", lw=1.1, zorder=2)


def curve(ax, f, y, model):
    kw = dict(color=COLORS[model], linestyle=STYLES[model], linewidth=2.8,
              solid_capstyle="round", label=label(model),
              zorder=3 if model == "Measured" else 4)
    if model == "RF":
        kw.update(marker="o", markersize=3.8, markevery=51,
                  markerfacecolor="white", markeredgewidth=.9)
    if model == "Last measured":
        kw["zorder"] = 5
    line, = ax.plot(f, y, **kw)
    assert np.array_equal(line.get_xdata(), f)
    assert np.array_equal(line.get_ydata(), y)
    assert line.get_linewidth() == 2.8
    assert not line.get_path().should_simplify


def legend_handles(models, measured=True):
    ordered = (["Measured"] if measured else []) + models
    handles = []
    for m in ordered:
        h = Line2D([0], [0], color=COLORS[m], linestyle=STYLES[m],
                   linewidth=2.8, solid_capstyle="round", label=label(m))
        if m == "RF":
            h.set_marker("o"); h.set_markersize(4)
            h.set_markerfacecolor("white"); h.set_markeredgewidth(.9)
        handles.append(h)
    return handles


def shared_legend(fig, models, *, measured=True, y=.992):
    handles = legend_handles(models, measured)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, y),
               ncol=len(handles), frameon=False, handlelength=2.8,
               columnspacing=1.6, handletextpad=.65,
               prop={"family": "DejaVu Sans", "size": 12, "weight": "bold"})


def roi_band(ax, d):
    ax.axvspan(d["fwhm_lo"], d["fwhm_hi"], color="#56738B", alpha=.085,
               lw=0, zorder=0)


def train_label(d):
    t = d["train"]
    if len(t) <= 3:
        return "{" + ", ".join(map(str, t)) + "}"
    return "{" + str(t[0]) + ", …, " + str(t[-1]) + "}"


def get_pred(D, n, ap, model):
    d = D[str(n)]
    if model == "Last measured":
        previous = D[str(max(d["train"]))]
        assert np.array_equal(previous["freqs"], d["freqs"])
        return np.asarray(previous["actual"])
    return np.asarray(d[ap][model]["pred"])


def spectra(ax, D, n, ap, models, *, zoom=False, shade=True, residual=False):
    d = D[str(n)]
    f, actual = np.asarray(d["freqs"]), np.asarray(d["actual"])
    base_axes(ax, residual=residual, zoom=zoom)
    if shade:
        roi_band(ax, d)
    if not residual:
        curve(ax, f, actual, "Measured")
    ys = [] if residual else [actual]
    for model in models:
        p = get_pred(D, n, ap, model)
        y = (p - actual) * 1000 if residual else p
        ys.append(y)
        curve(ax, f, y, model)
    mask = (f >= ZOOM[0]) & (f <= ZOOM[1]) if zoom else np.ones(len(f), dtype=bool)
    lo, hi = min(np.min(y[mask]) for y in ys), max(np.max(y[mask]) for y in ys)
    if residual:
        lo, hi = min(lo, 0), max(hi, 0)
    pad = (hi - lo) * .10
    ax.set_ylim(lo - pad, hi + pad)


def panel_specs():
    specs = {}
    specs[5] = [dict(kind="heatmap", ap=ap, region=reg, letter=letter)
                for ap, reg, letter in [("Vector", "Full", "a"),
                                       ("Pointwise", "Full", "b"),
                                       ("Vector", "ROI", "c"),
                                       ("Pointwise", "ROI", "d")]]
    specs[6] = [dict(kind="spectrum", n=n, ap=ap, desc=ap, letter="abcd"[i],
                     models=["RF", "MLP", "PINN", "MDOF-PINN"], shade=False)
                for i, (n, ap) in enumerate([(2,"Vector"),(2,"Pointwise"),
                                             (3,"Vector"),(3,"Pointwise")])]
    specs[7] = [dict(kind="spectrum", n=n, ap="Pointwise", zoom=zoom,
                     desc="Resonance zoom" if zoom else "Full spectrum",
                     letter="abcd"[i], models=["RF","GB","MDOF-PINN"],
                     metric="ROI" if zoom else "Full")
                for i, (n, zoom) in enumerate([(5,False),(5,True),(11,False),(11,True)])]
    specs[8] = [dict(kind="spectrum", n=12, ap="Pointwise", zoom=zoom,
                     residual=residual, desc=desc, letter="abc"[i],
                     models=["RF","GB","MLP","MDOF-PINN"])
                for i, (zoom, residual, desc) in enumerate([
                    (False,False,"Full spectrum"),(True,False,"Resonance zoom"),
                    (False,True,"Signed residual")])]
    specs[8].append(dict(kind="bar", n=12, letter="d"))
    specs[9] = [dict(kind="spectrum", n=n, ap="Pointwise", zoom=col==1,
                     residual=col==2, desc=["Full spectrum","Resonance zoom","Residual"][col],
                     letter="abcdef"[row*3+col], models=["RF","GB","MDOF-PINN","Last measured"],
                     annotation=col==0)
                for row,n in enumerate([13,16]) for col in range(3)]
    return specs


def add_metric_footer(ax, d, ap, models, region):
    key = "mae_full" if region == "Full" else "mae_roi"
    heading = "Full-spectrum" if region == "Full" else "Stored-ROI"
    values = "   •   ".join(f"{m} {1000*d[ap][m][key]:.3f}" for m in models)
    ax.text(.5, -.31, f"{heading} MAE (mV)\n{values}", transform=ax.transAxes,
            ha="center", va="top", linespacing=1.45)


def draw_panel(ax, D, s, *, compact_title=False, footer=True):
    letter = s["letter"]
    if s["kind"] == "heatmap":
        ns = list(range(2,17)); ap=s["ap"]; reg=s["region"]
        key = "mae_full" if reg == "Full" else "mae_roi"
        vals=np.array([[D[str(n)][ap][m][key]*1000 for n in ns] for m in MODELS])
        ax.grid(False)
        mesh=ax.pcolormesh(np.arange(16)-.5, np.arange(6)-.5, vals,
                           cmap="viridis_r", norm=LogNorm(vmin=.03,vmax=600),
                           edgecolors="white", linewidth=.65, shading="flat",
                           rasterized=False)
        ax.set_ylim(4.5,-.5); ax.set_xlim(-.5,14.5)
        ax.set_yticks(range(5), [label(m) for m in MODELS])
        ax.set_xticks(range(15), [f"{n}\n{len(D[str(n)]['train'])}" for n in ns])
        ax.set_xlabel("Target N; training-set size below")
        ax.set_title(f"({letter})  {ap} | " + ("Full spectrum" if reg=="Full" else "Stored ROI"),
                     loc="left",pad=2 if compact_title else 10)
        for n in [3,12]:
            ax.add_patch(Rectangle((ns.index(n)-.5,-.5),1,5,fill=False,
                                   edgecolor="black",linewidth=1.1,
                                   linestyle=(0,(3,2)),clip_on=False,zorder=4))
        return mesh
    d=D[str(s["n"])]
    if s["kind"] == "bar":
        y=np.arange(5); h=.32
        full=np.array([d["Pointwise"][m]["mae_full"]*1000 for m in MODELS])
        roi=np.array([d["Pointwise"][m]["mae_roi"]*1000 for m in MODELS])
        ax.barh(y-h/2,full,height=h,color="#334155",label="Full spectrum",zorder=3)
        ax.barh(y+h/2,roi,height=h,color="#A8B7C7",label="Stored ROI",zorder=3)
        for yy,v in list(zip(y-h/2,full))+list(zip(y+h/2,roi)):
            ax.text(v+.25,yy,f"{v:.2f}",va="center")
        ax.set_yticks(y,[label(m) for m in MODELS])
        ax.set_ylim(4.65,-.65); ax.set_xlim(0,27)
        ax.set_xticks([0,5,10,15,20,25]); ax.set_xlabel("MAE (mV)")
        ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
        ax.set_title("(d)  All predictive models\nPointwise; same training set",loc="left",pad=46)
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1.005),ncol=2,
                  handlelength=1.8,columnspacing=2,prop={"size":12,"weight":"bold"})
        return None
    spectra(ax,D,s["n"],s["ap"],s["models"],zoom=s.get("zoom",False),
            shade=s.get("shade",True),residual=s.get("residual",False))
    if "ylimits" in s: ax.set_ylim(s["ylimits"])
    sep="; " if compact_title else "\n"
    ax.set_title(f"({letter})  N={s['n']} | {s['desc']}{sep}Train: {train_label(d)}",loc="left",pad=6 if compact_title else 10)
    if s.get("annotation"):
        baseline=get_pred(D,s["n"],s["ap"],"Last measured")
        bmae=np.mean(np.abs(baseline-np.asarray(d["actual"])))*1000
        items=["Full MAE (mV)"]
        items.extend(f"{m}: {1000*d[s['ap']][m]['mae_full']:.3f}" for m in ["RF","GB","MDOF-PINN"])
        items.append(f"Last measured: {bmae:.3f}")
        ax.text(.975,.96,"\n".join(items),transform=ax.transAxes,ha="right",va="top",
                linespacing=1.4,bbox=dict(facecolor="white",edgecolor="none",alpha=.95,pad=4))
    if footer and s.get("metric"):
        add_metric_footer(ax,d,s["ap"],s["models"],s["metric"])
    return None


def same_y(axes):
    lo=min(ax.get_ylim()[0] for ax in axes); hi=max(ax.get_ylim()[1] for ax in axes)
    for ax in axes: ax.set_ylim(lo,hi)


def colourbar(fig, mesh, rect):
    cax=fig.add_axes(rect)
    cb=fig.colorbar(mesh,cax=cax,orientation="horizontal",ticks=[.03,.1,1,10,100,600])
    cb.set_ticklabels(["0.03","0.1","1","10","100","600"])
    cb.set_label("MAE (mV), logarithmic colour scale",labelpad=11)
    cb.outline.set_visible(False)
    cb.ax.grid(False)
    cb.ax.xaxis.set_minor_locator(mticker.NullLocator())
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(.5)


def atomic_save(fig, path, **kwargs):
    temp=path.with_name("."+path.stem+".pending"+path.suffix)
    fig.savefig(temp,**kwargs)
    assert temp.stat().st_size>0
    if path.suffix==".png":
        with Image.open(temp) as im: im.verify()
    temp.replace(path)


def save_set(fig, directory, stem, *, kind):
    directory.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    bbox=fig.get_tightbbox(renderer)
    w,h=fig.get_size_inches()
    # A small tolerance accommodates fractional-pixel bounding-box rounding.
    assert bbox.x0>=-.015 and bbox.y0>=-.015 and bbox.x1<=w+.015 and bbox.y1<=h+.015, (stem,tuple(bbox.extents),(w,h))
    for ax in fig.axes:
        for text in ax.get_xticklabels()+ax.get_yticklabels():
            assert text.get_fontsize()==14
            assert text.get_fontweight()=="bold"
        for text in [ax.xaxis.label,ax.yaxis.label]:
            assert text.get_fontsize()==16 and text.get_fontweight()=="bold"
        for edge in ["top","right"]:
            assert not ax.spines[edge].get_visible()
    for ext in ["png","pdf","svg"]:
        kw={"dpi":300}
        if ext=="pdf":
            kw["metadata"]={"Title":stem.replace("_"," "),"Creator":"Matplotlib",
                            "Subject":"PMUT predictions; original arrays unchanged; requested formatting"}
        atomic_save(fig,directory/(stem+"."+ext),**kw)
    AUDIT.append({"file":str(directory.name+"/"+stem),"kind":kind,
                  "canvas_inches":[float(w),float(h)],"raster_dpi":300,
                  "raster_pixels":[round(w*300),round(h*300)],
                  "text_inside_canvas":True,"style_checks":"passed"})
    plt.close(fig)


def composite(D,number,specs,out):
    cols=3 if number==9 else 2
    sizes={5:(16.8,10.8),6:(16.8,11.8),7:(16.8,12.8),8:(16.8,12.4),9:(22.4,12.8)}
    fig,axs=plt.subplots(2,cols,figsize=sizes[number])
    if number==5:
        fig.subplots_adjust(left=.145,right=.98,top=.93,bottom=.30,wspace=.43,hspace=.63)
    else:
        fig.subplots_adjust(left=.08 if number!=9 else .055,right=.98,top=.865,
                            bottom=.17 if number==7 else .13,
                            wspace=.32 if number!=8 else .48,
                            hspace=.78 if number==7 else .62)
    meshes=[draw_panel(ax,D,s) for ax,s in zip(axs.flat,specs)]
    if number==5:
        colourbar(fig,meshes[0],[.29,.145,.56,.027])
        fig.text(.55,.045,"Dashed columns: boundary-transfer tasks at N=3 and N=12.",ha="center")
        fig.text(.55,.018,"Stored ROI for N=2: 0.144–0.998 MHz. Exact bands are in the accompanying data.",ha="center")
    else:
        shared_legend(fig,specs[0]["models"])
        if number==6:
            for row in axs: same_y(row)
        if number==9:
            for col in range(3): same_y(axs[:,col])
        notes={7:"Pointwise predictions. Shading identifies the stored evaluation ROI.",
               8:"Pointwise predictions. Shading identifies the stored ROI; residuals are prediction minus measurement.",
               9:"Last measured: N=12 predicts N=13; N=15 predicts N=16. Pointwise predictions; shading identifies the stored ROI."}
        if number in notes: fig.text(.53,.018,notes[number],ha="center")
    for ax,s in zip(axs.flat,specs):
        if s["kind"]=="spectrum": s["ylimits"]=list(ax.get_ylim())
    save_set(fig,out,STEMS[number],kind="assembled figure")


def single_panel(D,number,s,root):
    fig,ax=plt.subplots(figsize=(11.2,6.7))
    if s["kind"]=="heatmap":
        fig.subplots_adjust(left=.215,right=.975,top=.87,bottom=.34)
    elif s["kind"]=="bar":
        fig.subplots_adjust(left=.24,right=.96,top=.72,bottom=.16)
    else:
        fig.subplots_adjust(left=.13,right=.975,top=.77,bottom=.24 if s.get("metric") else .16)
    mesh=draw_panel(ax,D,s)
    if mesh is not None:
        colourbar(fig,mesh,[.30,.145,.58,.03])
        fig.text(.57,.02,"Dashed columns mark N=3 and N=12 boundary-transfer tasks.",ha="center")
    elif s["kind"]=="spectrum":
        shared_legend(fig,s["models"],measured=not s.get("residual",False))
    stem=f"Fig_{number:02d}{s['letter']}_"+STEMS[number][7:]
    save_set(fig,root/"single_panels",stem,kind="single panel")
    return root/"single_panels"/(stem+".pdf")


def pair_definitions(specs):
    return [(5,"Full_spectrum",[specs[5][0],specs[5][1]]),
            (5,"Stored_ROI",[specs[5][2],specs[5][3]]),
            (6,"N2_Formulations",specs[6][:2]),
            (6,"N3_Formulations",specs[6][2:]),
            (7,"Full_spectrum",[specs[7][0],specs[7][2]]),
            (7,"Resonance_zoom",[specs[7][1],specs[7][3]]),
            (8,"Full_spectrum_and_residual",[specs[8][0],specs[8][2]]),
            (9,"Full_spectrum",[specs[9][0],specs[9][3]]),
            (9,"Resonance_zoom",[specs[9][1],specs[9][4]]),
            (9,"Residual",[specs[9][2],specs[9][5]])]


def paired_panels(D,number,name,specs,root):
    fig,axs=plt.subplots(2,1,figsize=(11.2,8.2),sharex=True)
    heat=specs[0]["kind"]=="heatmap"
    fig.subplots_adjust(left=.215 if heat else .13,right=.975,
                        top=.88 if heat else .865,bottom=.30 if heat else (.18 if number==7 else .13),
                        hspace=.16)
    meshes=[]
    for ax,s in zip(axs,specs):
        meshes.append(draw_panel(ax,D,s,compact_title=True,footer=False))
    axs[0].set_xlabel("")
    if heat:
        colourbar(fig,meshes[0],[.30,.145,.58,.026])
        fig.text(.57,.02,"Dashed columns mark N=3 and N=12 boundary-transfer tasks.",ha="center")
    else:
        shared_legend(fig,specs[0]["models"],measured=not all(s.get("residual",False) for s in specs))
        if number!=8: same_y(axs)
        if number==7:
            vals=[]
            for s in specs:
                d=D[str(s["n"])]; key="mae_roi" if s.get("zoom") else "mae_full"
                vals.append(f"N={s['n']}: "+"; ".join(f"{m} {1000*d['Pointwise'][m][key]:.3f}" for m in s["models"]))
            for yy,value in zip([.04,.015],vals):
                fig.text(.55,yy,"MAE (mV) — "+value,ha="center")
    stem=f"Fig_{number:02d}_Pair_{name}"
    save_set(fig,root/"paired_panels",stem,kind="two equal-height panels")
    return root/"paired_panels"/(stem+".pdf")



def metric_values(y,p,mask):
    error=p-y
    def r2(yy,ee):return 1-float(np.sum(ee**2)/np.sum((yy-np.mean(yy))**2))
    return [float(np.mean(abs(error))),r2(y,error),float(np.mean(abs(error[mask]))),r2(y[mask],error[mask])]


def load_pipeline_cache(cache, task_reference):
    rows = list(csv.DictReader(cache.open(encoding="utf-8-sig", newline="")))
    expected_scaling = "training_pmuts_only_v1"
    for row in rows:
        if row["model"] in {"RF", "GB", "MLP"}:
            assert row["target_scaling"] == expected_scaling

    selected = {}
    for row in rows:
        n = row["target_pmut"]
        if n not in task_reference or row["model"] not in MODELS:
            continue
        if json.loads(row["train_pmuts"]) != task_reference[n]["train"]:
            continue
        key = (n, row["approach"], row["model"])
        selected.setdefault(key, []).append(row)

    result = {}
    for n, reference in task_reference.items():
        target = {}
        expected_freqs = None
        expected_actual = None
        expected_roi = None
        for approach in ["Vector", "Pointwise"]:
            target[approach] = {}
            for model in MODELS:
                group = selected[(n, approach, model)]
                group.sort(key=lambda row: float(row["frequency_mhz"]))
                assert len(group) == 1000
                freqs = np.asarray([float(row["frequency_mhz"]) for row in group])
                actual = np.asarray([float(row["actual"]) for row in group])
                pred = np.asarray([float(row["predicted"]) for row in group])
                roi = (float(group[0]["fwhm_lo"]), float(group[0]["fwhm_hi"]))
                assert len(np.unique(freqs)) == 1000
                assert all((float(row["fwhm_lo"]), float(row["fwhm_hi"])) == roi for row in group)
                if expected_freqs is None:
                    expected_freqs, expected_actual, expected_roi = freqs, actual, roi
                else:
                    assert np.array_equal(freqs, expected_freqs)
                    assert np.array_equal(actual, expected_actual)
                    assert roi == expected_roi
                mask = (freqs >= roi[0]) & (freqs <= roi[1])
                full_mae, full_r2, roi_mae, roi_r2 = metric_values(actual, pred, mask)
                target[approach][model] = {
                    "pred": pred.tolist(),
                    "mae_full": full_mae,
                    "r2_full": full_r2,
                    "mae_roi": roi_mae,
                    "r2_roi": roi_r2,
                }
        result[n] = {
            "train": reference["train"],
            "freqs": expected_freqs.tolist(),
            "actual": expected_actual.tolist(),
            "fwhm_lo": expected_roi[0],
            "fwhm_hi": expected_roi[1],
            **target,
        }
    assert len(selected) == 15 * 2 * len(MODELS)
    return result


def write_supporting_data(D,root,source):
    data=root/"data";data.mkdir(exist_ok=True)
    with (data/"metrics.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["target_N","training_N","formulation","model","full_MAE_V","full_R2","ROI_MAE_V","ROI_R2","ROI_low_MHz","ROI_high_MHz","metric_source"])
        for n,d in D.items():
            for ap in ["Vector","Pointwise"]:
                for m in MODELS:
                    v=d[ap][m]
                    w.writerow([n,";".join(map(str,d["train"])),ap,m,v["mae_full"],v["r2_full"],v["mae_roi"],v["r2_roi"],d["fwhm_lo"],d["fwhm_hi"],"computed from saved prediction arrays"])
            prev=str(max(d["train"]))
            if prev in D:
                farr=np.asarray(d["freqs"]);mask=(farr>=d["fwhm_lo"])&(farr<=d["fwhm_hi"])
                vals=metric_values(np.asarray(d["actual"]),np.asarray(D[prev]["actual"]),mask)
                w.writerow([n,";".join(map(str,d["train"])),"not applicable","Last measured",*vals,d["fwhm_lo"],d["fwhm_hi"],"computed from rounded exported arrays"])
    with (data/"training_and_roi.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["target_N","training_N","n_training_configurations","n_frequency_points","ROI_low_MHz","ROI_high_MHz"])
        for n,d in D.items():w.writerow([n,";".join(map(str,d["train"])),len(d["train"]),len(d["freqs"]),d["fwhm_lo"],d["fwhm_hi"]])
    manifest={
        "source_file":source.as_posix(),
        "data_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
        "prediction_processing":"Loaded directly from the saved regime-aware prediction cache; no model training or prediction changes",
        "full_spectrum_MHz":[.1,2.5],"resonance_display_zoom_MHz":list(ZOOM),
        "source_frequency_grid":"Approximately logarithmic, 1000 points; used unchanged",
        "prediction_processing":"None: no training, smoothing, scaling offsets, clipping or interpolation",
        "main_model_metrics":"Computed from saved rounded prediction arrays; MAE displayed in mV",
        "baseline":"Copy the measured spectrum at the largest training N; evaluated on rounded exported arrays",
        "figure5":{"targets":list(range(2,17)),"models":MODELS,"approaches":["Vector","Pointwise"],"regions":["Full","ROI"]},
        "figure6":{"targets":[2,3],"models":["RF","MLP","PINN","MDOF-PINN"],"approaches":["Vector","Pointwise"]},
        "figure7":{"targets":[5,11],"models":["RF","GB","MDOF-PINN"],"approach":"Pointwise"},
        "figure8":{"targets":[12],"curve_models":["RF","GB","MLP","MDOF-PINN"],"metric_models":MODELS,"approach":"Pointwise"},
        "figure9":{"targets":[13,16],"models":["RF","GB","MDOF-PINN","Last measured"],"approach":"Pointwise"},
        "not_plotted_in_figures_5_to_9":["RF-MDOF-PINN hybrid","PINN-Informed-Loss","Separate cumulative-training sequence","Experimental repeat uncertainty bands"],
    }
    (data/"figure_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


README="""# PMUT prediction figures 5-9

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
"""


def validate(D):
    maxdiff=0.
    assert sorted(map(int,D))==list(range(2,17))
    for n,d in D.items():
        f=np.asarray(d["freqs"]);y=np.asarray(d["actual"])
        assert len(f)==len(y)==1000 and np.all(np.diff(f)>0)
        assert int(n) not in d["train"]
        assert np.all(np.isfinite(y))
        for ap in ["Vector","Pointwise"]:
            assert set(d[ap])==set(MODELS)
            for m in MODELS:
                p=np.asarray(d[ap][m]["pred"])
                assert len(p)==len(f) and np.all(np.isfinite(p))
                diff=abs(np.mean(np.abs(p-y))-d[ap][m]["mae_full"])
                maxdiff=max(maxdiff,diff)
    assert maxdiff<1e-6
    return maxdiff


def combined_pdf(paths,destination,title):
    writer=PdfWriter()
    for path in paths:
        reader=PdfReader(path)
        assert len(reader.pages)==1
        writer.add_page(reader.pages[0])
    writer.add_metadata({"/Title":title,"/Subject":"Original prediction data; requested shared figure formatting"})
    temp=destination.with_name("."+destination.name+".pending")
    with temp.open("wb") as f: writer.write(f)
    assert len(PdfReader(temp).pages)==len(paths)
    temp.replace(destination)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--pipeline-cache",type=Path,
                        help="Use saved regime_cache.csv predictions instead of the bundled JSON.")
    args=parser.parse_args()
    root=args.output or Path(__file__).resolve().parents[1]
    if args.pipeline_cache and args.source:
        parser.error("--source and --pipeline-cache cannot be used together")
    source=args.pipeline_cache or args.source or root/"data"/"prediction_data.json"
    root.mkdir(parents=True,exist_ok=True)
    out=root/"figures";out.mkdir(exist_ok=True)
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    if args.pipeline_cache:
        reference=json.loads((root/"data"/"prediction_data.json").read_text())
        D=load_pipeline_cache(source,reference)
    else:
        D=json.loads(source.read_text())
    maxdiff=validate(D)
    configure(); specs=panel_specs()
    for n in range(5,10):
        composite(D,n,specs[n],out)
        print("Figure",n,"complete",flush=True)
    singles=[]
    for n in range(5,10):
        singles.extend(single_panel(D,n,s,root) for s in specs[n])
        print("Figure",n,"source panels complete",flush=True)
    pairs=[]
    for n,name,ss in pair_definitions(specs):
        pairs.append(paired_panels(D,n,name,ss,root))
        print("Pair",n,name,"complete",flush=True)
    write_supporting_data(D,root,source)
    dest=root/"data"/"prediction_data.json"
    if args.pipeline_cache:
        dest.write_text(json.dumps(D,separators=(",",":"))+"\n")
    elif source.resolve()!=dest.resolve():
        shutil.copyfile(source,dest)
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==source_hash
    (root/"README.md").write_text(README)
    (root/"source").mkdir(exist_ok=True)
    target=root/"source"/"make_figures.py"
    if Path(__file__).resolve()!=target.resolve(): shutil.copyfile(__file__,target)
    (root/"source"/"shared_style.json").write_text(json.dumps(STYLE,indent=2)+"\n")
    combined_pdf([out/(STEMS[n]+".pdf") for n in range(5,10)],
                 root/"PMUT_Prediction_Figures_5_to_9.pdf","PMUT Prediction Figures 5-9")
    combined_pdf(singles+pairs,root/"PMUT_Source_Panels_and_Paired_Comparisons.pdf",
                 "PMUT source panels and paired comparisons")
    audit={"source_sha256":source_hash,"prediction_arrays_unchanged":True,
           "max_full_MAE_rounding_difference_V":maxdiff,
           "path_simplification":False,"figures":AUDIT}
    (root/"data"/"render_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print("Complete: five assembled figures, 22 single panels, 10 pairs, two PDF books.",flush=True)
    print("Source SHA-256:",source_hash,flush=True)


if __name__=="__main__":main()
