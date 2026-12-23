"""
Figures of the revised manuscript from the paper model P0 (sam_variants.PAPER evaluated with
runner.PAPER_EVAL), in the style the editor asked for (comment E.5): no figure titles, no boxes
around plots or legends, text of at least 8 pt at the printed width, line styles and marker
shapes so that no series is told apart by colour alone.

Reads, never writes, revision/phase_b/out/:
  paper_results.json        metrics, per-day values and breakdowns of every run
  sams_paper/cfg_<hash>/    the P0 shadow attenuation matrices (NaN = uncomputed bins, if any)
  cache_base_*.pkl          unshaded forecasts (built on first use if absent)
and evaluates P0 once on the clear days for the sample-level figures (4 July, scatter plots).
Writes 600-dpi PNG files to VoxSolaris_Article/figs/rev/ (or out/figures/ if that is absent) and prints the numbers the captions
quote.

Usage: python make_figures.py [--json PATH] [--only NAME [NAME ...]]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pvlib  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import runner as R  # noqa: E402
import sam_variants as SV  # noqa: E402

_ART_FIGS = HERE.parents[2] / "VoxSolaris_Article/figs/rev"   # the manuscript repository, if next to this one
FIG_DIR = Path(os.environ.get("VOXSOLARIS_FIG_DIR", _ART_FIGS if _ART_FIGS.parent.exists() else HERE / "out/figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4
DAY = "2021-07-04"   # case day of Figs 4-5

# Colours by role, the same in every figure. Blue/orange: adjacent CVD dE 24.7 (validated);
# measured output is neutral ink, as the reference every model is compared with.
C_MEAS = "#1f1f1f"     # measured output
C_BASE = "#eb6834"     # unshaded model
C_SHAD = "#2a78d6"     # shaded model (P0)
C_SHAD2 = "#184f95"    # Bank 2 where both banks show shaded-model values (shape carries identity)
C_DIFF = "#52514e"     # differences, measured energy
C_GRID = "#d9d8d4"
C_HATCH = "#9a9a96"
C_BAND = "#f0efec"
LS_BASE = (0, (4, 2))  # unshaded model: dashed
LS_B2 = (0, (4, 2))    # Bank 2 where banks share a colour role
SUN = [("2021-06-21", "Summer solstice (21 June)", "#eda100", "-", 1.6),
       ("2021-09-21", "Equinox (21 September)", "#008300", (0, (4, 2)), 1.2),
       ("2021-12-21", "Winter solstice (21 December)", "#6250d6", (0, (5, 1.5, 1, 1.5)), 1.2)]
C_AOI = "#e34948"
VARIANTS = [("A_buildings_only", "Buildings only (no vegetation)"),
            ("A_dsm25d_2m", "2.5D surface model, 2 m"),
            ("A_voxel_opaque_veg", "Voxels, opaque vegetation"),
            ("P0_paper", "Voxels, semi-transparent"),
            ("A_dsm25d_1m", "2.5D surface model, 1 m"),
            ("A_ncone1", "Semi-transparent, single ray per direction"),
            ("A_centre_point", "Semi-transparent, one point per array")]
K_RUNS = ["S_k_x0.5", "S_k_x0.75", "P0_paper", "S_k_x1.5", "S_k_x2.0"]
FACTS: dict = {}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "legend.handlelength": 2.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
        "grid.color": C_GRID, "grid.linewidth": 0.5, "hatch.color": C_HATCH, "hatch.linewidth": 0.5,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 600,
        "mathtext.default": "regular", "axes.unicode_minus": True,
    })


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=600, facecolor="white")
    w, h = fig.get_size_inches() / MM
    plt.close(fig)
    print(f"wrote {name}.png  {w:.0f} x {h:.0f} mm", flush=True)


def panel(ax, letter, text=None):
    ax.text(0.0, 1.02, f"({letter})" + (f" {text}" if text else ""), transform=ax.transAxes,
            ha="left", va="bottom")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_results(path: Path) -> dict:
    P = json.loads(path.read_text())
    need = ["P0_paper", "daily_P0", "breakdowns_P0"] + [k for k, _ in VARIANTS] + K_RUNS
    missing = [k for k in need if k not in P]
    if missing:
        raise SystemExit(f"{path.name} lacks {missing}; wait for run_paper.py or pass --json")
    if P["P0_paper"].get("sam") != SV.PAPER.tag():
        print(f"NOTE: metrics in {path.name} belong to SAM config '{P['P0_paper'].get('sam')}', "
              f"not the current P0 '{SV.PAPER.tag()}'", flush=True)
    return P


def p0_sams() -> dict:
    d = R.OUT / "sams_paper" / ("cfg_" + hashlib.sha1(SV.PAPER.tag().encode()).hexdigest()[:12])
    if not (d / "seconds.json").exists():
        raise SystemExit(f"P0 SAMs not found in {d}; run run_paper.py first")
    return {a: pd.read_csv(d / f"{a}.csv", index_col=0) for a in ("B1", "B2N", "B2S")}


def clear_day_frames(sams):
    """Per-sample P0 frames on the clear days, and the unshaded cache they were built from."""
    ec = R.PAPER_EVAL
    days = R.clear_days()
    path = R.OUT / f"cache_base_{ec.loader}.pkl"
    if not path.exists():   # a fresh copy (e.g. the Zenodo archive): build the unshaded forecasts once
        R.base_cache(ec.loader, days)
    cache = pickle.loads(path.read_bytes())
    missing = [(a, d) for d in days for a in R.ARRAYS if (a, d) not in cache]
    if missing:
        raise SystemExit(f"{path.name} lacks {missing[:3]}; this script does not write to out/")
    return R.evaluate(sams, ec, periods=("clear",)), cache


def array_components(bank, day, sams, cache):
    """Unshaded and shaded P0 output of each array of a bank, as runner.run_bank builds them."""
    ec = R.PAPER_EVAL
    out = {}
    for a in R.BANK_ARRAYS[bank]:
        f = cache[(a, day)]
        sm = R.smooth(sams[a], ec.window[a])
        base = R.to_local(f["output"], day, ec.shift_min, ec.derate[bank])
        shaded = R.to_local(R.inchain(a, day, f, sm, ec), day, ec.shift_min, ec.derate[bank])
        out[a] = (base, shaded)
    return out


# ---------------------------------------------------------------------------
# Figs 2-3: shadow attenuation matrices
# ---------------------------------------------------------------------------

def sun_path(date):
    t = pd.date_range(f"{date} 00:00", f"{date} 23:59", freq="5min", tz="Europe/Helsinki")
    sp = pvlib.solarposition.get_solarposition(t, R.LAT, R.LON)
    sp = sp[sp["apparent_elevation"] > 0]
    return np.deg2rad(sp["azimuth"].values), sp["apparent_zenith"].values


def aoi_boundary(tilt, az):
    """Directions at 90 deg angle of incidence above the horizon (behind the plane beyond it)."""
    a = np.deg2rad(np.linspace(az + 90, az + 270, 361))
    alt = np.degrees(np.arctan(-np.tan(np.deg2rad(tilt)) * np.cos(a - np.deg2rad(az))))
    return a, 90.0 - alt


def polar_sam(ax, sam: pd.DataFrame, tilt, az):
    S = sam.values.astype(float)
    n_alt, n_az = S.shape
    assert n_az == 360, n_az
    th_edges = np.deg2rad(np.arange(n_az + 1) - 0.5)
    r_edges = np.clip(90.0 - (np.arange(n_alt + 1) - 0.5), 0.0, 90.0)
    cmap = plt.get_cmap("Greys").copy()
    cmap.set_bad("white")
    mesh = ax.pcolormesh(*np.meshgrid(th_edges, r_edges), np.ma.masked_invalid(S), cmap=cmap,
                         vmin=0, vmax=1, shading="flat", rasterized=True)
    # hatch exactly the uncomputed (NaN) bins: per azimuth bin they run from the first NaN
    # altitude up to the zenith
    nan = np.isnan(S)
    lo = np.where(nan.any(axis=0), nan.argmax(axis=0), n_alt)
    for a in range(n_az):
        assert nan[lo[a]:, a].all(), f"NaN bins not contiguous at azimuth {a}"
    z_edge = np.where(lo < n_alt, np.clip(90.5 - lo, 0.0, 90.0), 0.0)
    th = np.deg2rad(np.repeat(np.arange(n_az) - 0.5, 2) + np.tile([0.0, 1.0], n_az))
    r = np.repeat(z_edge, 2)
    if nan.any():                               # only when part of the sky is not computed
        ax.fill_between(th, 0, r, facecolor="white", edgecolor=C_HATCH, hatch="////", linewidth=0, zorder=2)
        ax.plot(th, r, color=C_HATCH, lw=0.6, zorder=3)
    for date, _, c, ls, lw in SUN:
        t, z = sun_path(date)
        ax.plot(t, z, color=c, ls=ls, lw=lw, zorder=5)
    t, z = aoi_boundary(tilt, az)
    ax.plot(t, z, color=C_AOI, ls=(0, (1, 1.2)), lw=1.3, zorder=5)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, 90)
    ax.set_yticks([30, 60])
    ax.set_yticklabels(["60°", "30°"])
    ax.set_rlabel_position(12)
    for t in ax.get_yticklabels():                 # readable over dark (obstructed) sky
        t.set_bbox(dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    ax.set_xticklabels(["N", "45°", "E", "135°", "S", "225°", "W", "315°"])
    ax.tick_params(axis="x", pad=1)
    ax.grid(True, color="#8c8c88", lw=0.4, alpha=0.6)
    ax.set_axisbelow(False)
    ax.spines["polar"].set_linewidth(0.6)
    return mesh, int(nan.sum())


def sam_legend_handles(uncomputed: bool):
    h = [Patch(facecolor="white", edgecolor=C_HATCH, hatch="////", lw=0.6,
               label="Not computed (outside the sun path)")] if uncomputed else []
    h += [Line2D([], [], color=c, ls=ls, lw=lw, label=lab) for _, lab, c, ls, lw in SUN]
    h.append(Line2D([], [], color=C_AOI, ls=(0, (1, 1.2)), lw=1.3, label="90° angle of incidence"))
    return h


def colorbar(fig, mesh, cax):
    cb = fig.colorbar(mesh, cax=cax)
    cb.outline.set_visible(False)
    cb.set_label(r"Shadow intensity S = 1 − $\bar{T}$")
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cb.ax.tick_params(width=0.6, length=2.5)


def fig_sam_bank1(sams):
    fig = plt.figure(figsize=(115 * MM, 112 * MM))
    ax = fig.add_axes([0.06, 0.225, 0.665, 0.665 * 115 / 112], projection="polar")
    mesh, n_nan = polar_sam(ax, sams["B1"], 12.0, 170.0)
    colorbar(fig, mesh, fig.add_axes([0.80, 0.36, 0.025, 0.44]))
    fig.legend(handles=sam_legend_handles(n_nan > 0), loc="lower center", bbox_to_anchor=(0.5, 0.003), ncol=2,
               handlelength=2.2, columnspacing=1.2)
    FACTS["sam_uncomputed_bins_per_matrix"] = n_nan
    save(fig, "sam_bank1")


def fig_sam_bank2(sams):
    fig = plt.figure(figsize=(190 * MM, 100 * MM))
    w = 0.355
    axes = [fig.add_axes([0.045, 0.19, w, w * 190 / 100], projection="polar"),
            fig.add_axes([0.50, 0.19, w, w * 190 / 100], projection="polar")]
    n_nan = 0
    for ax, a, letter in zip(axes, ("B2N", "B2S"), "ab"):
        mesh, n = polar_sam(ax, sams[a], 20.0, 260.0)
        n_nan += n
        ax.text(-0.06, 1.03, f"({letter})", transform=ax.transAxes, ha="left", va="bottom")
    colorbar(fig, mesh, fig.add_axes([0.92, 0.31, 0.014, 0.46]))
    fig.legend(handles=sam_legend_handles(n_nan > 0), loc="lower center", bbox_to_anchor=(0.47, 0.005), ncol=3)
    save(fig, "sam_bank2")


# ---------------------------------------------------------------------------
# Figs 4-5: 4 July 2021
# ---------------------------------------------------------------------------

def time_axis(ax, bottom=True):
    ax.set_xlim(pd.Timestamp(f"{DAY} 03:00"), pd.Timestamp(f"{DAY} 23:00"))
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(4, 24, 2)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(True, axis="y")
    ax.set_ylim(bottom=0)
    if bottom:
        ax.set_xlabel("Local time (UTC+3)")
    else:
        ax.tick_params(labelbottom=False)


def day_metrics(x):
    d = x[x.daytime]
    out = {}
    for k in ("base", "shaded"):
        e = d[k] - d.real
        out[f"RMSE_{k}"] = round(float(np.sqrt(np.mean(e ** 2))), 1)
        out[f"R2_{k}"] = round(float(r2_score(d.real, d[k])), 3)
    return out


def fig_ts_b1(res):
    fr = res[("B1", "clear")]["frame"]
    x = fr[fr["day"] == pd.Timestamp(DAY)]
    fig, ax = plt.subplots(figsize=(140 * MM, 62 * MM), layout="constrained")
    ax.plot(x.index, x.real, color=C_MEAS, lw=1.0, label="Measured")
    ax.plot(x.index, x.base, color=C_BASE, ls=LS_BASE, lw=1.0, label="Unshaded model")
    ax.plot(x.index, x.shaded, color=C_SHAD, lw=1.2, label="Shaded model")
    ax.set_ylabel("Power (W)")
    time_axis(ax)
    fig.legend(loc="outside upper center", ncol=3)
    FACTS["july04_B1"] = day_metrics(x)
    save(fig, "b1_july04_timeseries")


def fig_ts_b2(res, sams, cache):
    fr = res[("B2", "clear")]["frame"]
    x = fr[fr["day"] == pd.Timestamp(DAY)]
    comp = array_components("B2", pd.Timestamp(DAY).date(), sams, cache)
    tot_b = comp["B2N"][0] + comp["B2S"][0]
    tot_s = comp["B2N"][1] + comp["B2S"][1]
    assert np.allclose(tot_b.values, x.base.values) and np.allclose(tot_s.values, x.shaded.values)
    fig, axes = plt.subplots(3, 1, figsize=(140 * MM, 130 * MM), layout="constrained", sharex=True,
                             height_ratios=[1.25, 1, 1])
    ax = axes[0]
    ax.plot(x.index, x.real, color=C_MEAS, lw=1.0, label="Measured")
    ax.plot(x.index, x.base, color=C_BASE, ls=LS_BASE, lw=1.0, label="Unshaded model")
    ax.plot(x.index, x.shaded, color=C_SHAD, lw=1.2, label="Shaded model")
    panel(ax, "a", "Bank 2, north and south sub-arrays together")
    for ax, a, letter, text in ((axes[1], "B2N", "b", "North sub-array, 8 panels (model only)"),
                                (axes[2], "B2S", "c", "South sub-array, 6 panels (model only)")):
        b, s = comp[a]
        ax.plot(b.index, b.values, color=C_BASE, ls=LS_BASE, lw=1.0)
        ax.plot(s.index, s.values, color=C_SHAD, lw=1.2)
        panel(ax, letter, text)
    for i, ax in enumerate(axes):
        ax.set_ylabel("Power (W)")
        time_axis(ax, bottom=(i == 2))
    fig.legend(handles=axes[0].get_legend_handles_labels()[0], loc="outside upper center", ncol=3)
    FACTS["july04_B2"] = day_metrics(x)
    save(fig, "b2_july04_timeseries")


# ---------------------------------------------------------------------------
# Figs 6, 9: scatter plots
# ---------------------------------------------------------------------------

def fig_scatter(res, P, bank, which):
    fr = res[(bank, "clear")]["frame"]
    dt = fr[fr.daytime]
    lim = float(np.ceil(max(dt.real.max(), dt.base.max(), dt.shaded.max()) / 500) * 500)
    y = dt[which].values
    x = dt.real.values
    r2 = float(r2_score(x, y))
    rmse = float(np.sqrt(np.mean((y - x) ** 2)))
    ref = P["P0_paper"][f"{bank}_clear"]
    key = "base" if which == "base" else "shaded"
    if abs(r2 - ref[f"R2_{key}"]) > 1e-3 or abs(rmse - ref[f"RMSE_{key}"]) > 0.05:
        print(f"NOTE: {bank} {which} scatter R2/RMSE {r2:.4f}/{rmse:.2f} differ from the JSON "
              f"{ref[f'R2_{key}']:.4f}/{ref[f'RMSE_{key}']:.2f}", flush=True)
    color = C_BASE if which == "base" else C_SHAD
    fig, ax = plt.subplots(figsize=(80 * MM, 78 * MM), layout="constrained")
    ax.scatter(x, y, s=4, c=color, alpha=0.35, linewidths=0, rasterized=True, zorder=2)
    ax.plot([0, lim], [0, lim], color=C_MEAS, lw=0.8, ls=(0, (3, 2)), label="1:1", zorder=3)
    slope, icpt = np.polyfit(x, y, 1)
    xx = np.array([0, lim])
    ax.plot(xx, slope * xx + icpt, color=C_DIFF, lw=1.1, label="Least-squares fit", zorder=3)
    ax.text(0.04, 0.97, f"$R^2$ = {r2:.2f}\nRMSE = {rmse:.0f} W\nn = {len(x)}", transform=ax.transAxes,
            ha="left", va="top")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Measured power (W)")
    ax.set_ylabel(f"Modelled power, {'unshaded' if which == 'base' else 'shaded'} (W)")
    ax.legend(loc="lower right")
    FACTS[f"scatter_{bank}_{key}"] = {"R2": round(r2, 3), "RMSE_W": round(rmse, 1), "n": int(len(x)),
                                      "OLS_slope": round(float(slope), 3), "OLS_intercept_W": round(float(icpt), 1)}
    save(fig, f"{bank.lower()}_clearsky_scatter_{'base' if which == 'base' else 'corr'}")


# ---------------------------------------------------------------------------
# Figs 7, 11: per-day metric distributions on the clear days
# ---------------------------------------------------------------------------

def fig_ridgeline(P, bank):
    d = pd.DataFrame(P["daily_P0"][bank])
    rows = [("RMSE", "RMSE (W)"), ("MAE", "MAE (W)"), ("MBE", "MBE (W)"), ("R2", "$R^2$"),
            ("RED", "RMSE reduction, unshaded − shaded (W)")]
    fig, axes = plt.subplots(len(rows), 1, figsize=(140 * MM, 135 * MM), layout="constrained")
    for ax, (key, label) in zip(axes, rows):
        if key == "RED":
            series = [((d.RMSE_base - d.RMSE_shaded).values, C_DIFF, "-")]
        else:
            series = [(d[f"{key}_base"].values, C_BASE, LS_BASE), (d[f"{key}_shaded"].values, C_SHAD, "-")]
        lo = min(v.min() for v, _, _ in series)
        hi = max(v.max() for v, _, _ in series)
        floor = -1.0 if key == "R2" else None    # one unshaded day has R2 far below -1
        if floor is not None and lo < floor:
            lo = floor
        pad = 0.15 * (hi - lo)
        xs = np.linspace(lo - pad, min(hi + pad, 1.02) if key == "R2" else hi + pad, 400)
        top = 0.0
        curves = []
        for v, c, ls in series:
            y = stats.gaussian_kde(v, bw_method="scott")(xs)
            curves.append((v, c, ls, y))
            top = max(top, y.max())
        for v, c, ls, y in curves:
            ax.fill_between(xs, 0, y, color=c, alpha=0.18, lw=0)
            ax.plot(xs, y, color=c, ls=ls, lw=1.0)
            inside = v >= xs[0]
            ax.plot(v[inside], np.full(inside.sum(), -0.09 * top), ls="none", marker="|", ms=6, mew=0.9,
                    color=c, clip_on=False)
            for val in v[~inside]:   # outside the axis: arrow at the left edge with the value
                ax.plot(xs[0], -0.09 * top, ls="none", marker="<", ms=5, color=c, clip_on=False)
                ax.text(xs[0], 0.12 * top, f" {val:.1f}".replace("-", "\u2212"), color=C_MEAS,
                        ha="left", va="bottom")
            if xs[0] <= v.mean():
                ax.axvline(v.mean(), ymax=0.92, color=c, ls=":", lw=1.0)
        if key in ("MBE", "RED") and lo < 0 < hi + pad:
            ax.axvline(0, color=C_MEAS, lw=0.5)
        ax.set_ylim(-0.16 * top, 1.08 * top)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(xs[0], xs[-1])
        ax.set_xlabel(label, labelpad=1)
    handles = [Patch(facecolor=C_BASE, alpha=0.35, edgecolor=C_BASE, ls="--", label="Unshaded model"),
               Patch(facecolor=C_SHAD, alpha=0.35, edgecolor=C_SHAD, label="Shaded model"),
               Patch(facecolor=C_DIFF, alpha=0.35, edgecolor=C_DIFF, label="Difference"),
               Line2D([], [], color=C_DIFF, ls="none", marker="|", ms=6, mew=0.9, label="One day"),
               Line2D([], [], color=C_DIFF, ls=":", lw=1.0, label="Mean of 10 days")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, handlelength=1.8)
    FACTS[f"ridgeline_{bank}_means"] = {c: round(float(d[c].mean()), 3) for c in
                                        ("RMSE_base", "RMSE_shaded", "MAE_base", "MAE_shaded", "MBE_base",
                                         "MBE_shaded", "R2_base", "R2_shaded")}
    FACTS[f"ridgeline_{bank}_days"] = list(d["day"])
    save(fig, f"{bank.lower()}_clearsky_ridgeline")


# ---------------------------------------------------------------------------
# Figs 8, 10: energy
# ---------------------------------------------------------------------------

def fig_energy(P, bank, period):
    b = P["P0_paper"][f"{bank}_{period}"]
    vals = [b["E_base"], b["E_shaded"], b["E_real"]]
    errs = [b["Eerr_base"], b["Eerr_shaded"], None]
    fig, ax = plt.subplots(figsize=(80 * MM, 64 * MM), layout="constrained")
    ax.bar(range(3), vals, width=0.6, color=[C_BASE, C_SHAD, C_DIFF], zorder=2)
    ax.axhline(vals[2], color=C_MEAS, lw=0.6, ls=(0, (2, 2)), zorder=1)
    top = max(vals)
    for i, (v, e) in enumerate(zip(vals, errs)):
        txt = f"{v:.1f}" + (f"\n({e:+.1f}%)".replace("-", "\u2212") if e is not None else "")
        ax.text(i, max(v, vals[2]) + 0.02 * top, txt, ha="center", va="bottom")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Unshaded\nmodel", "Shaded\nmodel", "Measured"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, top * 1.25)
    ax.set_ylabel("Energy (kWh)")
    FACTS[f"energy_{bank}_{period}"] = {"E_base": round(vals[0], 2), "E_shaded": round(vals[1], 2),
                                        "E_real": round(vals[2], 2), "Eerr_base": round(errs[0], 2),
                                        "Eerr_shaded": round(errs[1], 2)}
    save(fig, f"{bank.lower()}_{'clearsky' if period == 'clear' else 'fullperiod'}_energy")


# ---------------------------------------------------------------------------
# New figures: comparison and ablation, residual bias, extinction coefficient
# ---------------------------------------------------------------------------

def bank_legend_handles(extra_baselines=True, lines=True):
    h = [Line2D([], [], color=C_SHAD, marker="o", ms=5, ls="-" if lines else "none", lw=1.0,
                label="Bank 1, shaded"),
         Line2D([], [], color=C_SHAD2, marker="^", ms=5.5, ls=LS_B2 if lines else "none", lw=1.0,
                label="Bank 2, shaded")]
    if extra_baselines:
        h += [Line2D([], [], color=C_BASE, ls="-", lw=1.0, label="Bank 1, unshaded"),
              Line2D([], [], color=C_BASE, ls=LS_BASE, lw=1.0, label="Bank 2, unshaded")]
    return h


def fig_comparison(P):
    fig, axes = plt.subplots(2, 2, figsize=(190 * MM, 112 * MM), layout="constrained", sharey=True)
    y = np.arange(len(VARIANTS))
    p0_row = [k for k, _ in VARIANTS].index("P0_paper")
    for r, (metric, label) in enumerate((("RMSE", "Shaded RMSE (W)"), ("Eerr", "Energy error (%)"))):
        for c, (period, ptxt) in enumerate((("clear", "10 clear days"), ("full", "153 days, May–September"))):
            ax = axes[r, c]
            ax.axhspan(p0_row - 0.45, p0_row + 0.45, color=C_BAND, zorder=0, lw=0)
            ax.axhline(4.5, color=C_GRID, lw=0.6, zorder=0)
            for bank, mk, col, dy, ms in (("B1", "o", C_SHAD, -0.13, 5), ("B2", "^", C_SHAD2, 0.13, 5.5)):
                xs = [P[k][f"{bank}_{period}"][f"{metric}_shaded"] for k, _ in VARIANTS]
                ax.plot(xs, y + dy, ls="none", marker=mk, ms=ms, color=col, zorder=3)
                base = P["P0_paper"][f"{bank}_{period}"][f"{metric}_base"]
                ax.axvline(base, color=C_BASE, lw=1.0, ls="-" if bank == "B1" else LS_BASE, zorder=1)
            if metric == "Eerr":
                ax.axvline(0, color=C_MEAS, lw=0.6, zorder=1)
            ax.set_yticks(y)
            ax.set_yticklabels([lab for _, lab in VARIANTS])
            ax.set_ylim(len(VARIANTS) - 0.5, -0.5)
            ax.tick_params(axis="y", length=0)
            ax.grid(True, axis="x")
            ax.set_xlabel(label)
            panel(ax, "abcd"[2 * r + c], ptxt)
    fig.legend(handles=bank_legend_handles(lines=False), loc="outside upper center", ncol=4)
    FACTS["comparison"] = {k: {b: {m: round(P[k][b][m], 1) for m in ("RMSE_shaded", "Eerr_shaded")}
                               for b in ("B1_clear", "B2_clear", "B1_full", "B2_full")} for k, _ in VARIANTS}
    save(fig, "comparison_ablation")


def fig_bias(P):
    br = P["breakdowns_P0"]
    fig, axes = plt.subplots(2, 2, figsize=(190 * MM, 112 * MM), layout="constrained", sharey=True)
    months = ["5", "6", "7", "8", "9"]
    mnames = ["May", "June", "July", "August", "September"]
    skies = ["clear", "partly", "overcast"]
    snames = {"clear": "Clear", "partly": "Partly cloudy", "overcast": "Overcast"}
    for c, bank in enumerate(("B1", "B2")):
        for r, (key, cats, names) in enumerate(((f"{bank}_month", months, None), (f"{bank}_sky", skies, None))):
            ax = axes[r, c]
            tab = br[key]
            xs = np.arange(len(cats))
            base = [tab[k]["Eerr_base_pct"] for k in cats]
            shad = [tab[k]["Eerr_shaded_pct"] for k in cats]
            ax.axhline(0, color=C_MEAS, lw=0.6, zorder=1)
            ax.plot(xs, base, color=C_BASE, ls=LS_BASE, marker="o", ms=5, mfc="white", mew=1.0, zorder=3)
            ax.plot(xs, shad, color=C_SHAD, marker="o", ms=5, zorder=3)
            ax.set_xticks(xs)
            if r == 0:
                ax.set_xticklabels(mnames)
            else:
                ax.set_xticklabels([f"{snames[k]}\n({tab[k]['n_days']} days)" for k in cats])
            ax.set_xlim(-0.4, len(cats) - 0.6)
            ax.grid(True, axis="y")
            if c == 0:
                ax.set_ylabel("Energy error (%)")
            panel(ax, "abcd"[2 * r + c], f"Bank {bank[1]}, {'by month' if r == 0 else 'by daily sky condition'}")
    handles = [Line2D([], [], color=C_BASE, ls=LS_BASE, marker="o", ms=5, mfc="white", label="Unshaded model"),
               Line2D([], [], color=C_SHAD, marker="o", ms=5, label="Shaded model")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    FACTS["bias"] = {k: {kk: {m: v[m] for m in ("n_days", "Eerr_base_pct", "Eerr_shaded_pct")}
                         for kk, v in br[k].items()} for k in br}
    save(fig, "bias_month_sky")


def k_of(P, name):
    tag = P[name].get("sam", "")
    mult = 1.0
    for part in tag.split(","):
        if part.startswith("k_mult="):
            mult = float(part.split("=")[1])
    return SV.PAPER.k_eff * mult


def fig_k(P):
    ks = np.array([k_of(P, n) for n in K_RUNS])
    assert np.all(np.diff(ks) > 0), ks
    k0 = SV.PAPER.k_eff
    fig, axes = plt.subplots(2, 2, figsize=(190 * MM, 108 * MM), layout="constrained", sharex=True)
    for r, (metric, label) in enumerate((("RMSE", "Shaded RMSE (W)"), ("Eerr", "Energy error (%)"))):
        for c, (period, ptxt) in enumerate((("clear", "10 clear days"), ("full", "153 days, May–September"))):
            ax = axes[r, c]
            ax.axvline(k0, color=C_DIFF, lw=0.8, ls=":", zorder=1)
            for bank, mk, col, ls, ms in (("B1", "o", C_SHAD, "-", 5), ("B2", "^", C_SHAD2, LS_B2, 5.5)):
                ys = [P[n][f"{bank}_{period}"][f"{metric}_shaded"] for n in K_RUNS]
                ax.plot(ks, ys, color=col, ls=ls, marker=mk, ms=ms, lw=1.0, zorder=3)
                if metric == "RMSE":
                    base = P["P0_paper"][f"{bank}_{period}"]["RMSE_base"]
                    ax.axhline(base, color=C_BASE, lw=1.0, ls="-" if bank == "B1" else LS_BASE, zorder=1)
            if metric == "Eerr":
                ax.axhline(0, color=C_MEAS, lw=0.6, zorder=1)
            ax.grid(True, axis="y")
            ax.set_xticks(ks)
            ax.set_xticklabels([f"{k:.3f}" + ("\n(default)" if abs(k - k0) < 1e-9 else "") for k in ks])
            if r == 1:
                ax.set_xlabel(r"Effective extinction coefficient $k_{eff}$")
            if c == 0:
                ax.set_ylabel(label)
            panel(ax, "abcd"[2 * r + c], ptxt)
    fig.legend(handles=bank_legend_handles(), loc="outside upper center", ncol=4)
    FACTS["k"] = {f"{k:.4f}": {b: {m: round(P[n][b][m], 1) for m in ("RMSE_shaded", "Eerr_shaded")}
                               for b in ("B1_clear", "B2_clear", "B1_full", "B2_full")}
                  for k, n in zip(ks, K_RUNS)}
    save(fig, "k_sensitivity")


# ---------------------------------------------------------------------------

ALL = ["sam_bank1", "sam_bank2", "b1_july04_timeseries", "b2_july04_timeseries", "scatter", "ridgeline",
       "energy", "comparison_ablation", "bias_month_sky", "k_sensitivity"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(R.OUT / "paper_results.json"))
    ap.add_argument("--only", nargs="*", default=ALL, choices=ALL)
    args = ap.parse_args()
    style()
    P = load_results(Path(args.json))
    sams = p0_sams()
    if "sam_bank1" in args.only:
        fig_sam_bank1(sams)
    if "sam_bank2" in args.only:
        fig_sam_bank2(sams)
    if {"b1_july04_timeseries", "b2_july04_timeseries", "scatter"} & set(args.only):
        res, cache = clear_day_frames(sams)
        if "b1_july04_timeseries" in args.only:
            fig_ts_b1(res)
        if "b2_july04_timeseries" in args.only:
            fig_ts_b2(res, sams, cache)
        if "scatter" in args.only:
            for bank in ("B1", "B2"):
                for which in ("base", "shaded"):
                    fig_scatter(res, P, bank, which)
    if "ridgeline" in args.only:
        for bank in ("B1", "B2"):
            fig_ridgeline(P, bank)
    if "energy" in args.only:
        for bank in ("B1", "B2"):
            for period in ("clear", "full"):
                fig_energy(P, bank, period)
    if "comparison_ablation" in args.only:
        fig_comparison(P)
    if "bias_month_sky" in args.only:
        fig_bias(P)
    if "k_sensitivity" in args.only:
        fig_k(P)
    print(json.dumps(FACTS, indent=1, default=str))


if __name__ == "__main__":
    main()
