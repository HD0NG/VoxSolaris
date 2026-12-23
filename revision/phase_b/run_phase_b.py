"""
Phase B experiments. Resumable: results are appended to out/phase_b_results.json.

 1. Reconciliation: published numbers -> v2 baseline, one fix at a time.
 2. Comparison and ablation (E.8, R1.1, R1.2): 2.5D surface model, opaque-vegetation voxels,
    Beer-Lambert voxels, buildings only, solar-disc rays 1/6/16, SAM smoothing off,
    single array point.
 3. Sensitivity (R1.8, R1.10, X.18, X.19, X.23): extinction coefficient, voxel size,
    Bank 1 anchor, domain crop, derate, time shift, daytime definition (R1.11).
 4. Breakdowns of the v2 baseline (R1.14): monthly and by daily sky condition.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import runner as R  # noqa: E402
import sam_variants as SV  # noqa: E402

RES_PATH = R.OUT / "phase_b_results.json"
CLEAR8 = [pd.Timestamp(d).date() for d in ("2021-04-16", "2021-04-17", "2021-04-19", "2021-05-12",
                                          "2021-05-13", "2021-07-03", "2021-07-04", "2021-09-27")]
results = json.loads(RES_PATH.read_text()) if RES_PATH.exists() else {}

PUBLISHED = {
    "B1_clear": dict(RMSE_base=628.44, RMSE_shaded=312.77, MBE_shaded=96.12, R2_shaded=0.859, Eerr_shaded=9.33),
    "B2_clear": dict(RMSE_base=689.44, RMSE_shaded=297.70, MBE_shaded=27.34, R2_shaded=0.891, Eerr_shaded=2.92),
    "B1_full": dict(RMSE_base=548.86, RMSE_shaded=416.72, MBE_shaded=-48.58, R2_shaded=0.661, Eerr_shaded=-6.72),
    "B2_full": dict(RMSE_base=635.05, RMSE_shaded=470.65, MBE_shaded=-46.76, R2_shaded=0.614, Eerr_shaded=-5.93),
}


def save():
    RES_PATH.write_text(json.dumps(results, indent=1, default=str))


def use_store(path: Path):
    """Point record / sam_run / breakdown at another results file (run_paper.py has its own)."""
    global RES_PATH, results
    RES_PATH = path
    results = json.loads(path.read_text()) if path.exists() else {}


def sdiff_info(sams, ec):
    return {a: round(R.hemisphere_factor(R.smooth(sams[a], ec.window[a]), True), 4) for a in sams}


def record(name, sams, ec, note="", sam_tag="stored", periods=("clear", "full"), days_override=None):
    if name in results:
        print(f"skip {name} (done)")
        return None
    t0 = time.time()
    res = R.evaluate(sams, ec, periods=periods, days_override=days_override)
    entry = {"note": note, "sam": sam_tag, "eval": asdict(ec), "S_diff": sdiff_info(sams, ec)}
    for (bank, period), v in res.items():
        h = {k: round(float(x), 4) for k, x in v["headline"].items()}
        h["RMSE_shaded_dailymean"] = round(v["RMSE_shaded_dailymean"], 2)
        h["RMSE_base_dailymean"] = round(v["RMSE_base_dailymean"], 2)
        entry[f"{bank}_{period}"] = h
    results[name] = entry
    save()
    print(f"done {name} in {time.time() - t0:.0f}s: " +
          ", ".join(f"{k} RMSE {entry[k]['RMSE_shaded']:.1f} Eerr {entry[k]['Eerr_shaded']:+.1f}"
                    for k in entry if k[:2] in ("B1", "B2")), flush=True)
    return res


def sam_run(name, cfg: SV.SamConfig, note, ec=None):
    if name in results:
        print(f"skip {name} (done)")
        return
    sams = SV.make_sams(cfg, out_dir=R.OUT / "sams" / name)
    record(name, sams, ec or R.EvalConfig(), note=note, sam_tag=cfg.tag())


def main():
    stored = R.stored_sams()
    v2 = R.EvalConfig()

    # ---------------- 1. reconciliation ----------------
    record("r1_legacy_site", stored, R.EvalConfig(sdiff_fix=False, convention="legacy"),
           "Published conventions; Bank 2 N+S; one irradiance loader (site, cached CSV) for all runs")
    record("r1b_legacy_station_B2full", stored,
           R.EvalConfig(sdiff_fix=False, convention="legacy", loader="station_build"),
           "As r1 but the notebook's station loader (only B2_full is meaningful)", periods=("full",))
    record("r2_legacy_sdiff_fixed", stored, R.EvalConfig(sdiff_fix=True, convention="legacy"),
           "r1 + corrected hemisphere-factor index")
    res_v2 = record("v2_baseline", stored, v2,
                    "r2 + pooled metrics for all tables, energy over all samples (v2 baseline)")
    record("v2_daytime_elev0", stored, replace(v2, daytime="elev0"), "v2 with daytime = solar elevation > 0 deg")
    record("v2_daytime_elev5", stored, replace(v2, daytime="elev5"), "v2 with daytime = solar elevation > 5 deg")

    # ---------------- 2. comparison / ablation ----------------
    sam_run("A_dsm25d_2m", SV.SamConfig(dsm25d=True), "2.5D surface model (DSM extruded down, all opaque), 2 m")
    sam_run("A_dsm25d_1m", SV.SamConfig(dsm25d=True, voxel_size=1.0, api_cell=2.0),
            "2.5D surface model, 1 m raster")
    sam_run("A_voxel_opaque_veg", SV.SamConfig(veg_mode="opaque"), "Voxels, vegetation opaque")
    sam_run("A_buildings_only", SV.SamConfig(veg_mode="none"), "Voxels, vegetation removed")
    sam_run("A_ncone1", SV.SamConfig(n_cone=1), "Beer-Lambert voxels, disc centre ray only")
    sam_run("A_ncone16", SV.SamConfig(n_cone=16), "Beer-Lambert voxels, 16 disc rays")
    sam_run("A_centre_point", SV.SamConfig(points="centre"), "Beer-Lambert voxels, one point per array")
    record("A_no_smoothing", stored, replace(v2, window={"B1": (1, 1), "B2N": (1, 1), "B2S": (1, 1)}),
           "Published SAMs without the angular smoothing filter")
    if "A_ncone1_no_smoothing" not in results:
        sams = SV.make_sams(SV.SamConfig(n_cone=1), out_dir=R.OUT / "sams" / "A_ncone1_no_smoothing")
        record("A_ncone1_no_smoothing", sams, replace(v2, window={"B1": (1, 1), "B2N": (1, 1), "B2S": (1, 1)}),
               "Disc centre ray only and no smoothing", sam_tag="n_cone=1")

    # ---------------- 3. sensitivity ----------------
    for km in (0.5, 0.75, 1.1208, 1.5, 2.0):
        sam_run(f"S_k_x{km}", SV.SamConfig(k_mult=km),
                f"Extinction coefficient x{km} (k = {0.2404 * km:.3f}; x1.1208 = paper value 0.269)")
    sam_run("S_voxel_1m", SV.SamConfig(voxel_size=1.0, api_cell=2.0), "1 m voxels, penetration index on 2 m columns")
    sam_run("S_voxel_4m", SV.SamConfig(voxel_size=4.0), "4 m voxels, penetration index on 4 m columns")
    sam_run("S_b1_anchor_current", SV.SamConfig(b1_anchor=(532882.00, 6983507.00)),
            "Bank 1 anchor as in the current code (0.5 m west)")
    sam_run("S_crop_300m", SV.SamConfig(crop=(532735.0, 533035.0, 6983360.0, 6983660.0)),
            "Scene cropped to 300 x 300 m around the house (edges 150 m W/N as before, 150 m E/S instead of 350 m)")
    for thr in ("0.60", "0.80"):
        sam_run(f"S_reclass_seed{thr}", SV.SamConfig(lidar=str(R.OUT / f"lidar/reclassified_seed{thr}.laz")),
                f"Building reclassification seed threshold {thr} (as run 0.70); arrays placed as run")
    for d in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        record(f"S_derate_{d:.2f}", stored, replace(v2, derate={"B1": d, "B2": d}), f"Derate {d:.2f} for both banks")
    for s in (0, -15, -45, -60):
        record(f"S_shift_{s}", stored, replace(v2, shift_min=float(s)), f"Time shift {s} min")

    # ---------------- 3b. follow-ups ----------------
    sam_run("S_crop_300m_fixedgrid", SV.SamConfig(crop=(532735.0, 533035.0, 6983360.0, 6983660.0), origin_shift=(1e-9, 0, 0)),
            "Scene cropped to 300 x 300 m, grid origin kept as run")
    for dx, dy in ((0.5, 0), (0, 0.5), (1.0, 0), (0, 1.0), (1.0, 1.0), (0.5, 0.5), (1.5, 0.5), (0.5, 1.5)):
        sam_run(f"S_grid_{dx}_{dy}", SV.SamConfig(origin_shift=(dx, dy, 0.0)),
                f"Voxel grid origin shifted by ({dx}, {dy}) m, arrays fixed")
    for dx, dy in ((0.5, 0), (0, 0.5), (0.5, 0.5)):
        sam_run(f"S_grid_dsm1m_{dx}_{dy}", SV.SamConfig(dsm25d=True, voxel_size=1.0, api_cell=2.0, origin_shift=(dx, dy, 0.0)),
                f"2.5D 1 m surface model, grid origin shifted by ({dx}, {dy}) m")
    record("S_diffuse_moon_spencer", stored, replace(v2, diffuse_weight="moon_spencer"),
           "Hemisphere factor weighted with an overcast (Moon-Spencer) sky instead of an isotropic sky")

    # ---------------- 4. breakdowns ----------------
    breakdown("breakdowns", stored, v2)
    breakdown("breakdowns_moon_spencer", stored, replace(v2, diffuse_weight="moon_spencer"))

    # ---------------- 5. follow-ups to the co-author replies (13 Oct) ----------------
    record("F_clear8_sza80", stored, v2,
           "Clear days ranked with the detection's own cutoff (zenith < 80 deg): 8 days, 9 Jun and 26 Jul drop out",
           periods=("clear",), days_override={"clear": CLEAR8})
    record("F_poa_kernel", stored, replace(v2, diffuse_kernel="poa"),
           "Diffuse factor weighted by the panel's view of the sky (cosine of incidence), output x T_eff as run")
    record("F_inchain", stored, replace(v2, chain="inchain"),
           "Shading inside the FMI chain (dni/dhi_shading hooks): after transposition, before reflection losses, "
           "panel temperature and Huld; ground-reflected not shaded")
    record("F_inchain_poa", stored, replace(v2, chain="inchain", diffuse_kernel="poa"),
           "In-chain shading with the panel-view diffuse factor")
    record("F_inchain_poa_cs", stored, replace(v2, chain="inchain_cs", diffuse_kernel="poa"),
           "In-chain shading, panel-view diffuse factor, circumsolar diffuse shaded with the beam factor")
    record("F_close_mount_rederated", stored, replace(v2, temp_model="close_mount", derate={"B1": 0.872, "B2": 0.921}),
           "King close-roof-mount constants; derates re-estimated on the same unshaded clear-sky samples (0.872/0.921)")
    breakdown("breakdowns_inchain_poa_cs", stored, replace(v2, chain="inchain_cs", diffuse_kernel="poa"))


def breakdown(key, sams, ec, res=None):
    """Monthly and daily-sky-condition breakdown of the full period for one configuration."""
    if key in results:
        return
    res = res if res is not None else R.evaluate(sams, ec, periods=("full",))
    loc = pvlib.location.Location(*R.STATION)
    cache = R.base_cache("site_cached", R.full_days())
    kt = {}
    for d in R.full_days():
        f = cache[("B1", d)]
        cs = loc.get_clearsky(f.index, model="ineichen")["ghi"]
        up = (90 - f["apparent_zenith"]) > 5
        kt[pd.Timestamp(d)] = float(f["ghi"][up].clip(lower=0).sum() / cs[up].sum())
    out = {}
    for bank in ("B1", "B2"):
        fr = res[(bank, "full")]["frame"].copy()
        fr["month"] = fr["day"].dt.month
        fr["kt"] = fr["day"].map(kt)
        fr["sky"] = pd.cut(fr["kt"], [0, 0.4, 0.7, 2], labels=["overcast", "partly", "clear"])
        for grp in ("month", "sky"):
            rows = {}
            for k, x in fr.groupby(grp):
                y = x[x.daytime]
                e = lambda c: x[c].clip(lower=0).sum() * 5 / 60 / 1000
                rows[str(k)] = {
                    "n_days": int(x["day"].nunique()),
                    "E_real_kWh": round(e("real"), 1),
                    "Eerr_base_pct": round((e("base") / e("real") - 1) * 100, 1),
                    "Eerr_shaded_pct": round((e("shaded") / e("real") - 1) * 100, 1),
                    "RMSE_base": round(float(np.sqrt(((y.base - y.real) ** 2).mean())), 1),
                    "RMSE_shaded": round(float(np.sqrt(((y.shaded - y.real) ** 2).mean())), 1),
                    "MBE_shaded": round(float((y.shaded - y.real).mean()), 1),
                }
            out[f"{bank}_{grp}"] = rows
    results[key] = out
    save()
    print(f"done {key}", flush=True)


if __name__ == "__main__":
    main()
