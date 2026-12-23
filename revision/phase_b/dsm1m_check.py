"""
Why the 1 m 2.5D surface model (A_dsm25d_1m) fits Bank 1 so well on the clear days (Sec 5.5).

1. Is it an artefact of the surface? Empty columns and pits of the 1 m surface east of Bank 1, and
   the same surface with holes and pits filled as a conventional DSM would be (clear-day RMSE).
2. Where the gain comes from: the midday error (11:00-15:00 labels) of each clear day for the paper
   model P0, the 2 m and the 1 m surface, with the sun position at 13:00.
3. Shading or something else (snow)? On the low-sun days (sun below 40 deg at midday), the ratio
   measured / unshaded model over 10:00-16:00 against the same ratio of each model: tree shading
   gives sharp dips whose timing the geometry must reproduce.
Writes out/dsm1m_check.json (values rounded as quoted in the text).
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import run_paper as RP  # noqa: E402
import runner as R  # noqa: E402
import sam_variants as SV  # noqa: E402

P = SV.PAPER
CFG = {"P0": P, "dsm2m": replace(P, dsm25d=True),
       "dsm1m": replace(P, dsm25d=True, voxel_size=1.0, api_cell=2.0, b2_skip=2.0)}   # as A_dsm25d_1m
ANCHOR = np.array([532882.5, 6983507.0])
LOW_SUN_DEG = 40.0


def frames(sams):
    res = R.evaluate(sams, R.PAPER_EVAL, periods=("clear",), banks=("B1",))[("B1", "clear")]
    fr = res["frame"]
    return fr[fr.daytime], res


def surface(pts, cls, origin, vs):
    cg, dg, smin, dims = SV.voxelize(pts, cls, vs, api_cell=2.0 if vs < 2 else None, origin=origin)
    occ, gnd = cg > 0, cg == SV.g.GROUND_CLASS
    nz = cg.shape[2]
    top = np.where(occ.any(axis=2), nz - 1 - np.argmax(occ[:, :, ::-1], axis=2), -1)
    ground = np.where(gnd.any(axis=2), nz - 1 - np.argmax(gnd[:, :, ::-1], axis=2), -1)
    return cg, dg, smin, dims, top, ground


def main():
    sams = {k: RP.get_sams(c)[0] for k, c in CFG.items()}
    out = {"south_sector_B1_mean_S": {k: {f"alt{a0}_{a1}": round(float(s["B1"].values[a0:a1 + 1, 150:241].mean()), 2)
                                          for a0, a1 in ((21, 30), (31, 40))} for k, s in sams.items()}}

    # 1. the surface east of Bank 1, and the filled 1 m surface
    pts, cls = SV.g.load_and_prepare_lidar(str(SV.LIDAR_DEFAULT), relevant_classes=SV.g.RELEVANT_CLASSES)
    origin = pts.min(axis=0)
    x0, x1, y0, y1 = SV.BOX_200
    keep = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    surf = {}
    for vs in (2.0, 1.0):
        cg, dg, smin, dims, top, ground = surface(pts[keep], cls[keep], origin, vs)
        cx = smin[0] + (np.arange(dims[0]) + 0.5) * vs
        cy = smin[1] + (np.arange(dims[1]) + 0.5) * vs
        X, Y = np.meshgrid(cx, cy, indexing="ij")
        d = np.hypot(X - ANCHOR[0], Y - ANCHOR[1])
        az = (np.degrees(np.arctan2(X - ANCHOR[0], Y - ANCHOR[1])) + 360) % 360
        sec = (d >= 8) & (d <= 40) & (az >= 60) & (az <= 150) & (top >= 0)
        surf[vs] = (cg, dg, smin, dims, top)
        out[f"surface_east_{vs:.0f}m"] = {"median_height_above_ground_m": round(float(np.median((top - ground)[sec] * vs))),
                                         "empty_columns_pct": round(100 * float((top < 0)[(d >= 8) & (d <= 40) & (az >= 60) & (az <= 150)].mean()), 1)}
    cg, dg, smin, dims, top = surf[1.0]
    filled = np.where(top < 0, np.nan, top.astype(float))
    for _ in range(5):
        nb = ndimage.generic_filter(np.nan_to_num(filled, nan=-1), np.max, size=3)
        filled = np.where(np.isnan(filled) & (nb >= 0), nb, filled)
    filled = np.maximum(ndimage.grey_closing(np.nan_to_num(filled, nan=-1), size=(3, 3)), top).astype(int)
    z = np.arange(cg.shape[2])[None, None, :]
    cfg = CFG["dsm1m"]
    # the 1 m surface as in A_dsm25d_1m (vegetation never skipped), plus the voxels that fill holes and pits
    # (opaque; they lie away from the panels, so whether they could be skipped does not matter)
    cgm, dgm = SV.apply_modes(cg, dg, cfg)
    cgf = cgm.copy()
    cgf[(z <= filled[:, :, None]) & (cgm == 0)] = SV.g.BUILDING_CLASS
    sams_f = {}
    for bank in ("B1", "B2N", "B2S"):
        ap = SV.array_points(bank, pts, cls, smin, cfg)
        sams_f[bank] = SV.sweep(ap, smin, cfg.voxel_size, dims, cgf, dgm, 1.0, cfg.n_cone,
                                cfg.b1_skip if bank == "B1" else cfg.b2_skip, alt_ceiling=cfg.alt_ceiling, wrap_col=cfg.wrap_col)
    _, res_f = frames(sams_f)
    out["filled_1m"] = {"columns_raised_pct": round(100 * float((filled > top).mean()), 1),
                        "B1_clear_RMSE": round(res_f["RMSE_shaded_pooled"], 1)}

    # 2. and 3. per clear day
    fr, res = {}, {}
    for k, s in sams.items():
        fr[k], res[k] = frames(s)
    out["B1_clear_RMSE"] = {k: round(v["RMSE_shaded_pooled"], 1) for k, v in res.items()}
    out["filled_1m"]["dRMSE"] = round(out["filled_1m"]["B1_clear_RMSE"] - out["B1_clear_RMSE"]["dsm1m"], 1)
    days, low = {}, []
    for day in sorted(set(fr["P0"].index.date)):
        t = pd.Timestamp(f"{day} 13:30") - pd.Timedelta(hours=3)        # label 13:00 + 30 min shift, in UTC
        sp = pvlib.solarposition.get_solarposition(pd.DatetimeIndex([t.tz_localize("UTC")]), R.LAT, R.LON).iloc[0]
        rec = {"sun_elevation_deg": round(float(sp["apparent_elevation"]), 1), "sun_azimuth_deg": round(float(sp["azimuth"]), 1)}
        for k in CFG:
            y = fr[k].loc[str(day)]
            mid = y[(y.index.hour >= 11) & (y.index.hour < 15)]
            rec[f"midday_error_{k}_W"] = round(float((mid.shaded - mid.real).mean()))
            rec[f"excess_{k}_Wh"] = round(float((y.shaded - y.real).sum() * 5 / 60))
        if rec["sun_elevation_deg"] < LOW_SUN_DEG:
            low.append(str(day))
            w = {k: fr[k].loc[str(day)] for k in CFG}
            w = {k: v[(v.index.hour >= 10) & (v.index.hour < 16)] for k, v in w.items()}
            meas = (w["P0"].real / w["P0"].base).clip(0, 1.5)
            rec["measured_ratio_min"] = round(float(meas.min()), 2)
            rec["measured_ratio_mean"] = round(float(meas.mean()), 2)
            for k in CFG:
                mod = (w[k].shaded / w[k].base).clip(0, 1.5)
                rec[f"ratio_mean_{k}"] = round(float(mod.mean()), 2)
                rec[f"r_{k}"] = round(float(np.corrcoef(meas, mod)[0, 1]), 2)
        days[str(day)] = rec
    out["days"] = days
    out["low_sun_days"] = low

    def span(key, sel):
        """Range over the days, in the form quoted: angles in whole degrees, ratios in percent."""
        vals = [days[d][key] for d in sel]
        if key.startswith(("sun_", "measured_ratio", "ratio_mean")):
            f = (lambda v: int(round(100 * v))) if "ratio" in key else (lambda v: int(round(v)))
            vals = [f(v) for v in vals]
        return {"min": min(vals), "max": max(vals)}
    summer = [d for d in days if d not in low]
    out["low_sun"] = {k: span(k, low) for k in ("sun_elevation_deg", "sun_azimuth_deg", "measured_ratio_min", "measured_ratio_mean",
                                                "ratio_mean_P0", "ratio_mean_dsm1m", "r_P0", "r_dsm1m",
                                                "midday_error_P0_W", "midday_error_dsm1m_W", "midday_error_dsm2m_W")}
    out["summer"] = {k: span(k, summer) for k in ("sun_elevation_deg", "midday_error_P0_W", "midday_error_dsm1m_W")}
    tot = sum(days[d]["excess_P0_Wh"] for d in days)
    out["low_sun"]["share_of_P0_excess_energy_pct"] = round(100 * sum(days[d]["excess_P0_Wh"] for d in low) / tot)
    (HERE / "out/dsm1m_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "days"}, indent=1))


if __name__ == "__main__":
    main()
