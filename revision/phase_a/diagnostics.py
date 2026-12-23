"""
Phase A diagnostics (read-only on project data; writes to revision/phase_a/out/diag/):

 1. Timing: what lag between modelled and measured power fits best, on the clear days,
    for the full day and for samples the SAM says are unshaded. Tests whether the
    empirical -30 min forecast shift behaves like a clock offset or like a shading fix.
 2. DC/AC: measured DC power (V x I per MPPT) vs allocated AC energy, implied inverter
    efficiency, and how the empirical derates (0.80 / 0.85) split into inverter and
    DC-side parts.
 3. Bank 1 anchor sensitivity: published SAM (anchor x = 532882.50) vs current code
    (x = 532882.00) on the clear-sky and full-period metrics.
 4. Bank 2 monthly energy error: published north-SAM-only run vs intended N+S run.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pvlib  # noqa: E402
from sklearn.metrics import mean_squared_error  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import pv_analysis_b2 as pva2  # noqa: E402
import pv_analysis_re as pva1  # noqa: E402
import reproduce as rp  # noqa: E402
from evaluate_all_days import evaluate_all_days  # noqa: E402

OUT = HERE / "out/diag"
OUT.mkdir(parents=True, exist_ok=True)
LAGS = list(range(-60, 20, 5))  # minutes; negative = forecast moved earlier (as in the notebooks)
report = {}


def clear_days():
    return pva1.find_clear_days(rp.CLEAR, threshold=0.85, ranking_mode="daylight_fraction",
                                latitude=rp.LAT, longitude=rp.LON, timestamp_tz="UTC",
                                daylight_altitude_deg=0.0)["Date"].tolist()


def beam_shadow_on_local_index(idx_local_naive, sam, utc_offset_h=3):
    """S_beam at the true solar position for a local-naive (UTC+3) index, as apply_shadows does."""
    utc = (idx_local_naive - pd.Timedelta(hours=utc_offset_h)).tz_localize("UTC")
    sp = pvlib.solarposition.get_solarposition(utc, rp.LAT, rp.LON)
    alt = (90.0 - sp["apparent_zenith"]).values
    az = sp["azimuth"].values
    s = np.ones(len(idx_local_naive))
    up = alt > 0.5
    ai = np.clip(np.round(alt[up]).astype(int), 0, sam.shape[0] - 1)
    zi = np.clip(np.round(az[up]).astype(int), 0, sam.shape[1] - 1)
    s[up] = sam[ai, zi]
    return pd.Series(s, index=idx_local_naive), pd.Series(alt, index=idx_local_naive)


def lag_scan(name, days, run_day, sam_for_mask):
    """run_day(d) -> (measured, base, shaded) on a local-naive 5-min index, forecast shift = 0."""
    rows = []
    per_day_best = []
    for d in days:
        meas, base, shad = run_day(d)
        sb, alt = sam_for_mask(meas.index)
        # sample is "clean" if the beam is unshaded at every true time the lag scan can pull from
        sb_win = pd.concat([sb.shift(int(L / 5)) for L in LAGS], axis=1).max(axis=1)
        clean = (sb_win < 0.05) & (alt > 10) & (meas > 10)
        day_rmse = {}
        for L in LAGS:
            k = int(L / 5)
            b, s = base.shift(k), shad.shift(k)
            day = meas > 10
            r = {"day": str(d), "lag": L,
                 "rmse_shaded_day": float(np.sqrt(mean_squared_error(meas[day], s[day].fillna(0)))),
                 "n_clean": int(clean.sum())}
            if clean.sum() >= 12:
                r["rmse_base_clean"] = float(np.sqrt(mean_squared_error(meas[clean], b[clean].fillna(0))))
                r["rmse_shaded_clean"] = float(np.sqrt(mean_squared_error(meas[clean], s[clean].fillna(0))))
            rows.append(r)
            day_rmse[L] = r
        best_day = min(LAGS, key=lambda L: day_rmse[L]["rmse_shaded_day"])
        best_clean = (min(LAGS, key=lambda L: day_rmse[L]["rmse_base_clean"])
                      if "rmse_base_clean" in day_rmse[0] else None)
        per_day_best.append({"day": str(d), "best_lag_shaded_fullday": best_day,
                             "best_lag_base_unshaded": best_clean, "n_clean": int(clean.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"lag_scan_{name}.csv", index=False)
    cols = [c for c in ("rmse_shaded_day", "rmse_base_clean", "rmse_shaded_clean") if c in df.columns]
    agg = df.groupby("lag")[cols].mean()
    return {
        "mean_rmse_by_lag": agg.round(1).to_dict(),
        "best_lag_mean_shaded_fullday": int(agg["rmse_shaded_day"].idxmin()),
        "best_lag_mean_base_unshaded": int(agg["rmse_base_clean"].idxmin()) if "rmse_base_clean" in agg else None,
        "best_lag_mean_shaded_unshaded": int(agg["rmse_shaded_clean"].idxmin()) if "rmse_shaded_clean" in agg else None,
        "per_day": per_day_best,
    }


def main():
    days = clear_days()

    # ---------------- 1. Timing ----------------
    c1 = rp.cfg_b1()
    c1.forecast_shift_minutes = 0.0
    sam1 = pva1.load_and_smooth_shadow_matrix(rp.SAM_B1, window_size=c1.window_size)
    pv1 = pva1.load_inverter_data(rp.PV, expected_interval_min=5.0)
    load = rp.cached_loader(rp.LAT, rp.LON)

    def run_b1(d):
        dd, fb, fw = pva1.pv_analysis(d, sam1, pv1, load(d), cfg=c1, plot=False)
        return dd["Power_W"].fillna(0), fb["output"].fillna(0), fw["output_shaded"].fillna(0)

    report["timing_B1"] = lag_scan("B1", days, run_b1, lambda idx: beam_shadow_on_local_index(idx, sam1))

    cn, cs = rp.cfg_b2(4.62 * 8 / 14), rp.cfg_b2(4.62 * 6 / 14)
    cn.forecast_shift_minutes = cs.forecast_shift_minutes = 0.0
    samn = pva2.load_and_smooth_shadow_matrix(rp.SAM_B2N, window_size=cn.window_size)
    sams = pva2.load_and_smooth_shadow_matrix(rp.SAM_B2S, window_size=cs.window_size)
    pv2 = pva2.load_inverter_data(rp.PV, expected_interval_min=5.0, energy_column="MPP2")

    def run_b2(d):
        df_extra = load(d)
        dn, fbn, fwn = pva2.pv_analysis(d, samn, pv2, df_extra.copy(), cfg=cn, plot=False)
        _, fbs, fws = pva2.pv_analysis(d, sams, pv2, df_extra.copy(), cfg=cs, plot=False)
        return (dn["Power_W"].fillna(0), (fbn["output"] + fbs["output"]).fillna(0),
                (fwn["output_shaded"] + fws["output_shaded"]).fillna(0))

    def mask_b2(idx):
        sn, alt = beam_shadow_on_local_index(idx, samn)
        ss, _ = beam_shadow_on_local_index(idx, sams)
        return pd.concat([sn, ss], axis=1).max(axis=1), alt

    report["timing_B2"] = lag_scan("B2", days, run_b2, mask_b2)

    # ---------------- 2. DC / AC ----------------
    raw = pd.read_excel(rp.PV, header=None, skiprows=[0, 1], usecols=[0, 1, 2, 3, 7, 8, 16, 17])
    raw.columns = ["t", "E_ac", "E_mpp1", "E_mpp2", "V1", "V2", "I1", "I2"]
    t = pd.to_datetime(raw["t"], format="%d.%m.%Y %H:%M", errors="coerce")
    if t.isna().mean() > 0.5:  # cells already stored as Excel datetimes
        t = pd.to_datetime(raw["t"], errors="coerce")
    raw["t"] = t
    raw = raw.dropna(subset=["t"]).set_index("t").apply(pd.to_numeric, errors="coerce")
    raw = raw["2021-04-01":"2021-09-30"]
    p_dc1, p_dc2 = raw.V1 * raw.I1, raw.V2 * raw.I2
    p_ac = raw.E_ac * 12.0
    ok = (p_dc1 + p_dc2 > 100) & (p_ac > 50)
    split_meas = (raw.E_mpp1 / raw.E_ac)[ok]
    split_dc = (p_dc1 / (p_dc1 + p_dc2))[ok]
    eta = (p_ac / (p_dc1 + p_dc2))[ok]
    bins = pd.cut((p_dc1 + p_dc2)[ok], [100, 500, 1000, 2000, 3000, 4000, 6000, 9000])
    report["dc_ac"] = {
        "n_samples": int(ok.sum()),
        "mpp1_share_vs_dc_ratio_median_abs_diff": float((split_meas - split_dc).abs().median()),
        "inverter_eta_energy_weighted": float(p_ac[ok].sum() / (p_dc1 + p_dc2)[ok].sum()),
        "inverter_eta_by_dc_power_W": {str(k): round(float(v), 4) for k, v in eta.groupby(bins).median().items()},
        "note": "V and I are 5-min logger values; AC is interval energy x 12. Ratios are indicative.",
    }

    # model DC (no derate, -30 min shift as used) vs measured DC and allocated AC, on unshaded samples
    def implied_factor(bank):
        if bank == "B1":
            c = rp.cfg_b1()
            c.system_efficiency = 1.0
            sam = sam1
            dc_meas = p_dc1
        else:
            c = None
            dc_meas = p_dc2
        rows = []
        for d in days:
            if bank == "B1":
                dd, fb, fw = pva1.pv_analysis(d, sam, pv1, load(d), cfg=c, plot=False)
                sb, alt = beam_shadow_on_local_index(dd.index, sam1)
                model = fw["output_shaded"]
            else:
                cn1, cs1 = rp.cfg_b2(4.62 * 8 / 14), rp.cfg_b2(4.62 * 6 / 14)
                cn1.system_efficiency = cs1.system_efficiency = 1.0
                df_extra = load(d)
                dd, _, fwn = pva2.pv_analysis(d, samn, pv2, df_extra.copy(), cfg=cn1, plot=False)
                _, _, fws = pva2.pv_analysis(d, sams, pv2, df_extra.copy(), cfg=cs1, plot=False)
                sb, alt = mask_b2(dd.index)
                model = fwn["output_shaded"] + fws["output_shaded"]
            # the notebooks shift forecasts by -30 min; the beam mask must follow the true times
            sb_true = sb.shift(-6)
            clean = (sb_true < 0.02) & (alt.shift(-6) > 15) & (dd["Power_W"] > 200)
            dcm = dc_meas.reindex(dd.index)
            rows.append(pd.DataFrame({"meas_ac": dd["Power_W"][clean], "meas_dc": dcm[clean],
                                      "model_dc": model[clean]}))
        x = pd.concat(rows).dropna()
        return {"n": len(x),
                "meas_dc_over_model_dc": round(float(x.meas_dc.sum() / x.model_dc.sum()), 3),
                "meas_ac_over_model_dc": round(float(x.meas_ac.sum() / x.model_dc.sum()), 3),
                "meas_ac_over_meas_dc": round(float(x.meas_ac.sum() / x.meas_dc.sum()), 3)}

    report["implied_factor_B1_used_0.80"] = implied_factor("B1")
    report["implied_factor_B2_used_0.85"] = implied_factor("B2")

    # ---------------- 3. Bank 1 anchor sensitivity ----------------
    sam1_new = pva1.load_and_smooth_shadow_matrix(HERE / "out/sam/SE_regen.csv", window_size=(3, 3))
    c1 = rp.cfg_b1()
    out = {}
    for label, sam in [("published_anchor_532882.50", sam1), ("current_anchor_532882.00", sam1_new)]:
        rows, R, B, S = [], [], [], []
        for d in days:
            dd, fb, fw = pva1.pv_analysis(d, sam, pv1, load(d), cfg=c1, plot=False)
            rows.append(pva1.compute_metrics(dd, fb, fw, 5.0))
            R += list(dd["Power_W"].fillna(0)); B += list(fb["output"].fillna(0)); S += list(fw["output_shaded"].fillna(0))
        cs_ = rp.clear_summary(pd.DataFrame(rows), R, B, S)
        res, r, b, s = evaluate_all_days("2021-05-01", "2021-09-30", sam, pv1, load, cfg=c1)
        fs_ = rp.full_summary(res, r, b, s)
        out[label] = {"clear_RMSE_s": round(cs_["RMSE_s"], 1), "clear_Eerr_s": round((cs_["E_s"] / cs_["E_real"] - 1) * 100, 2),
                      "full_RMSE_s": round(fs_["RMSE_s"], 1), "full_R2_s": round(fs_["R2_s"], 3),
                      "full_Eerr_s": round(fs_["Eerr_s"], 2)}
    report["anchor_sensitivity_B1"] = out

    # ---------------- 4. Bank 2 monthly, published vs intended ----------------
    mon = {}
    for label, f in [("published_northSAM_only", "B2_full_per_day_northonly.csv"), ("intended_N+S", "B2_full_per_day_NS.csv")]:
        df = pd.read_csv(HERE / "out" / f, parse_dates=["Date"])
        g = df.groupby(df.Date.dt.month)[["Real_Wh", "Base_Wh", "Shaded_Wh"]].sum()
        mon[label] = ((g.Shaded_Wh / g.Real_Wh - 1) * 100).round(1).to_dict()
    df = pd.read_csv(HERE / "out/B1_full_per_day.csv", parse_dates=["Date"])
    g = df.groupby(df.Date.dt.month)[["Real_Wh", "Shaded_Wh"]].sum()
    mon["B1"] = ((g.Shaded_Wh / g.Real_Wh - 1) * 100).round(1).to_dict()
    report["monthly_shaded_energy_error_pct"] = mon

    (OUT / "diagnostics_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("timing")}, indent=2, default=str))
    for k in ("timing_B1", "timing_B2"):
        t = report[k]
        print(k, {kk: t[kk] for kk in t if kk.startswith("best")})
        print("  per-day:", [(p["day"], p["best_lag_shaded_fullday"], p["best_lag_base_unshaded"], p["n_clean"]) for p in t["per_day"]])


if __name__ == "__main__":
    main()
