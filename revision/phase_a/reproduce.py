"""
Phase A check: reproduce the published headline numbers (Tables 2-4 and the 4 July
case) from the stored inputs, using the settings found in the four analysis notebooks.

No figures are written and nothing outside revision/phase_a/out/ is touched.
Run from the VoxSolaris2 root:
    python revision/phase_a/reproduce.py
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pv_analysis_b2 as pva2  # noqa: E402
import pv_analysis_re as pva1  # noqa: E402
from build_extra_data import make_extra_data_loader  # noqa: E402
from evaluate_all_days import evaluate_all_days  # noqa: E402

OUT = ROOT / "revision/phase_a/out"
OUT.mkdir(parents=True, exist_ok=True)

RAD = ROOT / "data/pvdata/Kuopio Savilahti 1.4.2021 - 1.10.2021_rad.csv"
TW = ROOT / "data/pvdata/Kuopio Savilahti 1.4.2021 - 1.10.2021_temp_wind.csv"
CLEAR = ROOT / "data/Clear_sky_minutes_kuopio_RH16.txt"
PV = ROOT / "data/pvdata/pv_21.xlsx"
SAM_B1 = ROOT / "results/shadow_matrix_results_SE_pro/shadow_attenuation_matrix_conecasting_SE_v10.csv"
SAM_B2N = ROOT / "results/shadow_matrix_results_W_pro/shadow_attenuation_matrix_conecasting_W_north_v3.csv"
SAM_B2S = ROOT / "results/shadow_matrix_results_W_pro/shadow_attenuation_matrix_conecasting_W_south_v3.csv"

LAT, LON = 62.979849, 27.648656
STATION_LAT, STATION_LON = 62.8924, 27.6353

PUBLISHED = {
    "B1_clear": dict(RMSE_b=628.44, RMSE_s=312.77, MAE_b=476.48, MAE_s=195.31, MBE_b=466.87, MBE_s=96.12,
                     R2_b=0.432, R2_s=0.859, E_real=134.05, E_b=201.56, E_s=146.56),
    "B2_clear": dict(RMSE_b=689.44, RMSE_s=297.70, MAE_b=518.19, MAE_s=218.18, MBE_b=499.71, MBE_s=27.34,
                     R2_b=0.431, R2_s=0.891, E_real=149.39, E_b=224.20, E_s=153.75),
    "B1_full": dict(RMSE_b=548.86, RMSE_s=416.72, MAE_b=362.78, MAE_s=247.20, MBE_b=202.18, MBE_s=-48.58,
                    R2_b=0.413, R2_s=0.661, Eerr_b=28.73, Eerr_s=-6.72,
                    dRMSE_b=505.9, dRMSE_s=379.2),
    "B2_full": dict(RMSE_b=635.05, RMSE_s=470.65, MAE_b=412.09, MAE_s=286.76, MBE_b=259.67, MBE_s=-46.76,
                    R2_b=0.298, R2_s=0.614, Eerr_b=34.50, Eerr_s=-5.93,
                    dRMSE_b=584.1, dRMSE_s=426.6),
    "B1_0704": dict(RMSE_b=427.87, RMSE_s=187.35, R2_b=0.77, R2_s=0.96),
}


# ---------------------------------------------------------------------------
# Configuration as found in the notebooks (cell 2 of each)
# ---------------------------------------------------------------------------

def cfg_b1(module=pva1):
    return module.SiteConfig(
        latitude=LAT, longitude=LON, tilt_deg=12.0, azimuth_deg=170.0,
        nominal_power_kw=3.96, system_efficiency=0.8, local_tz="Europe/Helsinki",
        inverter_utc_offset_hours=3, forecast_shift_minutes=-30, window_size=(3, 3),
        interval="5min", interval_minutes=5.0,
    )


def cfg_b2(nominal_kw, module=pva2):
    return module.SiteConfig(
        latitude=LAT, longitude=LON, tilt_deg=20.0, azimuth_deg=260.0,
        nominal_power_kw=nominal_kw, system_efficiency=0.85, local_tz="Europe/Helsinki",
        inverter_utc_offset_hours=3, window_size=(2, 2), interval="5min",
        interval_minutes=5.0, forecast_shift_minutes=-30,
    )


def replace_dni_with_computed(df_extra, latitude, longitude):
    """Copy of the notebook helper (identical in all four notebooks)."""
    solpos = pvlib.solarposition.get_solarposition(df_extra.index, latitude, longitude)
    dni = pvlib.irradiance.dni(ghi=df_extra["ghi"], dhi=df_extra["dhi"], zenith=solpos["apparent_zenith"])
    df_extra["dni_cams"] = df_extra["dni"].copy()
    df_extra["dni"] = dni.clip(lower=0)
    return df_extra


def cached_loader(lat, lon):
    def _load(date_obj):
        df = pva1.load_extra_data_csv(ROOT / f"output/extra_data_{date_obj}.csv")
        return replace_dni_with_computed(df, lat, lon)
    return _load


# ---------------------------------------------------------------------------
# Summaries matching the notebook conventions
# ---------------------------------------------------------------------------

def clear_summary(results_df, real, base, shad):
    """print_performance_summary: daily means for RMSE/MAE/MBE, pooled R2 on real > 10 W."""
    r, b, s = (np.asarray(x, float) for x in (real, base, shad))
    m = r > 10.0
    return dict(
        RMSE_b=results_df.RMSE_Base.mean(), RMSE_s=results_df.RMSE_Shaded.mean(),
        MAE_b=results_df.MAE_Base.mean(), MAE_s=results_df.MAE_Shaded.mean(),
        MBE_b=results_df.MBE_Base.mean(), MBE_s=results_df.MBE_Shaded.mean(),
        R2_b=r2_score(r[m], b[m]), R2_s=r2_score(r[m], s[m]),
        E_real=results_df.Real_Wh.sum() / 1000, E_b=results_df.Base_Wh.sum() / 1000,
        E_s=results_df.Shaded_Wh.sum() / 1000,
        pooled_RMSE_b=float(np.sqrt(mean_squared_error(r[m], b[m]))),
        pooled_RMSE_s=float(np.sqrt(mean_squared_error(r[m], s[m]))),
    )


def full_summary(results_df, r, b, s):
    r, b, s = (np.asarray(x, float) for x in (r, b, s))
    er = results_df.Real_Wh.sum()
    return dict(
        RMSE_b=float(np.sqrt(mean_squared_error(r, b))), RMSE_s=float(np.sqrt(mean_squared_error(r, s))),
        MAE_b=mean_absolute_error(r, b), MAE_s=mean_absolute_error(r, s),
        MBE_b=float(np.mean(b - r)), MBE_s=float(np.mean(s - r)),
        R2_b=r2_score(r, b), R2_s=r2_score(r, s),
        Eerr_b=(results_df.Base_Wh.sum() - er) / er * 100, Eerr_s=(results_df.Shaded_Wh.sum() - er) / er * 100,
        dRMSE_b=results_df.RMSE_Base.mean(), dRMSE_s=results_df.RMSE_Shaded.mean(),
        n_days=len(results_df),
    )


def compare(name, got):
    pub = PUBLISHED[name]
    rows = {k: {"published": pub[k], "reproduced": round(float(got[k]), 4),
                "diff": round(float(got[k]) - pub[k], 4)} for k in pub}
    extra = {k: round(float(v), 4) for k, v in got.items() if k not in pub}
    return {"metrics": rows, "extra": extra}


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def main():
    report = {}

    c1 = cfg_b1()
    clear_days = pva1.find_clear_days(
        CLEAR, threshold=0.85, ranking_mode="daylight_fraction",
        latitude=LAT, longitude=LON, timestamp_tz="UTC", daylight_altitude_deg=0.0,
    )
    report["clear_days"] = sorted(str(d) for d in clear_days["Date"])

    sam_b1 = pva1.load_and_smooth_shadow_matrix(SAM_B1, window_size=c1.window_size)
    pv1 = pva1.load_inverter_data(PV, expected_interval_min=5.0)
    load1 = cached_loader(LAT, LON)

    # --- Bank 1 clear-sky (main_analysis_b1_f.ipynb c19) ---
    rows, R, B, S = [], [], [], []
    for d in clear_days["Date"]:
        dd, fb, fw = pva1.pv_analysis(d, sam_b1, pv1, load1(d), cfg=c1, plot=False)
        rows.append({"Date": str(d), **pva1.compute_metrics(dd, fb, fw, c1.interval_minutes)})
        R += list(dd["Power_W"].fillna(0).values)
        B += list(fb["output"].fillna(0).values)
        S += list(fw["output_shaded"].fillna(0).values)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "B1_clear_per_day.csv", index=False)
    report["B1_clear"] = compare("B1_clear", clear_summary(df, R, B, S))

    # --- Bank 1, 4 July (c15-16) ---
    d0704 = pd.Timestamp("2021-07-04").date()
    dd, fb, fw = pva1.pv_analysis(d0704, sam_b1, pv1, load1(d0704), cfg=c1, plot=False)
    m = pva1.compute_metrics(dd, fb, fw, c1.interval_minutes)
    report["B1_0704"] = compare("B1_0704", {"RMSE_b": m["RMSE_Base"], "RMSE_s": m["RMSE_Shaded"],
                                            "R2_b": m["R2_Base"], "R2_s": m["R2_Shaded"]})

    # --- Bank 1 full period (main_analysis_b1_re.ipynb c9) ---
    res, r, b, s = evaluate_all_days("2021-05-01", "2021-09-30", sam_b1, pv1, load1, cfg=c1,
                                     output_csv=str(OUT / "B1_full_per_day.csv"))
    report["B1_full"] = compare("B1_full", full_summary(res, r, b, s))

    # --- Bank 2 ---
    cn, cs, cc = cfg_b2(4.62 * 8 / 14), cfg_b2(4.62 * 6 / 14), cfg_b2(4.62)
    sam_n = pva2.load_and_smooth_shadow_matrix(SAM_B2N, window_size=cn.window_size)
    sam_s = pva2.load_and_smooth_shadow_matrix(SAM_B2S, window_size=cs.window_size)
    pv2 = pva2.load_inverter_data(PV, expected_interval_min=5.0, energy_column="MPP2")

    def bank2(d, excel_df, df_extra):
        dn, fbn, fwn = pva2.pv_analysis(d, sam_n, excel_df, df_extra, cfg=cn, plot=False)
        _, fbs, fws = pva2.pv_analysis(d, sam_s, excel_df, df_extra, cfg=cs, plot=False)
        fb = fbn.copy()
        fb["output"] = fbn["output"] + fbs["output"]
        fw = fwn.copy()
        fw["output_shaded"] = fwn["output_shaded"] + fws["output_shaded"]
        return dn.copy(), fb, fw

    # Bank 2 clear-sky (main_analysis_b2_f.ipynb c15)
    load2 = cached_loader(LAT, LON)
    rows, R, B, S = [], [], [], []
    for d in clear_days["Date"]:
        dd, fb, fw = bank2(d, pv2, load2(d))
        rows.append({"Date": str(d), **pva2.compute_metrics(dd, fb, fw, cc.interval_minutes)})
        R += list(dd["Power_W"].fillna(0).values)
        B += list(fb["output"].fillna(0).values)
        S += list(fw["output_shaded"].fillna(0).values)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "B2_clear_per_day.csv", index=False)
    report["B2_clear"] = compare("B2_clear", clear_summary(df, R, B, S))

    # Bank 2 full period (main_analysis_b2_f_all_d.ipynb c10), two variants:
    #  (a) intended: north + south sub-arrays summed
    #  (b) what the current evaluate_all_days does if the monkeypatch is ignored:
    #      pv_analysis_re.pv_analysis with the north SAM and the combined 4.62 kW config
    load2_full = make_extra_data_loader(rad_csv=str(RAD), temp_wind_csv=str(TW),
                                        latitude=STATION_LAT, longitude=STATION_LON)

    def wrapper(d, shadow_matrix, excel_df, df_extra, cfg, plot=False):
        return bank2(d, excel_df, df_extra)

    res, r, b, s = evaluate_all_days("2021-05-01", "2021-09-30", sam_n, pv2, load2_full, cfg=cc,
                                     output_csv=str(OUT / "B2_full_per_day_NS.csv"), analysis_func=wrapper)
    report["B2_full_variant_NS"] = compare("B2_full", full_summary(res, r, b, s))

    res, r, b, s = evaluate_all_days("2021-05-01", "2021-09-30", sam_n, pv2, load2_full,
                                     cfg=cfg_b2(4.62, module=pva1),
                                     output_csv=str(OUT / "B2_full_per_day_northonly.csv"))
    report["B2_full_variant_northSAM_only"] = compare("B2_full", full_summary(res, r, b, s))

    (OUT / "reproduce_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
