"""
Phase A check: is the ~30 min lag between measured and modelled power a stable logger
clock offset? Uses the inverter logs for 2020-2025 (total AC energy) and the shaded
FMI model driven by pvlib clear-sky irradiance (no station data needed), on smooth
near-clear days from March to October. For each day the lag that best matches the
shape of the measured curve (amplitude fitted per lag) is recorded.

Logger timestamps are converted to UTC assuming a fixed UTC+3 clock. The logs follow daylight saving
time (Sec. 2.3 of the paper; 03:00-04:00 is missing on each spring clock change), so the March days
before the change carry about 60 min of extra lag; the summer months are unaffected.
A lag that jumps by about 60 min between summer and winter months would mean the
logger follows daylight saving time; a constant lag means a fixed clock offset.

Writes to revision/phase_a/out/diag/timing_years.csv and prints a summary.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import fmi_pv_forecaster as pvfc  # noqa: E402
import pv_analysis_re as pva1  # noqa: E402
import reproduce as rp  # noqa: E402

OUT = HERE / "out/diag"
OUT.mkdir(parents=True, exist_ok=True)
LAGS = np.arange(-120, 65, 5)
LOC = pvlib.location.Location(rp.LAT, rp.LON)

SAM_B1 = pva1.load_and_smooth_shadow_matrix(rp.SAM_B1, window_size=(3, 3))
SAM_N = pva1.load_and_smooth_shadow_matrix(rp.SAM_B2N, window_size=(2, 2))
SAM_S = pva1.load_and_smooth_shadow_matrix(rp.SAM_B2S, window_size=(2, 2))
ARRAYS = [  # tilt, azimuth, kW, derate, SAM
    (12.0, 170.0, 3.96, 0.80, SAM_B1),
    (20.0, 260.0, 4.62 * 8 / 14, 0.85, SAM_N),
    (20.0, 260.0, 4.62 * 6 / 14, 0.85, SAM_S),
]


def load_total_ac(path):
    df = pd.read_excel(path, header=None, skiprows=[0, 1], usecols=[0, 1])
    df.columns = ["t", "E"]
    t = pd.to_datetime(df["t"], format="%d.%m.%Y %H:%M", errors="coerce")
    if t.isna().mean() > 0.5:
        t = pd.to_datetime(df["t"], errors="coerce")
    s = pd.Series(pd.to_numeric(df["E"], errors="coerce").values * 12.0, index=t)
    s = s[s.index.notna()]
    return s[~s.index.duplicated()].sort_index()


def candidate_days(p):
    """Smooth, high-yield days per month (March-October), chosen from the measurements only."""
    p = p[(p.index.month >= 3) & (p.index.month <= 10)]
    daily = p.groupby(p.index.date)
    rows = []
    for d, x in daily:
        if len(x) < 250 or x.sum() <= 0:
            continue
        rough = np.abs(np.diff(x.values, 2)).sum() / x.sum()
        rows.append((pd.Timestamp(d), x.sum() / 12.0, rough))
    df = pd.DataFrame(rows, columns=["day", "Wh", "rough"])
    df["month"] = df.day.dt.month
    keep = []
    for (_, g) in df.groupby([df.day.dt.year, "month"]):
        g = g[g.Wh >= g.Wh.median()]
        keep += g.nsmallest(5, "rough").day.tolist()
    return keep


def model_day(day):
    idx_utc = pd.date_range(day - pd.Timedelta(hours=3), periods=288, freq="5min", tz="UTC")
    cs = LOC.get_clearsky(idx_utc, model="ineichen")
    df = pd.DataFrame({"dni": cs.dni, "dhi": cs.dhi, "ghi": cs.ghi, "T": 15.0, "wind": 2.0, "albedo": 0.12},
                      index=idx_utc)
    df.index.name = "time"
    sp = pvlib.solarposition.get_solarposition(idx_utc, rp.LAT, rp.LON)
    total = np.zeros(len(idx_utc))
    pvfc.set_location(rp.LAT, rp.LON)
    for tilt, az, kw, derate, sam in ARRAYS:
        pvfc.set_angles(tilt, az)
        pvfc.set_nominal_power_kw(kw)
        f = pvfc.process_radiation_df(df.copy()).copy()
        for c in ("dni", "dhi", "ghi"):
            f[c] = df[c]
        f = pva1.apply_shadows(f, sam, cfg=pva1.SiteConfig(latitude=rp.LAT, longitude=rp.LON), solpos=sp)
        total += f["output_shaded"].fillna(0).values * derate
    # label in logger time (UTC+3), same as the measured series
    return pd.Series(total, index=idx_utc.tz_localize(None) + pd.Timedelta(hours=3))


def best_lag(meas, model):
    best = None
    for L in LAGS:
        f = model.shift(int(L / 5)).reindex(meas.index).fillna(0).values
        m = meas.values
        if (f * f).sum() == 0:
            continue
        a = (m * f).sum() / (f * f).sum()
        err = np.sqrt(np.mean((m - a * f) ** 2))
        if best is None or err < best[1]:
            best = (int(L), err, a)
    return best


def main():
    rows = []
    for year in range(2020, 2026):
        path = ROOT / f"data/pvdata/pv_{str(year)[2:]}.xlsx"
        if not path.exists():
            continue
        p = load_total_ac(path)
        for day in candidate_days(p):
            meas = p[day: day + pd.Timedelta(hours=23, minutes=55)].fillna(0.0)  # night rows are blank in the export
            if len(meas) < 250:
                continue
            model = model_day(day)
            L, err, a = best_lag(meas, model)
            rows.append({"day": day.date(), "year": year, "month": day.month, "best_lag_min": L,
                         "rmse": round(err, 1), "scale": round(a, 3), "meas_kWh": round(meas.sum() / 12000, 2)})
        print(year, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "timing_years.csv", index=False)
    print(df.groupby(["year", "month"]).best_lag_min.median().unstack().to_string())
    print("\nby year (median, IQR):")
    print(df.groupby("year").best_lag_min.describe()[["count", "25%", "50%", "75%"]].to_string())


if __name__ == "__main__":
    main()
