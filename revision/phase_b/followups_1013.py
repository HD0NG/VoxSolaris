"""
Checks prompted by the co-author replies of 12-13 Oct 2026. Results: out/followups_1013.json.

1. Clear-day selection (R1.12). W. Wandji Nyamsi: the RH16 detection only tested minutes with
   solar zenith < 80 deg. The published ranking divided clear minutes by all minutes with the sun
   above 0 deg. Recompute with the detection's own cutoff and compare the selected days.
2. Implied DC-side factor (E.11). T. Salola: King constants are the open-rack glass/cell/glass
   values; close-roof-mount constants may suit the site. Measured AC and measured DC (V x I)
   against modelled DC on clear-sky samples with an unshaded beam, for both constant sets.
3. Logger clock (R1.5b). T. Salola: a logger clock should drift one way, not back and forth.
   Best lag of the unshaded model on samples with an unshaded beam, day by day through 2021,
   on days the RH16 file marks as mostly clear.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runner as R  # noqa: E402

pva1 = R.pva1
OUT = R.OUT / "followups_1013.json"
res = json.loads(OUT.read_text()) if OUT.exists() else {}


def save():
    OUT.write_text(json.dumps(res, indent=1, default=str))


# ---------------------------------------------------------------------------
# 1. Clear-day selection
# ---------------------------------------------------------------------------

def clear_minutes() -> pd.DatetimeIndex:
    ts = pd.read_csv(R.CLEAR, sep=r"\s+", header=None, names=list("YmdHMS"))
    return pd.DatetimeIndex(pd.to_datetime(dict(year=ts.Y, month=ts.m, day=ts.d, hour=ts.H, minute=ts.M))
                            ).tz_localize("UTC")


def ranking(cutoff_deg: float, lat=R.LAT, lon=R.LON) -> pd.DataFrame:
    cm = clear_minutes()
    counts = pd.Series(1, index=cm).groupby(cm.date).sum()
    daylight = pva1._estimate_daylight_minutes(counts.index, lat, lon, "UTC", cutoff_deg)
    df = pd.DataFrame({"clear_min": counts, "denom_min": daylight})
    df["fraction"] = df.clear_min / df.denom_min
    q1, q3 = df.fraction.quantile([0.25, 0.75])
    df["threshold"] = q3 + 0.85 * (q3 - q1)
    df["selected"] = df.fraction > df.threshold
    return df


def clear_day_check():
    cm = clear_minutes()
    elev_st = 90 - pvlib.solarposition.get_solarposition(cm, *R.STATION)["apparent_zenith"]
    out = {"n_clear_minutes": len(cm), "n_days_with_clear_minutes": int(pd.Series(cm.date).nunique()),
           "min_elevation_of_clear_minutes_at_station_deg": round(float(elev_st.min()), 2),
           "share_of_clear_minutes_below_10deg_at_station": round(float((elev_st < 10).mean()), 5)}
    sel = {}
    for cut in (0.0, 10.0):
        df = ranking(cut)
        sel[cut] = df
        out[f"cutoff_{cut:g}"] = {
            "threshold": round(float(df.threshold.iloc[0]), 4),
            "selected": {str(d): round(float(v), 3) for d, v in df[df.selected].fraction.sort_index().items()},
            "top15": {str(d): round(float(v), 3) for d, v in df.fraction.sort_values(ascending=False).head(15).items()},
        }
    a, b = set(sel[0.0].index[sel[0.0].selected]), set(sel[10.0].index[sel[10.0].selected])
    out["dropped_with_80deg_cutoff"] = sorted(str(d) for d in a - b)
    out["added_with_80deg_cutoff"] = sorted(str(d) for d in b - a)
    out["kept"] = sorted(str(d) for d in a & b)
    res["clear_days"] = out
    save()
    return sorted(b)


# ---------------------------------------------------------------------------
# 2. Implied DC-side factor
# ---------------------------------------------------------------------------

def measured_dc() -> pd.DataFrame:
    raw = pd.read_excel(R.PV, header=None, skiprows=[0, 1], usecols=[0, 1, 2, 3, 7, 8, 16, 17])
    raw.columns = ["t", "E_ac", "E_mpp1", "E_mpp2", "V1", "V2", "I1", "I2"]
    t = pd.to_datetime(raw["t"], format="%d.%m.%Y %H:%M", errors="coerce")
    if t.isna().mean() > 0.5:
        t = pd.to_datetime(raw["t"], errors="coerce")
    raw["t"] = t
    raw = raw.dropna(subset=["t"]).set_index("t").apply(pd.to_numeric, errors="coerce")
    raw = raw[~raw.index.duplicated()]
    return pd.DataFrame({"B1": raw.V1 * raw.I1, "B2": raw.V2 * raw.I2})


def implied_factor(days, temp_model: str) -> dict:
    ec = R.EvalConfig(temp_model=temp_model)
    sams = {a: R.smooth(s, ec.window[a]) for a, s in R.stored_sams().items()}
    cache = R.base_cache(ec.loader, days, temp_model)
    dc = measured_dc()
    out = {}
    for bank in ("B1", "B2"):
        rows = []
        for d in days:
            model, beam = 0.0, []
            for a in R.BANK_ARRAYS[bank]:
                f = cache[(a, d)]
                model = model + R.to_local(R.shade(f, sams[a], True), d, ec.shift_min, 1.0)
                beam.append(R.to_local(pd.Series(R.beam_factor(f, sams[a]), index=f.index), d, ec.shift_min, 1.0))
            f0 = cache[(R.BANK_ARRAYS[bank][0], d)]
            alt = R.to_local(90 - f0["apparent_zenith"], d, ec.shift_min, 1.0)
            ac = R.measured(bank, d)
            clean = (pd.concat(beam, axis=1).max(axis=1) < 0.02) & (alt > 15) & (ac > 200)
            rows.append(pd.DataFrame({"ac": ac[clean], "dc": dc[bank].reindex(ac.index)[clean], "model": model[clean]}))
        x = pd.concat(rows).dropna()
        out[bank] = {"n": len(x),
                     "meas_ac_over_model_dc": round(float(x.ac.sum() / x.model.sum()), 3),
                     "meas_dc_over_model_dc": round(float(x.dc.sum() / x.model.sum()), 3),
                     "meas_ac_over_meas_dc": round(float(x.ac.sum() / x.dc.sum()), 3)}
    return out


# ---------------------------------------------------------------------------
# 3. Logger lag through 2021
# ---------------------------------------------------------------------------

LAGS = np.arange(-60, 16, 1)


def lag_through_2021(min_fraction=0.5):
    rk = ranking(10.0)
    days = [d for d in R.full_days() if d in rk.index and rk.loc[d, "fraction"] >= min_fraction]
    clear_ = R.clear_days()
    days = sorted(set(days) | {d for d in clear_ if d in rk.index})
    sams = {a: R.smooth(s, R.WINDOW[a]) for a, s in R.stored_sams().items()}
    cache = R.base_cache("site_cached", days)
    rows = []
    for d in days:
        f = cache[("B1", d)]
        meas = R.measured("B1", d)
        off = pva1._utc_offset_hours(d, R.TZ)
        # model at true UTC time u; a logger label L (local) shows the sample whose true time is L - lag
        u = (f.index.tz_convert("UTC") if f.index.tz is not None else f.index.tz_localize("UTC"))
        tu = (u - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(minutes=1)
        model = f["output"].values
        beam = R.beam_factor(f, sams["B1"])
        alt = (90 - f["apparent_zenith"]).values
        lab = meas.index
        tl = ((lab - pd.Timedelta(hours=off)).tz_localize("UTC") - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(minutes=1)
        tl = np.asarray(tl, dtype=float)
        # clean if the beam is unshaded and the sun above 15 deg at every true time the scan can reach
        ok = np.ones(len(lab), bool)
        for L in (LAGS.min(), -30, LAGS.max()):
            ok &= np.interp(tl - L, tu, beam, left=1, right=1) < 0.02
            ok &= np.interp(tl - L, tu, alt, left=0, right=0) > 15
        ok &= meas.values > 200
        if ok.sum() < 24:
            continue
        m = meas.values[ok]
        best, best_rmse = None, np.inf
        for L in LAGS:
            p = np.interp(tl[ok] - L, tu, model)
            k = (m * p).sum() / (p * p).sum()
            r = np.sqrt(np.mean((m - k * p) ** 2))
            if r < best_rmse:
                best, best_rmse = int(L), r
        rows.append({"day": str(d), "doy": pd.Timestamp(d).dayofyear, "best_lag_min": best,
                     "rmse": round(float(best_rmse), 1), "n": int(ok.sum()),
                     "clear_fraction": round(float(rk.loc[d, "fraction"]), 3)})
    df = pd.DataFrame(rows)
    rho, p = spearmanr(df.doy, df.best_lag_min)
    slope = np.polyfit(df.doy, df.best_lag_min, 1)[0] * 30.4
    month = df.assign(m=pd.to_datetime(df.day).dt.month).groupby("m").best_lag_min.agg(["median", "count"])
    res["lag_2021"] = {"n_days": len(df), "median_lag_min": float(df.best_lag_min.median()),
                       "iqr_min": [float(df.best_lag_min.quantile(0.25)), float(df.best_lag_min.quantile(0.75))],
                       "spearman_rho_vs_date": round(float(rho), 3), "p_value": round(float(p), 4),
                       "linear_slope_min_per_month": round(float(slope), 2),
                       "by_month": {int(k): {"median": float(v["median"]), "n": int(v["count"])} for k, v in month.iterrows()},
                       "per_day": rows}
    save()


if __name__ == "__main__":
    new_days = clear_day_check()
    print(json.dumps(res["clear_days"], indent=1))
    if "implied_factor" not in res:
        days = R.clear_days()
        res["implied_factor"] = {t: implied_factor(days, t) for t in ("open_rack", "close_mount")}
        save()
    print(json.dumps(res["implied_factor"], indent=1))
    if "lag_2021" not in res:
        lag_through_2021()
    print(json.dumps({k: v for k, v in res["lag_2021"].items() if k != "per_day"}, indent=1))
