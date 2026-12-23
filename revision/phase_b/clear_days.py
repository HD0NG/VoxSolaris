"""
Clear-day selection of Sec 2.5 (R1.12): daily clear fractions from the RH16 clear-sky minutes
(Reno and Hansen 2016 on 1-min GHI at Kuopio Savilahti, zenith < 80 deg, UTC minute starts)
and the threshold C_thr = Q3 + 0.85 IQR over the 132 days with at least one clear minute.

Two denominators: minutes with the sun above the horizon at the PV site (as in the paper and the
as-run selection) and minutes with zenith < 80 deg at the station (matched to the detection).
Writes out/clear_days.json.
"""

import json
from pathlib import Path

import pandas as pd
import pvlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SITE = (62.979849, 27.648656)
STATION = (62.89, 27.63)


def main():
    cs = pd.read_csv(ROOT / "data/Clear_sky_minutes_kuopio_RH16.txt", sep=r"\s+", header=None, names=list("YMDhms"))
    t = pd.to_datetime(dict(year=cs.Y, month=cs.M, day=cs.D, hour=cs.h, minute=cs.m), utc=True)
    clear = t.dt.floor("D").value_counts().sort_index()
    mins = pd.date_range("2021-04-01", "2021-10-25", freq="1min", tz="UTC", inclusive="left")
    day = mins.floor("D")
    up = pd.Series((pvlib.solarposition.get_solarposition(mins, *SITE)["apparent_elevation"] > 0).values,
                   index=mins).groupby(day).sum()
    z80 = pd.Series((pvlib.solarposition.get_solarposition(mins, *STATION)["apparent_zenith"] < 80).values,
                    index=mins).groupby(day).sum()
    clear = clear[(clear.index >= mins[0]) & (clear.index <= mins[-1])]
    out = {"n_days_with_clear_minutes": int(len(clear))}
    for name, den in (("sun_up", up), ("zenith80", z80)):
        f = clear / den.reindex(clear.index)
        q3, q1 = f.quantile(0.75), f.quantile(0.25)
        thr = q3 + 0.85 * (q3 - q1)
        out[name] = {"threshold": round(float(thr), 3),
                     "selected": [str(d.date()) for d in f.index[f > thr]],
                     "fraction": {str(d.date()): round(float(v), 3) for d, v in f.items()}}
        out[name]["n_selected"] = len(out[name]["selected"])
    (HERE / "out/clear_days.json").write_text(json.dumps(out, indent=1))
    print({k: (v["threshold"], v["n_selected"]) if isinstance(v, dict) else v for k, v in out.items()})


if __name__ == "__main__":
    main()
