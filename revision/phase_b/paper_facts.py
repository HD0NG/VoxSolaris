"""
Facts quoted in the Results text that are not metrics of paper_results.json: features of the
paper-model SAMs (Sec 5.1) and the 4 July 2021 10:15 case of Bank 1 (Sec 5.2).
Writes out/paper_facts.json (values rounded as quoted).

Times: the measured series carries the logger labels (local time, UTC+3); the modelled series
is shifted by -30 min (runner.PAPER_EVAL), so the model value at label L was computed for
L + 30 min, which is also the true time of the sample if the whole shift is clock error.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import run_paper as RP  # noqa: E402
import runner as R  # noqa: E402
import sam_variants as SV  # noqa: E402


def sector(sam, az0, az1, alt0, alt1):
    m = sam.values[alt0:alt1 + 1, az0:az1 + 1]
    m = m[~np.isnan(m)]
    return {"mean_S": round(float(m.mean()), 2), "share_partial_0.3_0.9": round(float(((m >= 0.3) & (m <= 0.9)).mean()), 2)}


def main():
    sams, _ = RP.get_sams(SV.PAPER)
    out = {"sam": {
        "B1_east_az60_149": {"alt1_20": sector(sams["B1"], 60, 149, 1, 20), "alt21_30": sector(sams["B1"], 60, 149, 21, 30),
                             "alt31_40": sector(sams["B1"], 60, 149, 31, 40)},
        "B1_south_az150_209": {"alt11_20": sector(sams["B1"], 150, 209, 11, 20), "alt31_52": sector(sams["B1"], 150, 209, 31, 52)},
        "B1_west_az240_299": {"alt1_20": sector(sams["B1"], 240, 299, 1, 20)},
        "B1_az100_115": {"alt1_9": sector(sams["B1"], 100, 115, 1, 9)},
        "B2N_west_az240_299": {"alt1_20": sector(sams["B2N"], 240, 299, 1, 20), "alt21_30": sector(sams["B2N"], 240, 299, 21, 30)},
        "B2S_west_az240_299": {"alt1_20": sector(sams["B2S"], 240, 299, 1, 20), "alt21_30": sector(sams["B2S"], 240, 299, 21, 30)},
        "B2N_east_az60_209": {"alt1_20": sector(sams["B2N"], 60, 209, 1, 20)},
        "B2S_east_az60_209": {"alt1_20": sector(sams["B2S"], 60, 209, 1, 20)},
    }}
    # the zone above the summer-solstice sun path (+2 deg) that the submitted figures hatched (run M_sunpath)
    sp, _ = RP.get_sams(SV.PAPER_SUNPATH)
    zone = np.isnan(sp["B1"].values)
    z = np.deg2rad(90.0 - np.arange(zone.shape[0], dtype=float))
    w = np.broadcast_to((np.cos(z) * np.sin(z))[:, None], zone.shape)   # Eq. 12 weights
    out["sam"]["sunpath_zone"] = {
        "share_of_bins_pct": round(100 * float(zone[1:].mean())),
        "share_of_diffuse_weight_pct": round(100 * float(w[zone].sum() / w.sum())),
        "mean_S": {a: round(float((sams[a].values * w)[zone].sum() / w[zone].sum()), 2) for a in ("B1", "B2N", "B2S")},
    }

    res = R.evaluate(sams, R.PAPER_EVAL, periods=("clear",), banks=("B1",))
    fr = res[("B1", "clear")]["frame"].sort_index()
    day = fr.loc["2021-07-04"]
    t = pd.Timestamp("2021-07-04 10:15")
    r = day.loc[t]
    true = (t + pd.Timedelta(minutes=30) - pd.Timedelta(hours=3)).tz_localize("UTC")
    sp = pvlib.solarposition.get_solarposition(pd.DatetimeIndex([true]), R.LAT, R.LON).iloc[0]
    ex = R.load_extra(pd.Timestamp("2021-07-04").date(), R.PAPER_EVAL.loader)
    print("forcing index:", ex.index[:2].tolist(), "| noon GHI:", float(ex["ghi"].max()))
    ex = ex.copy()
    ex.index = pd.DatetimeIndex(ex.index)
    if ex.index.tz is None:
        ex.index = ex.index.tz_localize("UTC")
    # forcing over the model times behind labels 09:20-11:00 (true 09:50-11:30 local = 06:50-08:30 UTC)
    w = ex.loc[pd.Timestamp("2021-07-04 06:50", tz="UTC"):pd.Timestamp("2021-07-04 08:30", tz="UTC")]
    out["case_0704_1015"] = {
        "measured_W": round(float(r["real"]), 0),
        "shaded_W": round(float(r["shaded"]), 0),
        "unshaded_W": round(float(r["base"]), 0),
        "model_transmittance": round(float(r["shaded"] / r["base"]), 2),
        "measured_transmittance": round(float(r["real"] / r["base"]), 2),
        "sun_azimuth_deg": round(float(sp["azimuth"]), 0),
        "sun_elevation_deg": round(float(sp["apparent_elevation"]), 0),
        "ghi_min": round(float(w["ghi"].min()), 0), "ghi_max": round(float(w["ghi"].max()), 0),
        "dni_min": round(float(w["dni"].min()), 0), "dni_max": round(float(w["dni"].max()), 0),
        "window_utc": "06:50-08:30",
    }
    (HERE / "out/paper_facts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
