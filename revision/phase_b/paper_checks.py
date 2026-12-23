"""
Checks quoted in the text of the revised manuscript (added after the code check of 3 Nov 2026).
Writes out/paper_checks.json; make_numbers.py turns it into \\res{checks/...} keys, with the values
rounded as quoted.

conversion       Sec 3.5 and E.11: the independent clear-day check of the DC-to-AC factors with the
                 reported model P0 (followups_1013.py ran it with the as-submitted model). Samples: clear
                 days, unshaded beam (beam factor < 0.02 at every array of the bank), solar elevation
                 > 15 deg, measured AC > 200 W. Ratios of sums: measured AC / modelled DC, measured DC
                 (logged V x I) / modelled DC, measured AC / measured DC. With the King close-roof-mount
                 constants, measured AC / modelled DC gives the re-estimated factors of
                 S_close_mount_rederated (run_paper.py reads them from here).
missing_forcing  Sec 2.5: samples of the 153 days without an air temperature, for which the FMI package
                 returns no output (both models zero), and the full-period shaded RMSE without them.
huld_floor       Sec 3.5 step 7: absorbed irradiance below which the 0.5 floor of the relative efficiency
                 acts (module at 10-40 deg C), and the largest output there as a share of the rated power.
station_km       Sec 2.4: geodesic distance between the installation and the Savilahti station.
als_density      Sec 2.2: returns per m2 in the 500 x 500 m tile (classes 2-6), all and first returns.

Usage: python paper_checks.py   (reads the P0 SAMs and base caches; about 1 min)
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import followups_1013 as FU  # noqa: E402  (import only reads out/followups_1013.json)
import run_paper as RP  # noqa: E402  (import only reads out/paper_results.json)

R, SV = RP.R, RP.SV
OUT = R.OUT / "paper_checks.json"
PE = R.PAPER_EVAL
K = (-0.017162, -0.040289, -0.004681, 0.000148, 0.000169, 0.000005)  # Huld k1-k6 of the package


def conversion(ps, temp_model):
    ec = replace(PE, temp_model=temp_model)
    days = R.clear_days()
    cache = R.base_cache(ec.loader, days, ec.temp_model)
    dc = FU.measured_dc()
    out = {}
    for bank in ("B1", "B2"):
        rows = []
        for d in days:
            model, beam = 0.0, []
            for a in R.BANK_ARRAYS[bank]:
                f = cache[(a, d)]
                sm = R.smooth(ps[a], ec.window[a])
                model = model + R.to_local(R.inchain(a, d, f, sm, ec), d, ec.shift_min, 1.0)
                beam.append(R.to_local(pd.Series(R.beam_factor(f, sm), index=f.index), d, ec.shift_min, 1.0))
            alt = R.to_local(90 - cache[(R.BANK_ARRAYS[bank][0], d)]["apparent_zenith"], d, ec.shift_min, 1.0)
            ac = R.measured(bank, d)
            clean = (pd.concat(beam, axis=1).max(axis=1) < 0.02) & (alt > 15) & (ac > 200)
            rows.append(pd.DataFrame({"ac": ac[clean], "dc": dc[bank].reindex(ac.index)[clean], "model": model[clean]}))
        x = pd.concat(rows).dropna()
        out[bank] = {"n": int(len(x)),
                     "meas_ac_over_model_dc": round(float(x.ac.sum() / x.model.sum()), 3),
                     "meas_dc_over_model_dc": round(float(x.dc.sum() / x.model.sum()), 3),
                     "meas_ac_over_meas_dc": round(float(x.ac.sum() / x.dc.sum()), 3)}
        for k in ("meas_ac_over_model_dc", "meas_dc_over_model_dc", "meas_ac_over_meas_dc"):
            out[bank][k + "_2dp"] = round(out[bank][k], 2)
    return out


def missing_forcing(ps):
    days = R.full_days()
    res = R.evaluate(ps, PE, periods=("full",))
    out = {"n_days_total": len(days)}
    flags = {}
    for d in days:
        extra = R.load_extra(d, PE.loader)
        flags[d] = (extra["T"].isna().astype(float), extra["wind"].isna().astype(float))
    out["n_days_missing_T"] = int(sum(bool(t.sum() > 0) for t, _ in flags.values()))
    for bank in ("B1", "B2"):
        fr = res[(bank, "full")]["frame"]
        miss_t = pd.concat([R.to_local(flags[d][0], d, PE.shift_min, 1.0) for d in days]) > 0.5
        miss_w = pd.concat([R.to_local(flags[d][1], d, PE.shift_min, 1.0) for d in days]) > 0.5
        miss_t = miss_t.reindex(fr.index).fillna(False).values
        miss_w = miss_w.reindex(fr.index).fillna(False).values
        day = fr.daytime.values
        sel = day & miss_t
        keep = day & ~miss_t
        e = fr.shaded.values[keep] - fr.real.values[keep]
        rmse_without = float(np.sqrt(np.mean(e ** 2)))
        rmse_all = float(res[(bank, "full")]["headline"]["RMSE_shaded"])
        out[bank] = {"n_daytime_samples_missing_T": int(sel.sum()),
                     "both_models_zero": bool((fr.base.values[sel] == 0).all() and (fr.shaded.values[sel] == 0).all()),
                     "measured_energy_share_pct": round(float(fr.real.values[sel].clip(min=0).sum() / fr.real.clip(lower=0).sum() * 100), 1),
                     "RMSE_shaded_without": round(rmse_without, 1),
                     "RMSE_shaded_drop": round(rmse_all - rmse_without, 1),
                     "n_daytime_samples_missing_wind_only": int((day & miss_w & ~miss_t).sum())}
    return out


def huld_floor():
    k1, k2, k3, k4, k5, k6 = K
    g_at = {}
    for tm in (10.0, 25.0, 40.0):
        td = tm - 25.0
        # 1 + k1 x + k2 x^2 + td (k3 + k4 x + k5 x^2) + k6 td^2 = 0.5, x = ln(G / 1000); lower root
        a, b, c = k2 + td * k5, k1 + td * k4, 0.5 + td * k3 + k6 * td ** 2
        s = np.sqrt(b * b - 4 * a * c)
        x = min((-b + s) / (2 * a), (-b - s) / (2 * a))
        g_at[tm] = float(np.exp(x))
    gmax = max(g_at.values())
    return {"G_Wm2_at_module_C": {str(int(k)): round(v * 1000, 1) for k, v in g_at.items()},
            "G_Wm2_at_25C_round5": int(round(g_at[25.0] * 1000 / 5.0) * 5),   # quoted as "about 25 W m-2"
            "output_max_pct": round(0.5 * gmax * 100, 1)}                    # 0.5 x G / 1000 at 40 deg C


def station_km():
    from pyproj import Geod
    d = Geod(ellps="WGS84").inv(R.LON, R.LAT, R.STATION[1], R.STATION[0])[2] / 1000
    return {"geodesic_km": round(d, 2), "quoted_km": round(d, 1)}


def als_density():
    import laspy
    las = laspy.read(str(R.ROOT / "output/filtered.laz"))
    area = 500.0 * 500.0
    rn = np.asarray(las.return_number)
    return {"all_returns_per_m2": round(len(rn) / area, 1), "first_returns_per_m2": round(int((rn == 1).sum()) / area, 1),
            "all_returns_per_m2_int": int(round(len(rn) / area)),
            "returns_per_0.5m_column": int(round(len(rn) / area * 0.25))}   # Sec 5.6: why no voxels below 1 m


def main():
    ps, _ = RP.get_sams(RP.P)
    out = {"conversion": {"open_rack": conversion(ps, "open_rack"), "close_mount": conversion(ps, "close_mount")},
           "missing_forcing": missing_forcing(ps), "huld_floor": huld_floor(), "station_km": station_km(),
           "als_density": als_density()}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
