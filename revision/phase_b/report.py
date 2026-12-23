"""Turn out/phase_b_results.json into out/phase_b_report.md (tables only, no interpretation)."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "out/phase_b_results.json").read_text())
BLOCKS = ["B1_clear", "B2_clear", "B1_full", "B2_full"]
PUB = {
    "B1_clear": dict(RMSE_base=628.44, RMSE_shaded=312.77, MBE_shaded=96.12, R2_shaded=0.859, Eerr_shaded=9.33),
    "B2_clear": dict(RMSE_base=689.44, RMSE_shaded=297.70, MBE_shaded=27.34, R2_shaded=0.891, Eerr_shaded=2.92),
    "B1_full": dict(RMSE_base=548.86, RMSE_shaded=416.72, MBE_shaded=-48.58, R2_shaded=0.661, Eerr_shaded=-6.72),
    "B2_full": dict(RMSE_base=635.05, RMSE_shaded=470.65, MBE_shaded=-46.76, R2_shaded=0.614, Eerr_shaded=-5.93),
}


def cell(e, b):
    h = e.get(b)
    if not h:
        return "–"
    return (f"{h['RMSE_shaded']:.0f} ({h['RMSE_reduction_pct']:.0f}%) / "
            f"{h['MBE_shaded']:+.0f} / {h['R2_shaded']:.2f} / {h['Eerr_shaded']:+.1f}%")


def table(names, title):
    lines = [f"### {title}", "",
             "Cells: shaded RMSE W (reduction vs unshaded) / MBE W / R² / energy error. Baseline (unshaded) RMSE in the last column.", "",
             "| Variant | Note | " + " | ".join(BLOCKS) + " | Unshaded RMSE B1c/B2c/B1f/B2f |",
             "|---|---|" + "---|" * len(BLOCKS) + "---|"]
    for n in names:
        if n not in R:
            continue
        e = R[n]
        base = "/".join(f"{e[b]['RMSE_base']:.0f}" if b in e else "–" for b in BLOCKS)
        lines.append(f"| {n} | {e['note']} | " + " | ".join(cell(e, b) for b in BLOCKS) + f" | {base} |")
    pub = "| published | as in submitted paper | " + " | ".join(
        f"{PUB[b]['RMSE_shaded']:.0f} ({(1 - PUB[b]['RMSE_shaded'] / PUB[b]['RMSE_base']) * 100:.0f}%) / "
        f"{PUB[b]['MBE_shaded']:+.0f} / {PUB[b]['R2_shaded']:.2f} / {PUB[b]['Eerr_shaded']:+.1f}%" for b in BLOCKS) + " | |"
    if title.startswith("1"):
        lines.insert(5, pub)
    return "\n".join(lines) + "\n"


def sdiff_table(names):
    lines = ["### Hemisphere factor S_diff (smoothed SAM, corrected index)", "", "| Variant | B1 | B2N | B2S |", "|---|---|---|---|"]
    for n in names:
        if n in R and "S_diff" in R[n]:
            s = R[n]["S_diff"]
            lines.append(f"| {n} | {s.get('B1', '–')} | {s.get('B2N', '–')} | {s.get('B2S', '–')} |")
    return "\n".join(lines) + "\n"


def breakdowns(name="breakdowns", title="v2 baseline", num="4"):
    if name not in R:
        return ""
    out = [f"### {num}. {title}, full period: monthly and by daily sky condition", ""]
    for key, rows in R[name].items():
        out += [f"**{key}**", "", "| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |",
                "|---|---|---|---|---|---|---|---|"]
        for g, v in rows.items():
            out.append(f"| {g} | {v['n_days']} | {v['E_real_kWh']} | {v['Eerr_base_pct']:+.1f}% | "
                       f"{v['Eerr_shaded_pct']:+.1f}% | {v['RMSE_base']} | {v['RMSE_shaded']} | {v['MBE_shaded']:+.1f} |")
        out.append("")
    return "\n".join(out)


recon = ["r1_legacy_site", "r1b_legacy_station_B2full", "r2_legacy_sdiff_fixed", "v2_baseline",
         "v2_daytime_elev0", "v2_daytime_elev5"]
abl = ["v2_baseline", "A_dsm25d_2m", "A_dsm25d_1m", "A_voxel_opaque_veg", "A_buildings_only",
       "A_ncone1", "A_ncone16", "A_no_smoothing", "A_ncone1_no_smoothing", "A_centre_point"]
sens = (["v2_baseline"] + [k for k in R if k.startswith("S_k_")] +
        ["S_voxel_1m", "S_voxel_4m", "S_b1_anchor_current", "S_crop_300m"] +
        [k for k in R if k.startswith("S_reclass")] +
        [k for k in R if k.startswith("S_derate")] + [k for k in R if k.startswith("S_shift")] +
        [k for k in R if k.startswith("S_grid")] + ["S_crop_300m_fixedgrid", "S_diffuse_moon_spencer"])

fol = ["v2_baseline"] + [k for k in R if k.startswith("F_")]

md = ["# Phase B results", "",
      table(recon, "1. Reconciliation: published to v2 baseline"),
      table(abl, "2. Comparison and ablation (v2 evaluation)"),
      table(sens, "3. Sensitivity (v2 evaluation)"),
      sdiff_table(abl + sens),
      breakdowns(),
      breakdowns("breakdowns_moon_spencer", "Overcast-sky (Moon-Spencer) diffuse weighting"),
      table(fol, "5. Follow-ups to the co-author replies (13 Oct)"),
      breakdowns("breakdowns_inchain_poa_cs", "In-chain shading, panel-view diffuse factor, circumsolar with beam", "5b")]
(HERE / "out/phase_b_report.md").write_text("\n".join(md))
print("\n".join(md))
