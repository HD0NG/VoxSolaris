"""Turn out/paper_results.json into out/paper_report.md (tables only, no interpretation)."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "out/paper_results.json").read_text())
RECLASS = HERE / "out/lidar/reclass_paper_summary.json"
BLOCKS = ["B1_clear", "B2_clear", "B1_full", "B2_full"]
# submitted paper: Tables 2-3 (clear sky, means of daily values) and Table 4 (full period, pooled)
PUB = {
    "B1_clear": dict(RMSE_base=628.44, RMSE_shaded=312.77, MAE_base=476.48, MAE_shaded=195.31, MBE_base=466.87,
                     MBE_shaded=96.12, R2_base=0.432, R2_shaded=0.859, Eerr_base=50.36, Eerr_shaded=9.33),
    "B2_clear": dict(RMSE_base=689.44, RMSE_shaded=297.70, MAE_base=518.19, MAE_shaded=218.18, MBE_base=499.71,
                     MBE_shaded=27.34, R2_base=0.431, R2_shaded=0.891, Eerr_base=50.08, Eerr_shaded=2.92),
    "B1_full": dict(RMSE_base=548.86, RMSE_shaded=416.72, MAE_base=362.78, MAE_shaded=247.20, MBE_base=202.18,
                    MBE_shaded=-48.58, R2_base=0.413, R2_shaded=0.661, Eerr_base=28.73, Eerr_shaded=-6.72),
    "B2_full": dict(RMSE_base=635.05, RMSE_shaded=470.65, MBE_shaded=-46.76, R2_base=0.298, R2_shaded=0.614,
                    Eerr_shaded=-5.93),
}


def cell(e, b):
    h = e.get(b)
    if not h:
        return "–"
    return (f"{h['RMSE_shaded']:.1f} ({h['RMSE_reduction_pct']:.1f}%) / {h['MBE_shaded']:+.0f} / "
            f"{h['R2_shaded']:.3f} / {h['Eerr_shaded']:+.1f}%")


def table(names, title):
    lines = [f"### {title}", "",
             "Cells: shaded RMSE W (reduction vs unshaded) / MBE W / R² / energy error.", "",
             "| Run | Note | " + " | ".join(BLOCKS) + " | Unshaded RMSE B1c/B2c/B1f/B2f |",
             "|---|---|" + "---|" * len(BLOCKS) + "---|"]
    for n in names:
        if n not in R:
            continue
        e = R[n]
        base = "/".join(f"{e[b]['RMSE_base']:.0f}" if b in e else "–" for b in BLOCKS)
        lines.append(f"| {n} | {e['note']} | " + " | ".join(cell(e, b) for b in BLOCKS) + f" | {base} |")
    return "\n".join(lines) + "\n"


def headline_tables():
    if "P0_paper" not in R:
        return ""
    e = R["P0_paper"]
    out = ["### 2. Paper model P0 in the format of Tables 2-4", "",
           "Pooled metrics (the published Tables 2-3 used means of daily values; Table 4 was pooled). "
           "Daytime: measured > 10 W. Energy over all samples.", "",
           "| Block | Model | RMSE | MAE | MBE | R² | Energy kWh (measured) | Energy error | RMSE, daily mean |",
           "|---|---|---|---|---|---|---|---|---|"]
    for b in BLOCKS:
        h = e[b]
        p = PUB[b]
        for k, lab in (("base", "unshaded"), ("shaded", "shaded")):
            out.append(f"| {b} | {lab} | {h[f'RMSE_{k}']:.1f} | {h[f'MAE_{k}']:.1f} | {h[f'MBE_{k}']:+.1f} | "
                       f"{h[f'R2_{k}']:.3f} | {h[f'E_{k}']:.1f} ({h['E_real']:.1f}) | {h[f'Eerr_{k}']:+.1f}% | "
                       f"{h[f'RMSE_{k}_dailymean']:.1f} |")
        pub = " / ".join(f"{m} {p[m]}" for m in ("RMSE_base", "RMSE_shaded", "MBE_shaded", "R2_shaded", "Eerr_shaded"))
        out.append(f"| {b} | published | {pub} | | | | | | |")
    return "\n".join(out) + "\n"


def day_table(day="2021-07-04"):
    out = [f"### 3. Clear days, per day (Figs 4-5 use {day})", "",
           "| Day | B1 as run: RMSE base → shaded | B1 paper | B2 as run | B2 paper |", "|---|---|---|---|---|"]
    a, p = R.get("daily_L0_as_run"), R.get("daily_P0")
    if not a or not p:
        return ""
    for i, r in enumerate(p["B1"]):
        cells = []
        for src in (a["B1"], p["B1"], a["B2"], p["B2"]):
            x = src[i]
            cells.append(f"{x['RMSE_base']:.1f} → {x['RMSE_shaded']:.1f}")
        out.append(f"| {r['day']}{' (Fig 4/5)' if r['day'] == day else ''} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def sdiff_table(names):
    lines = ["### S_diff by Eq. 12 (after the run's smoothing setting; uncomputed bins count as 0)", "",
             "| Run | B1 | B2N | B2S |", "|---|---|---|---|"]
    for n in names:
        if n in R and "S_diff" in R[n]:
            s = R[n]["S_diff"]
            lines.append(f"| {n} | {s.get('B1', '–')} | {s.get('B2N', '–')} | {s.get('B2S', '–')} |")
    return "\n".join(lines) + "\n"


def times_table(names):
    lines = ["### SAM sweep time per array (s; 10-core laptop, numba)", "", "| Run | B1 | B2N | B2S |", "|---|---|---|---|"]
    for n in names:
        if n in R and "sam_seconds" in R[n]:
            s = R[n]["sam_seconds"]
            lines.append(f"| {n} | {s.get('B1', '–')} | {s.get('B2N', '–')} | {s.get('B2S', '–')} |")
    return "\n".join(lines) + "\n"


def breakdowns(name, title, num):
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


def reclass():
    if not RECLASS.exists():
        return ""
    s = json.loads(RECLASS.read_text())
    out = ["### 9. Sec 3.2 as written (planarity > threshold, HAG > 3 m, no other step), 200 x 200 m area", "",
           f"Class 5 points: {s['n_class5']:,}. As-run building points: {s['as_run_building_points']:,} "
           f"in {s['as_run_building_columns_2m']} columns of 2 m.", "",
           "| Threshold | Building points | Share of class 5 | Also as-run building | As-run building recovered | "
           "2 m columns with building | of which outside as-run buildings |", "|---|---|---|---|---|---|---|"]
    for t, v in s["thresholds"].items():
        out.append(f"| {t} | {v['building_points']:,} | {v['share_of_class5']:.1%} | {v['also_as_run_building']:,} | "
                   f"{v['as_run_building_recovered_share']:.0%} | {v['building_columns_2m']:,} | "
                   f"{v['columns_outside_as_run_buildings']:,} |")
    return "\n".join(out) + "\n"


ladder = ["L0_as_run", "L1_ncone16", "L2_k_paper", "L3_matrix360", "L4_scene200", "L5_no_smoothing", "L6_inchain",
          "P0_paper"]
minus = ["P0_paper"] + [k for k in R if k.startswith("M_")]
abl = ["P0_paper"] + [k for k in R if k.startswith("A_")]
sens = ["P0_paper"] + [k for k in R if k.startswith("S_")]

md = ["# Paper-conformant model: rebuilt results", "",
      "Model P0: 16 rays, k_eff = 1/β = 0.481 (σ/β = 0.269 as M_k_sigma), full hemisphere computed, 91 × 360, 200 × 200 m scene, "
      "no smoothing, attenuation inside the FMI chain for beam, sky diffuse and ground-reflected, "
      "DNI = 0 where the closure is undefined. "
      "Derates 0.80/0.85 and −30 min as decided on 7 Oct. Reclassification as run (preprocessing_v3).", "",
      table(ladder, "1. Ladder: as run → paper model, one change at a time"),
      headline_tables(),
      day_table(),
      table(minus, "4. Paper model with one statement reverted to the as-run setting"),
      table(abl, "5. Comparison and ablation on the paper model"),
      table(sens, "6. Sensitivity on the paper model"),
      sdiff_table(ladder + minus[1:] + abl[1:] + sens[1:]),
      times_table(ladder + minus[1:] + abl[1:] + sens[1:]),
      breakdowns("breakdowns_P0", "Paper model", "7"),
      breakdowns("breakdowns_P0_moon_spencer", "Paper model with overcast-sky (Moon-Spencer) S_diff", "8"),
      reclass()]
(HERE / "out/paper_report.md").write_text("\n".join(md))
print("\n".join(md))
