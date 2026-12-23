"""
Write the manuscript's number store from out/paper_results.json.

Every result quoted in the revised manuscript is typeset as \\res{<key>}, where the key is the
path of the value in paper_results.json, e.g. \\res{P0_paper/B1_clear/RMSE_shaded}. Quantities
that combine several entries (ranges over grid positions, differences between runs) live under
derived/ and are defined in derived() below. A key that does not exist prints a visible marker
in the PDF instead of a number; check_numbers.py lists such keys before compilation.

Usage: python make_numbers.py [results.json] [numbers.tex]
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out/paper_results.json"
_ART = HERE.parents[2] / "VoxSolaris_Article"   # the manuscript repository, if next to this one
DST = Path(sys.argv[2]) if len(sys.argv) > 2 else (_ART / "numbers.tex" if _ART.exists() else HERE / "out/numbers.tex")
BLOCKS = ("B1_clear", "B2_clear", "B1_full", "B2_full")


def minus(s: str) -> str:
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def fmt(metric: str, v) -> str:
    """Rounding rules: W and kWh to 0.1, percentages to 0.1, R^2 to 0.01, S_diff to 0.001,
    signed quantities (energy errors, MBE) with an explicit sign."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int) and not metric.startswith(("RMSE", "MAE", "MBE", "E", "R2")):
        return str(v)
    v = float(v)
    if metric.startswith("R2"):
        s = f"{v:.2f}"
    elif metric.startswith("S_diff") or metric in ("B1", "B2N", "B2S") and abs(v) < 1:
        s = f"{v:.3f}"
    else:
        s = f"{v:.1f}"
    if s.strip("-0.") == "":
        s = s.lstrip("-")                        # no "-0.0"
    if metric.startswith(("Eerr", "MBE")):
        return minus(s) if s.startswith("-") else ("$+$" + s if s.strip("0.") else s)
    return minus(s)


def flatten(prefix, obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(f"{prefix}/{k}" if prefix else str(k), v, out)
    elif isinstance(obj, list):
        for row in obj:                          # daily tables: key the rows by their day
            if isinstance(row, dict) and "day" in row:
                flatten(f"{prefix}/{row['day']}", {k: v for k, v in row.items() if k != "day"}, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        s = fmt(prefix.split("/")[-1] if "/S_diff/" not in f"/{prefix}/" else "S_diff", obj)
        if s is not None:
            out[prefix] = s


def plain(prefix, obj, out, digits):
    """Numbers of a secondary results file with fixed decimals (lists of strings are skipped)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            plain(f"{prefix}/{k}", v, out, digits)
    elif isinstance(obj, list):                  # e.g. one dict per object, keyed by position
        for i, v in enumerate(obj):
            plain(f"{prefix}/{i}", v, out, digits)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, int):
        out[prefix] = minus(f"{obj:,}".replace(",", "{,}"))
    elif isinstance(obj, float):
        if digits is None:                       # values stored already rounded as quoted
            out[prefix] = minus(f"{int(obj):,}".replace(",", "{,}") if obj.is_integer() else repr(obj))
        else:
            out[prefix] = minus(f"{obj:.{digits}f}")


def derived(P: dict) -> dict:
    """Combinations of entries quoted in the text. Each is documented by its key."""
    d, worst, worst_e = {}, {}, {}
    grid = ["P0_paper"] + [k for k in P if k.startswith("S_grid_") and "dsm" not in k]
    dsm1 = ["A_dsm25d_1m"] + [k for k in P if k.startswith("S_grid_dsm1m_")]
    for b in BLOCKS:
        for name, runs in (("grid_band_voxel", grid), ("grid_band_dsm1m", dsm1)):
            vals = [P[r][b]["RMSE_shaded"] for r in runs if r in P and b in P[r]]
            if vals:
                d[f"derived/{name}/{b}/min"] = fmt("RMSE", min(vals))
                d[f"derived/{name}/{b}/max"] = fmt("RMSE", max(vals))
                d[f"derived/{name}/{b}/n"] = str(len(vals))
        for a, c, tag in (("A_voxel_opaque_veg", "A_dsm25d_2m", "opaque_vs_dsm2m"),
                          ("A_ncone1", "P0_paper", "ncone1_vs_P0"),
                          ("M_ncone6", "P0_paper", "ncone6_vs_P0"),
                          ("M_sunpath", "P0_paper", "sunpath_vs_P0"),
                          ("M_ceiling55", "P0_paper", "ceiling55_vs_P0"),
                          ("S_poa_kernel", "P0_paper", "poakernel_vs_P0"),
                          ("M_posthoc", "P0_paper", "posthoc_vs_P0"),
                          ("M_ground_unshaded", "P0_paper", "groundunshaded_vs_P0"),
                          ("S_unmapped_reverted", "P0_paper", "unmapped_vs_P0"),
                          ("S_diffuse_moon_spencer", "P0_paper", "moonspencer_vs_P0"),
                          ("S_circumsolar_beam", "P0_paper", "circumsolar_vs_P0"),
                          ("S_close_mount_rederated", "P0_paper", "closemount_vs_P0"),
                          ("S_module_datasheet", "P0_paper", "datasheet_vs_P0"),
                          ("S_solar_midpoint", "P0_paper", "midpoint_vs_P0")):
            if a in P and c in P and b in P[a] and b in P[c]:
                d[f"derived/{tag}/{b}/abs_dRMSE"] = fmt("RMSE", abs(P[a][b]["RMSE_shaded"] - P[c][b]["RMSE_shaded"]))
                d[f"derived/{tag}/{b}/dRMSE"] = fmt("RMSE", P[a][b]["RMSE_shaded"] - P[c][b]["RMSE_shaded"])
                d[f"derived/{tag}/{b}/dEerr"] = fmt("Eerr", P[a][b]["Eerr_shaded"] - P[c][b]["Eerr_shaded"])
                d[f"derived/{tag}/{b}/abs_dEerr"] = fmt("pct", abs(P[a][b]["Eerr_shaded"] - P[c][b]["Eerr_shaded"]))
                worst[tag] = max(worst.get(tag, 0.0), abs(P[a][b]["RMSE_shaded"] - P[c][b]["RMSE_shaded"]))
                worst_e[tag] = max(worst_e.get(tag, 0.0), abs(P[a][b]["Eerr_shaded"] - P[c][b]["Eerr_shaded"]))
        for fam, runs in (("derate", [k for k in P if k.startswith("S_derate_")]),
                          ("shift", [k for k in P if k.startswith("S_shift_")] + ["P0_paper"]),
                          ("k", [k for k in P if k.startswith("S_k_x")] + ["P0_paper"])):
            red = [P[r][b]["RMSE_reduction_pct"] for r in runs if r in P and b in P[r]]
            err = [P[r][b]["Eerr_shaded"] for r in runs if r in P and b in P[r]]
            if red:
                d[f"derived/{fam}_range/{b}/reduction_min"] = fmt("pct", min(red))
                d[f"derived/{fam}_range/{b}/reduction_max"] = fmt("pct", max(red))
                d[f"derived/{fam}_range/{b}/Eerr_span"] = fmt("pct", max(err) - min(err))
    for tag, runs in (("opaque2m", ("A_voxel_opaque_veg", "A_dsm25d_2m")),):   # range over runs and the four blocks
        err = [P[r][b]["Eerr_shaded"] for r in runs for b in BLOCKS if r in P and b in P[r]]
        if err:
            d[f"derived/{tag}_Eerr/min"] = fmt("Eerr", min(err))
            d[f"derived/{tag}_Eerr/max"] = fmt("Eerr", max(err))
    for bank in ("B1", "B2"):             # clear days with a daily R2 above 0.7
        rows = P.get("daily_P0", {}).get(bank, [])
        for m_ in ("shaded", "base"):
            d[f"derived/daily_P0/{bank}/n_R2_{m_}_above_0.7"] = str(sum(r[f"R2_{m_}"] > 0.7 for r in rows))
    for tag, v in worst.items():          # largest |difference in shaded RMSE| over the four blocks
        d[f"derived/{tag}/max_abs_dRMSE"] = fmt("RMSE", v)
    for tag, v in worst_e.items():        # largest |difference in energy error| over the four blocks
        d[f"derived/{tag}/max_abs_dEerr"] = fmt("pct", v)
    return d


def main():
    P = json.loads(SRC.read_text())
    store = {}
    for name, entry in P.items():
        if not isinstance(entry, dict):
            continue
        for k, v in entry.items():
            if k in ("note", "sam", "eval", "sam_tag", "sam_dir"):
                continue
            flatten(f"{name}/{k}", v, store)
    store.update(derived(P))
    # other results files of the revision, keyed by their file name
    for name, rel, digits in (("clear_days", "out/clear_days.json", 3),
                              ("reclass", "out/lidar/reclass_paper_summary.json", 3),
                              ("facts", "out/paper_facts.json", None),
                              ("osm", "out/lidar/osm_footprint_check.json", None),
                              ("nls", "out/lidar/nls_footprint_check.json", None),
                              ("dsm1m", "out/dsm1m_check.json", None),
                              ("checks", "out/paper_checks.json", None)):
        path = HERE / rel
        if path.exists():
            plain(name, json.loads(path.read_text()), store, digits)
    lines = ["% Generated by VoxSolaris2/revision/phase_b/make_numbers.py from " + SRC.name + ". Do not edit.",
             "% \\res{<key>}: <key> is the path of the value in paper_results.json (or derived/... ,",
             "% defined in make_numbers.py). Missing keys print a bold marker.",
             "\\makeatletter",
             "\\newcommand{\\res}[1]{\\ifcsname res@#1\\endcsname\\csname res@#1\\endcsname"
             "\\else\\textbf{[missing: \\detokenize{#1}]}\\fi}"]
    for k in sorted(store):
        lines.append(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{store[k]}}}")
    lines.append("\\makeatother")
    DST.write_text("\n".join(lines) + "\n")
    print(f"wrote {DST} with {len(store)} values")


if __name__ == "__main__":
    main()
