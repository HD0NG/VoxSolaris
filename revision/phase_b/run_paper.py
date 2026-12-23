"""
Results rebuilt with the model as the submitted paper describes it (requested 17 Oct 2026).
Resumable: results go to out/paper_results.json, SAMs to out/sams_paper/ (one folder per
distinct SAM configuration; out/sams_paper/index.json maps run names to folders).

Paper model P0 = sam_variants.PAPER + runner.PAPER_EVAL:
  16 Vogel-spiral rays per solar disc (Sec 3.4); k_eff = 1 / beta = 0.481 (Sec 3.4; changed 5 Nov
  from the submitted text's sigma / beta = 0.269, which corrected for shoot clumping a second time;
  that value is run as M_k_sigma);
  the full hemisphere computed (decided 21 Oct; the flat 55 deg ceiling of the text and the
  sun-path zone hatched in Figs 2-3 are run as M_ceiling55 and M_sunpath);
  91 x 360 matrix; 200 x 200 m scene (Sec 2.2); no SAM smoothing (none is described);
  attenuation inside the FMI chain for the beam, sky-diffuse and ground-reflected components
  (Sec 3.5 step 3; Eqs. 10, 11, 13); S_diff by Eq. 12; DNI = 0 where the closure
  (GHI - DHI) / cos(zenith) is undefined (Sec 2.4; as run it was NaN and the sample's
  modelled power became zero).
Kept as run, because the paper is silent or cannot be followed as written:
  derates 0.80 / 0.85 and the -30 min shift (decided 7 Oct, to be disclosed);
  the reclassification of preprocessing_v3 (Sec 3.2 as written is run as a variant);
  the self-occlusion zone and roof offsets (Algorithm 1 says only "not the starting voxel");
  the as-run voxel lattice origin. Evaluation as in the paper: daytime = measured > 10 W,
  the 10 clear days; pooled metrics (decided 7 Oct).

 1. Ladder: as run -> paper model, one change at a time.
 2. Paper model with one statement reverted to the as-run setting.
 3. Comparison and ablation (E.8, R1.1, R1.2) on the paper model.
 4. Sensitivity (R1.8, R1.9a, R1.10, R1.11, R1.12, R1.13, E.10, E.11, X.18, X.19, X.23).
 5. Breakdowns and per-day metrics.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import runner as R  # noqa: E402
import sam_variants as SV  # noqa: E402
import run_phase_b as PB  # noqa: E402

# Side-by-side runs (5 Nov: k_eff = 1/beta, no second shoot-clumping correction):
# VOX_RUN_TAG=<tag> writes out/paper_results_<tag>.json and out/sams_paper_<tag>/, and
# VOX_K_EFF=<k> replaces the paper model's k_eff. Unset, nothing changes.
RUN_TAG = os.environ.get("VOX_RUN_TAG", "")
PB.use_store(R.OUT / (f"paper_results_{RUN_TAG}.json" if RUN_TAG else "paper_results.json"))
SAM_DIR = R.OUT / (f"sams_paper_{RUN_TAG}" if RUN_TAG else "sams_paper")
INDEX = SAM_DIR / "index.json"
P = replace(SV.PAPER, k_eff=float(os.environ["VOX_K_EFF"])) if os.environ.get("VOX_K_EFF") else SV.PAPER
PE = R.PAPER_EVAL
V2 = R.EvalConfig()
BOX_300 = (532736.0, 533036.0, 6983366.0, 6983666.0)
GRID = ((0.5, 0), (0, 0.5), (1.0, 0), (0, 1.0), (1.0, 1.0), (0.5, 0.5), (1.5, 0.5), (0.5, 1.5))


def get_sams(cfg: SV.SamConfig):
    """SAMs for one configuration, generated once and read back afterwards."""
    tag = cfg.tag()
    d = SAM_DIR / ("cfg_" + hashlib.sha1(tag.encode()).hexdigest()[:12])
    if not (d / "seconds.json").exists():  # written last
        SV.make_sams(cfg, out_dir=d)
        (d / "config.txt").write_text(tag + "\n")
        (d / "seconds.json").write_text(json.dumps({k: round(v, 1) for k, v in SV.TIMES.items()}))
    return {a: pd.read_csv(d / f"{a}.csv", index_col=0) for a in ("B1", "B2N", "B2S")}, d


def sam_run(name, cfg, note, ec=PE):
    if name in PB.results:
        print(f"skip {name} (done)")
        return
    sams, d = get_sams(cfg)
    index = json.loads(INDEX.read_text()) if INDEX.exists() else {}
    index[name] = d.name
    INDEX.write_text(json.dumps(index, indent=1))
    PB.record(name, sams, ec, note=note, sam_tag=cfg.tag())
    PB.results[name]["sam_dir"] = d.name
    PB.results[name]["sam_seconds"] = json.loads((d / "seconds.json").read_text())
    PB.save()


def daily(key, sams, ec):
    """Per-day clear-sky metrics (the paper's Figs 4-5 day is 4 July)."""
    if key in PB.results:
        return
    res = R.evaluate(sams, ec, periods=("clear",))
    out = {}
    for bank in ("B1", "B2"):
        rows = res[(bank, "clear")]["daily"].to_dict("records")
        out[bank] = [{k: (str(v) if k == "day" else round(float(v), 2)) for k, v in r.items()} for r in rows]
    PB.results[key] = out
    PB.save()


def main():
    stored = R.stored_sams()

    # ---------------- 1. ladder: as run -> paper model ----------------
    PB.record("L0_as_run", stored, V2, "As run (v2 baseline): 6 rays, k = 0.240, full hemisphere, "
              "500 m scene, smoothing 3x3 / 2x2, output x T_eff")
    sam_run("L1_ncone16", SV.SamConfig(n_cone=16), "+ 16 rays per solar disc (Sec 3.4)", ec=V2)
    sam_run("L2_k_paper", SV.SamConfig(n_cone=16, k_eff=P.k_eff), f"+ k_eff = {P.k_eff:.3f} (Sec 3.4)", ec=V2)
    sam_run("L3_matrix360", replace(P, crop=None), "+ 91 x 360 matrix (Sec 3.6.1); full hemisphere computed", ec=V2)
    sam_run("L4_scene200", P, "+ 200 x 200 m scene (Sec 2.2): the paper SAMs", ec=V2)
    ps, _ = get_sams(P)
    PB.record("L5_no_smoothing", ps, replace(V2, window=dict(R.NO_SMOOTHING)), "+ no SAM smoothing", sam_tag=P.tag())
    PB.record("L6_inchain", ps, replace(PE, loader="site_cached"),
              "+ attenuation inside the FMI chain for beam, sky diffuse and ground-reflected (Sec 3.5, Eqs. 10, 11, 13)",
              sam_tag=P.tag())
    PB.record("P0_paper", ps, PE, "+ DNI = 0 where the closure is undefined, instead of NaN (Sec 2.4): the paper model",
              sam_tag=P.tag())

    # ---------------- 2. paper model with one statement reverted ----------------
    sam_run("M_ncone6", replace(P, n_cone=6), "Paper model, 6 rays (as run)")
    sam_run("M_k_asrun", replace(P, k_eff=None), "Paper model, k = 0.240 (as run, G / beta)")
    sam_run("M_k_sigma", replace(P, k_eff=SV.SIGMA / SV.g.BETA_FINLAND),
            "Paper model, k = sigma / beta = 0.269 (as the submitted text described it; shoot clumping twice)")
    sam_run("M_sunpath", replace(P, alt_ceiling="sunpath"),
            "Paper model, directions above the summer-solstice sun path + 2 deg not computed and counted as "
            "unobstructed (the hatched zone of the submitted Figs 2-3)")
    sam_run("M_ceiling55", replace(P, alt_ceiling=55.0), "Paper model, flat 55 deg ceiling (the text of Secs 3.6.1, 4.3)")
    sam_run("M_scene500", replace(P, crop=None), "Paper model, 500 x 500 m scene (as run)")
    PB.record("M_smoothing", ps, replace(PE, window=dict(R.WINDOW)), "Paper model, SAM smoothing 3x3 / 2x2 (as run)",
              sam_tag=P.tag())
    PB.record("M_posthoc", ps, replace(PE, chain="posthoc"), "Paper model, output x T_eff (as run)", sam_tag=P.tag())
    PB.record("M_ground_unshaded", ps, replace(PE, chain="inchain"),
              "Paper model, ground-reflected not shaded (FMI hooks; Sec 6.5.2 of the submitted text)", sam_tag=P.tag())

    # ---------------- 3. comparison and ablation ----------------
    # Opaque vegetation is never skipped in the self-occlusion zone (sam_variants.opaque_skippable, fixed
    # 3 Nov 2026). On 1 m grids, b2_skip = 2 m keeps Bank 2's self-occlusion zone at its 2 m-grid extent
    # (the 26-neighbour block shrinks with the voxels, and two Bank 2 south points were blocked by their own roof).
    sam_run("A_dsm25d_2m", replace(P, dsm25d=True),
            "2.5D surface model (DSM extruded down, all opaque; vegetation never skipped), 2 m")
    sam_run("A_dsm25d_1m", replace(P, dsm25d=True, voxel_size=1.0, api_cell=2.0, b2_skip=2.0),
            "2.5D surface model, 1 m raster (vegetation never skipped; Bank 2 d_skip 2 m)")
    sam_run("A_voxel_opaque_veg", replace(P, veg_mode="opaque"), "Voxels, vegetation opaque (never skipped)")
    sam_run("A_buildings_only", replace(P, veg_mode="none"), "Voxels, vegetation removed")
    sam_run("A_ncone1", replace(P, n_cone=1), "Beer-Lambert voxels, disc centre ray only")
    sam_run("A_centre_point", replace(P, points="centre"), "Beer-Lambert voxels, one point per array")

    # ---------------- 4. sensitivity ----------------
    for km in (0.5, 0.75, 1.5, 2.0):
        sam_run(f"S_k_x{km}", replace(P, k_mult=km), f"k_eff x{km} (k = {P.k_eff * km:.3f})")
    sam_run("S_voxel_1m", replace(P, voxel_size=1.0, api_cell=2.0, b2_skip=2.0),
            "1 m voxels, penetration index on 2 m columns; Bank 2 d_skip 2 m (self-occlusion zone of the 2 m grid)")
    sam_run("S_voxel_4m", replace(P, voxel_size=4.0), "4 m voxels, penetration index on 4 m columns")
    sam_run("S_b1_anchor_current", replace(P, b1_anchor=(532882.00, 6983507.00)),
            "Bank 1 anchor as in the current code (0.5 m west)")
    sam_run("S_scene300", replace(P, crop=BOX_300), "300 x 300 m scene around the installation")
    for thr in ("0.60", "0.80"):
        sam_run(f"S_reclass_seed{thr}", replace(P, lidar=str(R.OUT / f"lidar/reclassified_seed{thr}.laz")),
                f"As-run reclassification with seed threshold {thr} (as run 0.70)")
    for thr in ("0.60", "0.70", "0.80"):
        sam_run(f"S_reclass_sec32_P{thr}", replace(P, lidar=str(R.OUT / f"lidar/reclassified_paper_P{thr}.laz")),
                f"Reclassification as Sec 3.2 is written: planarity > {thr}, HAG > 3 m, no other step")
    sam_run("S_unmapped_reverted", replace(P, lidar=str(R.OUT / "lidar/reclassified_unmapped_reverted.laz")),
            "The building object without an OSM footprint (22 m east of Bank 1) back to high vegetation (footprint_check.py)")
    for dx, dy in GRID:
        sam_run(f"S_grid_{dx}_{dy}", replace(P, origin_shift=(dx, dy, 0.0)),
                f"Voxel grid origin shifted by ({dx}, {dy}) m, arrays fixed")
    for dx, dy in ((0.5, 0), (0, 0.5), (0.5, 0.5)):
        sam_run(f"S_grid_dsm1m_{dx}_{dy}",
                replace(P, dsm25d=True, voxel_size=1.0, api_cell=2.0, b2_skip=2.0, origin_shift=(dx, dy, 0.0)),
                f"2.5D 1 m surface model (vegetation never skipped; Bank 2 d_skip 2 m), grid origin shifted by ({dx}, {dy}) m")
    for d in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        PB.record(f"S_derate_{d:.2f}", ps, replace(PE, derate={"B1": d, "B2": d}), f"Derate {d:.2f} for both banks",
                  sam_tag=P.tag())
    for s in (0, -15, -45, -60):
        PB.record(f"S_shift_{s}", ps, replace(PE, shift_min=float(s)), f"Time shift {s} min", sam_tag=P.tag())
    PB.record("S_daytime_elev0", ps, replace(PE, daytime="elev0"), "Daytime = solar elevation > 0 deg (R1.11)",
              sam_tag=P.tag())
    PB.record("S_daytime_elev5", ps, replace(PE, daytime="elev5"), "Daytime = solar elevation > 5 deg",
              sam_tag=P.tag())
    PB.record("S_clear8_sza80", ps, PE, "Clear days ranked with the detection's cutoff (zenith < 80 deg): 8 days",
              sam_tag=P.tag(), periods=("clear",), days_override={"clear": PB.CLEAR8})
    PB.record("S_diffuse_moon_spencer", ps, replace(PE, diffuse_weight="moon_spencer"),
              "S_diff with an overcast (Moon-Spencer) sky instead of an isotropic sky", sam_tag=P.tag())
    PB.record("S_poa_kernel", ps, replace(PE, diffuse_kernel="poa"),
              "S_diff weighted by the panel's view of the sky (E.10a)", sam_tag=P.tag())
    PB.record("S_circumsolar_beam", ps, replace(PE, chain="paper_cs"),
              "Circumsolar diffuse shaded with the beam factor (R1.13)", sam_tag=P.tag())
    # derates re-estimated with P0 on the unshaded bright clear-day samples (paper_checks.py; until 3 Nov 2026
    # the as-submitted model gave 0.872 / 0.921)
    cm = json.loads((R.OUT / "paper_checks.json").read_text())["conversion"]["close_mount"]
    cm_derate = {b: cm[b]["meas_ac_over_model_dc"] for b in ("B1", "B2")}
    PB.record("S_close_mount_rederated", ps, replace(PE, temp_model="close_mount", derate=cm_derate),
              f"King close-roof-mount constants, derates re-estimated with P0 on unshaded clear-sky samples "
              f"({cm_derate['B1']} / {cm_derate['B2']}; paper_checks.py)", sam_tag=P.tag())
    PB.record("S_solar_midpoint", ps, replace(PE, solar_offset_min=2.5),
              "Solar angles at the midpoint of each 5-minute irradiance window (label + 2.5 min)", sam_tag=P.tag())
    sam_run("S_module_datasheet", replace(P, panel_size=(1.002, 1.684)),
            "Module datasheet values (Amerisolar AS-6M30-HC, 330 W; added 30 Oct): panels 1.002 x 1.684 m, "
            "monocrystalline reflectance constant 0.169, King open-rack glass/polymer constants (-3.56, -0.075), "
            "Huld k3 -0.0036 (-0.36 %/K at STC); derates as P0",
            ec=replace(PE, temp_model="open_rack_glass_polymer", reflectance=0.169, huld_k3=-0.0036))

    # ---------------- 5. breakdowns and per-day metrics ----------------
    PB.breakdown("breakdowns_P0", ps, PE)
    PB.breakdown("breakdowns_P0_moon_spencer", ps, replace(PE, diffuse_weight="moon_spencer"))
    daily("daily_P0", ps, PE)
    daily("daily_L0_as_run", stored, V2)


if __name__ == "__main__":
    main()
