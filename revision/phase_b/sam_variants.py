"""
Shadow attenuation matrix (SAM) generator with switches for the revision experiments.

It reuses the published numba kernels (3D-DDA traversal with Beer-Lambert attenuation)
from shadow_matrix_simulation_re.py and the Bank 2 array geometry from
shadow_matrix_simulation_b2.py. With the default settings it reproduces the
published SAMs exactly (checked in check_regression()).

Switches
--------
veg_mode    "bl"      vegetation voxels attenuate with Beer-Lambert (published)
            "opaque"  vegetation voxels block the ray (transmittance 0)
            "none"    vegetation removed (buildings and terrain only)
dsm25d      True: 2.5D surface model. Every voxel from the ground up to the highest
            occupied voxel of its column is opaque, i.e. a raster DSM extruded down.
opaque_skippable  False (since 3 Nov 2026): vegetation made opaque keeps a vegetation class with
            a density that transmits nothing, so that, as for P0, it is never skipped in the
            self-occlusion zone (Sec 3.4). True: as run before, vegetation became the building
            class and was skipped next to the panels like the own roof.
k_eff       extinction coefficient; None = as run, G / beta = 0.240 (G = 0.5)
            PAPER uses 1 / beta = 0.481 (5 Nov; the submitted text's sigma / beta = 0.269 is M_k_sigma)
k_mult      multiplier on the extinction coefficient
n_cone      rays per solar disc (1 = disc centre only; as run 6, paper 16)
alt_ceiling directions above this solar altitude (deg) are not traced and stored as NaN;
            None = full hemisphere (as run); 55.0 = the flat ceiling stated in the text;
            "sunpath" = the uncomputed zone drawn in the paper's SAM figures: everything above
            the summer-solstice sun path + 2 deg (2 deg where the sun stays below the horizon)
wrap_col    True: 91 x 361 with Azimuth_360 = Azimuth_0 (as run); False: 91 x 360 (paper)
crop        scene extent; PAPER uses the 200 x 200 m analysis area of Sec 2.2 (BOX_200)
voxel_size  voxel edge length in m (published 2.0)
api_cell    column size in m for the penetration index; None = voxel_size (published)
points      "panels" (one point per panel, published) or "centre" (array centroid only)
b1_anchor   Bank 1 anchor x, y (published 532882.50, 6983507.00)
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from functools import lru_cache
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pvlib

import shadow_matrix_simulation_b2 as g2
import shadow_matrix_simulation_re as g

ROOT = Path(g.__file__).resolve().parent
LIDAR_DEFAULT = ROOT / "output/reclassified_final_v5.laz"
G_SPHERICAL = 0.5     # G(theta) the published kernel multiplies k by
SIGMA = 0.56          # optical scaling parameter of the paper (Kuusk 1995)
# 200 x 200 m analysis area of Sec 2.2, centred on the installation (crop of the earlier
# reclassification notebook, RdTest/reclassify_LiDAR_v2.ipynb: centre 532886, 6983516)
BOX_200 = (532786.0, 532986.0, 6983416.0, 6983616.0)
TIMES: Dict[str, float] = {}   # wall time of the last sweep per bank (s)


@dataclass
class SamConfig:
    veg_mode: str = "bl"
    dsm25d: bool = False
    k_eff: Optional[float] = None
    k_mult: float = 1.0
    n_cone: int = 6
    alt_ceiling: Optional[Union[float, str]] = None
    wrap_col: bool = True
    voxel_size: float = 2.0
    api_cell: Optional[float] = None
    points: str = "panels"
    panel_size: Tuple[float, float] = (1.0, 1.6)  # width x length along the slope (m); datasheet 1.002 x 1.684
    b1_anchor: Tuple[float, float] = (532882.50, 6983507.00)
    lidar: str = str(LIDAR_DEFAULT)
    crop: Optional[Tuple[float, float, float, float]] = None  # xmin, xmax, ymin, ymax
    origin_shift: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # grid origin moved by -shift (m)
    # as-run geometry per bank (Bank 1: script entry point; Bank 2: notebook cell 7)
    b1_offset: float = -0.5
    b1_skip: float = 3.0
    b2_offset: float = -1.5
    b2_skip: float = 1.0
    opaque_skippable: bool = False

    def tag(self) -> str:
        d = asdict(self)
        base = asdict(SamConfig())
        parts = [f"{k}={v}" for k, v in d.items() if v != base[k] and k not in ("lidar", "opaque_skippable")]
        if self.lidar != base["lidar"]:
            parts.append(f"lidar={Path(self.lidar).stem}")
        # the fixed opaque variants get their own folders; the as-run ones keep the old tags
        if (self.veg_mode == "opaque" or self.dsm25d) and not self.opaque_skippable:
            parts.append("opaque_veg=unskipped")
        return "default" if not parts else ",".join(parts)


# ---------------------------------------------------------------------------
# Voxelisation
# ---------------------------------------------------------------------------

def voxelize(points, classes, voxel_size, beta=g.BETA_FINLAND, api_cell=None, force_custom=False, origin=None):
    """Published voxelize_scene, with the penetration-index column size decoupled."""
    if not force_custom and origin is None and (api_cell is None or abs(api_cell - voxel_size) < 1e-9):
        return g.voxelize_scene(points, classes, voxel_size, beta)
    if api_cell is None:
        api_cell = voxel_size

    scene_min = np.min(points, axis=0) if origin is None else np.asarray(origin, dtype=np.float64)
    scene_max = np.max(points, axis=0)
    grid_dims = np.maximum(np.ceil((scene_max - scene_min) / voxel_size).astype(np.int32), 1)
    nx, ny, nz = grid_dims
    vi = np.clip(np.floor((points - scene_min) / voxel_size).astype(np.int32), 0, grid_dims - 1)
    vi_x, vi_y, vi_z = vi[:, 0], vi[:, 1], vi[:, 2]
    class_grid = g._assign_class_priority(vi_x, vi_y, vi_z, classes, nx, ny, nz)

    ground = classes == g.GROUND_CLASS
    veg = (classes == 3) | (classes == 4) | (classes == 5)

    # penetration index on api_cell columns
    adims = np.maximum(np.ceil((scene_max[:2] - scene_min[:2]) / api_cell).astype(np.int32), 1)
    ai = np.clip(np.floor((points[:, :2] - scene_min[:2]) / api_cell).astype(np.int32), 0, adims - 1)
    aflat = ai[:, 0].astype(np.int64) * adims[1] + ai[:, 1]
    tot = np.bincount(aflat, minlength=adims[0] * adims[1])
    gnd = np.bincount(aflat[ground], minlength=adims[0] * adims[1])
    api = np.ones(adims[0] * adims[1], dtype=np.float32)
    ok = tot > 0
    api[ok] = gnd[ok] / tot[ok]
    api = np.clip(api, 0.01, 1.0).reshape(adims)
    lai_api = -beta * np.log(api)

    # map each voxel column centre to its penetration-index cell
    cx = scene_min[0] + (np.arange(nx) + 0.5) * voxel_size
    cy = scene_min[1] + (np.arange(ny) + 0.5) * voxel_size
    ix = np.clip(np.floor((cx - scene_min[0]) / api_cell).astype(int), 0, adims[0] - 1)
    iy = np.clip(np.floor((cy - scene_min[1]) / api_cell).astype(int), 0, adims[1] - 1)
    column_lai_e = lai_api[np.ix_(ix, iy)]

    flat2 = vi_x.astype(np.int64) * ny + vi_y
    veg2 = np.bincount(flat2[veg], minlength=nx * ny).reshape(nx, ny)
    flat3 = vi_x[veg].astype(np.int64) * ny * nz + vi_y[veg].astype(np.int64) * nz + vi_z[veg]
    dens = np.bincount(flat3, minlength=nx * ny * nz).astype(np.float32).reshape(nx, ny, nz)
    safe = np.where(veg2 > 0, veg2, 1).astype(np.float32)
    dens = dens / safe[:, :, None] * (column_lai_e / voxel_size)[:, :, None]
    dens[veg2 == 0, :] = 0.0

    g._fill_below_surface(class_grid, g.GROUND_CLASS, g.CLASS_PRIORITY)
    g._fill_below_surface(class_grid, g.BUILDING_CLASS, g.CLASS_PRIORITY)
    return class_grid, dens.astype(np.float32), scene_min, grid_dims


OPAQUE_LAD = 1e9   # leaf-area density (m2 m-3) of opaque vegetation: no ray gets through one voxel


def apply_modes(class_grid, dens_grid, cfg: SamConfig):
    orig = class_grid
    class_grid = class_grid.copy()
    dens_grid = dens_grid.copy()
    if cfg.dsm25d:
        occupied = class_grid > 0
        nz = class_grid.shape[2]
        top = np.where(occupied.any(axis=2), nz - 1 - np.argmax(occupied[:, :, ::-1], axis=2), -1)
        z = np.arange(nz)[None, None, :]
        solid = z <= top[:, :, None]
        class_grid[solid] = g.BUILDING_CLASS
        dens_grid[:] = 0.0
        if not cfg.opaque_skippable:
            # columns topped by vegetation: their building and ground voxels stay building, every other
            # voxel up to the top becomes opaque vegetation, which the self-occlusion zone never skips
            ix, iy = np.indices(top.shape)
            top_cls = np.where(top >= 0, orig[ix, iy, np.clip(top, 0, nz - 1)], 0)
            veg_col = (top_cls >= 3) & (top_cls <= 5)
            keep = (orig == g.BUILDING_CLASS) | (orig == g.GROUND_CLASS)
            fill_veg = solid & veg_col[:, :, None] & ~keep
            class_grid[fill_veg] = 5
            dens_grid[fill_veg] = OPAQUE_LAD
        return class_grid, dens_grid
    veg = (class_grid >= 3) & (class_grid <= 5)
    if cfg.veg_mode == "opaque":
        if cfg.opaque_skippable:
            class_grid[veg] = g.BUILDING_CLASS
        else:
            dens_grid[veg] = OPAQUE_LAD
    elif cfg.veg_mode == "none":
        dens_grid[:] = 0.0
    elif cfg.veg_mode != "bl":
        raise ValueError(cfg.veg_mode)
    return class_grid, dens_grid


# ---------------------------------------------------------------------------
# Array geometry (as run)
# ---------------------------------------------------------------------------

def roof_z(points, classes, xy, offset, scene_min_z, radius=3.0):
    d = np.linalg.norm(points[:, :2] - np.asarray(xy), axis=1)
    roof = points[(d < radius) & (classes == g.BUILDING_CLASS)]
    return (roof[:, 2].max() + offset) if len(roof) else scene_min_z


def array_points(bank, points, classes, scene_min, cfg: SamConfig):
    if bank == "B1":
        xy = np.asarray(cfg.b1_anchor)
        z = roof_z(points, classes, xy, cfg.b1_offset, scene_min[2])
        pts = g.generate_pv_array_points(np.array([xy[0], xy[1], z]), tilt_deg=12, az_deg=170,
                                         panel_width_m=cfg.panel_size[0], panel_height_m=cfg.panel_size[1], row_configuration=(5, 4, 3))
    elif bank == "B2N":
        xy = g2.NORTH_CORNER_2D
        z = roof_z(points, classes, xy, cfg.b2_offset, scene_min[2])
        pts = g2.generate_pv_array_points(np.array([xy[0], xy[1], z]), tilt_deg=20, az_deg=260,
                                          panel_width_m=cfg.panel_size[0], panel_height_m=cfg.panel_size[1], row_configuration=(6, 2),
                                          align="left")
    elif bank == "B2S":
        xy = g2.SOUTH_CORNER_2D
        z = roof_z(points, classes, xy, cfg.b2_offset, scene_min[2])
        pts = g2.generate_pv_array_points(np.array([xy[0], xy[1], z]), tilt_deg=20, az_deg=260,
                                          panel_width_m=cfg.panel_size[0], panel_height_m=cfg.panel_size[1], row_configuration=(4, 2),
                                          align="right")
    else:
        raise ValueError(bank)
    if cfg.points == "centre":
        pts = pts.mean(axis=0, keepdims=True)
    return np.ascontiguousarray(pts)


# ---------------------------------------------------------------------------
# Hemispherical sweep (as run)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def sunpath_ceiling(lat=62.9798, lon=27.6486, buffer=2.0) -> np.ndarray:
    """Altitude (deg) above which each 1-deg azimuth bin is left uncomputed: the summer-solstice
    sun path + buffer, built exactly as the hatched zone of the paper's SAM figures
    (visual_utils.plot_shadow_matrix_with_sunpaths): 10-min sun positions on 21 June 2021,
    interpolated over azimuth, 0 where the sun stays below the horizon. No sun position of the
    year lies above that path, so beam lookups never fall in the zone."""
    times = pd.date_range("2021-06-21 00:00", "2021-06-21 23:59", freq="10min", tz="Europe/Helsinki")
    sol = pvlib.solarposition.get_solarposition(times, lat, lon)
    day = sol[sol["elevation"] > 0].sort_values("azimuth")
    return np.interp(np.arange(g.AZIMUTH_STEPS, dtype=float), day["azimuth"].values, day["elevation"].values,
                     left=0.0, right=0.0) + buffer


def sweep(pts, scene_min, voxel_size, grid_dims, class_grid, dens_grid, k, n_cone, skip, buf=0.1,
          alt_ceiling=None, wrap_col=True):
    offsets = np.zeros((1, 2)) if n_cone == 1 else g.precompute_cone_offsets(n_cone)
    r = np.deg2rad(g.SOLAR_ANGULAR_RADIUS_DEG)
    args = (np.ascontiguousarray(scene_min), float(voxel_size), np.ascontiguousarray(grid_dims),
            np.ascontiguousarray(class_grid), np.ascontiguousarray(dens_grid), float(k),
            g.GROUND_CLASS, g.BUILDING_CLASS, buf, float(skip))
    els = np.linspace(0, np.pi / 2, g.ELEVATION_STEPS, endpoint=True)
    azs = np.linspace(0, 2 * np.pi, g.AZIMUTH_STEPS, endpoint=False)
    T = np.zeros((g.ELEVATION_STEPS, g.AZIMUTH_STEPS))
    if alt_ceiling == "sunpath":
        ceiling = sunpath_ceiling()
    elif alt_ceiling is None or isinstance(alt_ceiling, (int, float)):
        ceiling = None
    else:
        raise ValueError(alt_ceiling)
    for ei, el in enumerate(els):
        if el < 0.001:
            continue  # horizon row: transmittance 0, as published
        if ceiling is None and alt_ceiling is not None and ei > alt_ceiling:
            T[ei, :] = np.nan  # above the computation ceiling: uncomputed mask
            continue
        dirs = np.stack([np.cos(el) * np.sin(azs), np.cos(el) * np.cos(azs), np.full_like(azs, np.sin(el))], 1)
        for ai in range(g.AZIMUTH_STEPS):
            if ceiling is not None and ei > ceiling[ai]:
                T[ei, ai] = np.nan  # outside the sun path: uncomputed zone
                continue
            cone = g.build_cone_directions(dirs[ai], r, offsets)
            T[ei, ai] = g.trace_batch(pts, cone, *args)
    df = pd.DataFrame(1.0 - T, index=[f"Altitude_{i}" for i in range(g.ELEVATION_STEPS)],
                      columns=[f"Azimuth_{i}" for i in range(g.AZIMUTH_STEPS)])
    if wrap_col:
        df["Azimuth_360"] = df["Azimuth_0"]
    return df


_SCENE_CACHE: Dict[tuple, tuple] = {}


def make_sams(cfg: SamConfig, banks=("B1", "B2N", "B2S"), out_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Return {bank: SAM DataFrame (91 x 361, shadow intensity)} for one configuration."""
    key = (cfg.lidar, cfg.voxel_size, cfg.api_cell, cfg.crop, tuple(cfg.origin_shift))
    if key not in _SCENE_CACHE:
        pts, cls = g.load_and_prepare_lidar(cfg.lidar, relevant_classes=g.RELEVANT_CLASSES)
        origin = None
        if cfg.crop is not None or any(cfg.origin_shift):
            # keep the as-run grid origin (minimum of the as-run scene), optionally shifted
            if "_placement" not in _SCENE_CACHE:
                _SCENE_CACHE["_placement"] = g.load_and_prepare_lidar(str(LIDAR_DEFAULT), relevant_classes=g.RELEVANT_CLASSES)
            origin = _SCENE_CACHE["_placement"][0].min(axis=0) - np.asarray(cfg.origin_shift)
        if cfg.crop is not None:
            x0, x1, y0, y1 = cfg.crop
            keep = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
            pts, cls = pts[keep], cls[keep]
        cg, dg, smin, dims = voxelize(pts, cls, cfg.voxel_size, api_cell=cfg.api_cell, origin=origin)
        placement = _SCENE_CACHE.get("_placement")
        _SCENE_CACHE.clear()
        if placement is not None:
            _SCENE_CACHE["_placement"] = placement
        _SCENE_CACHE[key] = (pts, cls, cg, dg, smin, dims)
    pts, cls, cg, dg, smin, dims = _SCENE_CACHE[key]
    cgm, dgm = apply_modes(cg, dg, cfg)
    # the kernel attenuates with exp(-k * G * LAD * ds), G = 0.5
    k = (g.K_BASE_FINLAND if cfg.k_eff is None else cfg.k_eff / G_SPHERICAL) * cfg.k_mult
    # Arrays are always placed with the as-run LiDAR, so that variants of the point cloud
    # (reclassification thresholds, crops) change the obstacles but never the panel heights.
    if cfg.lidar != str(LIDAR_DEFAULT) or cfg.crop is not None or any(cfg.origin_shift):
        if "_placement" not in _SCENE_CACHE:
            _SCENE_CACHE["_placement"] = g.load_and_prepare_lidar(str(LIDAR_DEFAULT), relevant_classes=g.RELEVANT_CLASSES)
        ppts, pcls = _SCENE_CACHE["_placement"]
    else:
        ppts, pcls = pts, cls
    out = {}
    for bank in banks:
        t0 = time.time()
        ap = array_points(bank, ppts, pcls, smin, cfg)
        skip = cfg.b1_skip if bank == "B1" else cfg.b2_skip
        out[bank] = sweep(ap, smin, cfg.voxel_size, dims, cgm, dgm, k, cfg.n_cone, skip,
                          alt_ceiling=cfg.alt_ceiling, wrap_col=cfg.wrap_col)
        TIMES[bank] = time.time() - t0
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            out[bank].to_csv(out_dir / f"{bank}.csv")
        print(f"  SAM {bank} [{cfg.tag()}] {TIMES[bank]:.1f}s", flush=True)
    return out


# The model as the submitted paper describes it (Secs 2.2, 3.4, 3.6.1, 4.3): 16 Vogel-spiral
# rays per solar disc, k_eff = 1 / beta (changed 5 Nov from the submitted sigma / beta, which
# corrected for shoot clumping a second time; run as M_k_sigma), a 91 x 360 matrix and the 200 x 200 m analysis
# area, computed over the full hemisphere (decided 21 Oct; the submitted SAMs were full-
# hemisphere too). The flat 55 deg ceiling of the text (PAPER_55) and the sun-path zone hatched
# in the submitted Figs 2-3 (PAPER_SUNPATH) are run as variants. The voxel lattice keeps the as-run origin, so that the crop removes obstacles without
# moving the grid. Not taken from the paper: the reclassification (Sec 3.2 as written marks
# canopy as building; see reclass_paper.py) and the self-occlusion zone of Algorithm 1 (as
# run, see X.8).
PAPER = SamConfig(k_eff=1.0 / g.BETA_FINLAND, n_cone=16, alt_ceiling=None, wrap_col=False, crop=BOX_200)
PAPER_SUNPATH = SamConfig(k_eff=1.0 / g.BETA_FINLAND, n_cone=16, alt_ceiling="sunpath", wrap_col=False, crop=BOX_200)
PAPER_55 = SamConfig(k_eff=1.0 / g.BETA_FINLAND, n_cone=16, alt_ceiling=55.0, wrap_col=False, crop=BOX_200)


def check_regression() -> dict:
    """Default config must reproduce the three published SAMs."""
    stored = {
        "B1": ROOT / "results/shadow_matrix_results_SE_pro/shadow_attenuation_matrix_conecasting_SE_v10.csv",
        "B2N": ROOT / "results/shadow_matrix_results_W_pro/shadow_attenuation_matrix_conecasting_W_north_v3.csv",
        "B2S": ROOT / "results/shadow_matrix_results_W_pro/shadow_attenuation_matrix_conecasting_W_south_v3.csv",
    }
    sams = make_sams(SamConfig())
    res = {}
    for b, p in stored.items():
        d = np.abs(sams[b].values - pd.read_csv(p, index_col=0).values)
        res[b] = {"max_abs_diff": float(d.max()), "n_diff": int((d > 1e-12).sum())}
    # the decoupled voxeliser must equal the published one when api_cell == voxel_size
    pts, cls = g.load_and_prepare_lidar(str(LIDAR_DEFAULT), relevant_classes=g.RELEVANT_CLASSES)
    a = g.voxelize_scene(pts, cls, 2.0, g.BETA_FINLAND)
    b = voxelize(pts, cls, 2.0, api_cell=2.0, force_custom=True)
    res["voxelize_custom_vs_published"] = {
        "class_equal": bool(np.array_equal(a[0], b[0])),
        "dens_max_abs_diff": float(np.abs(a[1] - b[1]).max()),
    }
    return res


if __name__ == "__main__":
    import json
    print(json.dumps(check_regression(), indent=2))
