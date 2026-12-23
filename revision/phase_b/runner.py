"""
Evaluation runner for the revision.

The unshaded FMI forecast does not depend on the shadow matrix, so it is computed once
per array and day and cached. Any SAM variant, derate, time shift or daytime definition
is then applied afterwards, following pv_analysis_re.pv_analysis step by step.

Conventions
-----------
legacy  as published: clear-sky RMSE/MAE/MBE are means of daily values, energy summed
        over samples with measured power > 10 W; full period pooled, energy over all
        samples; hemisphere factor with the off-by-one altitude index.
v2      pooled metrics everywhere (daily means kept as secondary), energy over all
        samples, corrected hemisphere factor, one irradiance loader for both banks.
PAPER   the model as the submitted paper describes it: no SAM smoothing, attenuation
        inside the FMI chain for all three plane-of-array components (Eqs. 10, 11, 13),
        DNI = 0 where the closure is undefined (Sec 2.4), with the SAMs of
        sam_variants.PAPER. Derates and time shift as v2.

The FMI package is imported from the wheel committed in this repository (whl/), the build
the published results were computed with. The copy installed in the environment is not
used: on 17 Oct 2026 it was an older build without the shading hooks, whose unshaded output
differs by up to 62 W per sample.
"""

from __future__ import annotations

import hashlib
import io
import pickle
import shutil
import sys
import warnings
import zipfile
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field, replace
from datetime import timedelta
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import pvlib
from scipy.ndimage import uniform_filter
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

WHEEL = ROOT / "whl/fmi_pv_forecast-0.1.0-py3-none-any.whl"
VENDOR = HERE.parent / "_vendor_fmi"


def _use_repository_wheel():
    """Extract the committed wheel (once per wheel hash) and put it first on sys.path."""
    sha = hashlib.sha256(WHEEL.read_bytes()).hexdigest()
    stamp = VENDOR / "WHEEL_SHA256"
    if not stamp.exists() or stamp.read_text().strip() != sha:
        shutil.rmtree(VENDOR, ignore_errors=True)
        with zipfile.ZipFile(WHEEL) as z:
            z.extractall(VENDOR)
        stamp.write_text(sha)
    sys.path.insert(0, str(VENDOR))


_use_repository_wheel()
import fmi_pv_forecaster as pvfc  # noqa: E402
from fmi_pv_forecaster import pv_forecaster as _pvf  # noqa: E402
from fmi_pv_forecaster.helpers import irradiance_transpositions as _it  # noqa: E402
from fmi_pv_forecaster.helpers import output_estimator as _oe  # noqa: E402
from fmi_pv_forecaster.helpers import panel_temperature_estimator as _pte  # noqa: E402
from fmi_pv_forecaster.helpers import reflection_estimator as _re  # noqa: E402

assert Path(pvfc.__file__).resolve().is_relative_to(VENDOR.resolve()), pvfc.__file__
import pv_analysis_b2 as pva2  # noqa: E402
import pv_analysis_re as pva1  # noqa: E402
from build_extra_data import make_extra_data_loader  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

LAT, LON = 62.979849, 27.648656
STATION = (62.8924, 27.6353)
RAD = ROOT / "data/pvdata/Kuopio Savilahti 1.4.2021 - 1.10.2021_rad.csv"
TW = ROOT / "data/pvdata/Kuopio Savilahti 1.4.2021 - 1.10.2021_temp_wind.csv"
CLEAR = ROOT / "data/Clear_sky_minutes_kuopio_RH16.txt"
PV = ROOT / "data/pvdata/pv_21.xlsx"
STORED_SAM = {
    "B1": ROOT / "results/shadow_matrix_results_SE_pro/shadow_attenuation_matrix_conecasting_SE_v10.csv",
    "B2N": ROOT / "results/shadow_matrix_results_W_pro/shadow_attenuation_matrix_conecasting_W_north_v3.csv",
    "B2S": ROOT / "results/shadow_matrix_results_W_pro/shadow_attenuation_matrix_conecasting_W_south_v3.csv",
}
ARRAYS = {"B1": (12.0, 170.0, 3.96), "B2N": (20.0, 260.0, 4.62 * 8 / 14), "B2S": (20.0, 260.0, 4.62 * 6 / 14)}
BANK_ARRAYS = {"B1": ("B1",), "B2": ("B2N", "B2S")}
WINDOW = {"B1": (3, 3), "B2N": (2, 2), "B2S": (2, 2)}
TZ = pva1.SiteConfig().tz


@dataclass
class EvalConfig:
    derate: Dict[str, float] = field(default_factory=lambda: {"B1": 0.80, "B2": 0.85})
    shift_min: float = -30.0
    window: Dict[str, tuple] = field(default_factory=lambda: dict(WINDOW))
    sdiff_fix: bool = True
    loader: str = "site_cached"          # or "station_build" (legacy Bank 2 full period),
    #                                       "site_cached_dni0" (DNI = 0 where the closure is undefined)
    daytime: str = "power10"              # "power10" | "elev0" | "elev5"
    convention: str = "v2"                # "v2" | "legacy"
    diffuse_weight: str = "isotropic"     # "isotropic" | "moon_spencer" (overcast sky, zenith 3x horizon)
    diffuse_kernel: str = "horizontal"    # "horizontal" (Eq. 12 as run) | "poa" (weighted by the panel's view of the sky)
    chain: str = "posthoc"                # "posthoc" (output x T_eff, as run) | "inchain" (FMI dni/dhi_shading hooks)
    #                                       | "inchain_cs" (as inchain, circumsolar diffuse shaded with the beam factor)
    #                                       | "paper" (as inchain, ground-reflected also x (1 - S_diff), Eq. 13)
    #                                       | "paper_cs" (as paper, circumsolar diffuse shaded with the beam factor)
    temp_model: str = "open_rack"         # King constants: "open_rack" (package default) | "close_mount"
    #                                       | "open_rack_glass_polymer" (glass/backsheet, as the module datasheet)
    reflectance: float = 0.159            # angular-loss constant: package value (polycrystalline) | 0.169 (mono)
    huld_k3: float = -0.004681            # Huld k3: package value (about -0.47 %/K at STC) | -0.0036 (-0.36 %/K)
    solar_offset_min: float = 0.0         # solar angles at label + offset (2.5 = midpoint of the 5-min window);
    #                                       the outputs are moved back to the labels before the time shift


NO_SMOOTHING = {"B1": (1, 1), "B2N": (1, 1), "B2S": (1, 1)}
PAPER_EVAL = EvalConfig(window=dict(NO_SMOOTHING), chain="paper", loader="site_cached_dni0")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def clear_days():
    return [pd.Timestamp(d).date() for d in pva1.find_clear_days(
        CLEAR, threshold=0.85, ranking_mode="daylight_fraction", latitude=LAT, longitude=LON,
        timestamp_tz="UTC", daylight_altitude_deg=0.0)["Date"]]


def full_days():
    return [d.date() for d in pd.date_range("2021-05-01", "2021-09-30", freq="D")]


def _replace_dni(df, lat, lon, nan_to_zero=False):
    sp = pvlib.solarposition.get_solarposition(df.index, lat, lon)
    dni = pvlib.irradiance.dni(ghi=df["ghi"], dhi=df["dhi"], zenith=sp["apparent_zenith"])
    df["dni_cams"] = df["dni"].copy()
    df["dni"] = dni.clip(lower=0)
    if nan_to_zero:
        # Sec 2.4: DNI = 0 where the closure is undefined (DHI > GHI, or zenith >= 88 deg in
        # pvlib). As run it stayed NaN, and the FMI chain then returned zero power for the sample.
        df["dni"] = df["dni"].fillna(0.0)
    return df


_station_loader = None


def load_extra(day, loader, solar_offset_min: float = 0.0):
    """site_cached: as run. site_cached_dni0: as run, with DNI = 0 instead of NaN (Sec 2.4).
    solar_offset_min: the index is moved by this offset first, so that every solar angle (closure,
    transposition, angle of incidence, SAM lookup) is computed at label + offset."""
    global _station_loader
    if loader in ("site_cached", "site_cached_dni0"):
        df = pva1.load_extra_data_csv(ROOT / f"output/extra_data_{day}.csv")
        if solar_offset_min:
            df.index = df.index + pd.Timedelta(minutes=solar_offset_min)
        return _replace_dni(df, LAT, LON, nan_to_zero=loader == "site_cached_dni0")
    assert not solar_offset_min, "solar_offset_min is implemented for the cached site loaders only"
    if loader == "station_build":
        if _station_loader is None:
            _station_loader = make_extra_data_loader(rad_csv=str(RAD), temp_wind_csv=str(TW),
                                                     latitude=STATION[0], longitude=STATION[1])
        return _station_loader(day)
    raise ValueError(loader)


# King et al. (2004) constants (pvlib SAPM table): glass/cell/glass modules, and open-rack
# glass/cell/polymer sheet for the installed glass/backsheet modules
KING = {"open_rack": (-3.47, -0.0594), "close_mount": (-2.98, -0.0471),
        "open_rack_glass_polymer": (-3.56, -0.075)}


@contextmanager
def king_constants(temp_model: str):
    """Swap the constants of the package's King temperature model (open rack is the package default)."""
    a, b = KING[temp_model]
    orig = _pte.temperature_of_module

    def patched(absorbed_radiation, wind, module_elevation, air_temperature):
        wind_speed = wind * (module_elevation / 10) ** 0.1429
        return absorbed_radiation * np.exp(a + b * wind_speed) + air_temperature

    if temp_model != "open_rack":
        _pte.temperature_of_module = patched
    try:
        yield
    finally:
        _pte.temperature_of_module = orig


# Package values of the two other module constants (the defaults of EvalConfig)
REFLECTANCE_PACKAGE = 0.159  # reflection_estimator.reflectance_constant (polycrystalline silicon)
HULD_K3_PACKAGE = -0.004681  # k3 in output_estimator.__estimate_output
assert _re.reflectance_constant == REFLECTANCE_PACKAGE, _re.reflectance_constant


def huld_output(k3: float):
    """The package's Huld (2010) output function with another k3 (same arithmetic, efficiency 0.5-1.0)."""
    k1, k2, k4, k5, k6 = -0.017162, -0.040289, 0.000148, 0.000169, 0.000005

    def estimate_output(absorbed_radiation, panel_temp):
        nrad = absorbed_radiation / 1000.0
        tdiff = panel_temp - 25
        part_k1 = k1 * np.log(nrad)
        part_k2 = k2 * (np.log(nrad) ** 2)
        part_k3k4k5 = tdiff * (k3 + k4 * np.log(nrad) + k5 * (np.log(nrad) ** 2))
        part_k6 = k6 * (tdiff ** 2)
        efficiency = np.minimum(np.maximum(1 + part_k1 + part_k2 + part_k3k4k5 + part_k6, 0.5), 1.0)
        return _oe.rated_power * 1000.0 * nrad * efficiency

    return estimate_output


@contextmanager
def pv_constants(temp_model: str = "open_rack", reflectance: float = REFLECTANCE_PACKAGE,
                 huld_k3: float = HULD_K3_PACKAGE):
    """King constants, reflectance constant and Huld k3 for one run; the defaults leave the package as it is."""
    orig_refl, orig_huld = _re.reflectance_constant, getattr(_oe, "__estimate_output")
    if reflectance != REFLECTANCE_PACKAGE:
        _re.reflectance_constant = reflectance
    if huld_k3 != HULD_K3_PACKAGE:
        setattr(_oe, "__estimate_output", huld_output(huld_k3))
    try:
        with king_constants(temp_model):
            yield
    finally:
        _re.reflectance_constant = orig_refl
        setattr(_oe, "__estimate_output", orig_huld)


def run_fmi(extra: pd.DataFrame, array: str) -> pd.Series:
    tilt, az, kw = ARRAYS[array]
    pvfc.set_angles(tilt, az)
    pvfc.set_nominal_power_kw(kw)
    with redirect_stdout(io.StringIO()):  # the shading hooks print one line per call
        return pvfc.process_radiation_df(extra.copy())["output"].copy()


def base_cache(loader: str, days, temp_model: str = "open_rack", reflectance: float = REFLECTANCE_PACKAGE,
               huld_k3: float = HULD_K3_PACKAGE, solar_offset_min: float = 0.0) -> Dict[tuple, pd.DataFrame]:
    """Unshaded FMI forecast per (array, day): output, dni, dhi, ghi, apparent_zenith, azimuth (UTC).
    With solar_offset_min, the frames stay indexed at label + offset (to_local moves them back)."""
    tag = "" if temp_model == "open_rack" else f"_{temp_model}"
    tag += "" if reflectance == REFLECTANCE_PACKAGE else f"_refl{reflectance:g}"
    tag += "" if huld_k3 == HULD_K3_PACKAGE else f"_k3{huld_k3:g}"
    tag += "" if not solar_offset_min else f"_sol{solar_offset_min:g}"
    path = OUT / f"cache_base_{loader}{tag}.pkl"
    cache = pickle.loads(path.read_bytes()) if path.exists() else {}
    missing = [(a, d) for d in days for a in ARRAYS if (a, d) not in cache]
    if missing:
        pvfc.set_location(LAT, LON)
        for d in sorted({d for _, d in missing}):
            extra = load_extra(d, loader, solar_offset_min)
            sp = pvlib.solarposition.get_solarposition(extra.index, LAT, LON)
            for a in ARRAYS:
                if (a, d) not in [(x, y) for x, y in missing if y == d]:
                    continue
                tilt, az, kw = ARRAYS[a]
                pvfc.set_angles(tilt, az)
                pvfc.set_nominal_power_kw(kw)
                with pv_constants(temp_model, reflectance, huld_k3):
                    f = pvfc.process_radiation_df(extra.copy()).copy()
                f = f[["output"]]
                for c in ("dni", "dhi", "ghi"):
                    f[c] = extra[c].reindex(f.index)
                f["apparent_zenith"] = sp["apparent_zenith"].reindex(f.index)
                f["azimuth"] = sp["azimuth"].reindex(f.index)
                cache[(a, d)] = f
        path.write_bytes(pickle.dumps(cache))
    return cache


_measured = {}
_measured_day = {}


def measured(bank, day) -> pd.Series:
    """Measured power on the local full-day index, as built in pv_analysis (memoised per day)."""
    key = (bank, day)
    if key in _measured_day:
        return _measured_day[key]
    if bank not in _measured:
        df = (pva1.load_inverter_data(PV, expected_interval_min=5.0) if bank == "B1"
              else pva2.load_inverter_data(PV, expected_interval_min=5.0, energy_column="MPP2"))
        _measured[bank] = {d: x for d, x in df.groupby(df["Timestamp"].dt.date)}
    cfg = pva1.SiteConfig()
    dd = _measured[bank].get(day, pd.DataFrame(columns=["Timestamp", "Power_W"])).copy().set_index("Timestamp")
    dd = pva1._inverter_to_local_naive(dd, day, cfg)
    idx = pd.date_range(f"{day} 00:00:00", periods=288, freq="5min")
    s = dd.reindex(idx, fill_value=0.0)["Power_W"].fillna(0.0)
    _measured_day[key] = s
    return s


# ---------------------------------------------------------------------------
# Shading and post-processing (mirrors apply_shadows and pv_analysis)
# ---------------------------------------------------------------------------

def smooth(sam_df, window):
    raw = np.nan_to_num(sam_df.values if hasattr(sam_df, "values") else sam_df, nan=0.0)
    if tuple(window) == (1, 1):
        return np.clip(raw, 0, 1)
    return np.clip(uniform_filter(raw, size=(int(window[1]), int(window[0])), mode="nearest"), 0.0, 1.0)


def hemisphere_factor(sam, fix: bool, weight: str = "isotropic", plane: Optional[tuple] = None) -> float:
    """Sky-diffuse shading factor. plane=None: horizontal weighting (Eq. 12, cos z sin z).
    plane=(tilt, azimuth): each sky element weighted by its cosine of incidence on the panel
    (zero behind the panel) times its solid angle; isotropic or overcast radiance as `weight`."""
    n_alt = sam.shape[0]
    sam = np.nan_to_num(np.asarray(sam, dtype=float), nan=0.0)  # uncomputed bins count as unobstructed
    if fix:
        m = sam[:, :360] if sam.shape[1] == 361 else sam
        alts = np.arange(n_alt, dtype=float)
    else:
        m = sam
        alts = np.arange(1, n_alt + 1, dtype=float)
    z = np.deg2rad(90.0 - alts)
    if plane is None:
        w1 = np.cos(z) * np.sin(z)
        if weight == "moon_spencer":
            w1 = w1 * (1.0 + 2.0 * np.cos(z)) / 3.0
        w = np.broadcast_to(w1[:, None], m.shape)
    else:
        tilt, paz = np.deg2rad(plane[0]), np.deg2rad(plane[1])
        phi = np.deg2rad(np.arange(m.shape[1], dtype=float))[None, :]
        zz = z[:, None]
        cos_inc = np.cos(zz) * np.cos(tilt) + np.sin(zz) * np.sin(tilt) * np.cos(phi - paz)
        w = np.clip(cos_inc, 0, None) * np.sin(zz)
        if weight == "moon_spencer":
            w = w * (1.0 + 2.0 * np.cos(zz)) / 3.0
    return float(np.clip((m * w).sum() / w.sum(), 0, 1))


def beam_factor(f: pd.DataFrame, sam: np.ndarray) -> np.ndarray:
    """SAM value at the sun position of each row (0 below 0.5 deg elevation).
    91 x 361 (as run): column 360 repeats column 0. 91 x 360: azimuth wraps to column 0."""
    alt = (90.0 - f["apparent_zenith"]).values
    az = f["azimuth"].values
    bsf = np.zeros(len(f))
    up = alt > 0.5
    ai = np.clip(np.round(alt[up]).astype(int), 0, sam.shape[0] - 1)
    if sam.shape[1] == 361:
        zi = np.clip(np.round(az[up]).astype(int), 0, 360)
    else:
        zi = np.round(az[up]).astype(int) % sam.shape[1]
    bsf[up] = np.clip(np.nan_to_num(sam[ai, zi], nan=0.0), 0, 1)
    return bsf


def shade(f: pd.DataFrame, sam: np.ndarray, sdiff_fix: bool, weight: str = "isotropic",
          plane: Optional[tuple] = None) -> pd.Series:
    bsf = beam_factor(f, sam)
    dsf = hemisphere_factor(sam, sdiff_fix, weight, plane)
    ghi = f["ghi"].clip(lower=1e-6)
    cosz = np.cos(np.deg2rad(f["apparent_zenith"])).clip(lower=0)
    bf = ((f["dni"] * cosz) / ghi).clip(0, 1).fillna(0)
    df_ = (f["dhi"] / ghi).clip(0, 1).fillna(0)
    of = (1.0 - bf - df_).clip(0, 1)
    t = (bf * (1 - bsf) + df_ * (1 - dsf) + of * (1 - dsf)).clip(0, 1)
    return f["output"] * t


_extra_mem = {}


def fmi_chain(extra: pd.DataFrame, array: str, s_beam, s_sky, s_ground) -> pd.Series:
    """The package's process_radiation_df, step by step, with the SAM attenuation applied
    after the plane-of-array transposition and before the reflection losses (Sec 3.5, step 3):
    dni_poa x (1 - s_beam), dhi_poa x (1 - s_sky), ghi_poa (ground-reflected) x (1 - s_ground).
    With s_ground = 0 this equals the package's own dni_shading / dhi_shading hooks."""
    tilt, az, kw = ARRAYS[array]
    pvfc.set_angles(tilt, az)
    pvfc.set_nominal_power_kw(kw)
    data = extra.copy()
    if "cloud_cover" not in data.columns:
        data["cloud_cover"] = 0
    data = _it.irradiance_df_to_poa_df(data, _pvf.site_latitude, _pvf.site_longitude, tilt, az)
    data["dni_poa"] = data["dni_poa"] * (1 - s_beam)    # Eq. 10
    data["dhi_poa"] = data["dhi_poa"] * (1 - s_sky)     # Eq. 11
    data["ghi_poa"] = data["ghi_poa"] * (1 - s_ground)  # Eq. 13
    data = _re.add_reflection_corrected_poa_components_to_df(data, _pvf.site_latitude, _pvf.site_longitude, tilt, az)
    data = _re.add_reflection_corrected_poa_to_df(data)
    data = _pte.add_estimated_panel_temperature(data)
    data = _oe.add_output_to_df(data)
    return data["output"]


def inchain(array: str, day, f: pd.DataFrame, sam: np.ndarray, ec: EvalConfig) -> pd.Series:
    """Shaded forecast with the attenuation applied inside the FMI chain: after the POA
    transposition, before reflection losses, panel temperature and the Huld model.
    inchain / inchain_cs: dni_poa x (1 - S_beam), dhi_poa x (1 - S_diff), ground-reflected not
    shaded (the package hooks). paper / paper_cs: ground-reflected also x (1 - S_diff), Eq. 13.
    *_cs: the circumsolar part of the Perez-Driesse sky diffuse is shaded with the beam factor
    and the isotropic and horizon parts with S_diff."""
    key = (ec.loader, day, ec.solar_offset_min)
    if key not in _extra_mem:
        _extra_mem[key] = load_extra(day, ec.loader, ec.solar_offset_min)
    extra = _extra_mem[key].copy()
    plane = ARRAYS[array][:2] if ec.diffuse_kernel == "poa" else None
    bsf = pd.Series(beam_factor(f, sam), index=f.index).reindex(extra.index).fillna(0.0)
    dsf = hemisphere_factor(sam, ec.sdiff_fix, ec.diffuse_weight, plane)
    s_sky = pd.Series(dsf, index=extra.index)
    if ec.chain in ("inchain_cs", "paper_cs"):
        tilt, az, _ = ARRAYS[array]
        sp = pvlib.solarposition.get_solarposition(extra.index, LAT, LON)
        am = pvlib.atmosphere.get_relative_airmass(sp["apparent_zenith"])
        comp = pvlib.irradiance.perez_driesse(tilt, az, extra["dhi"], extra["dni"],
                                              pvlib.irradiance.get_extra_radiation(extra.index),
                                              sp["apparent_zenith"], sp["azimuth"], am, return_components=True)
        comp = comp.rename(columns=lambda c: c.replace("poa_", ""))  # pvlib < 0.11 prefixed the names
        tot = comp["sky_diffuse"]
        ok = tot > 1.0
        eff = (comp["isotropic"] * dsf + comp["circumsolar"] * bsf + comp["horizon"] * dsf)
        s_sky = (eff / tot.where(ok)).where(ok, dsf).clip(0, 1).fillna(dsf)
    s_ground = dsf if ec.chain in ("paper", "paper_cs") else 0.0
    pvfc.set_location(LAT, LON)
    with pv_constants(ec.temp_model, ec.reflectance, ec.huld_k3):
        out = fmi_chain(extra, array, bsf, s_sky, s_ground)
    return out.reindex(f.index).fillna(0.0)


def to_local(s: pd.Series, day, shift_min, eff, solar_offset_min: float = 0.0) -> pd.Series:
    s = s.copy()
    if solar_offset_min:  # back from label + offset to the label
        s.index = s.index - pd.Timedelta(minutes=solar_offset_min)
    if shift_min:
        n = round(shift_min / 5.0)
        s.index = s.index + timedelta(minutes=n * 5)
    off = pva1._utc_offset_hours(day, TZ)
    s.index = (s.index + timedelta(hours=off)).tz_localize(None)
    idx = pd.date_range(f"{day} 00:00:00", periods=288, freq="5min")
    return s.reindex(idx, fill_value=0.0).fillna(0.0) * eff


def solar_elev_local(idx_local, shift_min) -> np.ndarray:
    """Apparent solar elevation at the true time of each logger label (label - shift)."""
    utc = (idx_local - pd.Timedelta(minutes=shift_min) - pd.Timedelta(hours=3)).tz_localize("UTC")
    sp = pvlib.solarposition.get_solarposition(utc, LAT, LON)
    return (90.0 - sp["apparent_zenith"]).values


def run_bank(bank, days, sams: Dict[str, np.ndarray], ec: EvalConfig, cache=None) -> pd.DataFrame:
    """Per-sample frame for one bank: real, base, shaded, day, daytime flag."""
    cache = cache if cache is not None else base_cache(ec.loader, days, ec.temp_model, ec.reflectance, ec.huld_k3,
                                                       ec.solar_offset_min)
    rows = []
    for d in days:
        real = measured(bank, d)
        base = 0.0
        shaded = 0.0
        for a in BANK_ARRAYS[bank]:
            f = cache[(a, d)]
            sm = smooth(sams[a], ec.window[a])
            base = base + to_local(f["output"], d, ec.shift_min, ec.derate[bank], ec.solar_offset_min)
            if ec.chain == "posthoc":
                plane = ARRAYS[a][:2] if ec.diffuse_kernel == "poa" else None
                s = shade(f, sm, ec.sdiff_fix, ec.diffuse_weight, plane)
            else:
                s = inchain(a, d, f, sm, ec)
            shaded = shaded + to_local(s, d, ec.shift_min, ec.derate[bank], ec.solar_offset_min)
        fr = pd.DataFrame({"real": real, "base": base, "shaded": shaded})
        fr["day"] = pd.Timestamp(d)
        if ec.daytime == "power10":
            fr["daytime"] = fr["real"] > 10.0
        else:
            thr = 0.0 if ec.daytime == "elev0" else 5.0
            fr["daytime"] = solar_elev_local(fr.index, ec.shift_min) > thr
        rows.append(fr)
    return pd.concat(rows)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _m(r, p):
    e = p - r
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))), MBE=float(np.mean(e)),
                R2=float(r2_score(r, p)) if len(r) > 2 else np.nan)


def summarise(fr: pd.DataFrame, period: str, ec: EvalConfig) -> dict:
    """period: 'clear' or 'full'."""
    out = {}
    dt = fr[fr.daytime]
    daily = []
    for d, x in fr.groupby("day"):
        y = x[x.daytime]
        if len(y) < 3:
            continue
        rec = {"day": d.date()}
        for k in ("base", "shaded"):
            for mk, mv in _m(y.real.values, y[k].values).items():
                rec[f"{mk}_{k}"] = mv
        rec["E_real_day_Wh"] = float(y.real.clip(lower=0).sum() * 5 / 60)
        rec["E_real_all_Wh"] = float(x.real.clip(lower=0).sum() * 5 / 60)
        for k in ("base", "shaded"):
            rec[f"E_{k}_day_Wh"] = float(y[k].clip(lower=0).sum() * 5 / 60)
            rec[f"E_{k}_all_Wh"] = float(x[k].clip(lower=0).sum() * 5 / 60)
        daily.append(rec)
    daily = pd.DataFrame(daily)
    for k in ("base", "shaded"):
        pooled = _m(dt.real.values, dt[k].values)
        for mk, mv in pooled.items():
            out[f"{mk}_{k}_pooled"] = mv
            out[f"{mk}_{k}_dailymean"] = float(daily[f"{mk}_{k}"].mean())
        out[f"RMSE_{k}_dailystd"] = float(daily[f"RMSE_{k}"].std())
    # pooled R2 on measured > 10 W, as in the published clear-sky summary
    m10 = fr.real > 10
    for k in ("base", "shaded"):
        out[f"R2_{k}_pooled_p10"] = float(r2_score(fr.real[m10], fr[k][m10]))
    for scope in ("day", "all"):
        er = daily[f"E_real_{scope}_Wh"].sum()
        for k in ("base", "shaded"):
            ek = daily[f"E_{k}_{scope}_Wh"].sum()
            out[f"E_{k}_{scope}_kWh"] = ek / 1000
            out[f"Eerr_{k}_{scope}_pct"] = (ek - er) / er * 100
        out[f"E_real_{scope}_kWh"] = er / 1000
    out["n_days"] = int(len(daily))
    out["n_samples"] = int(len(dt))

    # headline numbers in the requested convention
    if ec.convention == "legacy" and period == "clear":
        sel = {k: out[f"{k}_dailymean"] for k in
               ("RMSE_base", "RMSE_shaded", "MAE_base", "MAE_shaded", "MBE_base", "MBE_shaded")}
        sel.update(R2_base=out["R2_base_pooled_p10"], R2_shaded=out["R2_shaded_pooled_p10"],
                   Eerr_base=out["Eerr_base_day_pct"], Eerr_shaded=out["Eerr_shaded_day_pct"],
                   E_real=out["E_real_day_kWh"], E_base=out["E_base_day_kWh"], E_shaded=out["E_shaded_day_kWh"])
    else:
        sel = {k: out[f"{k}_pooled"] for k in
               ("RMSE_base", "RMSE_shaded", "MAE_base", "MAE_shaded", "MBE_base", "MBE_shaded",
                "R2_base", "R2_shaded")}
        sel.update(Eerr_base=out["Eerr_base_all_pct"], Eerr_shaded=out["Eerr_shaded_all_pct"],
                   E_real=out["E_real_all_kWh"], E_base=out["E_base_all_kWh"], E_shaded=out["E_shaded_all_kWh"])
    sel["RMSE_reduction_pct"] = (1 - sel["RMSE_shaded"] / sel["RMSE_base"]) * 100
    out["headline"] = sel
    out["daily"] = daily
    return out


def stored_sams() -> Dict[str, pd.DataFrame]:
    return {k: pd.read_csv(p, index_col=0) for k, p in STORED_SAM.items()}


def evaluate(sams, ec: EvalConfig, periods=("clear", "full"), banks=("B1", "B2"), days_override=None) -> dict:
    res = {}
    for period in periods:
        days = clear_days() if period == "clear" else full_days()
        if days_override is not None and period in days_override:
            days = days_override[period]
        cache = base_cache(ec.loader, days, ec.temp_model, ec.reflectance, ec.huld_k3, ec.solar_offset_min)
        for bank in banks:
            fr = run_bank(bank, days, sams, ec, cache)
            res[(bank, period)] = summarise(fr, period, ec)
            res[(bank, period)]["frame"] = fr
    return res
