"""Farm-level NASA POWER climatology for SLC Agrícola, São Martinho and Adecoagro.

The listed LatAm land names are, financially, a bet on yield per hectare far
more than on hectares: SLC's planted area moves a few percent a year, but its
soybean yield has swung between roughly 3.0 and 4.0 t/ha inside the same
decade, and São Martinho's TCH between roughly 75 and 92 t/ha. Yield is what
the market misprices, and yield is mostly weather acting on a fixed, known
set of coordinates.

That is the point of this extractor. Rather than a state- or country-level
weather series that a farm may or may not resemble, it pulls NASA POWER daily
data at the coordinate of every farm, mill and cluster the three companies
actually operate, and turns it into the agronomic indices that drive yield —
rainfall in the critical window, consecutive dry days, heat days above the
pollination threshold, and a simple soil-water balance — each expressed both
in levels and as a z-score against the 1991-2020 climatology.

Design notes
------------
* The asset registry (config/agri_company_assets.json) is the single source of
  truth for coordinates, crop class and ownership windows. Ownership windows
  matter: a farm that entered the perimeter in 2021/22 must not contribute
  climate to the company aggregate for 2018/19, otherwise the "same-asset"
  comparison the analysis rests on is corrupted from the start.
* Crop calendars also live in the registry, not in code, because the windows
  are the main modelling lever an analyst will want to tweak. Each calendar
  carries a FULL cycle window and a CRITICAL window (pod fill, flowering,
  sucrose accumulation), and indices are computed over both.
* Row crops and cane are kept strictly apart. They respond to opposite
  signals in the same months: October-March rain builds cane tonnage for the
  NEXT harvest, while for a soybean crop already in the ground the same rain
  is only useful until pod fill ends. Mixing them produces a model that fits
  nothing.
* Raw daily data is cached per asset under cache/agri_company_climate/ and
  refreshed incrementally, so a daily run costs one small request per asset
  instead of re-pulling 45 years.
* KNOWN DATA CAVEAT — POWER's PRECTOTCORR is not homogeneous through time.
  Annual totals drift down roughly 40% between the 1980s and the 2020s with
  almost the same shape at points as different as Sapezal (MT), Pradópolis
  (SP) and Luís Eduardo Magalhães (BA). Treat rainfall LEVELS across decades
  as unreliable and model on the detrended anomalies (_dtz) rather than the
  fixed-base z-scores (_z). Temperature shows only ~+0.03 C/yr and is fine.

Outputs
-------
BR_AGRI_COMPANY_CLIMATE_ASSET_MONTHLY.csv    asset x month, core weather
BR_AGRI_COMPANY_CLIMATE_SEASON_INDICES.csv   asset x calendar x season, indices + z-scores
BR_AGRI_COMPANY_CLIMATE_WEIGHTED_DAILY.csv   company x crop class, area-weighted daily
BR_AGRI_COMPANY_CLIMATE_ASSET_DAILY.csv      daily site observations since 2010 for seasonal monitoring
"""

import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests as rq

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from import_utils import save_dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from offline_io import track_run, record_series  # noqa: E402
    OFFLINE_ENABLED = True
except Exception:  # pragma: no cover - local runs without offline creds
    OFFLINE_ENABLED = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
REGISTRY_FILE = ROOT_DIR / "config" / "agri_company_assets.json"
CACHE_DIR = ROOT_DIR / "cache" / "agri_company_climate"

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_PARAMS = "T2M,T2M_MAX,T2M_MIN,PRECTOTCORR,ALLSKY_SFC_SW_DWN,RH2M"

# NASA POWER daily coverage starts 1981-01-01. Keeping the full history is
# what makes the z-scores meaningful and lets the model see 1997-98, 2015-16
# and 2023-24 El Nino years alongside the 2021-22 La Nina drought.
START_DATE = datetime(1981, 1, 1)
CLIMATOLOGY_BASE = (1991, 2020)
MAX_WORKERS = 6

# --- Agronomic thresholds ---------------------------------------------------
# A dry day for spell purposes: below 1 mm does not reach the root zone.
DRY_DAY_MM = 1.0
# Soybean and corn pollination fail above ~34C; cotton sheds squares above
# ~36C. Both counters are carried so the model can pick per crop.
HEAT_T1_C = 34.0
HEAT_T2_C = 36.0
# Growing degree days, base 10C with a 30C cap (above which C3/C4 growth in
# these crops stops responding to extra warmth).
GDD_BASE_C = 10.0
GDD_CAP_C = 30.0
# Single-bucket soil water model. 100 mm of plant-available water is the
# conventional figure for a medium-textured cerrado soil at 1 m rooting depth.
SOIL_AWC_MM = 100.0
SOIL_STRESS_FRACTION = 0.40

F_ASSET_MONTHLY = "BR_AGRI_COMPANY_CLIMATE_ASSET_MONTHLY.csv"
F_SEASON_INDICES = "BR_AGRI_COMPANY_CLIMATE_SEASON_INDICES.csv"
F_WEIGHTED_DAILY = "BR_AGRI_COMPANY_CLIMATE_WEIGHTED_DAILY.csv"
F_ASSET_DAILY = "BR_AGRI_COMPANY_CLIMATE_ASSET_DAILY.csv"

DAILY_METRICS = [
    "Temperature_C", "Temp_Max_C", "Temp_Min_C",
    "Precipitation_mm", "Solar_MJ_m2", "Humidity_pct", "ET0_mm",
]


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def load_registry(path: Path = REGISTRY_FILE) -> dict:
    """Load and validate the asset registry."""
    if not path.exists():
        raise FileNotFoundError(
            f"Asset registry not found at {path}. Build it with "
            f"scripts/build_agri_asset_registry.py before running this extractor."
        )
    with open(path, encoding="utf-8") as fh:
        reg = json.load(fh)

    calendars = reg.get("crop_calendars", {})
    assets = reg.get("assets", [])
    if not assets:
        raise ValueError(f"Asset registry {path} contains no assets")

    problems: List[str] = []
    seen_ids = set()
    for a in assets:
        aid = a.get("asset_id")
        if not aid:
            problems.append(f"asset without asset_id: {a}")
            continue
        if aid in seen_ids:
            problems.append(f"duplicate asset_id: {aid}")
        seen_ids.add(aid)

        lat, lon = a.get("latitude"), a.get("longitude")
        if lat is None or lon is None:
            problems.append(f"{aid}: missing coordinates")
            continue
        # Everything we track sits in South America's southern/western quadrant.
        # A sign error here silently pulls weather from Kazakhstan, so fail loud.
        if not (-56.0 <= lat <= 6.0):
            problems.append(f"{aid}: latitude {lat} outside South America")
        if not (-76.0 <= lon <= -33.0):
            problems.append(f"{aid}: longitude {lon} outside South America")

        for cal in a.get("calendars", []):
            if cal not in calendars:
                problems.append(f"{aid}: unknown crop calendar '{cal}'")

    if problems:
        raise ValueError(
            "Asset registry failed validation:\n  - " + "\n  - ".join(problems)
        )

    logger.info(
        f"Registry: {len(assets)} assets, {len(calendars)} crop calendars, "
        f"{len({a['company'] for a in assets})} companies"
    )
    return reg


# ---------------------------------------------------------------------------
# NASA POWER
# ---------------------------------------------------------------------------
def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y%m%d")


def _fetch_point_daily(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """One NASA POWER call. Retries with backoff; -999 sentinels become NaN."""
    params = {
        "parameters": NASA_PARAMS,
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": start,
        "end": end,
        "format": "JSON",
    }
    last_err: Optional[Exception] = None
    for attempt in range(4):
        try:
            resp = rq.get(NASA_POWER_URL, params=params, timeout=180)
            if resp.status_code != 200:
                raise ValueError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            param = resp.json().get("properties", {}).get("parameter", {})
            if not param:
                raise ValueError("missing 'parameter' block in response")

            frames = []
            rename = {
                "T2M": "Temperature_C",
                "T2M_MAX": "Temp_Max_C",
                "T2M_MIN": "Temp_Min_C",
                "PRECTOTCORR": "Precipitation_mm",
                "ALLSKY_SFC_SW_DWN": "Solar_MJ_m2",
                "RH2M": "Humidity_pct",
            }
            for key, col in rename.items():
                series = param.get(key, {})
                if not series:
                    continue
                frames.append(
                    pd.DataFrame(
                        {
                            "Date": pd.to_datetime(list(series.keys())),
                            col: pd.to_numeric(list(series.values()), errors="coerce"),
                        }
                    ).set_index("Date")
                )
            if not frames:
                raise ValueError("no usable parameters in response")

            df = pd.concat(frames, axis=1).reset_index()
            for col in df.columns:
                if col == "Date":
                    continue
                # POWER encodes missing as -999; no real value in these fields
                # is anywhere near it, and precipitation/solar cannot be negative.
                df.loc[df[col] <= -900, col] = np.nan
                if col in ("Precipitation_mm", "Solar_MJ_m2", "Humidity_pct"):
                    df.loc[df[col] < 0, col] = np.nan
            return df.sort_values("Date").reset_index(drop=True)
        except Exception as exc:  # noqa: BLE001 - retry any transport/format error
            last_err = exc
            wait = 2 ** attempt
            logger.warning(
                f"NASA POWER attempt {attempt + 1}/4 failed for ({lat}, {lon}): "
                f"{exc}. Retrying in {wait}s"
            )
            time.sleep(wait)
    raise RuntimeError(f"NASA POWER failed for ({lat}, {lon}): {last_err}")


def _fetch_history(lat: float, lon: float, start_dt: datetime,
                   end_dt: datetime) -> pd.DataFrame:
    """Full history in 15-year chunks to keep individual responses small."""
    chunks = []
    cursor = start_dt
    while cursor.date() <= end_dt.date():
        chunk_end = min(datetime(cursor.year + 14, 12, 31), end_dt)
        chunks.append(_fetch_point_daily(lat, lon, _fmt(cursor), _fmt(chunk_end)))
        cursor = datetime(chunk_end.year + 1, 1, 1)
    out = pd.concat(chunks, ignore_index=True)
    return out.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)


def fetch_asset_daily(asset: dict, end_dt: datetime,
                      refresh_days: int = 20) -> pd.DataFrame:
    """Cached, incremental daily history for one asset.

    NASA POWER revises its most recent weeks as satellite and reanalysis
    inputs settle, so the refresh always re-pulls the trailing window rather
    than appending only strictly-new dates.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{asset['asset_id']}.csv"
    lat, lon = float(asset["latitude"]), float(asset["longitude"])

    cached: Optional[pd.DataFrame] = None
    if cache_file.exists():
        try:
            cached = pd.read_csv(cache_file, parse_dates=["Date"])
        except Exception as exc:  # noqa: BLE001 - a corrupt cache is not fatal
            logger.warning(f"{asset['asset_id']}: unreadable cache ({exc}); refetching")
            cached = None

    if cached is None or cached.empty:
        logger.info(f"{asset['asset_id']}: full history fetch from {START_DATE.date()}")
        df = _fetch_history(lat, lon, START_DATE, end_dt)
    else:
        last = cached["Date"].max()
        refresh_from = last - timedelta(days=refresh_days)
        if refresh_from.date() >= end_dt.date():
            return cached
        logger.info(
            f"{asset['asset_id']}: incremental fetch {refresh_from.date()} → {end_dt.date()}"
        )
        fresh = _fetch_point_daily(lat, lon, _fmt(refresh_from), _fmt(end_dt))
        df = (
            pd.concat([cached[cached["Date"] < refresh_from], fresh], ignore_index=True)
            .drop_duplicates(subset=["Date"], keep="last")
            .sort_values("Date")
            .reset_index(drop=True)
        )

    # Trim the empty tail: POWER returns rows for dates it has not populated
    # yet, and a NaN day is not the same as a dry day downstream.
    if "Temperature_C" in df.columns:
        valid = df["Temperature_C"].notna()
        if valid.any():
            df = df.loc[: valid[valid].index[-1]].reset_index(drop=True)

    df.to_csv(cache_file, index=False)
    return df


# ---------------------------------------------------------------------------
# Derived daily fields
# ---------------------------------------------------------------------------
def _extraterrestrial_radiation(lat_deg: float, doy: np.ndarray) -> np.ndarray:
    """FAO-56 Ra in MJ m-2 day-1, needed for the Hargreaves ET0 estimate."""
    lat = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365.0)
    decl = 0.409 * np.sin(2 * np.pi * doy / 365.0 - 1.39)
    # Clip guards the polar edge case; irrelevant at our latitudes but cheap.
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0))
    return (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws)
    )


def add_derived_fields(df: pd.DataFrame, lat: float) -> pd.DataFrame:
    """Add Hargreaves ET0 and the soil-water bucket to a daily asset frame.

    Hargreaves rather than Penman-Monteith: POWER gives us temperature
    reliably everywhere and for the full 1981 history, while wind and
    dewpoint quality varies. For relative, cross-season stress comparison —
    which is all the yield model needs — the temperature-based estimate is
    the more robust choice.
    """
    df = df.sort_values("Date").reset_index(drop=True).copy()
    doy = df["Date"].dt.dayofyear.to_numpy()
    ra = _extraterrestrial_radiation(lat, doy)

    tmax = df["Temp_Max_C"].to_numpy(dtype=float)
    tmin = df["Temp_Min_C"].to_numpy(dtype=float)
    tmean = df["Temperature_C"].to_numpy(dtype=float)
    trange = np.clip(tmax - tmin, 0, None)

    et0 = 0.0023 * (ra * 0.408) * (tmean + 17.8) * np.sqrt(trange)
    df["ET0_mm"] = np.clip(et0, 0, None)

    # Single-bucket water balance. Starts full: every window we score begins
    # either in the wet season or after a fallow, and the 45-year run-in makes
    # the initial condition irrelevant long before the seasons we report.
    precip = df["Precipitation_mm"].fillna(0).to_numpy(dtype=float)
    demand = np.nan_to_num(df["ET0_mm"].to_numpy(dtype=float))
    storage = np.empty(len(df))
    deficit = np.empty(len(df))
    s = SOIL_AWC_MM
    for i in range(len(df)):
        s = min(SOIL_AWC_MM, s + precip[i])
        actual = min(demand[i], s)
        deficit[i] = demand[i] - actual
        s = max(0.0, s - actual)
        storage[i] = s
    df["Soil_Water_mm"] = storage
    df["Water_Deficit_mm"] = deficit
    return df


# ---------------------------------------------------------------------------
# Season windows and indices
# ---------------------------------------------------------------------------
def _window_dates(season_start_year: int, start_md: str, end_md: str
                  ) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Resolve a MM-DD window onto a season, rolling into the next calendar year.

    Southern-hemisphere crop cycles straddle new year, so a window whose end
    month-day is earlier than its start month-day belongs to year + 1.
    """
    sm, sd = (int(x) for x in start_md.split("-"))
    em, ed = (int(x) for x in end_md.split("-"))
    start = pd.Timestamp(season_start_year, sm, sd)
    end_year = season_start_year + (1 if (em, ed) < (sm, sd) else 0)
    return start, pd.Timestamp(end_year, em, ed)


def _season_label(year: int, spans_year_end: bool) -> str:
    return f"{year}/{str(year + 1)[-2:]}" if spans_year_end else str(year)


def _harvest_season(year: int, spans_year_end: bool, cal: dict) -> str:
    """Which reported harvest this weather window actually shows up in.

    For row crops the answer is trivially the same season. For cane it is not:
    the rain that falls between October 2024 and March 2025 builds the stalk
    that is cut from April 2025, which the mills report as safra 2025/26. Get
    this wrong by one year and the cane model inverts.
    """
    offset = int(cal.get("harvest_season_offset", 0))
    return _season_label(year + offset, spans_year_end)


def compute_window_indices(window: pd.DataFrame, prefix: str) -> Dict[str, float]:
    """Agronomic indices over one date window of one asset."""
    if window.empty:
        return {}

    def _nanmean(values: pd.Series) -> float:
        # POWER's solar record only starts in 1984, so early windows are
        # legitimately empty; numpy warns on those rather than returning NaN.
        arr = values.to_numpy(dtype=float)
        return float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")

    precip = window["Precipitation_mm"].fillna(0).to_numpy(dtype=float)
    tmax = window["Temp_Max_C"].to_numpy(dtype=float)
    tmin = window["Temp_Min_C"].to_numpy(dtype=float)
    tmean = window["Temperature_C"].to_numpy(dtype=float)

    dry = precip < DRY_DAY_MM
    # Longest run of dry days: the single best rainfall statistic for yield,
    # because 300 mm delivered in three storms is not 300 mm of usable water.
    max_spell = 0
    run = 0
    spells_10 = 0
    for is_dry in dry:
        if is_dry:
            run += 1
            max_spell = max(max_spell, run)
            if run == 10:
                spells_10 += 1
        else:
            run = 0

    gdd = np.clip(np.minimum(tmean, GDD_CAP_C) - GDD_BASE_C, 0, None)

    out = {
        f"{prefix}_days": float(len(window)),
        f"{prefix}_precip_mm": float(np.nansum(precip)),
        f"{prefix}_rain_days": float(np.sum(~dry)),
        f"{prefix}_max_dry_spell_days": float(max_spell),
        f"{prefix}_dry_spells_10d": float(spells_10),
        f"{prefix}_tmax_mean_c": _nanmean(window["Temp_Max_C"]),
        f"{prefix}_tmin_mean_c": _nanmean(window["Temp_Min_C"]),
        f"{prefix}_tmean_c": _nanmean(window["Temperature_C"]),
        f"{prefix}_heat_days_34c": float(np.nansum(tmax >= HEAT_T1_C)),
        f"{prefix}_heat_days_36c": float(np.nansum(tmax >= HEAT_T2_C)),
        f"{prefix}_gdd": float(np.nansum(gdd)),
        f"{prefix}_srad_mean_mj": _nanmean(window["Solar_MJ_m2"]),
        f"{prefix}_et0_mm": float(np.nansum(window["ET0_mm"])),
        f"{prefix}_water_balance_mm": float(
            np.nansum(precip) - np.nansum(window["ET0_mm"])
        ),
        f"{prefix}_water_deficit_mm": float(np.nansum(window["Water_Deficit_mm"])),
        f"{prefix}_stress_days": float(
            np.nansum(window["Soil_Water_mm"] < SOIL_AWC_MM * SOIL_STRESS_FRACTION)
        ),
        f"{prefix}_soil_water_mean_mm": _nanmean(window["Soil_Water_mm"]),
    }
    return out


def build_season_indices(daily: pd.DataFrame, asset: dict,
                         calendars: Dict[str, dict]) -> pd.DataFrame:
    """Season-by-season indices for every calendar attached to an asset."""
    rows: List[Dict] = []
    indexed = daily.set_index("Date").sort_index()
    first_year = int(daily["Date"].min().year)
    last_date = daily["Date"].max()

    for cal_name in asset.get("calendars", []):
        cal = calendars[cal_name]
        full_start, full_end = cal["full_window"]
        spans = tuple(int(x) for x in full_end.split("-")) < tuple(
            int(x) for x in full_start.split("-")
        )
        for year in range(first_year, last_date.year + 1):
            w_start, w_end = _window_dates(year, full_start, full_end)
            # Only score completed windows; a half-finished season would enter
            # the climatology as a drought and poison every z-score after it.
            if w_end > last_date:
                continue
            if w_start < daily["Date"].min():
                continue

            rec = {
                "asset_id": asset["asset_id"],
                "company": asset["company"],
                "asset_name": asset["asset_name"],
                "country": asset.get("country"),
                "state_province": asset.get("state_province"),
                "crop_class": asset.get("crop_class"),
                "calendar": cal_name,
                "crop": cal.get("crop"),
                "season": _season_label(year, spans),
                "season_start_year": year,
                "harvest_season": _harvest_season(year, spans, cal),
                "window_start": w_start.date(),
                "window_end": w_end.date(),
            }
            rec.update(
                compute_window_indices(indexed.loc[w_start:w_end].reset_index(), "full")
            )
            if cal.get("critical_window"):
                c_start, c_end = _window_dates(year, *cal["critical_window"])
                rec.update(
                    compute_window_indices(
                        indexed.loc[c_start:c_end].reset_index(), "crit"
                    )
                )
            rows.append(rec)

    return pd.DataFrame(rows)


def add_climatology_zscores(df: pd.DataFrame,
                            base: Tuple[int, int] = CLIMATOLOGY_BASE) -> pd.DataFrame:
    """Attach 1991-2020 mean/sd and a z-score for every numeric index.

    The z-score is the form the yield model actually consumes: an asset in
    Bahia and an asset in Rio Grande do Sul have completely different rainfall
    levels but comparable anomalies, which is what lets one pooled model span
    the portfolio.
    """
    if df.empty:
        return df
    index_cols = [
        c for c in df.columns
        if (c.startswith("full_") or c.startswith("crit_"))
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    base_mask = df["season_start_year"].between(base[0], base[1])
    stats = (
        df[base_mask]
        .groupby(["asset_id", "calendar"])[index_cols]
        .agg(["mean", "std"])
    )

    out = df.copy()
    derived: Dict[str, np.ndarray] = {}
    for col in index_cols:
        means = stats[(col, "mean")]
        sds = stats[(col, "std")]
        key = pd.MultiIndex.from_frame(out[["asset_id", "calendar"]])
        m = means.reindex(key).to_numpy()
        s = sds.reindex(key).to_numpy()
        derived[f"{col}_clim"] = m
        with np.errstate(invalid="ignore", divide="ignore"):
            derived[f"{col}_z"] = np.where(
                (s > 0) & np.isfinite(s), (out[col].to_numpy() - m) / s, np.nan
            )

    # Percentile rank against the same base period. Water deficit and dry
    # spells are heavily right-skewed, so a z-score of +9 overstates how
    # unusual a season really was; the percentile is the honest companion
    # statistic and is what belongs on a chart.
    base_rows = out[base_mask]
    for col in index_cols:
        ranks = np.full(len(out), np.nan)
        for (aid, cal), grp in out.groupby(["asset_id", "calendar"], sort=False):
            ref = base_rows.loc[
                (base_rows["asset_id"] == aid) & (base_rows["calendar"] == cal), col
            ].dropna().to_numpy()
            if ref.size < 10:
                continue
            vals = grp[col].to_numpy(dtype=float)
            pct = np.array([
                np.nan if not np.isfinite(v) else (ref <= v).mean() * 100.0
                for v in vals
            ])
            ranks[out.index.get_indexer(grp.index)] = pct
        derived[f"{col}_pct"] = ranks

    # Detrended anomaly. NASA POWER's bias-corrected precipitation (PRECTOTCORR)
    # carries a strong downward drift that is present with near-identical shape
    # at points in Mato Grosso, São Paulo and Bahia alike — roughly -40% of
    # annual rainfall between the 1980s and the 2020s. A drift of that size and
    # that uniformity across three different climate regimes is a property of
    # the dataset, not of the weather, so any anomaly measured against a fixed
    # historical base reads recent seasons as structurally dry and would hand a
    # yield model a spurious trend to fit. The detrended z-score removes a
    # linear drift per asset and calendar before standardising, which leaves
    # the year-to-year deviation the model actually wants regardless of whether
    # the drift is instrumental or real. Prefer the _dtz columns for modelling
    # and keep _z for describing a season to a human.
    for col in index_cols:
        dtz = np.full(len(out), np.nan)
        for _, grp in out.groupby(["asset_id", "calendar"], sort=False):
            vals = grp[col].to_numpy(dtype=float)
            years = grp["season_start_year"].to_numpy(dtype=float)
            ok = np.isfinite(vals) & np.isfinite(years)
            if ok.sum() < 15:
                continue
            slope, intercept = np.polyfit(years[ok], vals[ok], 1)
            resid = vals - (slope * years + intercept)
            sd = np.nanstd(resid[ok])
            if not np.isfinite(sd) or sd == 0:
                continue
            dtz[out.index.get_indexer(grp.index)] = resid / sd
        derived[f"{col}_dtz"] = dtz

    return pd.concat([out, pd.DataFrame(derived, index=out.index)], axis=1)


# ---------------------------------------------------------------------------
# Company aggregation
# ---------------------------------------------------------------------------
def build_weighted_daily(asset_frames: Dict[str, pd.DataFrame],
                         assets: List[dict]) -> pd.DataFrame:
    """Area-weighted daily series per company and crop class.

    Weights come from the registry's reference area, and assets only
    contribute inside their ownership window — the perimeter correction that
    makes the company series comparable with its own history rather than with
    whatever it happened to own that year.
    """
    by_asset = {a["asset_id"]: a for a in assets}

    # Where a company/crop-class group has no disclosed areas at all, fall back
    # to equal weights and say so, rather than dropping the group entirely.
    # Adecoagro's per-mill cane areas are not disclosed, and silently omitting
    # Adecoagro from the weighted series is a worse error than weighting its
    # three mills equally and labelling the assumption.
    groups: Dict[Tuple[str, str], List[str]] = {}
    for asset_id in asset_frames:
        a = by_asset[asset_id]
        groups.setdefault((a["company"], a.get("crop_class")), []).append(asset_id)
    group_has_area = {
        key: any(by_asset[i].get("reference_area_ha") for i in ids)
        for key, ids in groups.items()
    }

    parts = []
    for asset_id, df in asset_frames.items():
        a = by_asset[asset_id]
        key = (a["company"], a.get("crop_class"))
        weight = a.get("reference_area_ha")
        if not weight:
            if group_has_area[key]:
                # Peers in this group do have areas — including this asset at a
                # made-up weight would distort a real weighted average.
                continue
            weight = 1.0
        weight_basis = "disclosed_area" if group_has_area[key] else "assumed_equal"
        sub = df[["Date"] + [c for c in DAILY_METRICS if c in df.columns]].copy()
        owned_from = a.get("owned_from_date")
        owned_to = a.get("owned_to_date")
        if owned_from:
            sub = sub[sub["Date"] >= pd.Timestamp(owned_from)]
        if owned_to:
            sub = sub[sub["Date"] <= pd.Timestamp(owned_to)]
        sub["asset_id"] = asset_id
        sub["company"] = a["company"]
        sub["crop_class"] = a.get("crop_class")
        sub["weight"] = float(weight)
        sub["weight_basis"] = weight_basis
        parts.append(sub)

    if not parts:
        return pd.DataFrame()

    panel = pd.concat(parts, ignore_index=True)
    metrics = [c for c in DAILY_METRICS if c in panel.columns]

    def _weighted(group: pd.DataFrame) -> pd.Series:
        res = {}
        for metric in metrics:
            vals = group[metric]
            wts = group["weight"].where(vals.notna())
            total = wts.sum()
            res[metric] = float((vals.fillna(0) * wts.fillna(0)).sum() / total) if total else np.nan
        res["assets_in_perimeter"] = float(group["asset_id"].nunique())
        res["area_ha_in_perimeter"] = float(group["weight"].sum())
        res["weight_basis"] = group["weight_basis"].iloc[0]
        return pd.Series(res)

    out = (
        panel.groupby(["company", "crop_class", "Date"], dropna=False)
        .apply(_weighted, include_groups=False)
        .reset_index()
    )
    return out.sort_values(["company", "crop_class", "Date"]).reset_index(drop=True)


def build_asset_daily(asset_frames: Dict[str, pd.DataFrame],
                      assets: List[dict], start_date: str = "2010-01-01") -> pd.DataFrame:
    """Daily site observations and weights for date-aligned season comparisons.

    Keep weather before operational entry: the monitor holds today's selected
    physical sites fixed when comparing seasons. Entry/exit dates let the UI
    select that basket explicitly. Missing observations remain missing. Soil
    bucket outputs are excluded because their legacy missing-day fill would
    conceal gaps; climatic water balance is calculated from rain minus ET0.
    """
    parts = []
    metrics = ["Temperature_C", "Temp_Max_C", "Temp_Min_C",
               "Precipitation_mm", "ET0_mm"]
    for asset in assets:
        raw = asset_frames.get(asset["asset_id"])
        if raw is None or raw.empty:
            continue
        frame = raw.reindex(columns=["Date"] + metrics).copy()
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        frame = frame.loc[frame["Date"].ge(pd.Timestamp(start_date))]
        if frame.empty:
            continue
        if frame["Date"].duplicated().any():
            raise ValueError(f"Duplicate weather dates for {asset['asset_id']}")
        for metric in metrics:
            frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
            frame.loc[~np.isfinite(frame[metric]) | frame[metric].le(-900), metric] = np.nan
            if metric in ("Precipitation_mm", "ET0_mm"):
                frame.loc[frame[metric].lt(0), metric] = np.nan
            frame[metric] = frame[metric].round(4).astype("float32")
        for field in ["asset_id", "company", "asset_name", "crop_class", "country",
                      "state_province", "reference_area_ha", "owned_from_date",
                      "owned_to_date", "coord_basis"]:
            frame[field] = asset.get(field)
        parts.append(frame)
    if not parts:
        raise ValueError("No daily site observations available for seasonal monitoring")
    result = pd.concat(parts, ignore_index=True).sort_values(["asset_id", "Date"])
    result["reference_area_ha"] = pd.to_numeric(result["reference_area_ha"], errors="coerce")
    for field in ["asset_id", "company", "asset_name", "crop_class", "country",
                  "state_province", "owned_from_date", "owned_to_date", "coord_basis"]:
        result[field] = result[field].astype("category")
    return result.reset_index(drop=True)


def build_asset_monthly(asset_frames: Dict[str, pd.DataFrame],
                        assets: List[dict]) -> pd.DataFrame:
    """Monthly asset panel: the level a human actually reads on a chart."""
    by_asset = {a["asset_id"]: a for a in assets}
    parts = []
    for asset_id, df in asset_frames.items():
        a = by_asset[asset_id]
        sub = df.copy()
        sub["Month"] = sub["Date"].dt.to_period("M").dt.to_timestamp()
        agg = sub.groupby("Month").agg(
            Temperature_C=("Temperature_C", "mean"),
            Temp_Max_C=("Temp_Max_C", "mean"),
            Temp_Min_C=("Temp_Min_C", "mean"),
            Precipitation_mm=("Precipitation_mm", "sum"),
            Rain_Days=("Precipitation_mm", lambda s: float((s >= DRY_DAY_MM).sum())),
            Solar_MJ_m2=("Solar_MJ_m2", "mean"),
            Humidity_pct=("Humidity_pct", "mean"),
            ET0_mm=("ET0_mm", "sum"),
            Water_Deficit_mm=("Water_Deficit_mm", "sum"),
            Soil_Water_mm=("Soil_Water_mm", "mean"),
        ).reset_index()
        agg.insert(0, "asset_id", asset_id)
        agg.insert(1, "company", a["company"])
        agg.insert(2, "asset_name", a["asset_name"])
        agg.insert(3, "crop_class", a.get("crop_class"))
        agg.insert(4, "state_province", a.get("state_province"))
        parts.append(agg)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
class AgriCompanyClimateExtractor:
    def __init__(self, registry: Optional[dict] = None) -> None:
        self.registry = registry or load_registry()
        self.assets = self.registry["assets"]
        self.calendars = self.registry["crop_calendars"]

    def collect(self, end_dt: datetime) -> Dict[str, pd.DataFrame]:
        frames: Dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {
                pool.submit(fetch_asset_daily, a, end_dt): a for a in self.assets
            }
            for fut in as_completed(futures):
                asset = futures[fut]
                try:
                    raw = fut.result()
                except Exception as exc:  # noqa: BLE001 - one bad point must not
                    # kill a 50-asset run; the summary reports what is missing.
                    logger.error(f"{asset['asset_id']}: fetch failed — {exc}")
                    continue
                frames[asset["asset_id"]] = add_derived_fields(
                    raw, float(asset["latitude"])
                )
        logger.info(f"Collected daily weather for {len(frames)}/{len(self.assets)} assets")
        return frames

    def extract(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        # POWER's near-real-time feed runs several days behind; the exact lag
        # drifts, so we ask for a generous window and trim whatever came back
        # empty rather than hard-coding a lag we would have to maintain.
        end_dt = datetime.utcnow() - timedelta(days=2)
        frames = self.collect(end_dt)
        if not frames:
            raise RuntimeError("No asset weather could be retrieved")

        by_asset = {a["asset_id"]: a for a in self.assets}
        season_parts = [
            build_season_indices(df, by_asset[aid], self.calendars)
            for aid, df in frames.items()
        ]
        seasons = pd.concat([s for s in season_parts if not s.empty], ignore_index=True)
        seasons = add_climatology_zscores(seasons)

        monthly = build_asset_monthly(frames, self.assets)
        weighted = build_weighted_daily(frames, self.assets)
        daily_sites = build_asset_daily(frames, self.assets)

        save_dataset(monthly, F_ASSET_MONTHLY, index=False, encoding="utf-8-sig")
        save_dataset(seasons, F_SEASON_INDICES, index=False, encoding="utf-8-sig")
        save_dataset(weighted, F_WEIGHTED_DAILY, index=False, encoding="utf-8-sig")
        save_dataset(daily_sites, F_ASSET_DAILY, index=False, encoding="utf-8-sig")

        logger.info(
            f"Saved {len(monthly)} monthly rows, {len(seasons)} season-index rows, "
            f"{len(weighted)} weighted daily rows"
        )
        return monthly, seasons, weighted


def run():
    extractor = AgriCompanyClimateExtractor()
    if not OFFLINE_ENABLED:
        logger.info("Offline compatibility helpers unavailable — running file-only extraction.")
        return extractor.extract()

    with track_run("br_agri_company_climate") as stats:
        monthly, seasons, weighted = extractor.extract()

        long = (
            weighted.melt(
                id_vars=["company", "crop_class", "Date"],
                value_vars=[c for c in DAILY_METRICS if c in weighted.columns],
                var_name="metric",
                value_name="value",
            )
            .dropna(subset=["value"])
        )
        long["date"] = pd.to_datetime(long["Date"]).dt.date
        long["dims"] = long.apply(
            lambda r: {
                "company": r["company"],
                "crop_class": r["crop_class"],
                "metric": r["metric"],
            },
            axis=1,
        )
        res = record_series(
            long[["date", "value", "dims"]],
            series_id="BR_AGRI_COMPANY_CLIMATE_WEIGHTED_DAILY",
            run_id=stats["run_id"],
        )
        stats["rows_written"] += res.rows_written
        stats["rows_added"] += res.rows_added
        stats["rows_revised"] += res.rows_revised
        return monthly, seasons, weighted


def main():
    run()


if __name__ == "__main__":
    main()
