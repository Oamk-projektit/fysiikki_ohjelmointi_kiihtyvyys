from __future__ import annotations

import re
from dataclasses import dataclass
from typing import BinaryIO, Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PhyphoxData:
    accel: pd.DataFrame
    location: pd.DataFrame
    accel_sheet: str
    location_sheet: str


def _clean_col(col: str) -> str:
    return re.sub(r"\s+", " ", str(col)).strip().lower()


def _guess_time_column(columns: Iterable[str]) -> str | None:
    cols = list(columns)
    candidates = []
    for c in cols:
        cc = _clean_col(c)
        score = 0
        if "time" in cc or cc in {"t", "t [s]", "time [s]"}:
            score += 3
        if "[s" in cc or "(s" in cc or " s" in cc:
            score += 1
        if re.search(r"\btime\b", cc):
            score += 1
        candidates.append((score, c))
    candidates.sort(reverse=True, key=lambda x: x[0])
    if not candidates or candidates[0][0] <= 0:
        return None
    return candidates[0][1]


def _guess_xyz(columns: Iterable[str]) -> tuple[str | None, str | None, str | None]:
    x = y = z = None
    for c in columns:
        cc = _clean_col(c)
        # Phyphox often exports like "Linear acceleration x (m/s²)"
        if x is None and re.search(r"\bx\b", cc):
            if "acc" in cc or "linear" in cc or "m/s" in cc:
                x = c
        if y is None and re.search(r"\by\b", cc):
            if "acc" in cc or "linear" in cc or "m/s" in cc:
                y = c
        if z is None and re.search(r"\bz\b", cc):
            if "acc" in cc or "linear" in cc or "m/s" in cc:
                z = c
    return x, y, z


def _guess_lat_lon(columns: Iterable[str]) -> tuple[str | None, str | None]:
    lat = lon = None
    for c in columns:
        cc = _clean_col(c)
        if lat is None and ("latitude" in cc or re.search(r"\blat\b", cc)):
            lat = c
        if lon is None and ("longitude" in cc or re.search(r"\blon\b", cc)):
            lon = c
    return lat, lon


def _guess_speed(columns: Iterable[str]) -> str | None:
    for c in columns:
        cc = _clean_col(c)
        if "speed" in cc or cc in {"v", "velocity"}:
            return c
    return None


def _sheet_score_accel(df: pd.DataFrame) -> int:
    score = 0
    time_col = _guess_time_column(df.columns)
    if time_col is not None:
        score += 3
    x, y, z = _guess_xyz(df.columns)
    score += int(x is not None) + int(y is not None) + int(z is not None)
    return score


def _sheet_score_location(df: pd.DataFrame) -> int:
    score = 0
    time_col = _guess_time_column(df.columns)
    if time_col is not None:
        score += 3
    lat, lon = _guess_lat_lon(df.columns)
    score += int(lat is not None) + int(lon is not None)
    if _guess_speed(df.columns) is not None:
        score += 1
    return score


def _standardize_accel(df: pd.DataFrame) -> pd.DataFrame:
    time_col = _guess_time_column(df.columns)
    if time_col is None:
        raise ValueError("Could not find time column for acceleration sheet")

    x, y, z = _guess_xyz(df.columns)
    if x is None or y is None or z is None:
        raise ValueError("Could not find x/y/z columns for acceleration sheet")

    out = pd.DataFrame(
        {
            "time_s": pd.to_numeric(df[time_col], errors="coerce"),
            "ax_ms2": pd.to_numeric(df[x], errors="coerce"),
            "ay_ms2": pd.to_numeric(df[y], errors="coerce"),
            "az_ms2": pd.to_numeric(df[z], errors="coerce"),
        }
    )
    out = out.dropna(subset=["time_s", "ax_ms2", "ay_ms2", "az_ms2"]).sort_values("time_s")
    out = out.reset_index(drop=True)
    return out


def _standardize_location(df: pd.DataFrame) -> pd.DataFrame:
    time_col = _guess_time_column(df.columns)
    if time_col is None:
        raise ValueError("Could not find time column for location sheet")

    lat_col, lon_col = _guess_lat_lon(df.columns)
    if lat_col is None or lon_col is None:
        raise ValueError("Could not find latitude/longitude columns for location sheet")

    speed_col = _guess_speed(df.columns)

    out = {
        "time_s": pd.to_numeric(df[time_col], errors="coerce"),
        "lat": pd.to_numeric(df[lat_col], errors="coerce"),
        "lon": pd.to_numeric(df[lon_col], errors="coerce"),
    }
    if speed_col is not None:
        out["speed_ms"] = pd.to_numeric(df[speed_col], errors="coerce")

    out_df = pd.DataFrame(out)
    out_df = out_df.dropna(subset=["time_s", "lat", "lon"]).sort_values("time_s")
    out_df = out_df.reset_index(drop=True)
    return out_df


def load_phyphox_excel(file: str | BinaryIO) -> PhyphoxData:
    """Load a Phyphox export where acceleration + location are in separate sheets.

    Supports .xls/.xlsx via pandas engines.
    """

    # ExcelFile picks engine automatically for xlsx; xls needs xlrd.
    try:
        xls = pd.ExcelFile(file)
    except Exception:
        xls = pd.ExcelFile(file, engine="xlrd")

    best_accel: tuple[int, str, pd.DataFrame] | None = None
    best_loc: tuple[int, str, pd.DataFrame] | None = None

    for sheet in xls.sheet_names:
        try:
            df = xls.parse(sheet)
        except Exception:
            continue
        if df is None or df.empty:
            continue

        accel_score = _sheet_score_accel(df)
        loc_score = _sheet_score_location(df)

        if best_accel is None or accel_score > best_accel[0]:
            best_accel = (accel_score, sheet, df)
        if best_loc is None or loc_score > best_loc[0]:
            best_loc = (loc_score, sheet, df)

    if best_accel is None or best_accel[0] < 5:
        raise ValueError(
            "Could not identify acceleration sheet. Ensure Linear Acceleration data is included in the export."
        )
    if best_loc is None or best_loc[0] < 5:
        raise ValueError(
            "Could not identify location sheet. Ensure Location data is included in the export."
        )

    accel = _standardize_accel(best_accel[2])
    loc = _standardize_location(best_loc[2])
    return PhyphoxData(accel=accel, location=loc, accel_sheet=best_accel[1], location_sheet=best_loc[1])


def load_phyphox_csv_pair(accel_csv: str | BinaryIO, location_csv: str | BinaryIO) -> PhyphoxData:
    """Optional helper if you have Accelerometer.csv + Location.csv exports."""
    accel_df = pd.read_csv(accel_csv)
    loc_df = pd.read_csv(location_csv)
    accel = _standardize_accel(accel_df)
    loc = _standardize_location(loc_df)
    return PhyphoxData(accel=accel, location=loc, accel_sheet="(csv)", location_sheet="(csv)")
