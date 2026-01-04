from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch


@dataclass(frozen=True)
class StepAnalysis:
    chosen_component: str
    fs_hz: float
    duration_s: float
    steps_filtered: int
    steps_fft: int
    peak_freq_hz: float


@dataclass(frozen=True)
class GpsAnalysis:
    duration_s: float
    distance_m: float
    avg_speed_ms: float


def _haversine_m(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6_371_000.0
    phi1 = np.deg2rad(lat1)
    phi2 = np.deg2rad(lat2)
    dphi = np.deg2rad(lat2 - lat1)
    dlambda = np.deg2rad(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return 2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def estimate_gps_speed_ms(location: pd.DataFrame) -> np.ndarray:
    """Estimate speed from successive GPS points.

    Returns an array of length N (same as location), with speed[0]=nan.
    """
    t = location["time_s"].to_numpy(dtype=float)
    lat = location["lat"].to_numpy(dtype=float)
    lon = location["lon"].to_numpy(dtype=float)

    dt = np.diff(t)
    d = _haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])

    speed = np.full_like(t, np.nan, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed[1:] = d / dt

    return speed


def detect_motion_start_time(location: pd.DataFrame, speed_threshold_ms: float = 0.6, min_points: int = 4) -> float:
    """Find a start time when movement begins based on GPS speed.

    Picks the first time where speed stays above threshold for `min_points` points.
    """
    if "speed_ms" in location.columns:
        speed = location["speed_ms"].to_numpy(dtype=float)
    else:
        speed = estimate_gps_speed_ms(location)

    t = location["time_s"].to_numpy(dtype=float)
    ok = np.isfinite(speed)
    if ok.sum() < min_points + 1:
        return float(t[0])

    above = (speed > speed_threshold_ms) & ok
    for i in range(0, len(t) - min_points):
        if np.all(above[i : i + min_points]):
            return float(t[i])

    return float(t[0])


def trim_and_sync(accel: pd.DataFrame, location: pd.DataFrame, start_time_s: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = accel[accel["time_s"] >= start_time_s].copy()
    l = location[location["time_s"] >= start_time_s].copy()
    if a.empty or l.empty:
        raise ValueError("Trimming removed all data; check GPS lock / thresholds")

    a["time_s"] = a["time_s"] - start_time_s
    l["time_s"] = l["time_s"] - start_time_s
    a = a.reset_index(drop=True)
    l = l.reset_index(drop=True)
    return a, l


def _fs_from_time(time_s: np.ndarray) -> float:
    dt = np.diff(time_s)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size == 0:
        raise ValueError("Invalid time axis")
    return float(1.0 / np.median(dt))


def choose_step_component(accel: pd.DataFrame, fmin_hz: float = 0.8, fmax_hz: float = 3.5) -> str:
    t = accel["time_s"].to_numpy(dtype=float)
    fs = _fs_from_time(t)

    best = None
    for comp in ["ax_ms2", "ay_ms2", "az_ms2"]:
        x = accel[comp].to_numpy(dtype=float)
        x = x - np.mean(x)
        f, pxx = welch(x, fs=fs, nperseg=min(2048, len(x)))
        band = (f >= fmin_hz) & (f <= fmax_hz)
        if not np.any(band):
            continue
        peak = float(np.max(pxx[band]))
        baseline = float(np.median(pxx[band]))
        score = peak / (baseline + 1e-12)
        if best is None or score > best[0]:
            best = (score, comp)

    return best[1] if best is not None else "az_ms2"


def bandpass_filter(x: np.ndarray, fs_hz: float, f_lo: float = 0.7, f_hi: float = 3.5, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs_hz
    lo = f_lo / nyq
    hi = f_hi / nyq
    b, a = butter(order, [lo, hi], btype="band")
    return filtfilt(b, a, x)


def count_steps_filtered(time_s: np.ndarray, x: np.ndarray, fs_hz: float) -> int:
    # Peak counting on both polarities (phone might be flipped)
    std = float(np.std(x))
    prominence = max(0.25 * std, 0.15)
    min_dist = max(1, int(fs_hz / 3.5))

    peaks_pos, _ = find_peaks(x, prominence=prominence, distance=min_dist)
    peaks_neg, _ = find_peaks(-x, prominence=prominence, distance=min_dist)
    return int(max(len(peaks_pos), len(peaks_neg)))


def steps_from_fft(time_s: np.ndarray, x: np.ndarray, fs_hz: float, fmin_hz: float = 0.8, fmax_hz: float = 3.5) -> tuple[int, float]:
    x0 = x - float(np.mean(x))
    f, pxx = welch(x0, fs=fs_hz, nperseg=min(4096, len(x0)))
    band = (f >= fmin_hz) & (f <= fmax_hz)
    if not np.any(band):
        return 0, float("nan")

    idx = int(np.argmax(pxx[band]))
    f_band = f[band]
    peak_freq = float(f_band[idx])
    duration = float(time_s[-1] - time_s[0])
    return int(np.round(peak_freq * duration)), peak_freq


def analyze_steps(accel: pd.DataFrame) -> tuple[StepAnalysis, pd.DataFrame, tuple[np.ndarray, np.ndarray]]:
    comp = choose_step_component(accel)
    t = accel["time_s"].to_numpy(dtype=float)
    fs = _fs_from_time(t)
    raw = accel[comp].to_numpy(dtype=float)

    filt = bandpass_filter(raw - float(np.mean(raw)), fs_hz=fs)
    steps_f = count_steps_filtered(t, filt, fs_hz=fs)
    steps_fft_n, peak_freq = steps_from_fft(t, raw, fs_hz=fs)

    f, pxx = welch((raw - np.mean(raw)), fs=fs, nperseg=min(4096, len(raw)))

    out_df = pd.DataFrame({"time_s": t, "filtered": filt})
    analysis = StepAnalysis(
        chosen_component=comp,
        fs_hz=fs,
        duration_s=float(t[-1] - t[0]),
        steps_filtered=steps_f,
        steps_fft=steps_fft_n,
        peak_freq_hz=float(peak_freq),
    )
    return analysis, out_df, (f, pxx)


def analyze_gps(location: pd.DataFrame) -> tuple[GpsAnalysis, pd.DataFrame]:
    t = location["time_s"].to_numpy(dtype=float)
    lat = location["lat"].to_numpy(dtype=float)
    lon = location["lon"].to_numpy(dtype=float)

    if len(location) < 2:
        raise ValueError("Not enough GPS points")

    d = _haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    cum = np.concatenate([[0.0], np.cumsum(d)])
    duration = float(t[-1] - t[0])
    distance = float(cum[-1])
    avg_speed = distance / duration if duration > 0 else float("nan")

    out = location.copy()
    out["cum_distance_m"] = cum
    return GpsAnalysis(duration_s=duration, distance_m=distance, avg_speed_ms=float(avg_speed)), out
