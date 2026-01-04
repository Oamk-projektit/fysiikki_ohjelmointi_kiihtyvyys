from __future__ import annotations

import pathlib
from io import BytesIO

import plotly.graph_objects as go
import streamlit as st

import requests

try:
    # Local, multi-file project layout
    from src.analysis import analyze_gps, analyze_steps, detect_motion_start_time, trim_and_sync
    from src.phyphox_io import load_phyphox_csv_pair, load_phyphox_excel
except Exception:  # pragma: no cover
    # Fallback: allow `streamlit run <raw github url>/app.py` where only this file is available.
    import re
    from dataclasses import dataclass
    from typing import BinaryIO, Iterable

    import numpy as np
    import pandas as pd
    from scipy.signal import butter, filtfilt, find_peaks, welch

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
        return out.reset_index(drop=True)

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
        return out_df.reset_index(drop=True)

    def load_phyphox_excel(file: str | BinaryIO) -> PhyphoxData:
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
            raise ValueError("Could not identify acceleration sheet")
        if best_loc is None or best_loc[0] < 5:
            raise ValueError("Could not identify location sheet")

        accel = _standardize_accel(best_accel[2])
        loc = _standardize_location(best_loc[2])
        return PhyphoxData(accel=accel, location=loc, accel_sheet=best_accel[1], location_sheet=best_loc[1])

    def load_phyphox_csv_pair(accel_csv: str | BinaryIO, location_csv: str | BinaryIO) -> PhyphoxData:
        accel_df = pd.read_csv(accel_csv)
        loc_df = pd.read_csv(location_csv)
        accel = _standardize_accel(accel_df)
        loc = _standardize_location(loc_df)
        return PhyphoxData(accel=accel, location=loc, accel_sheet="(csv)", location_sheet="(csv)")

    def _haversine_m(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
        r = 6_371_000.0
        phi1 = np.deg2rad(lat1)
        phi2 = np.deg2rad(lat2)
        dphi = np.deg2rad(lat2 - lat1)
        dlambda = np.deg2rad(lon2 - lon1)
        a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
        return 2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    def estimate_gps_speed_ms(location: pd.DataFrame) -> np.ndarray:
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
            raise ValueError("Trimming removed all data")
        a["time_s"] = a["time_s"] - start_time_s
        l["time_s"] = l["time_s"] - start_time_s
        return a.reset_index(drop=True), l.reset_index(drop=True)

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

    def count_steps_filtered(x: np.ndarray, fs_hz: float) -> int:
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

    def analyze_steps(accel: pd.DataFrame):
        comp = choose_step_component(accel)
        t = accel["time_s"].to_numpy(dtype=float)
        fs = _fs_from_time(t)
        raw = accel[comp].to_numpy(dtype=float)
        filt = bandpass_filter(raw - float(np.mean(raw)), fs_hz=fs)
        steps_f = count_steps_filtered(filt, fs_hz=fs)
        steps_fft_n, peak_freq = steps_from_fft(t, raw, fs_hz=fs)
        f, pxx = welch((raw - np.mean(raw)), fs=fs, nperseg=min(4096, len(raw)))
        out_df = pd.DataFrame({"time_s": t, "filtered": filt})

        @dataclass(frozen=True)
        class StepAnalysis:
            chosen_component: str
            fs_hz: float
            duration_s: float
            steps_filtered: int
            steps_fft: int
            peak_freq_hz: float

        analysis = StepAnalysis(
            chosen_component=comp,
            fs_hz=fs,
            duration_s=float(t[-1] - t[0]),
            steps_filtered=int(steps_f),
            steps_fft=int(steps_fft_n),
            peak_freq_hz=float(peak_freq),
        )
        return analysis, out_df, (f, pxx)

    def analyze_gps(location: pd.DataFrame):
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

        @dataclass(frozen=True)
        class GpsAnalysis:
            duration_s: float
            distance_m: float
            avg_speed_ms: float

        out = location.copy()
        out["cum_distance_m"] = cum
        return GpsAnalysis(duration_s=duration, distance_m=distance, avg_speed_ms=float(avg_speed)), out


def main() -> None:
    st.set_page_config(page_title="Phyphox: kiihtyvyys + GPS", layout="wide")

    st.title("Phyphox-mittaus: kiihtyvyys + GPS")
    st.write(
        "Lataa Phyphox-mittaus (Excel tai kaksi CSV:tä). Sovellus valitsee askelille parhaan "
        "kiihtyvyyskomponentin, leikkaa alun automaattisesti (paikallaanolo) ja tuottaa tunnusluvut ja kuvaajat."
    )

    with st.sidebar:
        st.header("Data")
        mode = st.radio("Lähde", ["Excel (.xls/.xlsx)", "Kaksi CSV:tä"], horizontal=False)

        excel_file = None
        accel_csv = None
        location_csv = None
        excel_url = ""
        accel_url = ""
        location_url = ""

        if mode.startswith("Excel"):
            excel_file = st.file_uploader("Phyphox export (.xls/.xlsx)", type=["xls", "xlsx"])  # type: ignore
            excel_url = st.text_input(
                "...tai GitHub RAW -URL (xls/xlsx)",
                value="",
                help="Esim. https://raw.githubusercontent.com/<user>/<repo>/<branch>/data/raw/Data%20from%20phyphox.xls",
            ).strip()
        else:
            accel_csv = st.file_uploader("Accelerometer/Linear Acceleration CSV", type=["csv"])  # type: ignore
            location_csv = st.file_uploader("Location CSV", type=["csv"])  # type: ignore
            accel_url = st.text_input(
                "...tai Accelerometer CSV GitHub RAW -URL",
                value="",
                help="Esim. https://raw.githubusercontent.com/<user>/<repo>/<branch>/data/raw/Accelerometer.csv",
            ).strip()
            location_url = st.text_input(
                "...tai Location CSV GitHub RAW -URL",
                value="",
                help="Esim. https://raw.githubusercontent.com/<user>/<repo>/<branch>/data/raw/Location.csv",
            ).strip()

        st.header("Mittauskuvat (valinnainen)")
        images = st.file_uploader("PNG-kuvat", type=["png"], accept_multiple_files=True)  # type: ignore

    def _try_load_from_repo_raw() -> tuple[object | None, str | None]:
        base = pathlib.Path(__file__).resolve().parent
        raw_dir = base / "data" / "raw"
        if not raw_dir.exists() or not raw_dir.is_dir():
            return None, None

        # Prefer a single Excel export if present
        excel_files = sorted(list(raw_dir.glob("*.xls")) + list(raw_dir.glob("*.xlsx")))
        if excel_files:
            chosen = max(excel_files, key=lambda p: p.stat().st_mtime)
            try:
                return load_phyphox_excel(str(chosen)), f"Ladattiin automaattisesti: {chosen.as_posix()}"
            except Exception:
                pass

        # Otherwise, try to find accel+location CSV pair
        csv_files = list(raw_dir.glob("*.csv"))
        if not csv_files:
            return None, None

        def _looks_like_accel(name: str) -> bool:
            n = name.lower()
            return "accel" in n or "accelerometer" in n or "linear" in n

        def _looks_like_loc(name: str) -> bool:
            n = name.lower()
            return "location" in n or ("gps" in n and "acc" not in n)

        accel_candidates = [p for p in csv_files if _looks_like_accel(p.name)]
        loc_candidates = [p for p in csv_files if _looks_like_loc(p.name)]

        if accel_candidates and loc_candidates:
            accel_path = max(accel_candidates, key=lambda p: p.stat().st_mtime)
            loc_path = max(loc_candidates, key=lambda p: p.stat().st_mtime)
            try:
                return (
                    load_phyphox_csv_pair(str(accel_path), str(loc_path)),
                    f"Ladattiin automaattisesti: {accel_path.as_posix()} + {loc_path.as_posix()}",
                )
            except Exception:
                return None, None

        return None, None

    def _load_data():
        auto_data, auto_msg = _try_load_from_repo_raw()
        if auto_data is not None:
            if auto_msg:
                st.sidebar.success(auto_msg)
            return auto_data
        if excel_url:
            resp = requests.get(excel_url, timeout=30)
            resp.raise_for_status()
            return load_phyphox_excel(BytesIO(resp.content))
        if accel_url and location_url:
            return load_phyphox_csv_pair(accel_url, location_url)
        if excel_file is not None:
            return load_phyphox_excel(excel_file)
        if accel_csv is not None and location_csv is not None:
            return load_phyphox_csv_pair(accel_csv, location_csv)
        return None

    data = _load_data()

    if data is None:
        st.info("Lataa ensin data sivupalkista.")
        if images:
            st.subheader("Kuvat")
            st.image(images)
        st.stop()

    # Auto-trim using GPS
    start_time = detect_motion_start_time(data.location)
    accel, loc = trim_and_sync(data.accel, data.location, start_time)

    # Analyses
    step_analysis, filtered_df, (freq, pxx) = analyze_steps(accel)
    gps_analysis, loc_df = analyze_gps(loc)

    steps_for_stride = step_analysis.steps_filtered if step_analysis.steps_filtered > 0 else step_analysis.steps_fft
    step_length_m = gps_analysis.distance_m / steps_for_stride if steps_for_stride > 0 else float("nan")

    # --- Metrics
    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Askelmäärä (suodatettu)", f"{step_analysis.steps_filtered:d}")
    c2.metric("Askelmäärä (Fourier)", f"{step_analysis.steps_fft:d}")
    c3.metric("Keskinopeus (GPS)", f"{gps_analysis.avg_speed_ms:.2f} m/s")
    c4.metric("Matka (GPS)", f"{gps_analysis.distance_m:.0f} m")
    c5.metric("Askelpituus", f"{step_length_m:.2f} m")

    st.caption(
        f"Valittu kiihtyvyyskomponentti: {step_analysis.chosen_component} | "
        f"Huipputaajuus (PSD): {step_analysis.peak_freq_hz:.2f} Hz | "
        f"Leikkaus alkoi ajasta: {start_time:.2f} s (alkuperäinen aikaskaala)"
    )

    # --- Plots
    left, right = st.columns(2)

    with left:
        st.subheader("Suodatettu kiihtyvyysdata (askelmäärä)")
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=filtered_df["time_s"],
                y=filtered_df["filtered"],
                mode="lines",
                name="bandpass 0.7–3.5 Hz",
            )
        )
        fig.update_layout(
            xaxis_title="t (s)",
            yaxis_title=f"{step_analysis.chosen_component} (suodatettu)",
            margin=dict(l=10, r=10, t=30, b=10),
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Tehospektritiheys (PSD)")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=freq, y=pxx, mode="lines", name="PSD"))
        fig2.update_layout(
            xaxis_title="f (Hz)",
            yaxis_title="PSD",
            xaxis=dict(range=[0, 8]),
            margin=dict(l=10, r=10, t=30, b=10),
            height=360,
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Reitti kartalla")
    if len(loc_df) >= 2:
        fig3 = go.Figure(
            go.Scattermapbox(
                lat=loc_df["lat"],
                lon=loc_df["lon"],
                mode="lines+markers",
                line=dict(width=3),
                marker=dict(size=6),
                name="reitti",
            )
        )
        fig3.update_layout(
            mapbox_style="open-street-map",
            mapbox=dict(
                center=dict(lat=float(loc_df["lat"].median()), lon=float(loc_df["lon"].median())),
                zoom=15,
            ),
            margin=dict(l=10, r=10, t=10, b=10),
            height=520,
        )
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.warning("GPS-pisteitä liian vähän kartan piirtämiseen.")

    if images:
        st.subheader("Mittauskuvat")
        st.image(images)

    with st.expander("Debug: tunnistetut välilehdet ja esikatselu"):
        st.write(f"Accel-sheet: {data.accel_sheet}")
        st.write(f"Location-sheet: {data.location_sheet}")
        st.write("Accel (head)")
        st.dataframe(accel.head(10))
        st.write("Location (head)")
        st.dataframe(loc_df.head(10))


def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if _running_in_streamlit():
    main()
