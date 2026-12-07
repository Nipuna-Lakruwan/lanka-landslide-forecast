"""Build the modelling table for the landslide-warning forecaster.

File: src/build_dataset.py
Author: Nipuna Lakruwan
Date: 2026-12-08

One row per (division, day). Features use only rainfall known strictly before that
day (lagged accumulations), so there is no leakage from the day being predicted.
Label is the DMC landslide-warning level issued for that division that day
(0 none, 1 watch, 2 warning, 3 evacuate).

Data sources (all MIT, by Nuwan Senaratna):
  - lk_dmc_landslides : official DMC warnings, data/warnings.json
  - weather_lk        : Dept. of Meteorology daily rainfall, data/weather_raw.json
  - lk_admin_regions  : division (DSD) centroids, data/dsds.json
Station coordinates are parsed from weather_lk chart filenames (data/stations.json).
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
MIN_STATION_DAYS = 300          # a station must have at least this many daily readings
ACCUM_WINDOWS = [1, 3, 7, 14, 30]  # rainfall accumulation windows, in days


def _haversine_km(lat1, lng1, lat2, lng2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_warnings() -> dict[tuple[str, str], int]:
    """(date_iso, dsd_id) -> max warning level that day."""
    raw = json.load(open(DATA / "warnings.json"))
    out: dict[tuple[str, str], int] = {}
    for day in raw:
        d = day["date_id"]
        for level, districts in day["level_to_district_to_dsds"].items():
            lvl = int(level)
            for _district, dsds in districts.items():
                for dsd in dsds:
                    key = (d, dsd)
                    out[key] = max(out.get(key, 0), lvl)
    return out


def load_station_rain() -> pd.DataFrame:
    """Daily rainfall per station, forward-filled over short gaps, with coordinates."""
    coords = json.load(open(DATA / "stations.json"))
    event = json.load(open(DATA / "weather_raw.json"))["event_data"]
    frames = []
    for name, xy in coords.items():
        series = event.get(name)
        if not series or len(series) < MIN_STATION_DAYS:
            continue
        rows = []
        for ymd, m in series.items():
            rain = m.get("rain_mm")
            if rain is None:
                continue
            rows.append((pd.Timestamp(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"), float(rain)))
        if len(rows) < MIN_STATION_DAYS:
            continue
        s = pd.DataFrame(rows, columns=["day", "rain_mm"]).set_index("day").sort_index()
        # Reindex to a full daily calendar; fill gaps of up to 3 days, else leave NaN.
        full = pd.date_range(s.index.min(), s.index.max(), freq="D")
        s = s.reindex(full).ffill(limit=3)
        s["station"] = name
        s["lat"] = xy["lat"]
        s["lng"] = xy["lng"]
        frames.append(s.reset_index(names="day"))
    out = pd.concat(frames, ignore_index=True)
    print(f"  stations used: {out['station'].nunique()} "
          f"({', '.join(sorted(out['station'].unique()))})")
    return out


def nearest_station(dsds: list[dict], stations: pd.DataFrame) -> dict[str, tuple[str, float]]:
    coords = stations.drop_duplicates("station")[["station", "lat", "lng"]].to_dict("records")
    out = {}
    for d in dsds:
        if d.get("center_lat") is None:
            continue
        best = min(coords, key=lambda s: _haversine_km(d["center_lat"], d["center_lng"], s["lat"], s["lng"]))
        out[d["id"]] = (best["station"], _haversine_km(d["center_lat"], d["center_lng"], best["lat"], best["lng"]))
    return out


def main() -> None:
    print("Loading warnings, rainfall and division centroids...")
    warnings = load_warnings()
    stations = load_station_rain()
    dsds = json.load(open(DATA / "dsds.json"))

    # Divisions that ever receive a warning are the ones worth modelling.
    warned_dsds = sorted({dsd for (_d, dsd) in warnings})
    link = nearest_station(dsds, stations)
    modelled = [d for d in warned_dsds if d in link]
    dists = np.array([link[d][1] for d in modelled])
    print(f"  divisions modelled: {len(modelled)} of {len(warned_dsds)} warned "
          f"(nearest-station distance median {np.median(dists):.0f} km, max {dists.max():.0f} km)")

    # Per-station rainfall lookup for fast accumulation.
    rain_by_station = {name: g.set_index("day")["rain_mm"] for name, g in stations.groupby("station")}

    # Model over the window where both warnings and rainfall exist.
    warn_days = sorted({pd.Timestamp(d) for (d, _dsd) in warnings})
    start = max(min(warn_days), stations["day"].min() + timedelta(days=max(ACCUM_WINDOWS)))
    end = min(max(warn_days), stations["day"].max())
    calendar = pd.date_range(start, end, freq="D")
    print(f"  modelling window: {start.date()} to {end.date()} ({len(calendar)} days)")

    rows = []
    for dsd in modelled:
        station, dist_km = link[dsd]
        rain = rain_by_station[station]
        rain = rain.reindex(pd.date_range(rain.index.min(), rain.index.max(), freq="D"))
        for day in calendar:
            if day not in rain.index:
                continue
            feats = {"dsd": dsd, "station": station, "station_dist_km": round(dist_km, 1),
                     "day": day, "month": day.month,
                     "level": warnings.get((day.strftime("%Y-%m-%d"), dsd), 0)}
            ok = True
            for w in ACCUM_WINDOWS:
                # Strictly past rainfall: the w days ending yesterday.
                window = rain.loc[day - timedelta(days=w): day - timedelta(days=1)]
                if window.isna().any() or len(window) < w:
                    ok = False
                    break
                feats[f"rain_{w}d"] = float(window.sum())
            if ok:
                rows.append(feats)

    df = pd.DataFrame(rows).sort_values(["day", "dsd"]).reset_index(drop=True)
    df["any_warning"] = (df["level"] > 0).astype(int)
    out = DATA / "dataset.parquet"
    df.to_parquet(out, index=False)
    print(f"\nWrote {out}")
    print(f"  rows: {len(df):,} | divisions: {df['dsd'].nunique()} | "
          f"days: {df['day'].nunique()}")
    print(f"  warning rate: {df['any_warning'].mean():.3%} "
          f"({df['any_warning'].sum():,} positive rows)")
    print("  level distribution:", df["level"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
