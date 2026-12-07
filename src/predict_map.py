"""Produce today's landslide-warning risk map from the latest rainfall.

File: src/predict_map.py
Author: Nipuna Lakruwan
Date: 2026-12-08

For each modelled division, take the most recent rainfall accumulations available and
score the onset model, then draw a map of Sri Lanka coloured by predicted risk. This
is an early-signal indicator, not an official warning (see README).
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
FEATURES = ["rain_1d", "rain_3d", "rain_7d", "rain_14d", "rain_30d", "month", "station_dist_km"]
ACCUM = [1, 3, 7, 14, 30]


def main() -> None:
    model = joblib.load(RESULTS / "onset_model.joblib")
    df = pd.read_parquet(DATA / "dataset.parquet")
    dsds = {d["id"]: d for d in json.load(open(DATA / "dsds.json"))}

    latest_day = df["day"].max()
    latest = df[df["day"] == latest_day].copy()
    latest["risk"] = model.predict_proba(latest[FEATURES])[:, 1]
    latest["lat"] = latest["dsd"].map(lambda i: dsds[i]["center_lat"])
    latest["lng"] = latest["dsd"].map(lambda i: dsds[i]["center_lng"])
    latest = latest.sort_values("risk", ascending=False)

    out = latest[["dsd", "risk", "rain_3d", "rain_14d", "station"]].copy()
    out["name"] = out["dsd"].map(lambda i: dsds[i]["name"])
    out.to_csv(RESULTS / "latest_risk.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 8))
    sc = ax.scatter(latest["lng"], latest["lat"], c=latest["risk"], cmap="YlOrRd",
                    s=70, edgecolor="#333", linewidth=0.3, vmin=0, vmax=max(0.05, latest["risk"].max()))
    for _, r in latest.head(5).iterrows():
        ax.annotate(dsds[r["dsd"]]["name"], (r["lng"], r["lat"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_title(f"Landslide-warning onset risk from rainfall\n{latest_day.date()} "
                 f"(early signal, not an official warning)", fontsize=10)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_aspect(1.1)
    fig.colorbar(sc, ax=ax, shrink=0.6, label="modelled onset probability")
    fig.tight_layout()
    fig.savefig(RESULTS / "risk_map.png", dpi=130)
    print(f"Wrote results/risk_map.png and results/latest_risk.csv for {latest_day.date()}")
    print("Top 5 divisions by modelled risk:")
    print(out.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
