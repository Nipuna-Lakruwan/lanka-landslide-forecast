"""Download the public source data this project builds on.

File: src/fetch_data.py
Author: Nipuna Lakruwan
Date: 2026-12-08

All sources are MIT-licensed open data by Nuwan Senaratna (github.com/nuuuwan).
Run once before build_dataset.py. Heavy raw weather JSON is git-ignored and
re-fetched here rather than committed.
"""
import json
import re
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = "https://raw.githubusercontent.com"
FILES = {
    "warnings.json": f"{RAW}/nuuuwan/lk_dmc_landslides/main/data/all.json",
    "weather_raw.json": f"{RAW}/nuuuwan/weather_lk/data/alert_data.json",
    "dsds.json": f"{RAW}/nuuuwan/lk_admin_regions/main/data/ents/dsds.json",
}


def main() -> None:
    DATA.mkdir(exist_ok=True)
    for name, url in FILES.items():
        print(f"fetching {name} ...")
        urllib.request.urlretrieve(url, DATA / name)
    # Station coordinates are encoded in weather_lk chart filenames; fetch the data-branch
    # tree and parse "<lng>E-<lat>N-<name>.png".
    tree = json.loads(urllib.request.urlopen(
        "https://api.github.com/repos/nuuuwan/weather_lk/git/trees/data?recursive=1").read())
    stations = {}
    for leaf in tree["tree"]:
        m = re.search(r"min_max_plot/([\d.]+)E-([\d.]+)N-(.+)\.png$", leaf["path"])
        if m:
            stations[m.group(3)] = {"lng": float(m.group(1)), "lat": float(m.group(2))}
    json.dump(stations, open(DATA / "stations.json", "w"), indent=1)
    print(f"parsed {len(stations)} station coordinates")


if __name__ == "__main__":
    main()
