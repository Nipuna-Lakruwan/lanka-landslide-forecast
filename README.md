<!--
  File: README.md
  Author: Nipuna Lakruwan
  Date: 2026-12-08
  Action: Added (new file)
  Description: Project overview, honest results, data credits, limits and run steps for the
               Sri Lanka landslide-warning forecaster.
-->

# Lanka Landslide Forecast

**Can daily rainfall predict a Sri Lankan landslide warning before it is issued? A little, honestly measured.**

Sri Lanka's Disaster Management Centre (DMC) issues landslide warnings for individual
divisions, mostly during the monsoon. This project asks a narrow, checkable question:
using only rainfall known up to yesterday, how well can you predict whether a division
will be placed under a warning today? The answer is a modest-but-real signal, and the
honest write-up of *why* it is only modest is the point.

![Risk map](results/risk_map.png)

> **Not an official warning.** This is a research prototype and an early-signal indicator.
> For real decisions, follow the [DMC](https://www.dmc.gov.lk/) and the National Building
> Research Organisation.

## Two questions, two very different answers

**1. "Is a warning in effect today?"** Here a trivial **persistence** baseline (repeat
yesterday's state) wins easily, PR-AUC **0.76** vs **0.36** for the rainfall model.
Warnings are sticky: once a division is under warning it usually stays under warning for
several days, so yesterday's state is a strong predictor. Reporting a rainfall model's
accuracy on this task would look impressive and mean nothing.

**2. "Will a *new* warning start today?"** (the useful question). Restricting to
division-days with no warning yesterday, persistence is useless by construction, and
rainfall is the only signal. This is the headline task below.

## Results (onset task)

Held-out **later** time period (trained on days up to 2024-07-20, tested after it),
30,250 division-days with no warning the day before. 95% intervals are bootstrapped.

| Model | PR-AUC [95% CI] | ROC-AUC | Lift over base rate |
|---|---|---|---|
| **LightGBM (rainfall)** | **0.036** [0.023, 0.059] | **0.727** | **4.4x** |
| Rainfall threshold (3-day) | 0.028 | – | 3.4x |
| Per-division base rate (geography only) | 0.011 | 0.605 | 1.4x |
| Base rate (always-off) | 0.008 | 0.500 | 1.0x |

**Does rainfall actually help, or is it just learning which divisions are landslide-prone?**
The geography-only control (each division's historical onset rate, no rainfall, no time)
reaches only ROC-AUC **0.605**. The rainfall model clearly beats it (**0.727**), so the
rainfall signal is real, not a geography artefact. (I originally included the division's
distance-to-station as a feature; it let the model lean on location and actually *lowered*
held-out ROC-AUC to 0.716, so it was removed. The commit history shows the before/after.)

Reading this honestly: new warnings are rare (**0.83%** of eligible division-days), so
even a useful model has low precision. Rainfall ranks onset days meaningfully above quiet
days (ROC-AUC 0.73, 4.4x the base rate) but is **far from precise**. That is expected: a
landslide depends on local slope, soil and geology, and the nearest rain gauge is a median
of **25 km away**. Rainfall is a real ingredient, not the whole story, which is why DMC
relies on ground teams and terrain, not a rainfall rule. The model does catch **94%** of
warning-*spell* starts at an 80%-recall operating point, so as a "watch these divisions"
prompt it has value; as a precise predictor it does not.

Most important features: 30-day, 14-day and 7-day rainfall accumulation.

## How it works

| Step | Code |
|---|---|
| Download the open source data | [`src/fetch_data.py`](src/fetch_data.py) |
| Join warnings + rainfall + division centroids into one leak-free table | [`src/build_dataset.py`](src/build_dataset.py) |
| Train and evaluate (onset + in-effect tasks, baselines, bootstrap CIs) | [`src/train.py`](src/train.py) |
| Score today's rainfall and draw the risk map | [`src/predict_map.py`](src/predict_map.py) |

Each division is linked to its nearest of 21 weather stations (hill-country stations
included). Features are rainfall accumulations over the 1, 3, 7, 14 and 30 days **ending
yesterday**, plus the month, so nothing from the day being predicted leaks in. The model
is a LightGBM classifier with class weighting for the 5% warning rate.

## Data

All source data is MIT-licensed open data collected by **Nuwan Senaratna**
([@nuuuwan](https://github.com/nuuuwan)). This project would not exist without it.

| Source | Used for |
|---|---|
| [lk_dmc_landslides](https://github.com/nuuuwan/lk_dmc_landslides) | 613 days of DMC warnings (2019-2026), 159 divisions |
| [weather_lk](https://github.com/nuuuwan/weather_lk) | Dept. of Meteorology daily rainfall |
| [lk_admin_regions](https://github.com/nuuuwan/lk_admin_regions) | division (DSD) centroids |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/fetch_data.py       # download open data
python src/build_dataset.py    # build the modelling table
python src/train.py            # train + evaluate -> results/metrics.json
python src/predict_map.py      # latest-rainfall risk map -> results/risk_map.png
pytest -q                      # tests
```

## Limits and honest caveats

- **This predicts DMC *warnings*, not landslides.** DMC itself uses rainfall to issue
  warnings, so the model partly learns to reproduce DMC's own logic a day ahead. The
  stronger validation, matching against *actual* landslide events in the DMC situation
  reports, is future work.
- **Sparse gauges.** 21 stations for 157 divisions; local cloudbursts that trigger a
  single slope are invisible to a gauge 25 km away.
- **Rare positives.** Onsets are 0.83% of eligible days, so precision is inherently low;
  judge the model by ranking (ROC-AUC, lift), not raw accuracy.
- **Rainfall feed lags.** The public rainfall snapshot used here ends earlier than the
  warnings feed, so the risk map shows the latest day with complete rainfall, not
  necessarily today. A live version would need a fresher rainfall source.
- **Not a warning service.** Always follow official DMC guidance.

## License

MIT. See [LICENSE](LICENSE). Source data © their respective Sri Lankan government
agencies, compiled by Nuwan Senaratna under MIT.
