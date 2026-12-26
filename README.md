# F1 ML Prediction — win and podium probabilities for every driver

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Model](https://img.shields.io/badge/model-XGBoost%20%2B%20Plackett--Luce-orange)
![Backtest](https://img.shields.io/badge/backtest-23%20races-lightgrey)

F1 ML Prediction estimates each driver's **probability of winning or finishing on the podium** of a
Formula 1 Grand Prix, before or after qualifying. Results are exported to an Excel file, and past
predictions are scored once the race is over.

| Moment | Starting point | What the model adds |
|---|---|---|
| **Before qualifying** | Championship standings | Driver and team form, car pace, circuit |
| **After qualifying** | Starting grid | The same corrections, applied to the actual grid |

> The starting grid is already a strong predictor. The question is not whether the model is right, but
> whether it is better than the grid.

---

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Options](#options)
- [Results](#results)
- [How the model works](#how-the-model-works)
- [Project structure](#project-structure)
- [Design choices and limitations](#design-choices-and-limitations)
- [Data](#data)

## What it does

- **Predicts the next race**, or replays a past one without using its result.
- **Takes grid penalties into account**, when they are entered with `--grid`.
- **Backtests itself** against a simple reference, race by race.
- **Exports to Excel**: results, predictions, feature importance, metrics and backtest.
- **Keeps a track record**: each prediction of an upcoming race is saved, then scored after the race.

## Quick start

Requires Python 3.12+.

```bash
git clone https://github.com/alexisgardy8-design/F1_ML_prediction.git
cd F1_ML_prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                              # next race of the calendar
python main.py --grid VER=15 HAM=20         # with known grid penalties
python main.py --race 2026 23               # replays a past race
python main.py --race 2026 23 --before-quali
```

The first run downloads the data (about one minute) and caches it in `cache_fastf1/`. The backtest
takes about one more minute. If the season is over and the next calendar is not published, the program
exports the data and the backtest, without a prediction.

## Options

| Option | Purpose |
|---|---|
| `--years` | Seasons to load, the last one being predicted (default: current year and the 5 before) |
| `--race YEAR ROUND` | Replays a past race |
| `--before-quali` | Ignores qualifying |
| `--grid CODE=POS` | Known starting positions; other drivers move accordingly |
| `--backtest N` | Number of recent races used for the evaluation (default 24, 0 to disable) |
| `--live-timing` | Adds weather and top speeds (F1 account required) |
| `--output` | Path of the Excel file |
| `--no-wait` | Stops instead of waiting when the hourly API limit is reached |

## Results

Each race is predicted by a model trained only on earlier races. Settings were chosen on 2023-2025. The
figures below cover the 23 races of 2026, without `--live-timing`. Differences come with a 95%
confidence interval.

**After qualifying**

| Metric | Model | Grid only | Difference |
|---|---|---|---|
| Winner log loss (lower is better) | **1.003** | 1.293 | -0.290 [-0.461, -0.131] |
| Podium Brier score (lower is better) | 0.070 | 0.071 | -0.001 [-0.006, +0.004] |
| Winner found | 65.2% | 65.2% | 0 |
| Podium places found | 60.9% | 59.4% | +1.4 pt [-2.9, +5.8] |

**Before qualifying**

| Metric | Model | Standings only | Difference |
|---|---|---|---|
| Winner log loss (lower is better) | **1.681** | 1.907 | -0.226 [-0.344, -0.129] |
| Podium Brier score (lower is better) | **0.084** | 0.089 | -0.005 [-0.008, -0.002] |
| Winner found | 43.5% | 39.1% | +4.3 pts [0, +13.0] |
| Podium places found | 52.2% | 49.3% | +2.9 pts [0, +7.2] |

The model gives better win probabilities. After qualifying, however, it does not pick the right winner
more often than pole position does.

## How the model works

```mermaid
flowchart LR
    A[Results, qualifying,<br/>calendar] --> B[Features known<br/>before the start]
    B --> C[Reference:<br/>grid or standings]
    B --> D[50 XGBoost models]
    C --> D
    D --> E[Plackett-Luce<br/>probabilities]
    E --> F[Excel export]
    E --> G[Backtest and<br/>track record]
```

1. **Reference**: the grid, or the championship standings before qualifying.
2. **Correction**: boosted trees adjust it with driver and team form, car pace and circuit. They directly
   optimise the likelihood of the observed podium (Plackett-Luce).
3. **Average**: 50 models are trained on different samples of past races. The range shown is the spread
   between these models (5th to 95th percentile), not a margin of error on the race result.

## Project structure

```text
main.py            command line and export
data_loader.py     download and cache
race.py · driver_result.py · track.py · weather.py    data structures
features.py        model inputs
predictor.py       training and prediction
backtest.py        evaluation
archive.py         history and scoring of past predictions
```

## Design choices and limitations

Choices a reviewer is likely to ask about:

- **Always compared with a reference.** Beating chance is easy; beating the grid is the real test.
- **Recent seasons weigh more**, because cars and teams change.
- **Not modelled:** free practice, weather forecasts and safety cars.
- **Entered by hand:** grid penalties of an upcoming race and circuit characteristics (`track.py`).

## Data

Results, qualifying and calendar come from the public [Jolpica](https://github.com/jolpica/jolpica-f1)
API, through [FastF1](https://docs.fastf1.dev).

`--live-timing` uses Formula 1 data reserved for account holders. Set `F1_USERNAME` and `F1_PASSWORD` in
the environment. It needs many calls, so the first load can be long.

---

*Personal project by Alexis Gardy. Not affiliated with Formula 1.*
