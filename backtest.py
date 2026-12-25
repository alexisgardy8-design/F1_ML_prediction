from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from features import add_features
from predictor import (
    MIN_TRAINING_RACES,
    PODIUM,
    RANDOM_STATE,
    RaceModel,
    bagged_probabilities,
    plackett_luce,
)

N_RESAMPLES = 5000
METRICS = ["win_log_loss", "podium_brier", "win_hit", "podium_hit"]


def race_metrics(p_win: np.ndarray, p_podium: np.ndarray, position: np.ndarray) -> dict[str, float]:
    won, podium = position == 1, position <= PODIUM
    return {
        "win_log_loss": float(-np.log(max(p_win[won].sum(), 1e-9))),
        "podium_brier": float(np.mean((p_podium - podium) ** 2)),
        "win_hit": float(won[np.argmax(p_win)]),
        "podium_hit": float(podium[np.argsort(-p_podium, kind="stable")[:PODIUM]].mean()),
    }


def _evaluate_race(data: pd.DataFrame, race_id: int, has_quali: bool) -> dict:
    history = data[data["race_id"] < race_id].reset_index(drop=True)
    race = data[data["race_id"] == race_id].reset_index(drop=True)
    position = race["y_position"].to_numpy()
    wins, podiums = bagged_probabilities(history, race, has_quali)
    model = race_metrics(wins.mean(axis=0), podiums.mean(axis=0), position)
    reference = RaceModel(has_quali).fit(history, int(race["year"].iloc[0]))
    baseline = race_metrics(*plackett_luce(reference.baseline_scores(race)), position)
    return {"year": race["year"].iloc[0], "round": race["round"].iloc[0], "track": race["track"].iloc[0],
            **{f"model_{k}": v for k, v in model.items()},
            **{f"baseline_{k}": v for k, v in baseline.items()}}


def walk_forward(rows: pd.DataFrame, has_quali: bool, n_races: int) -> pd.DataFrame:
    """Predict each of the last races with a model trained only on the races before it."""
    data = add_features(rows, has_quali)
    race_ids = np.sort(data["race_id"].unique())[MIN_TRAINING_RACES:][-n_races:]
    if len(race_ids) == 0:
        raise ValueError(f"More than {MIN_TRAINING_RACES} races are needed: load more seasons.")
    return pd.DataFrame(Parallel(n_jobs=-1)(
        delayed(_evaluate_race)(data, int(race_id), has_quali) for race_id in race_ids))


def summarize(races: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric, with a 95 % bootstrap interval on the model - baseline difference."""
    rng = np.random.default_rng(RANDOM_STATE)
    draws = rng.integers(0, len(races), (N_RESAMPLES, len(races)))
    summary = []
    for metric in METRICS:
        model, baseline = races[f"model_{metric}"], races[f"baseline_{metric}"]
        difference = (model - baseline).to_numpy()
        low, high = np.percentile(difference[draws].mean(axis=1), [2.5, 97.5])
        summary.append({"metric": metric, "model": model.mean(), "baseline": baseline.mean(),
                        "difference": difference.mean(), "difference_low": low,
                        "difference_high": high, "n_races": len(races)})
    return pd.DataFrame(summary)
