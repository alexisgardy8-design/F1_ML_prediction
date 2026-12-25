from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar

from features import BACK_OF_GRID, add_features

RANDOM_STATE = 42
N_BOOTSTRAP = 50
UNCERTAINTY_PERCENTILES = (5, 95)
SAME_SEASON_WEIGHT = 3.0
PAST_SEASON_DECAY = 0.5
PODIUM = 3
UNCLASSIFIED = 99
MIN_TRAINING_RACES = 20

FORM_FEATURES = [
    "drv_pos_last3", "drv_pos_last5", "drv_points_last3",
    "drv_podium_rate_last5", "drv_win_rate_last5", "drv_dnf_rate_last5",
    "drv_grid_last3", "drv_track_avg_pos", "drv_track_races",
    "team_points_last3", "team_grid_last3",
    "car_deficit_mean", "car_deficit_last3", "car_deficit_tstat",
    "car_deficit_track_type", "car_temp_slope", "car_power_slope",
    "car_expected_deficit",
    "car_speed_deficit_mean", "car_speed_deficit_track_type", "power_x_speed_deficit",
    "track_power_index", "track_street", "track_night", "expected_track_temp",
    "season_points_before", "season_rank_before",
    "sprint",
]

QUALI_FEATURES = [
    "qualifying_position", "grid_position", "pct_pole_gap",
    "qualif_rain", "qualif_track_temp",
    "driver_vs_car", "gap_to_teammate", "quali_speed_deficit",
]

# A larger gap or a worse position can never improve the prediction.
DECREASING_FEATURES = {
    "car_deficit_mean", "car_deficit_last3", "car_deficit_tstat", "car_deficit_track_type",
    "car_expected_deficit", "car_speed_deficit_mean", "car_speed_deficit_track_type",
    "power_x_speed_deficit", "season_rank_before", "qualifying_position", "grid_position",
    "pct_pole_gap", "driver_vs_car", "gap_to_teammate", "quali_speed_deficit",
}

N_TREES = 75
TREE_PARAMS = {
    "max_depth": 3,
    "eta": 0.03,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 2.0,
    "tree_method": "hist",
    "base_score": 0.0,
    "disable_default_eval_metric": 1,
    "nthread": 1,
}


def plackett_luce(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact win and podium probabilities of each driver from the scores of one race."""
    w = np.exp(scores - scores.max())
    if len(w) <= PODIUM:
        return w / w.sum(), np.ones(len(w))
    # Sums over the other drivers are computed directly: subtracting from the total
    # would lose all precision when one driver dominates.
    others = 1.0 - np.eye(len(w))
    p_first = w / w.sum()
    p_pair = others * np.outer(p_first / (others @ w), w)
    remaining = np.einsum("ik,jk,k->ij", others, others, w)
    p_third = w * np.einsum("ik,jk,ij->k", others, others, p_pair / remaining)
    return p_first, np.clip(p_first + p_pair.sum(axis=0) + p_third, 0.0, 1.0)


class PodiumLoss:
    """Negative log-likelihood of the observed top 3 of each race (Plackett-Luce)."""

    def __init__(self, race_id: np.ndarray, position: np.ndarray):
        _, self.row = np.unique(race_id, return_inverse=True)
        position = np.where(np.isnan(position), UNCLASSIFIED, position)
        order = np.lexsort((position, self.row))
        sizes = np.bincount(self.row)
        starts = np.concatenate([[0], sizes.cumsum()[:-1]])
        self.col = np.empty(len(position), dtype=int)
        self.col[order] = np.arange(len(position)) - np.repeat(starts, sizes)
        self.shape = (len(sizes), sizes.max())

    def __call__(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Loss of each race, then gradient and hessian for each driver."""
        z = np.full(self.shape, -np.inf)
        z[self.row, self.col] = scores
        grad, hess, loss = np.zeros(self.shape), np.zeros(self.shape), np.zeros(self.shape[0])
        for k in range(PODIUM):
            remaining = z[:, k:]
            top = remaining.max(axis=1, keepdims=True)
            e = np.exp(remaining - top)
            total = e.sum(axis=1, keepdims=True)
            p = e / total
            loss -= remaining[:, 0] - top[:, 0] - np.log(total[:, 0])
            grad[:, k:] += p
            grad[:, k] -= 1
            hess[:, k:] += p * (1 - p)
        return loss, grad[self.row, self.col], hess[self.row, self.col]


def season_weights(years: np.ndarray, target_year: int) -> np.ndarray:
    gap = target_year - np.asarray(years)
    return np.where(gap == 0, SAME_SEASON_WEIGHT, PAST_SEASON_DECAY ** np.clip(gap - 1, 0, None))


def model_features(has_quali: bool) -> list[str]:
    return FORM_FEATURES + (QUALI_FEATURES if has_quali else [])


class RaceModel:
    """Baseline (grid, or championship rank before qualifying) corrected by boosted trees."""

    def __init__(self, has_quali: bool):
        self.has_quali = has_quali

    def fit(self, history: pd.DataFrame, target_year: int, race_counts: np.ndarray | None = None,
            seed: int = RANDOM_STATE) -> RaceModel:
        """history must be sorted by race. race_counts: number of draws of each race (bootstrap)."""
        candidates = model_features(self.has_quali)
        self.features = [f for f in candidates if history[f].notna().any()]
        loss = PodiumLoss(history["race_id"].to_numpy(), history["y_position"].to_numpy())
        weights = season_weights(history.groupby("race_id")["year"].first(), target_year)
        if race_counts is not None:
            weights = weights * race_counts
        weights = weights / weights.mean()

        reference = self._reference(history)
        self.strength = minimize_scalar(lambda s: (loss(s * reference)[0] * weights).sum(),
                                        bounds=(0, 5), method="bounded").x

        def objective(scores, _):
            _, grad, hess = loss(scores)
            return grad * weights[loss.row], hess * weights[loss.row]

        params = {**TREE_PARAMS, "seed": seed,
                  "monotone_constraints": {f: -1 for f in self.features if f in DECREASING_FEATURES}}
        self.booster = xgb.train(params, self._matrix(history), N_TREES, obj=objective)
        return self

    def scores(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self._matrix(df), output_margin=True).astype(float)

    def baseline_scores(self, df: pd.DataFrame) -> np.ndarray:
        return self.strength * self._reference(df)

    def importance(self) -> pd.DataFrame:
        gain = pd.Series(self.booster.get_score(importance_type="total_gain"), dtype=float)
        gain = gain.reindex(self.features).fillna(0)
        return ((gain / gain.sum()).sort_values(ascending=False)
                .rename("importance").rename_axis("feature").reset_index())

    def _reference(self, df: pd.DataFrame) -> np.ndarray:
        rank = df["grid_position"].fillna(BACK_OF_GRID) if self.has_quali else df["season_rank_before"]
        return -np.log(rank.to_numpy(dtype=float))

    def _matrix(self, df: pd.DataFrame) -> xgb.DMatrix:
        return xgb.DMatrix(df[self.features].astype(float), base_margin=self.baseline_scores(df))


def bagged_probabilities(history: pd.DataFrame, race: pd.DataFrame, has_quali: bool,
                         n_jobs: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Win and podium probabilities from models trained on resampled races: (models, drivers)."""
    target_year = int(race["year"].iloc[0])
    n_races = history["race_id"].nunique()
    rng = np.random.default_rng(RANDOM_STATE)
    draws = [np.bincount(rng.integers(0, n_races, n_races), minlength=n_races) for _ in range(N_BOOTSTRAP)]

    def one(b: int):
        model = RaceModel(has_quali).fit(history, target_year, draws[b], seed=RANDOM_STATE + b)
        return plackett_luce(model.scores(race))

    wins, podiums = zip(*Parallel(n_jobs=n_jobs)(delayed(one)(b) for b in range(N_BOOTSTRAP)))
    return np.vstack(wins), np.vstack(podiums)


def predict_race(history_rows: pd.DataFrame, upcoming_rows: pd.DataFrame,
                 has_quali: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predictions sorted by win probability, and importance of the features."""
    if len(history_rows[["year", "round"]].drop_duplicates()) < MIN_TRAINING_RACES:
        raise ValueError(f"At least {MIN_TRAINING_RACES} past races are needed: load more seasons.")
    full = add_features(pd.concat([history_rows, upcoming_rows], ignore_index=True), has_quali)
    race_id = int(upcoming_rows["year"].iloc[0] * 100 + upcoming_rows["round"].iloc[0])
    history = full[full["race_id"] < race_id].reset_index(drop=True)
    race = full[full["race_id"] == race_id].reset_index(drop=True)

    wins, podiums = bagged_probabilities(history, race, has_quali, n_jobs=-1)
    for name, p in (("p_win", wins), ("p_podium", podiums)):
        race[name] = p.mean(axis=0)
        race[f"{name}_low"], race[f"{name}_high"] = np.percentile(p, UNCERTAINTY_PERCENTILES, axis=0)
    columns = ["year", "round", "track", "driver", "team", "grid_position",
               "p_win", "p_win_low", "p_win_high", "p_podium", "p_podium_low", "p_podium_high"]
    predictions = race[columns].sort_values("p_win", ascending=False).reset_index(drop=True)
    importance = RaceModel(has_quali).fit(history, int(race["year"].iloc[0])).importance()
    return predictions, importance
