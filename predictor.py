from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from xgboost import XGBClassifier, XGBRanker

from track import get_track

log = logging.getLogger("f1")

N_TEST_RACES = 10
N_VAL_RACES = 10
MAX_GRID = 22
RANDOM_STATE = 42
SAME_SEASON_WEIGHT = 3.0
PAST_SEASON_DECAY = 0.5
N_BOOTSTRAP = 50
N_SIMULATIONS = 20_000
CI_PERCENTILES = (5, 95)
MIN_DEFICIT_STD = 0.05
MIN_RACES_FOR_SLOPE = 3
POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
TEMPERATURE_GRID = np.geomspace(1e-3, 1e3, 121)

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

MONOTONE = {
    "car_deficit_mean": -1, "car_deficit_last3": -1, "car_deficit_tstat": -1,
    "car_deficit_track_type": -1, "car_expected_deficit": -1,
    "car_speed_deficit_mean": -1, "car_speed_deficit_track_type": -1, "power_x_speed_deficit": -1,
    "qualifying_position": -1, "grid_position": -1, "pct_pole_gap": -1,
    "driver_vs_car": -1, "gap_to_teammate": -1, "quali_speed_deficit": -1,
}

BASE_PARAMS = dict(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=3,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    gamma=0.5,
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
RANKER_PARAMS = dict(objective="rank:pairwise", eval_metric="ndcg@3", early_stopping_rounds=50)
CLASSIFIER_PARAMS = dict(objective="binary:logistic", eval_metric="logloss", early_stopping_rounds=50)


def _past_rolling(df: pd.DataFrame, by, col: str, window: int) -> pd.Series:
    return df.groupby(by)[col].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def _past_expanding(df: pd.DataFrame, by, col: str, how: str = "mean") -> pd.Series:
    return df.groupby(by)[col].transform(lambda s: getattr(s.shift(1).expanding(), how)())


def _past_slope(df: pd.DataFrame, by, x: str, y: str) -> pd.Series:
    def slope(g: pd.DataFrame) -> pd.Series:
        valid = g[x].notna() & g[y].notna()
        xs, ys = g[x].where(valid), g[y].where(valid)
        n = valid.astype(float).shift(1).expanding().sum()
        mx = xs.shift(1).expanding().mean()
        my = ys.shift(1).expanding().mean()
        mxy = (xs * ys).shift(1).expanding().mean()
        mxx = (xs * xs).shift(1).expanding().mean()
        var = mxx - mx ** 2
        out = (mxy - mx * my) / var.where(var > 1e-9)
        return out.where(n >= MIN_RACES_FOR_SLOPE)
    return df.groupby(by, group_keys=False)[[x, y]].apply(slope).reindex(df.index)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["race_id"] = df["year"] * 100 + df["round"]
    df["track_key"] = df["track"].map(lambda t: get_track(t).name)
    df = df.sort_values(["race_id", "driver"]).reset_index(drop=True)
    for c in ("y_position", "y_points", "qualifying_position", "grid_position", "pct_pole_gap",
              "pct_q1_gap", "quali_top_speed", "qualif_track_temp", "track_power_index"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["grid_position"] = df["grid_position"].replace(0, MAX_GRID)
    df["grid_position"] = df["grid_position"].fillna(df["qualifying_position"])
    is_future = df["y_position"].isna() & df["y_dnf"].isna()
    df["pos_filled"] = df["y_position"].where(~df["y_dnf"].fillna(False).astype(bool), MAX_GRID)
    df.loc[is_future, "pos_filled"] = np.nan
    for c in ("y_win", "y_podium", "y_dnf"):
        df[c + "_f"] = df[c].astype(float)

    df["drv_pos_last3"] = _past_rolling(df, "driver", "pos_filled", 3)
    df["drv_pos_last5"] = _past_rolling(df, "driver", "pos_filled", 5)
    df["drv_points_last3"] = _past_rolling(df, "driver", "y_points", 3)
    df["drv_podium_rate_last5"] = _past_rolling(df, "driver", "y_podium_f", 5)
    df["drv_win_rate_last5"] = _past_rolling(df, "driver", "y_win_f", 5)
    df["drv_dnf_rate_last5"] = _past_rolling(df, "driver", "y_dnf_f", 5)
    df["drv_grid_last3"] = _past_rolling(df, "driver", "grid_position", 3)

    same_track_era = ["driver", "track_key", "era"]
    df["drv_track_avg_pos"] = _past_expanding(df, same_track_era, "pos_filled")
    df["drv_track_races"] = df.groupby(same_track_era)["pos_filled"].transform(
        lambda s: s.shift(1).notna().cumsum())

    team = (df.groupby(["team", "race_id"])
              .agg(team_pts=("y_points", "sum"), team_grid=("grid_position", "mean"))
              .reset_index().sort_values("race_id"))
    team.loc[team["race_id"].isin(df.loc[is_future, "race_id"]), "team_pts"] = np.nan
    team["team_points_last3"] = _past_rolling(team, "team", "team_pts", 3)
    team["team_grid_last3"] = _past_rolling(team, "team", "team_grid", 3)
    df = df.merge(team[["team", "race_id", "team_points_last3", "team_grid_last3"]],
                  on=["team", "race_id"], how="left")

    temps = (df.groupby(["track_key", "race_id"])["qualif_track_temp"].first()
               .reset_index().sort_values("race_id"))
    temps["expected_track_temp"] = _past_expanding(temps, "track_key", "qualif_track_temp")
    df = df.merge(temps[["race_id", "expected_track_temp"]], on="race_id", how="left")
    df["race_temp"] = df["qualif_track_temp"].fillna(df["expected_track_temp"])

    df = _add_car_features(df)

    df["season_points_before"] = df.groupby(["driver", "year"])["y_points"].transform(
        lambda s: s.shift(1).fillna(0).cumsum())
    df["season_rank_before"] = df.groupby("race_id")["season_points_before"].rank(
        ascending=False, method="min")

    for c in ("sprint", "qualif_rain", "track_street", "track_night"):
        df[c] = df[c].astype(float)
    df["relevance"] = df["y_position"].map(
        lambda p: POINTS[int(p) - 1] if pd.notna(p) and 1 <= p <= len(POINTS) else 0)
    return df.sort_values(["race_id", "driver"]).reset_index(drop=True)


def _add_car_features(df: pd.DataFrame) -> pd.DataFrame:
    df["car_basis"] = df["pct_q1_gap"].fillna(df["pct_pole_gap"])
    team_q = (df.groupby(["team", "year", "race_id", "track_power_class"], dropna=False)
                .agg(team_gap=("car_basis", "min"), team_speed=("quali_top_speed", "max"),
                     qtemp=("qualif_track_temp", "first"), race_temp=("race_temp", "first"),
                     power=("track_power_index", "first"))
                .reset_index().sort_values("race_id"))
    team_q["car_deficit"] = team_q["team_gap"] - team_q.groupby("race_id")["team_gap"].transform("min")
    team_q["speed_deficit"] = team_q.groupby("race_id")["team_speed"].transform("max") - team_q["team_speed"]

    season = ["team", "year"]
    team_q["car_deficit_mean"] = _past_expanding(team_q, season, "car_deficit")
    std = _past_expanding(team_q, season, "car_deficit", "std").clip(lower=MIN_DEFICIT_STD)
    n = _past_expanding(team_q, season, "car_deficit", "count")
    team_q["car_deficit_tstat"] = team_q["car_deficit_mean"] / (std / np.sqrt(n))
    team_q["car_deficit_last3"] = _past_rolling(team_q, "team", "car_deficit", 3)

    same_type = ["team", "year", "track_power_class"]
    team_q["car_deficit_track_type"] = _past_expanding(team_q, same_type, "car_deficit")
    team_q["car_speed_deficit_mean"] = _past_expanding(team_q, season, "speed_deficit")
    team_q["car_speed_deficit_track_type"] = _past_expanding(team_q, same_type, "speed_deficit")
    team_q["car_temp_slope"] = _past_slope(team_q, season, "qtemp", "car_deficit")
    team_q["car_power_slope"] = _past_slope(team_q, season, "power", "car_deficit")
    mean_temp = _past_expanding(team_q, season, "qtemp")
    mean_power = _past_expanding(team_q, season, "power")
    temp_effect = (team_q["car_temp_slope"] * (team_q["race_temp"] - mean_temp)).fillna(0)
    power_effect = (team_q["car_power_slope"] * (team_q["power"] - mean_power)).fillna(0)
    team_q["car_expected_deficit"] = team_q["car_deficit_mean"] + temp_effect + power_effect

    cols = ["car_deficit_mean", "car_deficit_tstat", "car_deficit_last3", "car_deficit_track_type",
            "car_speed_deficit_mean", "car_speed_deficit_track_type", "car_temp_slope",
            "car_power_slope", "car_expected_deficit"]
    df = df.merge(team_q[["team", "race_id"] + cols], on=["team", "race_id"], how="left")

    df["power_x_speed_deficit"] = df["track_power_index"] * df["car_speed_deficit_mean"]
    best_basis = df.groupby("race_id")["car_basis"].transform("min")
    df["driver_vs_car"] = (df["car_basis"] - best_basis) - df["car_deficit_mean"]
    df["gap_to_teammate"] = df["pct_pole_gap"] - df.groupby(["race_id", "team"])["pct_pole_gap"].transform("min")
    df["quali_speed_deficit"] = df.groupby("race_id")["quali_top_speed"].transform("max") - df["quali_top_speed"]
    return df


def season_weights(years, target_year: int) -> np.ndarray:
    gap = target_year - np.asarray(years)
    return np.where(gap == 0, SAME_SEASON_WEIGHT, PAST_SEASON_DECAY ** np.clip(gap - 1, 0, None))


def _params(features: list[str], extra: dict, **overrides) -> dict:
    params = {**BASE_PARAMS, **extra, **overrides}
    params["monotone_constraints"] = {f: c for f, c in MONOTONE.items() if f in features}
    return params


def _group_weights(df: pd.DataFrame, qid: np.ndarray, target_year: int) -> np.ndarray:
    first = pd.Series(df["year"].to_numpy()).groupby(qid, sort=False).first()
    return season_weights(first.to_numpy(), target_year)


def fit_ranker(df: pd.DataFrame, features: list[str], target_year: int,
               val: pd.DataFrame | None = None, qid: np.ndarray | None = None, **overrides) -> XGBRanker:
    qid = df["race_id"].to_numpy() if qid is None else qid
    extra = RANKER_PARAMS if val is not None else {k: v for k, v in RANKER_PARAMS.items()
                                                   if k != "early_stopping_rounds"}
    model = XGBRanker(**_params(features, extra, **overrides))
    kwargs = {}
    if val is not None:
        vqid = val["race_id"].to_numpy()
        kwargs = dict(eval_set=[(val[features], val["relevance"])], eval_qid=[vqid],
                      sample_weight_eval_set=[_group_weights(val, vqid, target_year)])
    model.fit(df[features], df["relevance"], qid=qid,
              sample_weight=_group_weights(df, qid, target_year), verbose=False, **kwargs)
    return model


def plackett_luce(scores: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    z = scores / temperature
    w = np.exp(z - z.max())
    total = w.sum()
    p1 = w / total
    rest1 = total - w
    a = np.divide(p1, rest1, out=np.zeros_like(p1), where=rest1 > 1e-12)
    p2 = w * (a.sum() - a)
    rest2 = total - w[:, None] - w[None, :]
    valid = (rest2 > 1e-12) & ~np.eye(len(w), dtype=bool) & (rest1[:, None] > 1e-12)
    c = np.zeros_like(rest2)
    safe_rest1 = np.where(rest1 > 1e-12, rest1, 1.0)
    c[valid] = (np.outer(p1, w) / safe_rest1[:, None])[valid] / rest2[valid]
    p3 = w * (c.sum() - c.sum(axis=0) - c.sum(axis=1))
    return p1, np.clip(p1 + p2 + p3, 0.0, 1.0)


def _top3_log_likelihood(scores: np.ndarray, positions: np.ndarray, temperature: float) -> float:
    z = scores / temperature
    available = np.ones(len(z), dtype=bool)
    ll = 0.0
    for pos in (1, 2, 3):
        idx = np.where(positions == pos)[0]
        if len(idx) != 1:
            return ll
        zs = z[available]
        ll += z[idx[0]] - (zs.max() + np.log(np.exp(zs - zs.max()).sum()))
        available[idx[0]] = False
    return ll


def calibrate_temperature(df: pd.DataFrame, scores: np.ndarray) -> float:
    races = [(g.index.to_numpy(), g["y_position"].to_numpy()) for _, g in df.groupby("race_id")]
    pos_in_df = {ix: i for i, ix in enumerate(df.index)}
    best_t, best_ll = 1.0, -np.inf
    for t in TEMPERATURE_GRID:
        ll = sum(_top3_log_likelihood(scores[[pos_in_df[i] for i in idx]], pos, t) for idx, pos in races)
        if ll > best_ll:
            best_t, best_ll = t, ll
    return float(best_t)


def race_probabilities(df: pd.DataFrame, scores: np.ndarray, temperature: float) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index, columns=["p_win", "p_podium"], dtype=float)
    scores = pd.Series(scores, index=df.index)
    for _, race in df.groupby("race_id"):
        p_win, p_podium = plackett_luce(scores.loc[race.index].to_numpy(), temperature)
        out.loc[race.index, "p_win"] = p_win
        out.loc[race.index, "p_podium"] = p_podium
    return out


def simulate_races(p_matrix: np.ndarray, n_sims: int, rng: np.random.Generator):
    p_matrix = np.atleast_2d(p_matrix)
    n_drivers = p_matrix.shape[1]
    log_p = np.log(np.clip(p_matrix[np.arange(n_sims) % p_matrix.shape[0]], 1e-12, None))
    order = np.argsort(-(log_p + rng.gumbel(size=log_p.shape)), axis=1)
    win_freq = np.bincount(order[:, 0], minlength=n_drivers) / n_sims
    podium_freq = np.bincount(order[:, :3].ravel(), minlength=n_drivers) / n_sims
    return win_freq, podium_freq


def temporal_split(df: pd.DataFrame):
    races = np.sort(df["race_id"].unique())
    if len(races) < N_TEST_RACES + N_VAL_RACES + 10:
        raise ValueError(f"Not enough races ({len(races)}): load more seasons.")
    test_r = races[-N_TEST_RACES:]
    val_r = races[-(N_TEST_RACES + N_VAL_RACES):-N_TEST_RACES]
    return (df[~df["race_id"].isin(np.concatenate([val_r, test_r]))],
            df[df["race_id"].isin(val_r)],
            df[df["race_id"].isin(test_r)])


def _race_hit_rate(df: pd.DataFrame, score_col: str, target: str, k: int) -> float:
    hits = []
    for _, race in df.groupby("race_id"):
        n_true = race[target].sum()
        if n_true:
            hits.append(race.nlargest(k, score_col)[target].sum() / min(k, n_true))
    return float(np.mean(hits))


def _prob_metrics(prefix: str, y: pd.Series, p: pd.Series) -> dict:
    p = p.clip(1e-6, 1 - 1e-6)
    return {
        f"{prefix}_log_loss": log_loss(y, p, labels=[0, 1]),
        f"{prefix}_brier": brier_score_loss(y, p),
        f"{prefix}_auc": roc_auc_score(y, p) if y.nunique() > 1 else np.nan,
    }


def _benchmark_podium_classifier(train, val, test, features, target_year) -> dict:
    model = XGBClassifier(**_params(features, CLASSIFIER_PARAMS))
    model.fit(train[features], train["y_podium"].astype(int),
              sample_weight=season_weights(train["year"], target_year),
              eval_set=[(val[features], val["y_podium"].astype(int))],
              sample_weight_eval_set=[season_weights(val["year"], target_year)], verbose=False)
    p = pd.Series(model.predict_proba(test[features])[:, 1], index=test.index)
    p = p * 3 / p.groupby(test["race_id"]).transform("sum")
    metrics = _prob_metrics("benchmark_podium_clf", test["y_podium"].astype(int), p.clip(upper=1))
    metrics["benchmark_podium_clf_top3_hit"] = _race_hit_rate(test.assign(_p=p), "_p", "y_podium", 3)
    return metrics


def train_and_evaluate(df: pd.DataFrame, features: list[str], has_quali: bool, target_year: int):
    train, val, test = temporal_split(df)
    model = fit_ranker(train, features, target_year, val=val)
    best_n = (model.best_iteration or 0) + 1

    temperature = calibrate_temperature(val, model.predict(val[features]))
    probs = race_probabilities(test, model.predict(test[features]), temperature)
    baseline = -(test["grid_position"] if has_quali else test["season_rank_before"])
    test = test.assign(_p_win=probs["p_win"], _p_podium=probs["p_podium"], _baseline=baseline)

    metrics = {
        "n_trees": best_n,
        "temperature": temperature,
        **_prob_metrics("win", test["y_win"].astype(int), test["_p_win"]),
        **_prob_metrics("podium", test["y_podium"].astype(int), test["_p_podium"]),
        "top1_hit_model": _race_hit_rate(test, "_p_win", "y_win", 1),
        "top1_hit_baseline": _race_hit_rate(test, "_baseline", "y_win", 1),
        "top3_hit_model": _race_hit_rate(test, "_p_podium", "y_podium", 3),
        "top3_hit_baseline": _race_hit_rate(test, "_baseline", "y_podium", 3),
        **_benchmark_podium_classifier(train, val, test, features, target_year),
    }
    log.info("Test (%d races): %s", N_TEST_RACES,
             ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()))

    final = fit_ranker(df, features, target_year, n_estimators=best_n)
    importance = pd.Series(final.feature_importances_, index=features).sort_values(ascending=False)
    return final, temperature, best_n, metrics, importance


def bootstrap_probabilities(hist: pd.DataFrame, nxt: pd.DataFrame, features: list[str],
                            n_trees: int, temperature: float, target_year: int):
    rng = np.random.default_rng(RANDOM_STATE)
    groups = hist.groupby("race_id").indices
    race_ids = np.array(list(groups))
    wins, podiums = [], []
    for b in range(N_BOOTSTRAP):
        sample = rng.choice(race_ids, size=len(race_ids), replace=True)
        boot = hist.iloc[np.concatenate([groups[r] for r in sample])]
        qid = np.repeat(np.arange(len(sample)), [len(groups[r]) for r in sample])
        model = fit_ranker(boot, features, target_year, qid=qid,
                           n_estimators=n_trees, random_state=RANDOM_STATE + b)
        p_win, p_podium = plackett_luce(model.predict(nxt[features]), temperature)
        wins.append(p_win)
        podiums.append(p_podium)
    return np.vstack(wins), np.vstack(podiums)


def predict_next_race(history: pd.DataFrame, upcoming: pd.DataFrame, has_quali: bool):
    features = FORM_FEATURES + (QUALI_FEATURES if has_quali else [])
    log.info("Mode: %s qualifying (%d features)", "after" if has_quali else "before", len(features))

    full = add_features(pd.concat([history, upcoming], ignore_index=True))
    target_year = int(upcoming["year"].iloc[0])
    next_id = int(target_year * 100 + upcoming["round"].iloc[0])
    full[features] = full[features].astype(float)
    hist = full[full["race_id"] != next_id].reset_index(drop=True)
    nxt = full[full["race_id"] == next_id].reset_index(drop=True)

    model, temperature, n_trees, metrics, importance = train_and_evaluate(
        hist, features, has_quali, target_year)
    nxt["p_win_model"], nxt["p_podium_model"] = plackett_luce(model.predict(nxt[features]), temperature)

    log.info("Training %d bootstrap models and simulating %d races...", N_BOOTSTRAP, N_SIMULATIONS)
    boot_win, boot_podium = bootstrap_probabilities(hist, nxt, features, n_trees, temperature, target_year)
    nxt["p_win"], nxt["p_podium"] = simulate_races(boot_win, N_SIMULATIONS,
                                                   np.random.default_rng(RANDOM_STATE))
    nxt["p_win_low"], nxt["p_win_high"] = np.percentile(boot_win, CI_PERCENTILES, axis=0)
    nxt["p_podium_low"], nxt["p_podium_high"] = np.percentile(boot_podium, CI_PERCENTILES, axis=0)

    top_win = nxt.nlargest(3, "p_win")[["driver", "team", "p_win", "p_win_low", "p_win_high"]] \
        .reset_index(drop=True)
    top_podium = nxt.nlargest(5, "p_podium")[["driver", "team", "p_podium", "p_podium_low",
                                              "p_podium_high"]].reset_index(drop=True)
    predictions = nxt[["year", "round", "track", "driver", "team", "p_win", "p_win_low", "p_win_high",
                       "p_podium", "p_podium_low", "p_podium_high", "p_win_model", "p_podium_model"]] \
        .sort_values("p_win", ascending=False).reset_index(drop=True)
    predictions["n_simulations"] = N_SIMULATIONS
    importance_df = importance.rename("importance").rename_axis("feature").reset_index()
    return top_win, top_podium, predictions, pd.DataFrame([metrics]), importance_df