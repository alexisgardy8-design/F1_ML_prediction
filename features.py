from __future__ import annotations

import numpy as np
import pandas as pd

BACK_OF_GRID = 22
MIN_DEFICIT_STD = 0.05
MIN_RACES_FOR_SLOPE = 3
NUMERIC_COLUMNS = ["y_position", "y_podium", "y_win", "y_dnf", "y_points", "qualifying_position",
                   "grid_position", "pct_pole_gap", "pct_q1_gap", "quali_top_speed",
                   "qualif_track_temp", "qualif_rain", "track_power_index", "track_street",
                   "track_night", "sprint"]


def race_ids(df: pd.DataFrame) -> pd.Series:
    return df["year"] * 100 + df["round"]


def _past_rolling(df: pd.DataFrame, by, col: str, window: int) -> pd.Series:
    return df.groupby(by)[col].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def _past_expanding(df: pd.DataFrame, by, col: str, how: str = "mean") -> pd.Series:
    return df.groupby(by)[col].transform(lambda s: getattr(s.shift(1).expanding(), how)())


def _past_slope(df: pd.DataFrame, by, x: str, y: str) -> pd.Series:
    """Slope of y against x, fitted on the previous races only."""
    valid = df[x].notna() & df[y].notna()
    t = df[by].assign(x=df[x].where(valid), y=df[y].where(valid))
    t["xy"], t["xx"] = t["x"] * t["y"], t["x"] ** 2
    mean = {c: _past_expanding(t, by, c) for c in ("x", "y", "xy", "xx")}
    n = _past_expanding(t, by, "x", "count")
    var = mean["xx"] - mean["x"] ** 2
    slope = (mean["xy"] - mean["x"] * mean["y"]) / var.where(var > 1e-9)
    return slope.where(n >= MIN_RACES_FOR_SLOPE)


def add_features(df: pd.DataFrame, has_quali: bool) -> pd.DataFrame:
    """Add the model features. Each one uses only what is known before the start of the race."""
    df = df.copy()
    df["race_id"] = race_ids(df)
    df = df.sort_values(["race_id", "driver"]).reset_index(drop=True)
    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce").astype(float)

    # The API encodes a pit lane start as grid 0.
    df["grid_position"] = df["grid_position"].replace(0, BACK_OF_GRID).fillna(df["qualifying_position"])
    df["pos_filled"] = df["y_position"].mask(df["y_dnf"] == 1, BACK_OF_GRID)

    df = _add_driver_form(df)
    df = _add_team_form(df)
    df = _add_track_temperature(df, has_quali)
    return _add_car_features(df)


def _add_driver_form(df: pd.DataFrame) -> pd.DataFrame:
    df["drv_pos_last3"] = _past_rolling(df, "driver", "pos_filled", 3)
    df["drv_pos_last5"] = _past_rolling(df, "driver", "pos_filled", 5)
    df["drv_points_last3"] = _past_rolling(df, "driver", "y_points", 3)
    df["drv_podium_rate_last5"] = _past_rolling(df, "driver", "y_podium", 5)
    df["drv_win_rate_last5"] = _past_rolling(df, "driver", "y_win", 5)
    df["drv_dnf_rate_last5"] = _past_rolling(df, "driver", "y_dnf", 5)
    df["drv_grid_last3"] = _past_rolling(df, "driver", "grid_position", 3)
    same_track_era = ["driver", "circuit_id", "era"]
    df["drv_track_avg_pos"] = _past_expanding(df, same_track_era, "pos_filled")
    df["drv_track_races"] = _past_expanding(df, same_track_era, "pos_filled", "count").fillna(0)
    df["season_points_before"] = df.groupby(["driver", "year"])["y_points"].transform(
        lambda s: s.shift(1).fillna(0).cumsum())
    df["season_rank_before"] = df.groupby("race_id")["season_points_before"].rank(
        ascending=False, method="average")
    return df


def _add_team_form(df: pd.DataFrame) -> pd.DataFrame:
    team = (df.groupby(["team_id", "race_id"])
              .agg(team_pts=("y_points", lambda s: s.sum(min_count=1)),
                   team_grid=("grid_position", "mean"))
              .reset_index().sort_values("race_id"))
    team["team_points_last3"] = _past_rolling(team, "team_id", "team_pts", 3)
    team["team_grid_last3"] = _past_rolling(team, "team_id", "team_grid", 3)
    return df.merge(team.drop(columns=["team_pts", "team_grid"]), on=["team_id", "race_id"], how="left")


def _add_track_temperature(df: pd.DataFrame, has_quali: bool) -> pd.DataFrame:
    temps = (df.groupby(["circuit_id", "race_id"])["qualif_track_temp"].first()
               .reset_index().sort_values("race_id"))
    temps["expected_track_temp"] = _past_expanding(temps, "circuit_id", "qualif_track_temp")
    df = df.merge(temps[["race_id", "expected_track_temp"]], on="race_id", how="left")
    # Before qualifying the measured temperature is unknown, so history must not use it either.
    df["race_temp"] = df["expected_track_temp"]
    if has_quali:
        df["race_temp"] = df["qualif_track_temp"].fillna(df["expected_track_temp"])
    return df


def _add_car_features(df: pd.DataFrame) -> pd.DataFrame:
    df["car_basis"] = df["pct_q1_gap"].fillna(df["pct_pole_gap"])
    cars = (df.groupby(["team_id", "year", "era", "race_id", "track_power_class"])
              .agg(team_gap=("car_basis", "min"), team_speed=("quali_top_speed", "max"),
                   qtemp=("qualif_track_temp", "first"), race_temp=("race_temp", "first"),
                   power=("track_power_index", "first"))
              .reset_index().sort_values("race_id"))
    by_race = cars.groupby("race_id")
    cars["car_deficit"] = cars["team_gap"] - by_race["team_gap"].transform("min")
    cars["speed_deficit"] = by_race["team_speed"].transform("max") - cars["team_speed"]

    season = ["team_id", "year"]
    cars["car_deficit_mean"] = _past_expanding(cars, season, "car_deficit")
    std = _past_expanding(cars, season, "car_deficit", "std").clip(lower=MIN_DEFICIT_STD)
    n = _past_expanding(cars, season, "car_deficit", "count")
    cars["car_deficit_tstat"] = cars["car_deficit_mean"] / (std / np.sqrt(n))
    cars["car_deficit_last3"] = _past_rolling(cars, ["team_id", "era"], "car_deficit", 3)

    same_type = ["team_id", "year", "track_power_class"]
    cars["car_deficit_track_type"] = _past_expanding(cars, same_type, "car_deficit")
    cars["car_speed_deficit_mean"] = _past_expanding(cars, season, "speed_deficit")
    cars["car_speed_deficit_track_type"] = _past_expanding(cars, same_type, "speed_deficit")
    cars["car_temp_slope"] = _past_slope(cars, season, "qtemp", "car_deficit")
    cars["car_power_slope"] = _past_slope(cars, season, "power", "car_deficit")
    temp_effect = cars["car_temp_slope"] * (cars["race_temp"] - _past_expanding(cars, season, "qtemp"))
    power_effect = cars["car_power_slope"] * (cars["power"] - _past_expanding(cars, season, "power"))
    cars["car_expected_deficit"] = cars["car_deficit_mean"] + temp_effect.fillna(0) + power_effect.fillna(0)

    new = ["car_deficit_mean", "car_deficit_tstat", "car_deficit_last3", "car_deficit_track_type",
           "car_speed_deficit_mean", "car_speed_deficit_track_type", "car_temp_slope",
           "car_power_slope", "car_expected_deficit"]
    df = df.merge(cars[["team_id", "race_id"] + new], on=["team_id", "race_id"], how="left")

    by_race = df.groupby("race_id")
    df["power_x_speed_deficit"] = df["track_power_index"] * df["car_speed_deficit_mean"]
    df["driver_vs_car"] = df["car_basis"] - by_race["car_basis"].transform("min") - df["car_deficit_mean"]
    best_of_team = df.groupby(["race_id", "team_id"])["pct_pole_gap"].transform("min")
    df["gap_to_teammate"] = df["pct_pole_gap"] - best_of_team
    df["quali_speed_deficit"] = by_race["quali_top_speed"].transform("max") - df["quali_top_speed"]
    return df
