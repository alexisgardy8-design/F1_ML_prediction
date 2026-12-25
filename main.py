from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from archive import save_predictions, score_predictions
from backtest import summarize, walk_forward
from data_loader import DataError, DataLoader
from predictor import predict_race
from race import Race

log = logging.getLogger("f1")

CACHE_DIR = Path("cache_fastf1")
DEFAULT_OUTPUT = Path("f1_data.xlsx")
ARCHIVE = Path("predictions_history.csv")
N_PAST_SEASONS = 5
N_BACKTEST_RACES = 24


def build_dataset(races: list[Race]) -> pd.DataFrame:
    return pd.concat([r.to_ml_rows() for r in races], ignore_index=True)


def build_races_table(races: list[Race]) -> pd.DataFrame:
    return pd.DataFrame([{
        "year": r.year,
        "round": r.rnd,
        "country": r.country,
        "track": r.track,
        "gp_name": r.gp_name,
        "date": r.race_date,
        "lap_count": r.lap_count,
        "sprint": r.sprint,
        "pole": r.pole(),
        "winner": r.winner(),
        "rain": r.race_weather.rain,
    } for r in races])


def split_replay(races: list[Race], year: int, rnd: int) -> tuple[list[Race], Race]:
    """Isolate a past race and keep only the races that took place before it."""
    target = next((r for r in races if (r.year, r.rnd) == (year, rnd)), None)
    if target is None:
        raise ValueError(f"Race {year} round {rnd} not found among the completed races.")
    return [r for r in races if (r.year, r.rnd) < (year, rnd)], target


def parse_grid(items: list[str]) -> dict[str, int]:
    grid = {}
    for item in items:
        code, _, position = item.partition("=")
        if not code or not position.isdigit() or int(position) < 1:
            raise ValueError(f"Invalid grid position '{item}', expected format: VER=15")
        grid[code.upper()] = int(position)
    if len(set(grid.values())) != len(grid):
        raise ValueError("Two drivers cannot share the same grid position.")
    return grid


def apply_grid(rows: pd.DataFrame, overrides: dict[str, int]) -> pd.DataFrame:
    """Set the known grid positions; the other drivers fill the free slots in their current order."""
    unknown = set(overrides) - set(rows["driver"])
    if unknown:
        raise ValueError(f"Unknown drivers: {', '.join(sorted(unknown))}")
    if max(overrides.values(), default=1) > len(rows):
        raise ValueError(f"Grid positions go from 1 to {len(rows)}.")
    rows = rows.copy()
    others = rows[~rows["driver"].isin(overrides)].sort_values("grid_position")["driver"]
    free = [p for p in range(1, len(rows) + 1) if p not in overrides.values()]
    rows["grid_position"] = rows["driver"].map({**overrides, **dict(zip(others, free))})
    return rows


def export_excel(sheets: dict[str, pd.DataFrame], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    log.info("Excel written: %s (sheets: %s)", path, ", ".join(sheets))


def print_predictions(predictions: pd.DataFrame, title: str, importance: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    for label, col, n in (("Favourites to win", "p_win", 3), ("Favourites for the podium", "p_podium", 5)):
        print(f"{label} [spread between models]:")
        for i, r in enumerate(predictions.nlargest(n, col).to_dict("records"), start=1):
            print(f"  {i}. {r['driver']:<4} ({r['team']:<16}) {r[col]:6.1%}"
                  f"   [{r[col + '_low']:.0%} - {r[col + '_high']:.0%}]")
    print("Main corrections to the baseline:")
    for r in importance.head(8).itertuples():
        print(f"  {r.feature:<30} {r.importance:6.1%}")


def print_metrics(metrics: pd.DataFrame) -> None:
    print(f"\nBacktest on the last {metrics['n_races'].iloc[0]} races [95% CI of the difference]:")
    for r in metrics.itertuples():
        print(f"  {r.metric:<14} model {r.model:.3f}   baseline {r.baseline:.3f}"
              f"   difference {r.difference:+.3f} [{r.difference_low:+.3f}, {r.difference_high:+.3f}]")


def parse_args() -> argparse.Namespace:
    this_year = date.today().year
    parser = argparse.ArgumentParser(description="Formula 1 win and podium probabilities")
    parser.add_argument("--years", type=int, nargs="+",
                        default=list(range(this_year - N_PAST_SEASONS, this_year + 1)),
                        help="seasons to load (the last one is the season to predict)")
    parser.add_argument("--race", type=int, nargs=2, metavar=("YEAR", "ROUND"),
                        help="replay a past race, using only the data available before it")
    parser.add_argument("--before-quali", action="store_true", help="ignore qualifying")
    parser.add_argument("--grid", nargs="+", default=[], metavar="CODE=POS",
                        help="known grid positions after penalties, e.g. VER=15 HAM=20")
    parser.add_argument("--backtest", type=int, default=N_BACKTEST_RACES, metavar="N",
                        help="number of recent races used to evaluate the model (0 to skip)")
    parser.add_argument("--live-timing", action="store_true",
                        help="add weather and speed traps (needs F1_USERNAME and F1_PASSWORD)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-wait", action="store_true",
                        help="stop instead of waiting when the hourly API limit is reached")
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    today = date.today()
    grid = parse_grid(args.grid)
    if grid and args.before_quali:
        raise ValueError("--grid and --before-quali cannot be used together.")

    loader = DataLoader(CACHE_DIR, wait_on_rate_limit=not args.no_wait, live_timing=args.live_timing)
    races = loader.load_completed(args.years, today)
    if not races:
        raise DataError("No completed race in the requested seasons.")
    results = build_dataset(races)

    if args.race:
        races, target = split_replay(races, *args.race)
        if not races:
            raise ValueError("No race before the one to replay: load earlier seasons.")
    else:
        target = loader.load_upcoming(max(args.years), today, races)
    dataset = build_dataset(races)
    has_quali = not args.before_quali and (target is None or target.has_qualifying)

    sheets = {"results": dataset, "races": build_races_table(races)}
    if target is None:
        log.warning("No upcoming race in the %d calendar: nothing to predict. "
                    "Use --race YEAR ROUND to replay a past race.", max(args.years))
    else:
        if grid and not has_quali:
            raise ValueError("--grid needs the qualifying results, which are not published yet.")
        log.info("Predicting %s %d (%s qualifying)", target.gp_name, target.year,
                 "after" if has_quali else "before")
        upcoming = apply_grid(target.to_upcoming_rows(), grid) if grid else target.to_upcoming_rows()
        predictions, importance = predict_race(dataset, upcoming, has_quali)
        print_predictions(predictions, f"{target.gp_name} {target.year}", importance)
        sheets.update(predictions=predictions, feature_importance=importance)
        if args.race:
            print(f"Actual winner: {target.winner()}")
        else:
            save_predictions(predictions, has_quali, ARCHIVE)

    if args.backtest > 0:
        by_race = walk_forward(dataset, has_quali, args.backtest)
        metrics = summarize(by_race)
        print_metrics(metrics)
        sheets.update(model_metrics=metrics, backtest=by_race)
    scores = score_predictions(ARCHIVE, results)
    if not scores.empty:
        sheets["track_record"] = scores
    export_excel(sheets, args.output)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(parse_args())
    except (DataError, ValueError) as exc:
        log.error("%s", exc)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
