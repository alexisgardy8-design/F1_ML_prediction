
import argparse
import logging
import time
from datetime import date
from pathlib import Path
 
import fastf1 as ff1
import numpy as np
import pandas as pd
from fastf1.exceptions import RateLimitExceededError
 
from race import Race, event_fields
from driver_result import DriverResult
from predictor import predict_next_race
 
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("f1")
 
CACHE_DIR = Path("cache_fastf1")
DEFAULT_OUTPUT = Path("f1_data.xlsx")
RATE_LIMIT_WAIT_MIN = 61
WAIT_ON_RATE_LIMIT = True
 
 
def with_rate_limit(fn, *args, **kwargs):
    while True:
        try:
            return fn(*args, **kwargs)
        except RateLimitExceededError:
            if not WAIT_ON_RATE_LIMIT:
                log.error("FastF1 limit reached (500 calls/h). Run again in 1 hour: "
                          "everything already downloaded is cached.")
                raise SystemExit(2)
            log.warning("FastF1 limit reached (500 calls/h). Waiting %d min, then resuming "
                        "(already downloaded data is cached)...", RATE_LIMIT_WAIT_MIN)
            time.sleep(RATE_LIMIT_WAIT_MIN * 60)
 
 
def completed_rounds(year: int) -> list[int]:
    schedule = with_rate_limit(ff1.get_event_schedule, year, include_testing=False)
    done = schedule[schedule["EventDate"].dt.date < date.today()]
    return done["RoundNumber"].astype(int).tolist()
 
 
def load_races(years: list[int], rounds: list[int] | None = None) -> list[Race]:
    races = []
    for year in years:
        for rnd in rounds or completed_rounds(year):
            try:
                race = with_rate_limit(Race.load_fastf1, year, rnd)
                races.append(race)
                log.info("OK  %s", race)
            except Exception as exc:
                log.warning("KO  %s R%s : %s", year, rnd, exc)
    return races
 
 
def build_dataset(races: list[Race]) -> pd.DataFrame:
    if not races:
        return pd.DataFrame()
    df = pd.concat([r.to_ml_rows() for r in races], ignore_index=True)
    return df.sort_values(["year", "round"]).reset_index(drop=True)
 
 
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
 
 
def next_event(year: int) -> pd.Series | None:
    schedule = with_rate_limit(ff1.get_event_schedule, year, include_testing=False)
    future = schedule[schedule["EventDate"].dt.date >= date.today()]
    return None if future.empty else future.iloc[0]
 
 
def load_upcoming(year: int, races: list[Race]) -> tuple[pd.DataFrame, bool]:
    ev = next_event(year)
    if ev is None:
        raise SystemExit(f"Season {year} is over: nothing to predict.")
    rnd = int(ev["RoundNumber"])
 
    has_quali = False
    try:
        q = ff1.get_session(year, rnd, "Q")
        with_rate_limit(q.load, laps=True, telemetry=False, weather=True, messages=False)
        has_quali = q.results is not None and not q.results.empty \
            and q.results["Position"].notna().any()
    except Exception as exc:
        log.info("Qualifying for %s not available yet (%s)", ev["EventName"], exc)
 
    if has_quali:
        upcoming = Race.from_qualifying(year, ev, q)
    else:
        last = max(races, key=lambda r: (r.year, r.rnd))
        results = [DriverResult(code=r.code, name=r.name, team=r.team) for r in last.results]
        upcoming = Race(**event_fields(year, ev), results=results)
 
    rows = upcoming.to_ml_rows()
    for col in ("y_position", "y_podium", "y_win", "y_dnf", "y_points"):
        rows[col] = np.nan
    log.info("Race to predict: %s (qualifying %s)", upcoming.gp_name,
             "available" if has_quali else "not available")
    return rows, has_quali
 
 
def export_excel(sheets: dict[str, pd.DataFrame], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    log.info("Excel written: %s (sheets: %s)", path, ", ".join(sheets))
 
 
def print_predictions(top_win: pd.DataFrame, top_podium: pd.DataFrame, gp_name: str,
                      importance: pd.DataFrame) -> None:
    print(f"\n=== {gp_name} ===")
    print("Favourites to win:")
    for i, r in top_win.iterrows():
        print(f"  {i + 1}. {r.driver:<4} ({r.team:<16}) {r.p_win:6.1%}"
              f"   [90% CI {r.p_win_low:.0%} - {r.p_win_high:.0%}]")
    print("Favourites for the podium:")
    for i, r in top_podium.iterrows():
        print(f"  {i + 1}. {r.driver:<4} ({r.team:<16}) {r.p_podium:6.1%}"
              f"   [90% CI {r.p_podium_low:.0%} - {r.p_podium_high:.0%}]")
    print("Most decisive parameters:")
    for _, r in importance.head(8).iterrows():
        print(f"  {r.feature:<30} {r.importance:6.1%}")
 
 
def main() -> None:
    parser = argparse.ArgumentParser(description="F1 extraction + prediction -> Excel")
    this_year = date.today().year
    parser.add_argument("--years", type=int, nargs="+",
                        default=list(range(this_year - 3, this_year + 1)),
                        help="training seasons (the last one = season to predict)")
    parser.add_argument("--rounds", type=int, nargs="+", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-wait", action="store_true",
                        help="stop instead of waiting when the FastF1 rate limit is hit")
    args = parser.parse_args()
 
    global WAIT_ON_RATE_LIMIT
    WAIT_ON_RATE_LIMIT = not args.no_wait
 
    CACHE_DIR.mkdir(exist_ok=True)
    ff1.Cache.enable_cache(str(CACHE_DIR))
 
    races = load_races(args.years, args.rounds)
    if not races:
        log.error("No race loaded, nothing to export.")
        raise SystemExit(1)
 
    dataset = build_dataset(races)
    upcoming, has_quali = load_upcoming(max(args.years), races)
    top_win, top_podium, predictions, metrics, importance = predict_next_race(
        dataset, upcoming, has_quali)
 
    print_predictions(top_win, top_podium, f"{upcoming['track'].iloc[0]} {max(args.years)}", importance)
    export_excel({
        "results": dataset,
        "races": build_races_table(races),
        "predictions": predictions,
        "model_metrics": metrics,
        "feature_importance": importance,
    }, args.output)
 
 
if __name__ == "__main__":
    main()
 