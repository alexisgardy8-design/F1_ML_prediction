from __future__ import annotations

import json
import logging
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import fastf1
from fastf1.ergast import Ergast
from fastf1.exceptions import ErgastError, RateLimitExceededError

from driver_result import DriverResult
from race import Race
from weather import Weather

log = logging.getLogger("f1")

PAGE_SIZE = 100
RATE_LIMIT_WAIT_MIN = 61
MAX_ATTEMPTS = 5
RETRY_DELAY_S = 10
MIN_INTERVAL_S = 1.0  # the API rejects bursts of requests

# Teams that changed name keep the history of the same organisation.
TEAM_LINEAGE = {"alphatauri": "rb", "alfa": "audi", "sauber": "audi"}


class DataError(RuntimeError):
    """The API data is missing or incomplete."""


class DataLoader:
    def __init__(self, cache_dir: Path, wait_on_rate_limit: bool = True, live_timing: bool = False):
        cache_dir.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.configure(cache_dir=str(cache_dir))
        self.cache_dir = cache_dir
        self.wait_on_rate_limit = wait_on_rate_limit
        self.live_timing = live_timing
        self.api = Ergast(result_type="raw", auto_cast=False)
        self._last_call = 0.0
        self._live_timing_checked = False

    def load_completed(self, years: list[int], today: date) -> list[Race]:
        races = []
        for year in sorted(years):
            season = self._load_season(year, today)
            log.info("Season %d: %d races loaded", year, len(season))
            races.extend(season)
        return races

    def load_upcoming(self, year: int, today: date, previous: list[Race]) -> Race | None:
        """Next race of the season, with its qualifying if already published. None if season is over."""
        future = [r for r in self._schedule(year) if r.race_date >= today]
        if not future:
            return None
        race = future[0]
        quali = self._fetch(self.api.get_qualifying_results, "QualifyingResults", season=year, round=race.rnd)
        if quali:
            race.results = [
                _driver_result(q, q, grid=_int(q["position"])) for q in quali[race.rnd]]
        elif previous:
            race.results = [DriverResult(code=r.code, name=r.name, team=r.team, team_id=r.team_id)
                            for r in previous[-1].results]
        else:
            raise DataError("No qualifying and no previous race: the entry list is unknown.")
        return self._add_live_timing(race, with_race=False) if quali else race

    def _load_season(self, year: int, today: date) -> list[Race]:
        races = [r for r in self._schedule(year) if r.race_date < today]
        if not races:
            return []
        finished = year < today.year
        results = self._season_table(self.api.get_race_results, "Results", year, finished)
        quali = self._season_table(self.api.get_qualifying_results, "QualifyingResults", year, finished)
        missing = [r.rnd for r in races if r.rnd not in results or r.rnd not in quali]
        if missing:
            raise DataError(f"Season {year}: results or qualifying missing for rounds {missing}. "
                            "They may not be published yet: try again later.")
        for race in races:
            race_quali = {q["Driver"]["driverId"]: q for q in quali[race.rnd]}
            rows = results[race.rnd]
            race.lap_count = max(int(row["laps"]) for row in rows)
            race.results = [_driver_result(row, race_quali.get(row["Driver"]["driverId"]),
                                           grid=_int(row["grid"])) for row in rows]
        return [self._add_live_timing(r, with_race=True) for r in races]

    def _schedule(self, year: int) -> list[Race]:
        events = self._call(self.api.get_race_schedule, season=year, limit=PAGE_SIZE)
        return [Race(
            year=year,
            rnd=int(ev["round"]),
            circuit_id=ev["Circuit"]["circuitId"],
            country=ev["Circuit"]["Location"]["country"],
            track=ev["Circuit"]["Location"]["locality"],
            gp_name=ev["raceName"],
            race_date=date.fromisoformat(ev["date"]),
            sprint="Sprint" in ev,
        ) for ev in events]

    def _season_table(self, endpoint, key: str, year: int, finished: bool) -> dict[int, list[dict]]:
        """Past seasons no longer change: they are downloaded once and kept on disk."""
        path = self.cache_dir / f"{year}_{key}.json"
        if finished and path.exists():
            rows = json.loads(path.read_text(encoding="utf-8"))
            return {int(rnd): entries for rnd, entries in rows.items()}
        rows = self._fetch(endpoint, key, season=year)
        if finished and rows:
            path.write_text(json.dumps(rows), encoding="utf-8")
        return rows

    def _fetch(self, endpoint, key: str, **query) -> dict[int, list[dict]]:
        """Download every page and group the rows by round (a race can span two pages)."""
        rows: dict[int, list[dict]] = {}
        offset = 0
        while True:
            page = self._call(endpoint, limit=PAGE_SIZE, offset=offset, **query)
            for race in page:
                rows.setdefault(int(race["round"]), []).extend(race[key])
            offset += PAGE_SIZE
            if offset >= page.total_results:
                return rows

    def _call(self, fn, **kwargs):
        attempt = 1
        while True:
            time.sleep(max(0.0, self._last_call + MIN_INTERVAL_S - time.monotonic()))
            self._last_call = time.monotonic()
            try:
                return fn(**kwargs)
            except RateLimitExceededError:
                if not self.wait_on_rate_limit:
                    raise DataError("Hourly API limit reached: run again in one hour "
                                    "(downloaded data is cached).") from None
                log.warning("Hourly API limit reached, resuming in %d min...", RATE_LIMIT_WAIT_MIN)
                time.sleep(RATE_LIMIT_WAIT_MIN * 60)
            except (ErgastError, OSError) as exc:
                if attempt == MAX_ATTEMPTS:
                    raise DataError(f"API unavailable after {MAX_ATTEMPTS} attempts: {exc}") from exc
                delay = RETRY_DELAY_S * 2 ** (attempt - 1)
                log.warning("API error (%s), new attempt in %d s", str(exc).splitlines()[-1], delay)
                time.sleep(delay)
                attempt += 1

    def _add_live_timing(self, race: Race, with_race: bool) -> Race:
        """Add weather and speed trap data, which require an F1 account."""
        if not self.live_timing:
            return race
        quali = self._load_session(race, "Q", laps=True)
        speeds = {}
        laps = _loaded(quali, "laps")
        if laps is not None and not laps.empty:
            speeds = laps.groupby("Driver")["SpeedST"].max().dropna().to_dict()
        race.results = [replace(r, quali_top_speed=speeds.get(r.code)) for r in race.results]
        race.qualif_weather = Weather.from_fastf1(_loaded(quali, "weather_data"))
        if with_race:
            session = self._load_session(race, "R", laps=False)
            race.race_weather = Weather.from_fastf1(_loaded(session, "weather_data"))
        if race.qualif_weather.track_temp is None:
            if not self._live_timing_checked:
                raise DataError("No live timing data: check the F1_USERNAME and F1_PASSWORD "
                                "environment variables, or run without --live-timing.")
            log.warning("No live timing data for %s %d", race.gp_name, race.year)
        self._live_timing_checked = True
        return race

    def _load_session(self, race: Race, name: str, laps: bool):
        session = self._call(fastf1.get_session, year=race.year, gp=race.rnd, identifier=name)
        self._call(session.load, laps=laps, telemetry=False, weather=True, messages=False)
        return session


def _loaded(session, name: str):
    try:
        return getattr(session, name)
    except fastf1.exceptions.DataNotLoadedError:
        return None


def _driver_result(row: dict, quali: dict | None, grid: int | None) -> DriverResult:
    driver, team = row["Driver"], row["Constructor"]
    quali = quali or {}
    times = {s: _seconds(quali.get(s)) for s in ("Q1", "Q2", "Q3")}
    return DriverResult(
        code=driver.get("code", driver["driverId"]),
        name=f"{driver['givenName']} {driver['familyName']}",
        team=team["name"],
        team_id=TEAM_LINEAGE.get(team["constructorId"], team["constructorId"]),
        qualifying_position=_int(quali.get("position")),
        grid_position=grid,
        fastest_lap_qualifying=min((t for t in times.values() if t is not None), default=None),
        q1_time=times["Q1"],
        final_position=_int(row.get("positionText")),
        status=row.get("status", ""),
        points=float(row.get("points", 0)),
    )


def _int(text: str | None) -> int | None:
    return int(text) if text is not None and str(text).isdigit() else None


def _seconds(text: str | None) -> float | None:
    if not text:
        return None
    minutes, _, seconds = text.rpartition(":")
    return int(minutes or 0) * 60 + float(seconds)
