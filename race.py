
from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Optional
 
import pandas as pd
import fastf1 as ff1
 
from weather import Weather
from driver_result import DriverResult
from track import Track, get_track
 
REGULATION_ERAS = (2014, 2017, 2022, 2026)
 
 
def regulation_era(year: int) -> int:
    return max((e for e in REGULATION_ERAS if e <= year), default=REGULATION_ERAS[0])
 
 
@dataclass
class Race:
    year: int
    rnd: int
    country: str
    track: str
    gp_name: str
    race_date: Optional[date] = None
    lap_count: Optional[int] = None
    sprint: bool = False
 
    qualif_weather: Weather = field(default_factory=Weather)
    race_weather: Weather = field(default_factory=Weather)
 
    safety_car_nb: Optional[int] = None
    red_flag_nb: Optional[int] = None
 
    results: list[DriverResult] = field(default_factory=list)
 
    @property
    def era(self) -> int:
        return regulation_era(self.year)
 
    @property
    def track_info(self) -> Track:
        return get_track(self.track)
 
    def final_ranking(self) -> list[str]:
        classified = [r for r in self.results if r.final_position is not None]
        return [r.code for r in sorted(classified, key=lambda r: r.final_position)]
 
    def qualifying_ranking(self) -> list[str]:
        q = [r for r in self.results if r.qualifying_position is not None]
        return [r.code for r in sorted(q, key=lambda r: r.qualifying_position)]
 
    def winner(self) -> Optional[str]:
        ranking = self.final_ranking()
        return ranking[0] if ranking else None
 
    def pole(self) -> Optional[str]:
        ranking = self.qualifying_ranking()
        return ranking[0] if ranking else None
 
    def to_ml_rows(self) -> pd.DataFrame:
        pole_time = _min([r.fastest_lap_qualifying for r in self.results])
        best_q1 = _min([r.q1_time for r in self.results])
        track = self.track_info
        rows = []
        for r in self.results:
            pole_gap = _diff(r.fastest_lap_qualifying, pole_time)
            q1_gap = _diff(r.q1_time, best_q1)
            rows.append({
                "year": self.year,
                "round": self.rnd,
                "era": self.era,
                "track": self.track,
                "track_power_index": track.power_index,
                "track_power_class": track.power_class,
                "track_street": track.street,
                "track_night": track.night,
                "driver": r.code,
                "team": r.team,
                "qualifying_position": r.qualifying_position,
                "grid_position": r.grid_position,
                "s_pole_gap": pole_gap,
                "pct_pole_gap": pole_gap / pole_time * 100 if pole_gap is not None else None,
                "pct_q1_gap": q1_gap / best_q1 * 100 if q1_gap is not None else None,
                "quali_top_speed": r.quali_top_speed,
                "sprint": self.sprint,
                **{f"qualif_{k}": v for k, v in asdict(self.qualif_weather).items()},
                **{f"race_{k}": v for k, v in asdict(self.race_weather).items()},
                "y_position": r.final_position,
                "y_podium": r.final_position is not None and r.final_position <= 3,
                "y_win": r.final_position == 1,
                "y_dnf": r.dnf(),
                "y_points": r.points,
            })
        return pd.DataFrame(rows)
 
    @classmethod
    def load_fastf1(cls, year: int, gp: str | int) -> "Race":
        qualif = ff1.get_session(year, gp, "Q")
        qualif.load(laps=True, telemetry=False, weather=True, messages=False)
        race = ff1.get_session(year, gp, "R")
        race.load(laps=False, telemetry=False, messages=False)
 
        ev = race.event
        quali = quali_table(qualif)
 
        results = []
        for _, row in race.results.iterrows():
            code = row["Abbreviation"]
            q = quali.get(code, {})
            results.append(DriverResult(
                code=code,
                name=row["FullName"],
                team=row["TeamName"],
                qualifying_position=q.get("position"),
                grid_position=_int(row["GridPosition"]),
                fastest_lap_qualifying=q.get("best"),
                q1_time=q.get("q1"),
                quali_top_speed=q.get("top_speed"),
                final_position=_int(row["Position"]) if _is_classified(row["Status"]) else None,
                status=row["Status"],
                points=float(row["Points"]) if pd.notna(row["Points"]) else 0.0,
            ))
 
        return cls(
            year=year,
            rnd=int(ev["RoundNumber"]),
            country=ev["Country"],
            track=ev["Location"],
            gp_name=ev["EventName"],
            race_date=ev["EventDate"].date(),
            lap_count=_int(_safe_attr(race, "total_laps")),
            sprint="sprint" in str(ev["EventFormat"]).lower(),
            qualif_weather=Weather.load_fastf1_data(qualif.weather_data),
            race_weather=Weather.load_fastf1_data(race.weather_data),
            results=results,
        )
 
    @classmethod
    def from_qualifying(cls, year: int, event: pd.Series, qualif) -> "Race":
        quali = quali_table(qualif)
        results = []
        for _, row in qualif.results.iterrows():
            q = quali.get(row["Abbreviation"], {})
            results.append(DriverResult(
                code=row["Abbreviation"], name=row["FullName"], team=row["TeamName"],
                qualifying_position=q.get("position"), grid_position=q.get("position"),
                fastest_lap_qualifying=q.get("best"), q1_time=q.get("q1"),
                quali_top_speed=q.get("top_speed")))
        return cls(**event_fields(year, event),
                   qualif_weather=Weather.load_fastf1_data(qualif.weather_data),
                   results=results)
 
    def __repr__(self) -> str:
        return (f"Race({self.year} R{self.rnd} {self.gp_name}, "
                f"pole={self.pole()}, winner={self.winner()})")
 
 
def event_fields(year: int, event: pd.Series) -> dict:
    return dict(year=year, rnd=int(event["RoundNumber"]), country=event["Country"],
                track=event["Location"], gp_name=event["EventName"],
                race_date=event["EventDate"].date(),
                sprint="sprint" in str(event["EventFormat"]).lower())
 
 
def quali_table(qualif) -> dict[str, dict]:
    top_speeds = {}
    laps = _safe_attr(qualif, "laps")
    if laps is not None and not laps.empty and "SpeedST" in laps:
        top_speeds = laps.groupby("Driver")["SpeedST"].max().to_dict()
    table = {}
    for _, row in qualif.results.iterrows():
        times = [row[s].total_seconds() for s in ("Q3", "Q2", "Q1") if pd.notna(row[s])]
        code = row["Abbreviation"]
        table[code] = {
            "position": _int(row["Position"]),
            "best": min(times) if times else None,
            "q1": row["Q1"].total_seconds() if pd.notna(row["Q1"]) else None,
            "top_speed": _float(top_speeds.get(code)),
        }
    return table
 
 
def _min(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return min(values) if values else None
 
 
def _diff(a, b) -> Optional[float]:
    return a - b if a is not None and b is not None else None
 
 
def _int(x) -> Optional[int]:
    try:
        return None if x is None or pd.isna(x) else int(x)
    except (TypeError, ValueError):
        return None
 
 
def _float(x) -> Optional[float]:
    try:
        return None if x is None or pd.isna(x) else float(x)
    except (TypeError, ValueError):
        return None
 
 
def _safe_attr(obj, name: str):
    try:
        return getattr(obj, name)
    except Exception:
        return None
 
 
def _is_classified(status: str) -> bool:
    return status == "Finished" or str(status).startswith("+")
 