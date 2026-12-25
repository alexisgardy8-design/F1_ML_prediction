from dataclasses import asdict, dataclass, field
from datetime import date

import pandas as pd

from driver_result import NOT_STARTED, RETIRED, DriverResult
from track import get_track
from weather import Weather

REGULATION_ERAS = (2014, 2017, 2022, 2026)
OUTCOME_COLUMNS = ["y_position", "y_podium", "y_win", "y_dnf", "y_points"]


def regulation_era(year: int) -> int:
    return max((e for e in REGULATION_ERAS if e <= year), default=REGULATION_ERAS[0])


@dataclass
class Race:
    year: int
    rnd: int
    circuit_id: str
    country: str
    track: str
    gp_name: str
    race_date: date
    lap_count: int | None = None
    sprint: bool = False
    qualif_weather: Weather = field(default_factory=Weather)
    race_weather: Weather = field(default_factory=Weather)
    results: list[DriverResult] = field(default_factory=list)

    @property
    def has_qualifying(self) -> bool:
        return any(r.qualifying_position is not None for r in self.results)

    def winner(self) -> str | None:
        return next((r.code for r in self.results if r.final_position == 1), None)

    def pole(self) -> str | None:
        return next((r.code for r in self.results if r.qualifying_position == 1), None)

    def to_ml_rows(self) -> pd.DataFrame:
        pole_time = _min(r.fastest_lap_qualifying for r in self.results)
        best_q1 = _min(r.q1_time for r in self.results)
        track = get_track(self.circuit_id)
        rows = []
        for r in self.results:
            if r.outcome == NOT_STARTED:
                continue
            rows.append({
                "year": self.year,
                "round": self.rnd,
                "era": regulation_era(self.year),
                "circuit_id": self.circuit_id,
                "track": self.track,
                "track_power_index": track.power_index,
                "track_power_class": track.power_class,
                "track_street": track.street,
                "track_night": track.night,
                "driver": r.code,
                "team": r.team,
                "team_id": r.team_id,
                "qualifying_position": r.qualifying_position,
                "grid_position": r.grid_position,
                "s_pole_gap": _diff(r.fastest_lap_qualifying, pole_time),
                "pct_pole_gap": _pct_gap(r.fastest_lap_qualifying, pole_time),
                "pct_q1_gap": _pct_gap(r.q1_time, best_q1),
                "quali_top_speed": r.quali_top_speed,
                "sprint": self.sprint,
                **{f"qualif_{k}": v for k, v in asdict(self.qualif_weather).items()},
                **{f"race_{k}": v for k, v in asdict(self.race_weather).items()},
                "status": r.status,
                "y_position": r.final_position,
                "y_podium": r.final_position is not None and r.final_position <= 3,
                "y_win": r.final_position == 1,
                "y_dnf": r.outcome == RETIRED,
                "y_points": r.points,
            })
        return pd.DataFrame(rows)

    def to_upcoming_rows(self) -> pd.DataFrame:
        """Same rows with everything that is only known after the race removed."""
        rows = self.to_ml_rows()
        hidden = OUTCOME_COLUMNS + ["status"] + [f"race_{k}" for k in asdict(self.race_weather)]
        rows[hidden] = float("nan")
        return rows

    def __repr__(self) -> str:
        return (f"Race({self.year} R{self.rnd} {self.gp_name}, "
                f"pole={self.pole()}, winner={self.winner()})")


def _min(values) -> float | None:
    return min((v for v in values if v is not None), default=None)


def _diff(a: float | None, b: float | None) -> float | None:
    return a - b if a is not None and b is not None else None


def _pct_gap(value: float | None, best: float | None) -> float | None:
    gap = _diff(value, best)
    return None if gap is None else gap / best * 100
