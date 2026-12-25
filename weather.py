from dataclasses import dataclass

import pandas as pd


@dataclass
class Weather:
    air_temp: float | None = None
    track_temp: float | None = None
    humidity: float | None = None
    pressure: float | None = None
    wind_speed: float | None = None
    wind_direction: float | None = None
    rain: bool | None = None

    @classmethod
    def from_fastf1(cls, weather_df: pd.DataFrame | None) -> "Weather":
        if weather_df is None or weather_df.empty:
            return cls()
        return cls(
            air_temp=float(weather_df["AirTemp"].mean()),
            track_temp=float(weather_df["TrackTemp"].mean()),
            humidity=float(weather_df["Humidity"].mean()),
            pressure=float(weather_df["Pressure"].mean()),
            wind_speed=float(weather_df["WindSpeed"].mean()),
            wind_direction=float(weather_df["WindDirection"].mean()),
            rain=bool(weather_df["Rainfall"].any()),
        )
