
from dataclasses import dataclass
from typing import Optional
 
import pandas as pd
 
 
@dataclass
class Weather:
    air_temp: Optional[float] = None
    track_temp: Optional[float] = None
    humidity: Optional[float] = None
    pressure: Optional[float] = None
    wind_speed: Optional[float] = None
    wind_direction: Optional[float] = None
    rain: bool = False
 
    @classmethod
    def load_fastf1_data(cls, weather_df: pd.DataFrame) -> "Weather":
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
 