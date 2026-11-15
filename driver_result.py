
from dataclasses import dataclass
from typing import Optional
 
 
@dataclass
class DriverResult:
    code: str
    name: str
    team: str
    qualifying_position: Optional[int] = None
    grid_position: Optional[int] = None
    fastest_lap_qualifying: Optional[float] = None
    q1_time: Optional[float] = None
    quali_top_speed: Optional[float] = None
    final_position: Optional[int] = None
    status: str = "Finished"
    points: float = 0.0
    stop_count: Optional[int] = None
 
    def dnf(self) -> bool:
        return not (self.status == "Finished" or self.status.startswith("+"))
 