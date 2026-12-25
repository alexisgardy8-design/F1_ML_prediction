from dataclasses import dataclass

FINISHED = "finished"
RETIRED = "retired"
DISQUALIFIED = "disqualified"
NOT_STARTED = "not_started"

NOT_STARTED_STATUSES = {"did not start", "did not qualify", "did not prequalify", "withdrew", "withdrawn"}


def classify_status(status: str) -> str:
    """Map an API status to an outcome. Lapped cars ("Lapped" or "+1 Lap") did finish the race."""
    text = str(status).strip().lower()
    if text in ("finished", "lapped") or text.startswith("+"):
        return FINISHED
    if text in NOT_STARTED_STATUSES:
        return NOT_STARTED
    if text in ("disqualified", "excluded"):
        return DISQUALIFIED
    return RETIRED


@dataclass
class DriverResult:
    code: str
    name: str
    team: str
    team_id: str
    qualifying_position: int | None = None
    grid_position: int | None = None
    fastest_lap_qualifying: float | None = None
    q1_time: float | None = None
    quali_top_speed: float | None = None
    final_position: int | None = None
    status: str = "Finished"
    points: float = 0.0

    @property
    def outcome(self) -> str:
        return classify_status(self.status)
