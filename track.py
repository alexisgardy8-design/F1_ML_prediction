import logging
from dataclasses import dataclass

log = logging.getLogger("f1")


@dataclass(frozen=True)
class Track:
    circuit_id: str
    power_index: int | None = None
    street: bool | None = None
    night: bool | None = None

    @property
    def power_class(self) -> str:
        if self.power_index is None:
            return "unknown"
        if self.power_index >= 4:
            return "power"
        if self.power_index <= 2:
            return "downforce"
        return "mixed"


# Keyed by the API circuit id, which is stable, unlike city names.
TRACKS = {t.circuit_id: t for t in [
    Track("albert_park", 3, True, False),
    Track("americas", 3, False, False),
    Track("bahrain", 3, False, True),
    Track("baku", 5, True, False),
    Track("catalunya", 2, False, False),
    Track("hungaroring", 1, False, False),
    Track("imola", 3, False, False),
    Track("interlagos", 3, False, False),
    Track("istanbul", 3, False, False),
    Track("jeddah", 4, True, True),
    Track("losail", 3, False, True),
    Track("madring", 3, True, False),
    Track("marina_bay", 1, True, True),
    Track("miami", 3, True, False),
    Track("monaco", 1, True, False),
    Track("monza", 5, False, False),
    Track("portimao", 3, False, False),
    Track("red_bull_ring", 3, False, False),
    Track("ricard", 3, False, False),
    Track("rodriguez", 4, False, False),
    Track("sepang", 4, False, False),
    Track("shanghai", 3, False, False),
    Track("silverstone", 3, False, False),
    Track("sochi", 3, True, False),
    Track("spa", 4, False, False),
    Track("suzuka", 3, False, False),
    Track("vegas", 5, True, True),
    Track("villeneuve", 4, True, False),
    Track("yas_marina", 3, False, True),
    Track("zandvoort", 2, False, False),
]}

_warned: set[str] = set()


def get_track(circuit_id: str) -> Track:
    track = TRACKS.get(circuit_id)
    if track is None:
        if circuit_id not in _warned:
            log.warning("Unknown circuit '%s': add it to TRACKS in track.py", circuit_id)
            _warned.add(circuit_id)
        return Track(circuit_id)
    return track
