
import logging
import unicodedata
from dataclasses import dataclass
from typing import Optional
 
log = logging.getLogger("f1")
 
 
@dataclass(frozen=True)
class Track:
    name: str
    power_index: Optional[int] = None
    street: Optional[bool] = None
    night: Optional[bool] = None
 
    @property
    def power_class(self) -> str:
        if self.power_index is None:
            return "unknown"
        if self.power_index >= 4:
            return "power"
        if self.power_index <= 2:
            return "downforce"
        return "mixed"
 
 
TRACKS = {t.name: t for t in [
    Track("sakhir", 3, False, True),
    Track("jeddah", 4, True, True),
    Track("melbourne", 3, True, False),
    Track("suzuka", 3, False, False),
    Track("shanghai", 3, False, False),
    Track("miami", 3, True, False),
    Track("imola", 3, False, False),
    Track("monaco", 1, True, False),
    Track("montreal", 4, True, False),
    Track("barcelona", 2, False, False),
    Track("madrid", 3, True, False),
    Track("spielberg", 3, False, False),
    Track("silverstone", 3, False, False),
    Track("budapest", 1, False, False),
    Track("spa-francorchamps", 4, False, False),
    Track("zandvoort", 2, False, False),
    Track("monza", 5, False, False),
    Track("baku", 5, True, False),
    Track("marina bay", 1, True, True),
    Track("austin", 3, False, False),
    Track("mexico city", 4, False, False),
    Track("sao paulo", 3, False, False),
    Track("las vegas", 5, True, True),
    Track("lusail", 3, False, True),
    Track("yas island", 3, False, True),
]}
 
ALIASES = {
    "singapore": "marina bay",
    "yas marina": "yas island",
    "abu dhabi": "yas island",
    "spa": "spa-francorchamps",
    "miami gardens": "miami",
    "montmelo": "barcelona",
    "catalunya": "barcelona",
    "interlagos": "sao paulo",
    "austin, texas": "austin",
}
 
_warned: set[str] = set()
 
 
def normalize(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return text.strip().lower()
 
 
def get_track(location: str) -> Track:
    key = normalize(location)
    key = ALIASES.get(key, key)
    track = TRACKS.get(key)
    if track is None:
        if key not in _warned:
            log.warning("Unknown track '%s': add it to TRACKS in track.py", location)
            _warned.add(key)
        return Track(key)
    return track
 