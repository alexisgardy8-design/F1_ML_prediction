from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backtest import METRICS, race_metrics

KEY = ["year", "round", "after_qualifying"]


def save_predictions(predictions: pd.DataFrame, after_qualifying: bool, path: Path) -> None:
    """Append the predictions of a future race, so that they can be scored once it is over."""
    rows = predictions.assign(after_qualifying=after_qualifying,
                              predicted_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)


def score_predictions(path: Path, results: pd.DataFrame) -> pd.DataFrame:
    """Metrics of the latest archived prediction of each race that has now been run."""
    columns = KEY + METRICS
    if not path.exists():
        return pd.DataFrame(columns=columns)
    archive = pd.read_csv(path)
    archive = archive[archive["predicted_at"] == archive.groupby(KEY)["predicted_at"].transform("max")]
    archive = archive.drop_duplicates(KEY + ["driver"], keep="last")
    merged = archive.merge(results[["year", "round", "driver", "y_position"]], on=["year", "round", "driver"])
    scores = [{**dict(zip(KEY, key)),
               **race_metrics(*(g[c].to_numpy(dtype=float) for c in ("p_win", "p_podium", "y_position")))}
              for key, g in merged.groupby(KEY)]
    return pd.DataFrame(scores, columns=columns)
