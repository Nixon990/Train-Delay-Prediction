"""Synthetic event generator and loader. Replace generate() with Darwin/HSP adapters."""
from pathlib import Path
import numpy as np
import pandas as pd

PATH = Path("data/synthetic/events.csv")
TIMES = ["scheduled_at", "actual_at"]

def generate(days=90, trains=30, stations=8, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for day in pd.date_range("2026-01-01", periods=days):
        day_effect = rng.gamma(1.5, 1.0)
        for t in range(trains):
            start = day + pd.Timedelta(minutes=360 + 30 * t)
            delay = rng.exponential(day_effect)
            for s in range(stations):
                incident = rng.exponential(8) if rng.random() < 0.04 else 0
                delay = max(0.0, 0.95 * delay + rng.normal(0, 1) + incident)
                sched = start + pd.Timedelta(minutes=12 * s)
                rows.append((f"{day:%Y%m%d}-T{t:02d}", f"S{s+1:02d}", s + 1,
                             sched, sched + pd.Timedelta(seconds=round(delay * 60))))
    return pd.DataFrame(rows, columns=["run_id", "station", "seq", *TIMES])

def load_events(path=PATH):
    return pd.read_csv(path, parse_dates=TIMES)

if __name__ == "__main__":
    PATH.parent.mkdir(parents=True, exist_ok=True)
    generate().to_csv(PATH, index=False)
