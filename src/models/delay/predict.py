import numpy as np
import pandas as pd
from src.features.delay_features import FEATURES, build_features

def exceed_probability(values, levels, buffer):
    """P(delay > buffer), interpolated from predicted quantiles."""
    cdf = np.interp(buffer, np.sort(values), levels, left=0.025, right=0.975)
    return float(1 - cdf)

def predict(bundle, events, run_id, station, as_of, connection_departure=None, min_transfer_min=5):
    as_of = pd.Timestamp(as_of)
    if not ((events.run_id == run_id) & (events.station == station)).any():
        raise KeyError("unknown run_id/station")
    q = pd.DataFrame({"run_id": [run_id], "station": [station], "as_of": [as_of]})
    q["as_of"] = q.as_of.astype(events.actual_at.dtype)
    x = build_features(events, q)
    if x.stops_ahead.iloc[0] <= 0:
        raise ValueError("train has already reached this station")
    levels = sorted(bundle["quantiles"])
    values = np.sort([bundle["quantiles"][a].predict(x[FEATURES])[0] for a in levels])
    at = dict(zip(levels, values))
    sched = x.scheduled_at.iloc[0]
    eta = lambda m: (sched + pd.Timedelta(minutes=float(m))).isoformat()
    out = {"eta": eta(at[0.5]), "eta_interval_90": [eta(at[0.05]), eta(at[0.95])],
           "delay_min": round(float(at[0.5]), 1),
           "p_delay_over": {str(t): float(m.predict_proba(x[FEATURES])[0, 1])
                            for t, m in bundle["classifiers"].items()},
           "missed_connection_risk": None}
    if connection_departure is not None:
        buffer = (pd.Timestamp(connection_departure) - sched).total_seconds() / 60 - min_transfer_min
        out["missed_connection_risk"] = exceed_probability(values, levels, buffer)
    return out
