"""Point-in-time features: one code path for training and serving."""
import pandas as pd

FEATURES = ["current_delay", "delay_change", "horizon_min", "stops_ahead", "hour",
            "dow", "seq", "station_hist_delay", "network_delay_60m"]

def build_features(events, queries):
    """queries: run_id, station, as_of. Only events with actual_at <= as_of are used."""
    ev = events.sort_values(["actual_at", "run_id", "seq"]).reset_index(drop=True)
    ev["delay"] = (ev.actual_at - ev.scheduled_at).dt.total_seconds() / 60
    ev["delay_change"] = ev.groupby("run_id").delay.diff().fillna(0)
    ev["station_hist_delay"] = ev.groupby("station").delay.transform(lambda s: s.expanding().mean())
    ev["network_delay_60m"] = ev.rolling("60min", on="actual_at").delay.mean()

    q = queries[["run_id", "station", "as_of"]].copy()
    q["row"] = range(len(q))
    q = q.sort_values("as_of")

    def latest(left, cols, by=None):
        out = pd.merge_asof(left, ev[["actual_at", *cols]], left_on="as_of",
                            right_on="actual_at", by=by)
        return out.drop(columns="actual_at")

    q = latest(q, ["run_id", "seq", "delay", "delay_change"], "run_id")
    q = q.rename(columns={"seq": "current_seq", "delay": "current_delay"})
    q = latest(q, ["network_delay_60m"])
    q = latest(q, ["station", "station_hist_delay"], "station")
    # The timetable is published in advance, so it is safe to join.
    q = q.merge(ev[["run_id", "station", "seq", "scheduled_at"]],
                on=["run_id", "station"], how="left")
    q["horizon_min"] = (q.scheduled_at - q.as_of).dt.total_seconds() / 60
    q["stops_ahead"] = q.seq - q.current_seq
    q["hour"] = q.scheduled_at.dt.hour
    q["dow"] = q.scheduled_at.dt.dayofweek
    return q.sort_values("row").reset_index(drop=True)
