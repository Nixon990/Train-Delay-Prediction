def validate(events):
    required = {"run_id", "station", "seq", "scheduled_at", "actual_at"}
    if missing := required - set(events.columns):
        raise ValueError(f"missing columns: {missing}")
    if events[list(required)].isna().any().any():
        raise ValueError("null values")
    if events.duplicated(["run_id", "station"]).any():
        raise ValueError("duplicate run/station")
    return events
