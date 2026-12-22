import pandas as pd
from src.data.ingestion import generate
from src.features.delay_features import build_features

def test_future_events_do_not_change_features():
    events = generate(days=5)
    cut = events.actual_at.quantile(0.6)
    queries = events[events.actual_at > cut].head(100).assign(as_of=cut)
    changed = events.copy()
    changed.loc[changed.actual_at > cut, "actual_at"] += pd.Timedelta(minutes=99)
    pd.testing.assert_frame_equal(build_features(events, queries), build_features(changed, queries))
