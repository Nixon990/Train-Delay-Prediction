import json
from pathlib import Path
import joblib
import lightgbm as lgb
from src.data.ingestion import load_events
from src.data.validation import validate
from src.features.delay_features import FEATURES, build_features
from src.models.delay.evaluate import classification, regression

def training_set(events):
    origin = events[["run_id", "seq", "actual_at"]].rename(columns={"actual_at": "as_of", "seq": "from_seq"})
    pairs = origin.merge(events, on="run_id")
    pairs = pairs[(pairs.seq > pairs.from_seq) & (pairs.actual_at > pairs.as_of)].reset_index(drop=True)
    x = build_features(events, pairs)
    x["y"] = (pairs.actual_at - pairs.scheduled_at).dt.total_seconds() / 60
    return x

def main():
    data = training_set(validate(load_events()))
    day = data.run_id.str[:8]
    days = sorted(day.unique())
    cut = days[int(0.8 * len(days))]
    train, test = data[day < cut], data[day >= cut]  # split by time, never randomly
    params = dict(n_estimators=150, learning_rate=0.05, num_leaves=31, verbose=-1)
    quantiles = {a: lgb.LGBMRegressor(objective="quantile", alpha=a, **params).fit(train[FEATURES], train.y)
                 for a in (0.05, 0.25, 0.5, 0.75, 0.9, 0.95)}
    classifiers = {t: lgb.LGBMClassifier(**params).fit(train[FEATURES], train.y > t) for t in (5, 10, 15)}
    low, mid, high = (quantiles[a].predict(test[FEATURES]) for a in (0.05, 0.5, 0.95))
    metrics = {
        "model": regression(test.y, mid),
        "baseline_timetable": regression(test.y, 0 * test.y),
        "baseline_last_delay": regression(test.y, test.current_delay),
        "baseline_station_mean": regression(test.y, test.station_hist_delay),
        "interval_90_coverage": float(((test.y >= low) & (test.y <= high)).mean()),
        "over": {t: classification(test.y > t, m.predict_proba(test[FEATURES])[:, 1])
                 for t, m in classifiers.items()},
    }
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump({"quantiles": quantiles, "classifiers": classifiers}, "artifacts/delay.joblib")
    Path("artifacts/metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
