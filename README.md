# Railway Intelligence Platform: Train Delay & Passenger Impact
Will the train be late, and will the passenger miss the connection?

## Quick start
    make install && make train && make test && make api

API docs: http://localhost:8000/docs

    curl -X POST localhost:8000/predict -H 'content-type: application/json' -d \
    '{"run_id":"20260330-T05","station":"S06","as_of":"2026-03-30T08:45:00","connection_departure":"2026-03-30T09:45:00"}'

## How it works
- Point-in-time features shared by training and serving, covered by a leakage test.
- LightGBM quantile regression (ETA and 90% interval), classifiers for delays over 5/10/15 min.
- Connection risk interpolated from the quantiles.
- Time-based split; compared with timetable, last-delay and station-mean baselines.

## Data
Current data is synthetic. Planned sources: Darwin Push Port and HSP (via Rail Data Marketplace),
Network Rail Open Data, ORR statistics. Check each licence before publishing any data.

## Roadmap
Real-data adapters, forecast snapshot collector, calibration, MLflow, drift monitoring, dashboard.

See [limitations](docs/assumptions-and-limitations.md).
