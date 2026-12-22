# Assumptions and limitations
- Data is **synthetic**; metrics say nothing about the real UK network.
- An event is treated as known at `actual_at`. With real feeds, filter on the message receipt time instead.
- Historical actuals (HSP) do not preserve past forecasts: collect Darwin Push Port snapshots to compare with the official forecast.
- Connection risk assumes the connecting train leaves on time.
- Probabilities are not separately calibrated; interval coverage must be checked.
- Cancellations, platform changes and runs crossing midnight are not modelled.
