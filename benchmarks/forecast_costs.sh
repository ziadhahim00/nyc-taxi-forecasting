#!/usr/bin/env bash
# Rolling validation of each selected model in its own process, one after another, with its peak memory.
# Writes one "peak_rss_mb" file per model beside its predictions. Run from the project root.
for model in B0 B1 B2 B3 M1-interactions M2-interactions M3-depth7; do
  benchmarks/peak_memory.sh python -m taxi_forecast validation --models "$model" 2>"/tmp/forecast_$model.err" || exit 1
  grep -o 'peak_rss_mb=.*' "/tmp/forecast_$model.err" | cut -d= -f2 >"data/forecast/validation/$model/peak_rss_mb"
done
