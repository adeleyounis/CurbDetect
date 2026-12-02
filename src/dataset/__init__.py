"""
The training-data pipeline: frames -> slices -> manifest -> splits -> (crops, later).  Run from src/:

    python -m dataset build RUN_ID [options]        slice a set of frames into ../outputs/runs/RUN_ID/  (slow, once per run)
    python -m dataset make NAME --runs RUN_ID ...   combine runs into ../outputs/datasets/NAME/ and split them (fast)
    python -m dataset browse NAME                   click through the dataset on a map, with photos and fits

Modules: frames (choose frames), manifest (one row per accepted slice), splits (location-based splits),
report (summaries and plots), browse (the map browser).
"""
