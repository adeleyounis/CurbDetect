"""The slice computation, one stage per module (slice_pipeline.py runs them in order: run_slices).

    config.py      settings: the shared fitting options and their validation
    points.py      which points: load one photo's LiDAR points and project them
    positions.py   where slices go: the depth bands and the candidate anchors in each
    measure.py     measure a band: try its anchors through the fit and validation checks
    slices_io.py   save the .npz and the candidates report
"""