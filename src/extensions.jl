# Functions implemented in package extensions.

"""
    trajectory_scene(prob, X; plan=nothing, frustum_every=10, frustum_depth=1.0) -> SpatialRender.Scene

Build a SpatialRender scene of a flight: the executed trajectory `X` (vector
of states), an optional predicted `plan` (vector of states), the target and
goal, and the camera frustum every `frustum_every` states. Show it with
`SpatialRender.open_viewer(scene)` or render it with
`SpatialRender.render_offscreen`.

Requires `using SpatialRender`.
"""
function trajectory_scene end

"""
    clean_telemetry_log(path; columns=nothing, time_column=nothing, epoch_unit=nothing,
                        outliers="hampel", outlier_window=7, outlier_threshold=nothing,
                        impute="interpolate", resample=nothing, resample_method="linear") -> DataFrame

Clean a recorded flight log (pixel tracks, IMU, state estimates; CSV, TSV,
Parquet, JSON, Excel) with KaosCleaner.jl before offline tuning or replay.
Outliers are flagged per column (`"hampel"`, `"mad"`, `"iqr"`, `"zscore"`)
and filled by `impute`; `resample` (e.g. `"10ms"`) puts the log on a uniform
grid using `time_column`.

KaosCleaner's Hampel filter is centred (non-causal); for the live loop use
[`HampelFilter`](@ref). Requires `using KaosCleaner`.
"""
function clean_telemetry_log end
