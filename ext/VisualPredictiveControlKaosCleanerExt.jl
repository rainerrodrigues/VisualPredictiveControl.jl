module VisualPredictiveControlKaosCleanerExt

using VisualPredictiveControl
import KaosCleaner
using KaosCleaner: CleanOptions, load_dataset, clean_dataset!

function VisualPredictiveControl.clean_telemetry_log(path::AbstractString; columns=nothing, time_column=nothing,
                                                     epoch_unit=nothing, outliers::Union{Nothing, String}="hampel",
                                                     outlier_window::Integer=7, outlier_threshold=nothing,
                                                     impute::Union{Nothing, String}="interpolate",
                                                     resample::Union{Nothing, String}=nothing,
                                                     resample_method::String="linear")
    tc = time_column === nothing ? nothing : String(time_column)
    epoch = (tc === nothing || epoch_unit === nothing) ? Dict{String, String}() : Dict(tc => String(epoch_unit))
    cols = columns === nothing ? nothing : [String(c) for c in columns]
    plan = outliers === nothing ? nothing : cols === nothing ? outliers : Dict(c => outliers for c in cols)
    fill = impute === nothing ? nothing : cols === nothing ? impute : Dict(c => impute for c in cols)
    opts = CleanOptions(; time_column=tc, epoch, outliers=plan, outlier_window=Int(outlier_window),
                        outlier_threshold=outlier_threshold === nothing ? nothing : Float64(outlier_threshold),
                        impute=fill, resample, resample_method,
                        rename=false, dedupe=false, drop_empty_rows=false)
    return clean_dataset!(load_dataset(path, opts), opts)
end

end
