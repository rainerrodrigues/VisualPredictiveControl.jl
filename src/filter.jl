# Causal (streaming) Hampel-type filter for pre-MPC telemetry hygiene.
#
# A plain causal Hampel filter (sample vs. median of the past window) lags any
# trend: on a manoeuvring vehicle it flags real motion, the median freezes and
# the controller flies on a stale state. This filter instead tests the
# *innovation* e = x − x̂ against a prediction x̂: the model's one-step
# prediction when the caller supplies one (innovation gating, as in a Kalman
# filter), otherwise a least-squares line through the last few *accepted* raw
# samples. Replacement values never feed later predictions, so one false
# alarm cannot snowball. The test is scaled by the MAD of recent innovations,
# and a run of more than `max_consecutive` rejections is accepted as a real
# change, so the filter can never lock up.

"""
    HampelFilter(nchannels; window=25, threshold=4.0, min_scale=0.0, max_consecutive=2, fit_points=3)

Streaming outlier rejection for `nchannels` signals (pixel tracks, IMU,
state estimates). Per channel a sample `x` with prediction `x̂` is rejected when

    |e − median(E)| > threshold · max(1.4826 · MAD(E), min_scale),   e = x − x̂,

where `E` holds the last `window` accepted innovations. Rejected (and
non-finite) samples are replaced by `x̂ + median(E)`. After `max_consecutive`
rejections in a row the next finite sample is accepted regardless. Accepted
samples pass through unchanged, so the filter adds no lag. Use
[`update!`](@ref) per sample.

Set `min_scale` to the sensor noise level (in the signal's units): it keeps
the test from collapsing on very smooth stretches and, with a model
prediction, enables gating from the first sample.

KaosCleaner.jl's Hampel filter is centred (non-causal) and works on whole
datasets, so it is the tool for recorded logs (see
[`clean_telemetry_log`](@ref)); this filter is for the live loop.
"""
mutable struct HampelFilter
    acc::Matrix{Float64}     # nchannels × fit_points: last accepted raw values (col 1 newest)
    tacc::Matrix{Int}        # their sample indices
    nacc::Vector{Int}        # accepted values stored
    raw::Vector{Float64}     # previous raw sample (accepted or not)
    res::Matrix{Float64}     # nchannels × window ring buffers of accepted innovations
    nres::Vector{Int}
    head::Vector{Int}
    streak::Vector{Int}      # consecutive rejections per channel
    n::Int                   # samples seen
    threshold::Float64
    min_scale::Float64
    max_consecutive::Int
    scratch::Vector{Float64}
    rejected::Int
end

function HampelFilter(nchannels::Integer; window::Integer=25, threshold::Real=4.0, min_scale::Real=0.0,
                      max_consecutive::Integer=2, fit_points::Integer=3)
    window ≥ 5 || throw(ArgumentError("window must be ≥ 5"))
    fit_points ≥ 2 || throw(ArgumentError("fit_points must be ≥ 2"))
    threshold > 0 || throw(ArgumentError("threshold must be positive"))
    z() = zeros(Int, nchannels)
    return HampelFilter(zeros(nchannels, fit_points), zeros(Int, nchannels, fit_points), z(), fill(NaN, nchannels),
                        zeros(nchannels, window), z(), z(),
                        z(), 0, threshold, min_scale, max_consecutive, zeros(window), 0)
end

"Forget the history of the filter."
function reset_filter!(f::HampelFilter)
    f.n = 0; f.rejected = 0
    fill!(f.nacc, 0); fill!(f.raw, NaN); fill!(f.nres, 0); fill!(f.head, 0); fill!(f.streak, 0)
    return f
end

# number of stored innovations before rejection starts without a model prediction
const MIN_HISTORY = 10

"""
    update!(filter, x[, x̂]) -> Vector{Float64}

Push sample `x` (one value per channel) and return the cleaned sample. `x̂`
is an optional prediction of `x` (e.g. the dynamics model propagated from the
last cleaned estimate with the applied input); without it a least-squares
line through the last `fit_points` accepted samples is extrapolated. Rejection starts once ten
innovations are stored, or, when a model prediction is given and
`min_scale > 0`, with the first prediction.
"""
function update!(f::HampelFilter, x::AbstractVector{<:Real})
    t = f.n + 1
    pred = [_line_prediction(f, c, t) for c in eachindex(f.nacc)]
    return _update!(f, x, pred, false)
end

# least-squares line through the stored accepted samples of channel c, at time t
function _line_prediction(f::HampelFilter, c::Int, t::Int)
    m = f.nacc[c]
    m == 0 && return 0.0
    m == 1 && return f.acc[c, 1]
    tm = sum(j -> f.tacc[c, j], 1:m) / m
    xm = sum(j -> f.acc[c, j], 1:m) / m
    stt = sum(j -> (f.tacc[c, j] - tm)^2, 1:m)
    stx = sum(j -> (f.tacc[c, j] - tm) * (f.acc[c, j] - xm), 1:m)
    return xm + stx / stt * (t - tm)
end

update!(f::HampelFilter, x::AbstractVector{<:Real}, pred::AbstractVector{<:Real}) = _update!(f, x, pred, true)

function _accept!(f::HampelFilter, c::Int, xc::Float64, t::Int; restart::Bool)
    K = size(f.acc, 2)
    if f.nacc[c] == 0
        f.nacc[c] = 1
    elseif restart
        # restart the fit through the previous raw sample: after a real step both
        # agree (slope ≈ 0); after false alarms on a trend they carry the slope
        f.acc[c, 2] = isfinite(f.raw[c]) ? f.raw[c] : xc; f.tacc[c, 2] = t - 1
        f.nacc[c] = 2
    else
        for j in K:-1:2
            f.acc[c, j] = f.acc[c, j - 1]; f.tacc[c, j] = f.tacc[c, j - 1]
        end
        f.nacc[c] = min(f.nacc[c] + 1, K)
    end
    f.acc[c, 1] = xc; f.tacc[c, 1] = t
    return f
end

function _update!(f::HampelFilter, x::AbstractVector{<:Real}, pred::AbstractVector{<:Real}, model::Bool)
    nc, w = size(f.res)
    length(x) == nc == length(pred) || throw(DimensionMismatch("expected $nc channels"))
    t = f.n + 1
    out = Vector{Float64}(undef, nc)
    for c in 1:nc
        xc = Float64(x[c])
        if f.n == 0 || (!model && f.nacc[c] == 0)
            out[c] = isfinite(xc) ? xc : 0.0
            isfinite(xc) && _accept!(f, c, xc, t; restart=true)
            f.raw[c] = xc
            continue
        end
        p = Float64(pred[c])
        e = xc - p
        nr = f.nres[c]
        med, scale = 0.0, f.min_scale
        if nr ≥ 1
            v = view(f.scratch, 1:nr)
            copyto!(v, view(f.res, c, 1:nr))
            med = median!(v)
            v .= abs.(v .- med)
            scale = max(1.4826 * median!(v), f.min_scale)
        end
        ready = nr ≥ MIN_HISTORY || (model && f.min_scale > 0)
        outlier = !isfinite(xc) ||
                  (ready && f.streak[c] < f.max_consecutive && scale > 0 && abs(e - med) > f.threshold * scale)
        if outlier
            out[c] = p + med
            f.streak[c] += 1
            f.rejected += 1
        else
            out[c] = xc
            # a forced accept after a burst is a level change, not noise: keep it
            # out of the innovation statistics and restart the extrapolation there
            jump = f.streak[c] ≥ f.max_consecutive
            if !jump && (model || f.nacc[c] ≥ 2)
                h = mod1(f.head[c] + 1, w)
                f.res[c, h] = e
                f.head[c] = h
                f.nres[c] = min(nr + 1, w)
            end
            _accept!(f, c, xc, t; restart=jump)
            f.streak[c] = 0
        end
        isfinite(xc) && (f.raw[c] = xc)
    end
    f.n += 1
    return out
end
