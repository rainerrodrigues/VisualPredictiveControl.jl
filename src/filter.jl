# Causal (streaming) Hampel-type filter for pre-MPC telemetry hygiene.
#
# A plain causal Hampel filter (sample vs. median of the past window) lags any
# trend: on a manoeuvring vehicle it flags real motion, the median freezes and
# the controller flies on a stale state. This filter instead tests the
# *innovation* e = x − x̂ against a prediction x̂ — the model's one-step
# prediction when the caller supplies one (innovation gating, as in a Kalman
# filter), otherwise a linear extrapolation of the last two outputs. The test is scaled by the MAD
# of recent innovations, and a run of more than `max_consecutive` rejections
# is accepted as a real change, so the filter can never lock up.

"""
    HampelFilter(nchannels; window=15, threshold=4.0, min_scale=0.0, max_consecutive=2)

Streaming outlier rejection for `nchannels` signals (pixel tracks, IMU,
state estimates). Per channel a sample `x` with prediction `x̂` is rejected when

    |e − median(E)| > threshold · max(1.4826 · MAD(E), min_scale),   e = x − x̂,

where `E` holds the last `window` accepted innovations. Set `min_scale` to
the sensor noise level (in the signal's units): it keeps the test from
collapsing on very smooth stretches and, with a model prediction, enables
gating from the first sample. Rejected (and
non-finite) samples are replaced by `x̂ + median(E)`. After `max_consecutive`
rejections in a row the next finite sample is accepted regardless. Accepted
samples pass through unchanged, so the filter adds no lag. Use
[`update!`](@ref) per sample.

KaosCleaner.jl's Hampel filter is centred (non-causal) and works on whole
datasets, so it is the tool for recorded logs (see
[`clean_telemetry_log`](@ref)); this filter is for the live loop.
"""
mutable struct HampelFilter
    last::Vector{Float64}    # previous output
    last2::Vector{Float64}   # output before that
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

function HampelFilter(nchannels::Integer; window::Integer=15, threshold::Real=4.0, min_scale::Real=0.0,
                      max_consecutive::Integer=2)
    window ≥ 3 || throw(ArgumentError("window must be ≥ 3"))
    threshold > 0 || throw(ArgumentError("threshold must be positive"))
    return HampelFilter(zeros(nchannels), zeros(nchannels), zeros(nchannels, window), zeros(Int, nchannels), zeros(Int, nchannels),
                        zeros(Int, nchannels), 0, threshold, min_scale, max_consecutive, zeros(window), 0)
end

"Forget the history of the filter."
function reset_filter!(f::HampelFilter)
    f.n = 0; f.rejected = 0
    fill!(f.nres, 0); fill!(f.head, 0); fill!(f.streak, 0)
    return f
end

"""
    update!(filter, x[, x̂]) -> Vector{Float64}

Push sample `x` (one value per channel) and return the cleaned sample. `x̂`
is an optional prediction of `x` (e.g. the dynamics model propagated from the
last cleaned estimate with the applied input); without it the last two outputs
are extrapolated linearly. Rejection starts once three innovations are stored — or, when a
model prediction is given and `min_scale > 0`, with the first prediction.
"""
update!(f::HampelFilter, x::AbstractVector{<:Real}) =
    _update!(f, x, f.n ≥ 2 ? 2 .* f.last .- f.last2 : f.last, false)
update!(f::HampelFilter, x::AbstractVector{<:Real}, pred::AbstractVector{<:Real}) = _update!(f, x, pred, true)

function _update!(f::HampelFilter, x::AbstractVector{<:Real}, pred::AbstractVector{<:Real}, model::Bool)
    nc, w = size(f.res)
    length(x) == nc == length(pred) || throw(DimensionMismatch("expected $nc channels"))
    out = Vector{Float64}(undef, nc)
    for c in 1:nc
        xc = Float64(x[c])
        if f.n == 0
            out[c] = isfinite(xc) ? xc : 0.0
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
        outlier = !isfinite(xc) ||
                  ((nr ≥ 3 || (model && f.min_scale > 0)) && f.streak[c] < f.max_consecutive && scale > 0 &&
                   abs(e - med) > f.threshold * scale)
        if outlier
            out[c] = p + med
            f.streak[c] += 1
            f.rejected += 1
        else
            out[c] = xc
            if f.streak[c] ≥ f.max_consecutive
                # forced accept after a burst: a level change, not noise — keep it out
                # of the innovation statistics and restart the extrapolation there
                f.last[c] = xc
            else
                h = mod1(f.head[c] + 1, w)
                f.res[c, h] = e
                f.head[c] = h
                f.nres[c] = min(nr + 1, w)
            end
            f.streak[c] = 0
        end
    end
    copyto!(f.last2, f.last)
    copyto!(f.last, out)
    f.n += 1
    return out
end
