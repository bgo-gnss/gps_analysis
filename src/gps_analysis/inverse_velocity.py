"""When would an accelerating slope fail? Inverse-velocity forecasting.

In tertiary creep the velocity of a failing mass grows as a power of the
time left, and its inverse falls towards zero at the failure time t_f
(Fukuzono 1985; Voight 1988; the linear case, α = 2):

    1/v(t) = (t_f − t) / A                 a straight line reaching 0 at t_f

so a line through the observed 1/v, extended to zero, forecasts t_f. This
module implements the *prospective* scheme of Leinauer et al. 2023
(Commun. Earth Environ. 4, 253, doi:10.1038/s43247-023-00909-z; Methods),
which fixes the three choices the classical method leaves open: how to
filter, where to start the fit, and how uncertain the forecast is.

**Independent implementation.** It is written from the Methods text of the
paper, not from the authors' R tool (PFTF, doi:10.5281/zenodo.8010361,
GPL/AGPL), and is not a port of it. Where the text leaves a detail open
the choice made here is stated in the function that makes it. A line-by-
line port of the R tool is kept outside this package as a cross-check.
Since 2026-12-13 the onset rule follows the R tool's behaviour (criterion
4 and the m + 1-row run, see :func:`onset_criteria`, :func:`find_onset`),
so onsets match the published validation; the code is still this
module's own.

Derivation chain (one function each; ``t`` equally spaced, step Δ):

    d(t)                       displacement along the motion  project_direction
    d̄_i = mean(d_{i−m+1..i})   trailing mean over m samples    trailing_mean
    v_{k,i} = slope of d̄ over the last n_k samples            trailing_slope
    u_{k,i} = 1 / v_{k,i}      inverse velocity                inverse_velocity
    onset   = start of the first stretch of m samples on which
              four acceleration criteria hold for every k     onset_criteria,
                                                               find_onset
    u_k ≈ a + b·t on [onset, i]  →  t_f,k = −a/b  (b < 0)      failure_time_fit
    t_f,k ← t_f,k − lag_k   (optional, off by default)         filter_lag
    drop t_f,k − t beyond the horizon (2 filter spans)         HORIZON_SPANS
    forecast = mean_k t_f,k; window = [min − r/2, max + r/2],
               r = max − min                                   failure_window

Every quantity at sample i uses samples ≤ i only (no look-ahead), so one
call on a whole series gives, row by row, what a run on the data up to
that row would have given.

What the method cannot do: it forecasts only while 1/v falls steadily. A
step to a new constant velocity has no falling trend; fitted from the
step, the drop of 1/v points at "failure now". :func:`forecast_flags`
marks such rows; it does not rescue them.

Units are the caller's: ``t`` in one time unit [T], displacement in one
length [L], velocities [L/T]. :func:`forecast_series` is the thin layer
for GNSS series (datetime64 epochs, N/E/U); it works in days.

References: Fukuzono 1985, Proc. IVth Int. Conf. Field Workshop on
Landslides, Tokyo, 145–150; Voight 1988, Nature 332, 125–130; Leinauer,
Weber, Cicoira, Beutel & Krautblatter 2023 (above), Methods and
Supplementary Fig. 2 (window sets).
"""

from __future__ import annotations

import dataclasses
from bisect import insort
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

#: flags of :func:`forecast_flags`
FLAG_NO_ONSET = "no_onset"
FLAG_NO_FIT = "no_fit"
FLAG_PAST = "past"
FLAG_RISING = "rising"
FLAG_FEW_WINDOWS = "few_windows"
FLAG_SCATTERED = "scattered"
FLAG_UNCONFIRMED = "unconfirmed"
FLAG_FAR = "far"
FLAG_STALLED = "stalled"
FLAG_EXPIRED = "expired"

#: flags that make a row's number meaningless. ``past`` (the forecast time is
#: reached: the method's normal end state, the paper's forecasts are −1 ± 4 d
#: early) and ``unconfirmed`` (provisional) are states to show, not reasons
#: to hide the number (review 2026-12-13, findings 1 and 6).
BLOCKING_FLAGS = frozenset(
    {
        FLAG_NO_ONSET,
        FLAG_NO_FIT,
        FLAG_FAR,
        FLAG_FEW_WINDOWS,
        FLAG_RISING,
        FLAG_SCATTERED,
        FLAG_STALLED,
        FLAG_EXPIRED,
    }
)

#: a window's forecast further ahead than this many filter spans,
#: (m + max n_k)·Δ, is dropped before the mean (flag ``far`` when all are).
#: Catches a stale or false onset whose windows agree on a failure months
#: away, and the slope ≈ 0 case (review 2026-12-13, finding 2).
HORIZON_SPANS = 2.0


@dataclasses.dataclass(frozen=True)
class WindowSet:
    """Filter lengths for one kind of data.

    Attributes:
        name: Label.
        step: Sample spacing Δ [days].
        smooth: m, trailing-mean length [samples].
        velocity: n_k, regression lengths [samples], at least two.
        note: Where the lengths come from.
    """

    name: str
    step: float
    smooth: int
    velocity: tuple[int, ...]
    note: str = ""

    def __post_init__(self) -> None:
        if self.step <= 0 or self.smooth < 1:
            raise ValueError("step must be > 0 and smooth >= 1")
        if len(self.velocity) < 2 or min(self.velocity) < 2:
            raise ValueError("give at least two velocity windows, each >= 2")


#: window sets per data kind. ``daily`` and ``daily-long`` are the two
#: shorter daily sets of Leinauer et al. 2023, Supplementary Fig. 2a.
#: ``8h`` keeps the daily durations (3 d; 2–10 d) on 8-hour sessions.
#: ``rtk`` is for hourly medians: one day of smoothing (it averages out
#: multipath, which repeats daily) and 1–7 day regressions, the lengths a
#: few-mm coloured noise needs at a few mm/day. ``rtk-fast`` is shorter
#: (6 h; 6–48 h), only meaningful above ~10 mm/day. Both RTK sets are this
#: module's own, NOT the paper's short sets (w_smooth 2/6/10 h, w_v 2–20 h,
#: Suppl. Fig. 2a); at 4–7 mm hourly noise neither gives a usable forecast
#: (review 2026-12-13, finding 7), so no RTK forecast is published.
PRESETS: dict[str, WindowSet] = {
    "daily": WindowSet("daily", 1.0, 3, (2, 4, 6, 8, 10), "paper, shortest daily"),
    "daily-long": WindowSet(
        "daily-long", 1.0, 5, (2, 4, 7, 10, 15), "paper, middle daily"
    ),
    "8h": WindowSet("8h", 1.0 / 3.0, 9, (6, 12, 18, 24, 30), "daily durations"),
    "rtk": WindowSet(
        "rtk", 1.0 / 24.0, 24, (24, 48, 72, 120, 168), "hourly medians, slow"
    ),
    "rtk-fast": WindowSet(
        "rtk-fast", 1.0 / 24.0, 6, (6, 12, 24, 36, 48), "hourly medians, fast"
    ),
}


def direction_vector(azimuth: float, plunge: float | None = None) -> FloatArray:
    """Unit vector e of a direction in N/E/U.

        e = (cos α · cos δ, sin α · cos δ, −sin δ)

    Args:
        azimuth: α, clockwise from north [degrees].
        plunge: δ, below the horizontal [degrees]; None = horizontal (δ = 0
            and the Up component is not used).

    Returns:
        e, shape (3,), dimensionless.
    """
    a = np.radians(azimuth)
    p = 0.0 if plunge is None else np.radians(plunge)
    return np.array([np.cos(a) * np.cos(p), np.sin(a) * np.cos(p), -np.sin(p)])


def project_direction(
    neu: ArrayLike,
    azimuth: float,
    plunge: float | None = None,
    sigma: ArrayLike | None = None,
) -> tuple[FloatArray, FloatArray | None]:
    """Displacement along a fixed direction, d = e · x, and its σ.

        d_i = e_N·N_i + e_E·E_i + e_U·U_i
        σ_d,i = √(e_N²σ_N,i² + e_E²σ_E,i² + e_U²σ_U,i²)

    Args:
        neu: x, shape (N, 3) [L], columns north, east, up.
        azimuth: α of :func:`direction_vector` [degrees].
        plunge: δ of :func:`direction_vector` [degrees] or None.
        sigma: σ_N, σ_E, σ_U, shape (N, 3) [L], or None.

    Returns:
        ``(d, σ_d)``, each shape (N,) [L]; σ_d None without ``sigma``.

    Numerical notes: the components are taken as uncorrelated (the daily
    series carry no N/E/U correlations). With ``plunge=None`` a NaN in Up
    does not spoil d.
    """
    x = np.asarray(neu, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"neu must be (N, 3), got {x.shape}")
    e = direction_vector(azimuth, plunge)
    use = slice(0, 2) if plunge is None else slice(0, 3)
    d = x[:, use] @ e[use]
    if sigma is None:
        return d, None
    s = np.asarray(sigma, dtype=np.float64)
    if s.shape != x.shape:
        raise ValueError("sigma must have the shape of neu")
    return d, np.sqrt((s[:, use] ** 2) @ (e[use] ** 2))


def regular_grid(
    t: ArrayLike, y: ArrayLike, step: float
) -> tuple[FloatArray, FloatArray]:
    """Put samples on an equally spaced grid, gaps as NaN.

        j_i = round((t_i − t_min) / Δ);  g_j = mean of the y_i with j_i = j

    Args:
        t: Epochs, shape (N,) [T], any order; non-finite rows are dropped.
        y: Values, shape (N,) [L].
        step: Δ [T].

    Returns:
        ``(t_grid, y_grid)``, each shape (M,); cells with no sample are NaN.
    """
    tv = np.asarray(t, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(tv) & np.isfinite(yv)
    tv, yv = tv[ok], yv[ok]
    if tv.size == 0:
        return np.empty(0), np.empty(0)
    t0 = float(tv.min())
    cell = np.rint((tv - t0) / step).astype(np.int64)
    m = int(cell.max()) + 1
    total = np.bincount(cell, weights=yv, minlength=m)
    count = np.bincount(cell, minlength=m)
    grid = np.full(m, np.nan)
    grid[count > 0] = total[count > 0] / count[count > 0]
    return np.asarray(t0 + step * np.arange(m), dtype=np.float64), grid


def _window_sums(x: FloatArray, n: int) -> FloatArray:
    """Sum of the last n entries at each index (fewer at the start)."""
    c = np.concatenate(([0.0], np.cumsum(x)))
    lo = np.maximum(np.arange(x.size) + 1 - n, 0)
    return np.asarray(c[1:] - c[lo], dtype=np.float64)


def trailing_mean(y: ArrayLike, n: int, min_count: int | None = None) -> FloatArray:
    """Mean of the last n samples, d̄_i = (1/|S_i|) Σ_{j∈S_i} y_j.

    S_i = the finite samples among i−n+1 … i.

    Args:
        y: Shape (N,) [L]; NaN marks a missing sample.
        n: Window length [samples], ≥ 1.
        min_count: Fewest finite samples in a window; None = half of it,
            ⌈n/2⌉.

    Returns:
        d̄, shape (N,) [L]; NaN before n samples exist and where the window
        holds fewer than ``min_count`` finite samples.

    Reference: Leinauer et al. 2023, Methods, "Data smoothing". The paper
    assumes no gaps; the half-window rule is this module's (a mean of one
    sample repeated over a gap would read as zero velocity).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    v = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(v)
    count = _window_sums(ok.astype(np.float64), n)
    # centre on the first sample: the cumulative sums keep their precision,
    # and a longer series gives the same numbers on its first rows
    centre = float(v[ok][0]) if ok.any() else 0.0
    total = _window_sums(np.where(ok, v - centre, 0.0), n)
    out = np.full(v.shape, np.nan)
    need = (n + 1) // 2 if min_count is None else max(min_count, 1)
    good = count >= need
    good[: n - 1] = False
    out[good] = centre + total[good] / count[good]
    return out


def trailing_slope(
    t: ArrayLike, y: ArrayLike, n: int, min_count: int | None = None
) -> FloatArray:
    """Least-squares slope over the last n samples.

        v_i = (S·Σ t y − Σ t · Σ y) / (S·Σ t² − (Σ t)²),  sums over S_i

    with S_i the finite samples among i−n+1 … i and S their number.

    Args:
        t: Epochs, shape (N,) [T].
        y: Shape (N,) [L]; NaN marks a missing sample.
        n: Window length [samples], ≥ 2.
        min_count: Fewest finite samples in a window; None = half of it,
            max(2, ⌈n/2⌉).

    Returns:
        v, shape (N,) [L/T]; NaN before n samples exist and where fewer
        than ``min_count`` finite samples are in the window.

    Reference: Leinauer et al. 2023, Methods, "Inverse velocity calculation".

    Numerical notes: t and y are counted from their first finite sample
    before the running sums, so the normal-equation differences keep their
    precision at large epochs, and the result at i does not depend on
    samples after i.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    tv = np.asarray(t, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if tv.shape != yv.shape:
        raise ValueError("t and y must have the same shape")
    ok = np.isfinite(tv) & np.isfinite(yv)
    tc = np.where(ok, tv - (tv[ok][0] if ok.any() else 0.0), 0.0)
    yc = np.where(ok, yv - (yv[ok][0] if ok.any() else 0.0), 0.0)
    s = _window_sums(ok.astype(np.float64), n)
    st, sy = _window_sums(tc, n), _window_sums(yc, n)
    stt, sty = _window_sums(tc * tc, n), _window_sums(tc * yc, n)
    det = s * stt - st * st
    out = np.full(tv.shape, np.nan)
    need = max(2, (n + 1) // 2 if min_count is None else min_count)
    good = (s >= need) & (det > 1e-12 * np.maximum(s * stt, 1e-300))
    good[: n - 1] = False
    out[good] = (s[good] * sty[good] - st[good] * sy[good]) / det[good]
    return out


def inverse_velocity(v: ArrayLike) -> FloatArray:
    """u = 1/v; v = 0 gives NaN. A negative v keeps its sign."""
    vv = np.asarray(v, dtype=np.float64)
    out = np.full(vv.shape, np.nan)
    good = np.isfinite(vv) & (vv != 0.0)
    out[good] = 1.0 / vv[good]
    return out


def running_quantile(x: ArrayLike, q: float, *, include_current: bool) -> FloatArray:
    """Quantile of all finite values so far, Q_i = quantile_q{x_j : j ≤ i}.

    Args:
        x: Shape (N,); NaN is left out.
        q: Quantile, 0 … 1.
        include_current: Use j ≤ i; otherwise j < i (the values *before*).

    Returns:
        Q, shape (N,); NaN while no value has been seen.

    Numerical notes: linear interpolation between order statistics (the
    numpy default); a sorted list with insertion, O(N²) worst case.
    """
    v = np.asarray(x, dtype=np.float64)
    out = np.full(v.shape, np.nan)
    seen: list[float] = []

    def value() -> float:
        pos = q * (len(seen) - 1)
        lo = int(np.floor(pos))
        hi = min(lo + 1, len(seen) - 1)
        return seen[lo] + (pos - lo) * (seen[hi] - seen[lo])

    for i, xi in enumerate(v):
        if not include_current and seen:
            out[i] = value()
        if np.isfinite(xi):
            insort(seen, float(xi))
        if include_current and seen:
            out[i] = value()
    return out


def onset_criteria(smooth: ArrayLike, velocity: ArrayLike, m: int) -> BoolArray:
    """The four acceleration criteria at each sample, for one velocity window.

    With w = m samples back, h = m // 2, u = 1/v and M_i the median of the
    positive u up to i:

        1.  (d̄_i − d̄_{i−h}) / h  >  (d̄_{i−h} − d̄_{i−w}) / (w − h)
        2.  u_i < u_{i−w},  v_i > 0 and v_{i−w} > 0
        3.  M_i < M_{i−w}
        4.  u_i < q1_i, q1_i the 1 % quantile of the positive u up to and
            including i, and v_i > 0 (a new record velocity)

    Args:
        smooth: d̄, shape (N,) [L].
        velocity: v of one window, shape (N,) [L/T].
        m: Smoothing length [samples], ≥ 2.

    Returns:
        Shape (N, 4), True where a criterion holds; a comparison with a
        missing value is False.

    Reference: Leinauer et al. 2023, Methods, "Starting point definition"
    and Fig. 2b. Choices where the text is silent: criterion 1 compares
    *rates* so that an odd m does not favour either half (identical to the
    text for even m); criteria 2 and 4 need a positive velocity (a station
    moving backwards over the window is not accelerating towards failure);
    the median of criterion 3 and the quantile of criterion 4 are over
    positive inverse velocities, current value included. Criterion 4 is the
    R tool's reading (``5_qntl.R``, ``6_OOA-detection_auto_2.R``:
    ``iv[z] < q1[z]``), adopted 2026-12-13 after a review found the earlier
    "v above the 99 % quantile of the velocities strictly before" moved the
    onset by days on published cases (Agoyama, Preonzo). With fewer than
    about 100 values it asks for a strict new record.
    """
    if m < 2:
        raise ValueError("m must be >= 2")
    d = np.asarray(smooth, dtype=np.float64)
    v = np.asarray(velocity, dtype=np.float64)
    n = d.size
    out = np.zeros((n, 4), dtype=bool)
    if n <= m:
        return out
    h = m // 2
    i = np.arange(m, n)
    u = inverse_velocity(v)
    positive = np.where(u > 0, u, np.nan)
    median = running_quantile(positive, 0.5, include_current=True)
    q1 = running_quantile(positive, 0.01, include_current=True)
    with np.errstate(invalid="ignore"):
        late = (d[i] - d[i - h]) / h
        early = (d[i - h] - d[i - m]) / (m - h)
        out[i, 0] = late > early
        out[i, 1] = (u[i] < u[i - m]) & (v[i] > 0) & (v[i - m] > 0)
        out[i, 2] = median[i] < median[i - m]
        out[i, 3] = (u[i] < q1[i]) & (v[i] > 0)
    return out


def find_onset(criteria: Sequence[BoolArray], m: int) -> tuple[int, int] | None:
    """The onset of acceleration: the first m + 1 samples in a row on which
    every criterion of every velocity window holds.

    Args:
        criteria: One (N, 4) array per velocity window (:func:`onset_criteria`).
        m: Smoothing length [samples].

    Returns:
        ``(onset, declared)``: the first sample of that stretch and the
        sample at which it is complete (declared = onset + m), or None.

    Reference: Leinauer et al. 2023, Methods, "Starting point definition"
    ("all criteria true over one complete smoothing window", the onset one
    window before the current time); the R tool checks rows z − m … z, i.e.
    m + 1 rows, and sets the onset at z − m (``6_OOA-detection_auto_2.R``).
    """
    if not criteria:
        raise ValueError("no criteria given")
    ok = np.logical_and.reduce([c.all(axis=1) for c in criteria])
    run = 0
    for i, flag in enumerate(ok):
        run = run + 1 if flag else 0
        if run >= m + 1:
            return i - m, i
    return None


def failure_time_fit(
    t: ArrayLike, u: ArrayLike, onset: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Failure time from a line through the inverse velocities since the onset.

    At each sample i > onset, with the finite u_j, j = onset … i:

        u ≈ a_i + b_i · (t − t_onset)        ordinary least squares
        t_f,i = t_onset − a_i / b_i          only where b_i < 0

    Args:
        t: Epochs, shape (N,) [T].
        u: Inverse velocity, shape (N,) [T/L].
        onset: Index of the first sample of the fit.

    Returns:
        ``(t_f, a, b)``, each shape (N,): t_f [T] is NaN up to the onset,
        with fewer than two samples, and where the line does not fall;
        a [T/L] and b [1/L] are the line (NaN where no fit).

    Reference: Fukuzono 1985; Leinauer et al. 2023, Methods, "Forecast and
    uncertainty presentation" (the linear form, α = 2).
    """
    tv = np.asarray(t, dtype=np.float64)
    uv = np.asarray(u, dtype=np.float64)
    n = tv.size
    tf = np.full(n, np.nan)
    a = np.full(n, np.nan)
    b = np.full(n, np.nan)
    if not 0 <= onset < n:
        raise ValueError(f"onset {onset} outside the series")
    ok = np.isfinite(tv) & np.isfinite(uv)
    ok[:onset] = False
    x = np.where(ok, tv - tv[onset], 0.0)
    y = np.where(ok, uv, 0.0)
    s = np.cumsum(ok)
    sx, sy = np.cumsum(x), np.cumsum(y)
    sxx, sxy = np.cumsum(x * x), np.cumsum(x * y)
    det = s * sxx - sx * sx
    fit = (s >= 2) & (det > 0)
    fit[: onset + 1] = False
    b[fit] = (s[fit] * sxy[fit] - sx[fit] * sy[fit]) / det[fit]
    a[fit] = (sy[fit] - b[fit] * sx[fit]) / s[fit]
    falls = fit & (b < 0)
    tf[falls] = tv[onset] - a[falls] / b[falls]
    return tf, a, b


def filter_lag(smooth: int, velocity: int, step: float = 1.0) -> float:
    """How far a trailing mean and a trailing regression sit behind "now".

        lag = ((m − 1)/2 + (n − 1)/2) · Δ

    A symmetric window of m samples is centred (m − 1)/2 samples back. On an
    ideal hyperbola the fitted failure time is late by about this (a little
    less, 0.03–0.5 d for the daily set). On real run-ups the curvature of
    1/v offsets it: the uncorrected forecasts of the paper are −1 ± 4 d,
    the corrected ones were 3–8 d early on nine published cases (review
    2026-12-13), so :func:`forecast` does not correct by default.

    Args:
        smooth: m [samples].
        velocity: n [samples].
        step: Δ [T].

    Returns:
        The lag [T].

    Reference: the group delay of a symmetric FIR filter; Leinauer et al.
    2023, "Prospective real-time forecasting …" describe the effect
    (longer windows shift forecasts late) and do not correct it.
    """
    return ((smooth - 1) / 2.0 + (velocity - 1) / 2.0) * step


def failure_window(ttf: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Mean forecast and failure window across the velocity windows.

        mean_i = mean_k τ_{k,i};  r_i = max_k τ − min_k τ
        low_i = min_k τ − r_i/2;  high_i = max_k τ + r_i/2

    Args:
        ttf: τ, time to failure, shape (N, K) [T]; NaN = no forecast.

    Returns:
        ``(mean, low, high)``, each shape (N,) [T]; NaN where no window has
        a forecast.

    Reference: Leinauer et al. 2023, Methods, "Forecast and uncertainty
    presentation". An empirical range, not a confidence interval.
    """
    x = np.atleast_2d(np.asarray(ttf, dtype=np.float64))
    mean = np.full(x.shape[0], np.nan)
    low = np.full(x.shape[0], np.nan)
    high = np.full(x.shape[0], np.nan)
    has = np.isfinite(x).any(axis=1)
    if has.any():
        sub = x[has]
        lo, hi = np.nanmin(sub, axis=1), np.nanmax(sub, axis=1)
        mean[has] = np.nanmean(sub, axis=1)
        low[has] = lo - 0.5 * (hi - lo)
        high[has] = hi + 0.5 * (hi - lo)
    return mean, low, high


def slope_sigma(noise: float, n: int, step: float = 1.0) -> float:
    """σ of a least-squares slope over n equally spaced samples, white noise.

        σ_v = σ · √(12 / (n (n² − 1))) / Δ

    Args:
        noise: σ of one sample [L].
        n: Samples in the regression.
        step: Δ [T].

    Returns:
        σ_v [L/T]. Coloured noise (RTK) makes the true value larger.
    """
    if n < 2:
        return float("inf")
    return float(noise * np.sqrt(12.0 / (n * (n * n - 1.0))) / step)


def difference_noise(y: ArrayLike) -> float:
    """Noise of one sample from first differences, σ = 1.4826·MAD(Δy)/√2.

    Args:
        y: Shape (N,) [L]; NaN left out (differences of neighbours only).

    Returns:
        σ [L], NaN with fewer than three differences. Blind to a trend and
        to steps; too small for noise correlated from sample to sample.
    """
    v = np.asarray(y, dtype=np.float64)
    dy = np.diff(v)
    dy = dy[np.isfinite(dy)]
    if dy.size < 3:
        return float("nan")
    return float(1.4826 * np.median(np.abs(dy - np.median(dy))) / np.sqrt(2.0))


def forecast_flags(
    ttf_mean: float,
    ttf_before: float,
    n_forecasts: int,
    onset_known: bool,
    width: float = float("nan"),
    span: float = 0.0,
    n_far: int = 0,
    n_accel: int | None = None,
    n_windows: int | None = None,
) -> tuple[str, ...]:
    """Why a row's forecast should not be read as a failure time.

    Args:
        ttf_mean: Mean time to failure of the row [T] (NaN = none).
        ttf_before: The same one smoothing window earlier [T] (NaN = none).
        n_forecasts: Velocity windows with a forecast in the row.
        onset_known: An onset of acceleration was declared by this row.
        width: Width of the row's failure window [T] (NaN = not checked).
        span: Longest filter span, (m + max n_k)·Δ [T].
        n_far: Velocity windows whose forecast was dropped as beyond the
            horizon (:data:`HORIZON_SPANS`).
        n_accel: Velocity windows still accelerating now (criterion 2 of
            :func:`onset_criteria`: 1/v below its value one smoothing window
            back), None = not checked.
        n_windows: Velocity windows in all (with ``n_accel``).

    Returns:
        Flags, empty for a clean forecast. Blocking (:data:`BLOCKING_FLAGS`,
        the number means nothing): ``no_onset`` no onset yet; ``no_fit`` no
        window has a falling 1/v line; ``far`` every forecast is beyond the
        horizon (a stale or false onset, or a 1/v line that barely falls);
        ``few_windows`` fewer than two windows forecast (no failure window);
        ``stalled`` fewer than K − 1 windows still accelerating: a velocity
        step has finished its ramp through the filters (review 2026-12-13,
        second look: pulse rows 20 → 5 of 39, no cost on most published
        run-ups); ``expired`` the forecast time is more than one filter span
        behind (a "reached" that never ends);
        ``rising`` the time to failure grew over the last smoothing window,
        where a consistent forecast counts down (Leinauer et al. 2023,
        "Automatic onset of acceleration detection": a false onset shows as
        increasing life expectancy); ``scattered`` the velocity windows
        disagree, width > 2·max(|ttf_mean|, span): the forecasts have not
        converged (the paper's first phase after an onset), or there is no
        common 1/v trend to converge on. Not blocking: ``past`` the forecast
        failure time is reached (the method's normal end state; a velocity
        step gives it too, so show the velocity beside it).
    """
    if not onset_known:
        return (FLAG_NO_ONSET,)
    if n_forecasts == 0 or not np.isfinite(ttf_mean):
        return (FLAG_FAR,) if n_far > 0 else (FLAG_NO_FIT,)
    if n_far >= n_forecasts:
        # half or more of the windows beyond the horizon: the rest is no
        # consensus (Veslemannen: 45 d wrong with 3 of 5 dropped)
        return (FLAG_FAR,)
    flags: list[str] = []
    if n_forecasts < 2:
        flags.append(FLAG_FEW_WINDOWS)
    if ttf_mean < 0:
        flags.append(FLAG_PAST)
        if ttf_mean < -span:
            flags.append(FLAG_EXPIRED)
    if n_accel is not None and n_windows is not None and n_accel < n_windows - 1:
        flags.append(FLAG_STALLED)
    if np.isfinite(ttf_before) and ttf_mean > ttf_before:
        flags.append(FLAG_RISING)
    if np.isfinite(width) and width > 2.0 * max(abs(ttf_mean), span):
        flags.append(FLAG_SCATTERED)
    return tuple(flags)


@dataclasses.dataclass(frozen=True)
class Forecast:
    """Inverse-velocity forecast of one series, one row per grid sample.

    Attributes:
        t: Grid epochs, shape (N,) [T].
        displacement: d on the grid, shape (N,) [L] (NaN = no sample).
        smooth: d̄, shape (N,) [L].
        windows: The :class:`WindowSet` used.
        velocity: v_k, shape (N, K) [L/T].
        inverse: u_k = 1/v_k, shape (N, K) [T/L].
        velocity_sigma: White-noise σ of v_k, shape (K,) [L/T] (a guide).
        noise: First-difference noise of d [L].
        onset: Index of the onset of acceleration, or None.
        declared: Index at which the onset was declared, or None (also None
            for an onset set by hand).
        tof: Forecast failure time per window, shape (N, K) [T], after the
            lag correction when ``lag_corrected``.
        fit_intercept: a of the 1/v line, shape (N, K) [T/L], at t_onset.
        fit_slope: b of the 1/v line, shape (N, K) [1/L].
        ttf_mean: Mean time to failure, shape (N,) [T].
        ttf_low: Failure window, lower end, shape (N,) [T].
        ttf_high: Failure window, upper end, shape (N,) [T].
        lag: Filter lag per window, shape (K,) [T].
        lag_corrected: Whether ``tof`` has the lag removed.
        n_far: Windows per row whose forecast was dropped as beyond the
            horizon, shape (N,).
        n_accel: Windows per row still accelerating (criterion 2), shape (N,).
        horizon: The horizon [T], :data:`HORIZON_SPANS` filter spans.
    """

    t: FloatArray
    displacement: FloatArray
    smooth: FloatArray
    windows: WindowSet
    velocity: FloatArray
    inverse: FloatArray
    velocity_sigma: FloatArray
    noise: float
    onset: int | None
    declared: int | None
    tof: FloatArray
    fit_intercept: FloatArray
    fit_slope: FloatArray
    ttf_mean: FloatArray
    ttf_low: FloatArray
    ttf_high: FloatArray
    lag: FloatArray
    lag_corrected: bool
    n_far: NDArray[np.int64]
    horizon: float
    n_accel: NDArray[np.int64]

    def _row_flags(self, i: int) -> tuple[str, ...]:
        """:func:`forecast_flags` of row ``i`` (0 ≤ i < N)."""
        known = self.onset is not None and (self.declared is None or i >= self.declared)
        back = i - self.windows.smooth
        before = float(self.ttf_mean[back]) if back >= 0 else float("nan")
        w = self.windows
        return forecast_flags(
            float(self.ttf_mean[i]),
            before,
            int(np.isfinite(self.tof[i]).sum()),
            known,
            width=float(self.ttf_high[i] - self.ttf_low[i]),
            span=(w.smooth + max(w.velocity)) * w.step,
            n_far=int(self.n_far[i]),
            n_accel=int(self.n_accel[i]),
            n_windows=len(w.velocity),
        )

    def flags(self, i: int = -1) -> tuple[str, ...]:
        """Flags of row ``i``: :func:`forecast_flags`, plus ``unconfirmed``
        for a row with no blocking flag while one of the m − 1 rows before
        it has one. A forecast counts once it has held for one smoothing
        window (the rule the onset itself is declared by); single clean rows
        turn up by chance right after a step in velocity. ``unconfirmed`` is
        "provisional", not blocking (review 2026-12-13, finding 6).
        """
        i = i % self.t.size
        own = self._row_flags(i)
        if BLOCKING_FLAGS.intersection(own):
            return own
        first = max(i - self.windows.smooth + 1, 0)
        if any(
            BLOCKING_FLAGS.intersection(self._row_flags(j)) for j in range(first, i)
        ):
            return (*own, FLAG_UNCONFIRMED)
        return own

    def state(self, i: int = -1) -> str:
        """Row ``i`` in one word, for a status line or a page.

        ``no_onset``, ``no_fit``, ``far``, ``expired``, ``stalled`` (those
        flags); ``not_usable``
        (``rising``, ``scattered`` or ``few_windows``); ``reached`` (the
        forecast failure time is past); ``provisional`` (``unconfirmed``);
        ``forecast`` (clean).
        """
        flags = self.flags(i)
        for name in (FLAG_NO_ONSET, FLAG_NO_FIT, FLAG_FAR, FLAG_EXPIRED, FLAG_STALLED):
            if name in flags:
                return name
        if BLOCKING_FLAGS.intersection(flags):
            return "not_usable"
        if FLAG_PAST in flags:
            return "reached"
        if FLAG_UNCONFIRMED in flags:
            return "provisional"
        return "forecast"

    def accelerating(self, i: int = -1) -> bool:
        """Whether at least K − 1 velocity windows are still accelerating at
        row ``i`` (criterion 2): the wording of a page without failure times."""
        return int(self.n_accel[i % self.t.size]) >= len(self.windows.velocity) - 1

    def record(self, i: int = -1) -> dict[str, Any]:
        """Row ``i`` as plain Python values (JSON-ready; NaN → None).

        Times are in the unit of ``t``; :func:`series_record` turns them
        into dates for a series made by :func:`forecast_series`.
        """
        i = i % self.t.size
        flags = self.flags(i)
        return {
            "index": int(i),
            "t": _num(self.t[i]),
            "displacement": _num(self.displacement[i]),
            "smooth": _num(self.smooth[i]),
            "preset": self.windows.name,
            "step": self.windows.step,
            "smooth_samples": self.windows.smooth,
            "noise": _num(self.noise),
            "onset_t": None if self.onset is None else _num(self.t[self.onset]),
            "declared_t": (
                None if self.declared is None else _num(self.t[self.declared])
            ),
            "lag_corrected": self.lag_corrected,
            "windows": [
                {
                    "samples": int(n),
                    "velocity": _num(self.velocity[i, k]),
                    "velocity_sigma": _num(self.velocity_sigma[k]),
                    "inverse_velocity": _num(self.inverse[i, k]),
                    "lag": _num(self.lag[k]),
                    "tof": _num(self.tof[i, k]),
                    "ttf": _num(self.tof[i, k] - self.t[i]),
                }
                for k, n in enumerate(self.windows.velocity)
            ],
            "ttf_mean": _num(self.ttf_mean[i]),
            "ttf_low": _num(self.ttf_low[i]),
            "ttf_high": _num(self.ttf_high[i]),
            "n_far": int(self.n_far[i]),
            "n_accel": int(self.n_accel[i]),
            "accelerating": self.accelerating(i),
            "horizon": _num(self.horizon),
            "flags": list(flags),
            "state": self.state(i),
            "valid": not BLOCKING_FLAGS.intersection(flags),
        }


def _num(value: Any) -> float | None:
    """A float, or None for NaN/inf (JSON has neither)."""
    x = float(value)
    return x if np.isfinite(x) else None


def forecast(
    t: ArrayLike,
    displacement: ArrayLike,
    windows: WindowSet,
    *,
    onset: int | None = None,
    lag_correct: bool = False,
) -> Forecast:
    """Run the chain of the module docstring on an equally spaced series.

    Args:
        t: Epochs, shape (N,) [T], equally spaced by ``windows.step`` (make
            the grid with :func:`regular_grid`).
        displacement: d, shape (N,) [L], growing with the motion; NaN = gap.
        windows: Filter lengths; its ``step`` must be in the unit of ``t``.
        onset: Index of an onset set by hand (after a change of regime);
            None = detect it.
        lag_correct: Subtract :func:`filter_lag` from each window's failure
            time. Off by default: the paper's uncorrected numbers are the
            validated ones (see :func:`filter_lag`).

    Returns:
        The :class:`Forecast`. Rows before the onset was declared carry no
        forecast (they would need hindsight); with ``onset`` given, rows
        after it do.

    Raises:
        ValueError: ``t`` not equally spaced by ``windows.step``.
    """
    tv = np.asarray(t, dtype=np.float64)
    d = np.asarray(displacement, dtype=np.float64)
    if tv.ndim != 1 or tv.shape != d.shape:
        raise ValueError("t and displacement must be 1-D and the same length")
    if tv.size > 1 and not np.allclose(np.diff(tv), windows.step, rtol=1e-6):
        raise ValueError("t must be equally spaced by windows.step")
    m, lengths = windows.smooth, windows.velocity
    k_n = len(lengths)
    smooth = trailing_mean(d, m)
    velocity = np.column_stack([trailing_slope(tv, smooth, n) for n in lengths])
    inverse = inverse_velocity(velocity)

    declared: int | None = None
    if onset is None and m >= 2:
        found = find_onset(
            [onset_criteria(smooth, velocity[:, k], m) for k in range(k_n)], m
        )
        if found is not None:
            onset, declared = found

    lag = np.array([filter_lag(m, n, windows.step) for n in lengths])
    tof = np.full((tv.size, k_n), np.nan)
    a = np.full((tv.size, k_n), np.nan)
    b = np.full((tv.size, k_n), np.nan)
    if onset is not None and tv.size:
        for k in range(k_n):
            tof[:, k], a[:, k], b[:, k] = failure_time_fit(tv, inverse[:, k], onset)
        if lag_correct:
            tof = tof - lag
        # rows before the onset is known: before the declaration, or (an
        # onset by hand) its first m rows, so no fit rests on two points
        known = declared if declared is not None else min(onset + m, tv.size)
        tof[:known] = np.nan
        a[:known] = np.nan
        b[:known] = np.nan
    n_accel = np.zeros(tv.size, dtype=np.int64)
    if tv.size > m:
        with np.errstate(invalid="ignore", divide="ignore"):
            now, then = velocity[m:], velocity[:-m]
            falls = (1.0 / now < 1.0 / then) & (now > 0) & (then > 0)
        n_accel[m:] = falls.sum(axis=1)
    horizon = HORIZON_SPANS * (m + max(lengths)) * windows.step
    with np.errstate(invalid="ignore"):
        beyond = (tof - tv[:, None]) > horizon
    n_far = beyond.sum(axis=1).astype(np.int64)
    tof = np.where(beyond, np.nan, tof)
    mean, low, high = failure_window(tof - tv[:, None])
    noise = difference_noise(d)
    return Forecast(
        t=tv,
        displacement=d,
        smooth=smooth,
        windows=windows,
        velocity=velocity,
        inverse=inverse,
        velocity_sigma=np.array([slope_sigma(noise, n, windows.step) for n in lengths]),
        noise=noise,
        onset=onset,
        declared=declared,
        tof=tof,
        fit_intercept=a,
        fit_slope=b,
        ttf_mean=mean,
        ttf_low=low,
        ttf_high=high,
        lag=lag,
        lag_corrected=lag_correct,
        n_far=n_far,
        horizon=horizon,
        n_accel=n_accel,
    )


#: the epoch that :func:`forecast_series` counts days from
EPOCH = np.datetime64("1970-01-01T00:00:00", "s")


def days_since_epoch(times: ArrayLike) -> FloatArray:
    """datetime64 epochs as days since 1970-01-01 (UTC)."""
    stamps = np.asarray(times, dtype="datetime64[s]")
    return np.asarray((stamps - EPOCH).astype(np.int64) / 86400.0, dtype=np.float64)


def iso_time(days: float | None) -> str | None:
    """Days since 1970-01-01 as ``YYYY-MM-DDTHH:MM:SS`` (UTC); None stays."""
    if days is None or not np.isfinite(days):
        return None
    stamp = EPOCH + np.timedelta64(int(round(days * 86400.0)), "s")
    return str(np.datetime_as_string(stamp, unit="s"))


def forecast_series(
    times: ArrayLike,
    neu: ArrayLike,
    azimuth: float,
    *,
    plunge: float | None = None,
    sigma: ArrayLike | None = None,
    kind: str | WindowSet = "daily",
    max_sigma: float | None = None,
    onset: np.datetime64 | None = None,
    lag_correct: bool = False,
) -> Forecast:
    """Forecast for a GNSS series: project, grid, :func:`forecast`.

    Args:
        times: Epochs, shape (N,), datetime64 (UTC), any order.
        neu: North, east, up, shape (N, 3) [L, e.g. mm]; A − B for a
            baseline with A on the slide and B on stable ground.
        azimuth: Direction of the motion, clockwise from north [degrees].
        plunge: Its plunge below horizontal [degrees]; None = horizontal.
        sigma: σ of ``neu``, shape (N, 3) [L], or None.
        kind: A key of :data:`PRESETS` or a :class:`WindowSet` (step in days).
        max_sigma: With ``sigma``: leave out epochs whose projected σ is
            above this [L].
        onset: An onset set by hand; None = detect it.
        lag_correct: See :func:`forecast`.

    Returns:
        The :class:`Forecast`, ``t`` in days since 1970-01-01, lengths in
        the unit of ``neu``. The displacement is zeroed on its first sample.
    """
    windows = PRESETS[kind] if isinstance(kind, str) else kind
    d, sd = project_direction(neu, azimuth, plunge, sigma)
    if sd is not None and max_sigma is not None:
        d = np.where(sd <= max_sigma, d, np.nan)
    t, grid = regular_grid(days_since_epoch(times), d, windows.step)
    finite = np.flatnonzero(np.isfinite(grid))
    if finite.size:
        grid = grid - grid[finite[0]]
    index: int | None = None
    if onset is not None and t.size:
        index = int(np.argmin(np.abs(t - days_since_epoch([onset])[0])))
    return forecast(t, grid, windows, onset=index, lag_correct=lag_correct)


def series_record(result: Forecast, i: int = -1) -> dict[str, Any]:
    """:meth:`Forecast.record` of a :func:`forecast_series` result, with the
    times also as dates (``time``, ``onset``, ``declared``, ``tof_mean``,
    ``window_low``, ``window_high`` and each window's ``tof_time``).

    Lengths stay in the caller's unit, durations in days.
    """
    rec = result.record(i)
    now = rec["t"]

    def at(ttf: float | None) -> str | None:
        return None if ttf is None or now is None else iso_time(now + ttf)

    rec["time"] = iso_time(now)
    rec["onset"] = iso_time(rec["onset_t"])
    rec["declared"] = iso_time(rec["declared_t"])
    rec["tof_mean"] = at(rec["ttf_mean"])
    rec["window_low"] = at(rec["ttf_low"])
    rec["window_high"] = at(rec["ttf_high"])
    for w in rec["windows"]:
        w["tof_time"] = iso_time(w["tof"])
        w["days"] = w["samples"] * result.windows.step
    return rec
