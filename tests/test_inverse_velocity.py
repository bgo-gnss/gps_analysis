"""inverse_velocity: prospective failure-time forecast from 1/v."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gps_analysis import inverse_velocity as iv
from gps_analysis.inverse_velocity import PRESETS, WindowSet

DAILY = PRESETS["daily"]

#: the line-by-line port of the authors' R tool, kept outside the package
PORT = Path.home() / "gps-data/curation/inverse-velocity/inv_velocity.py"


def creep(
    sigma: float,
    seed: int,
    *,
    t_onset: float = 120.0,
    t_fail: float = 180.0,
    v0: float = 0.5,
    t_end: float = 178.0,
    step: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Steady creep v0 [mm/d], then v = A/(t_fail − t): 1/v is a line to t_fail."""
    t = np.arange(0.0, t_end + step / 2, step)
    a = v0 * (t_fail - t_onset)
    d = np.where(
        t < t_onset,
        v0 * t,
        v0 * t_onset - a * np.log(np.maximum(t_fail - t, 1e-9) / (t_fail - t_onset)),
    )
    return t, d + np.random.default_rng(seed).normal(0.0, sigma, t.size)


# --- atoms -------------------------------------------------------------------


def test_direction_vector_and_projection() -> None:
    np.testing.assert_allclose(iv.direction_vector(90.0), [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(
        iv.direction_vector(0.0, 30.0), [np.cos(np.pi / 6), 0, -0.5], atol=1e-12
    )
    # 10 mm towards azimuth 292°, 5 mm down
    az = np.radians(292.0)
    neu = np.array([[10 * np.cos(az), 10 * np.sin(az), -5.0]])
    d, s = iv.project_direction(neu, 292.0)
    assert d[0] == pytest.approx(10.0) and s is None
    plunge = np.degrees(np.arctan2(5.0, 10.0))
    d3, _ = iv.project_direction(neu, 292.0, plunge)
    assert d3[0] == pytest.approx(np.hypot(10.0, 5.0))
    # across the motion: nothing
    assert iv.project_direction(neu, 292.0 + 90.0)[0][0] == pytest.approx(0.0, abs=1e-9)


def test_projection_sigma_and_nan_up() -> None:
    neu = np.array([[3.0, 4.0, np.nan]])
    sig = np.array([[1.0, 2.0, 5.0]])
    d, s = iv.project_direction(neu, 0.0, sigma=sig)  # horizontal: Up not used
    assert d[0] == pytest.approx(3.0) and s is not None and s[0] == pytest.approx(1.0)
    _, s45 = iv.project_direction(np.zeros((1, 3)), 45.0, sigma=sig)
    assert s45 is not None and s45[0] == pytest.approx(np.sqrt(0.5 * 1 + 0.5 * 4))
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        iv.project_direction(np.zeros((3, 2)), 0.0)


def test_regular_grid_fills_gaps_and_averages_a_cell() -> None:
    t, y = iv.regular_grid([0.0, 1.02, 0.98, 4.0], [1.0, 2.0, 4.0, 9.0], 1.0)
    np.testing.assert_allclose(t, [0, 1, 2, 3, 4])
    np.testing.assert_allclose(y, [1.0, 3.0, np.nan, np.nan, 9.0])


def test_trailing_mean_and_slope_against_direct_fits() -> None:
    rng = np.random.default_rng(0)
    t = 20000.0 + np.arange(60.0) / 3.0  # large epochs: precision check
    y = 1e4 + 2.5 * (t - t[0]) + rng.normal(0, 1, t.size)
    y[23] = np.nan
    mean = iv.trailing_mean(y, 5)
    slope = iv.trailing_slope(t, y, 7)
    assert np.isnan(mean[:4]).all() and np.isnan(slope[:6]).all()
    for i in range(6, t.size):
        assert mean[i] == pytest.approx(np.nanmean(y[i - 4 : i + 1]), rel=1e-12)
        tt, yy = t[i - 6 : i + 1], y[i - 6 : i + 1]
        ok = np.isfinite(yy)
        assert slope[i] == pytest.approx(np.polyfit(tt[ok], yy[ok], 1)[0], rel=1e-7)


def test_windows_over_a_gap_are_blank_not_flat() -> None:
    y = np.array([1.0, np.nan, np.nan, np.nan, 2.0, 3.0, 4.0])
    assert np.isnan(iv.trailing_mean(y, 3)[2:5]).all()  # one sample of three
    assert iv.trailing_mean(y, 3)[5] == pytest.approx(2.5)
    assert iv.trailing_mean(y, 3, min_count=1)[2] == pytest.approx(1.0)
    t = np.arange(7.0)
    assert np.isnan(iv.trailing_slope(t, y, 4)[4])  # one sample of four
    assert iv.trailing_slope(t, y, 4)[6] == pytest.approx(1.0)


def test_running_quantile_with_and_without_the_current_value() -> None:
    x = np.array([5.0, np.nan, 1.0, 3.0, 9.0])
    np.testing.assert_allclose(
        iv.running_quantile(x, 0.5, include_current=True), [5, 5, 3, 3, 4]
    )
    before = iv.running_quantile(x, 0.5, include_current=False)
    assert np.isnan(before[0])
    np.testing.assert_allclose(before[1:], [5, 5, 3, 3])


def test_failure_time_fit_is_exact_on_a_line_and_blank_when_rising() -> None:
    t = np.arange(30.0)
    u = (40.0 - t) / 7.0
    u[12] = np.nan
    tf, a, b = iv.failure_time_fit(t, u, 10)
    assert np.isnan(tf[:11]).all()
    np.testing.assert_allclose(tf[11:], 40.0)
    np.testing.assert_allclose(b[11:], -1 / 7.0)
    np.testing.assert_allclose(a[11:], 30.0 / 7.0)
    rising, _, slope = iv.failure_time_fit(t, 1.0 + 0.1 * t, 5)
    assert np.isnan(rising).all() and np.all(slope[6:] > 0)


def test_failure_window_and_lag_and_slope_sigma() -> None:
    mean, low, high = iv.failure_window([[2.0, 4.0, np.nan], [np.nan] * 3])
    assert (mean[0], low[0], high[0]) == (3.0, 1.0, 5.0) and np.isnan(mean[1])
    assert iv.filter_lag(3, 10) == pytest.approx(5.5)
    assert iv.filter_lag(24, 24, 1 / 24) == pytest.approx(23 / 24)
    assert iv.slope_sigma(1.5, 7) == pytest.approx(1.5 * np.sqrt(12 / (7 * 48)))


def test_difference_noise_ignores_a_trend_and_a_step() -> None:
    rng = np.random.default_rng(2)
    y = 3.0 * np.arange(2000.0) + rng.normal(0, 2.0, 2000)
    y[1000:] += 500.0
    assert iv.difference_noise(y) == pytest.approx(2.0, rel=0.1)


def test_forecast_flags() -> None:
    nan = float("nan")
    assert iv.forecast_flags(nan, nan, 0, False) == ("no_onset",)
    assert iv.forecast_flags(nan, nan, 0, True) == ("no_fit",)
    assert iv.forecast_flags(12.0, 15.0, 5, True) == ()
    assert iv.forecast_flags(-3.0, nan, 5, True, span=13.0) == ("past",)
    # more than one filter span behind: expired (blocking)
    assert iv.forecast_flags(-20.0, nan, 5, True, span=13.0) == ("past", "expired")
    # windows no longer accelerating: stalled (blocking)
    assert iv.forecast_flags(4.0, 5.0, 5, True, n_accel=3, n_windows=5) == ("stalled",)
    assert iv.forecast_flags(4.0, 5.0, 5, True, n_accel=4, n_windows=5) == ()
    # half the windows beyond the horizon: far
    assert iv.forecast_flags(4.0, 5.0, 2, True, n_far=3) == ("far",)
    assert iv.forecast_flags(20.0, 15.0, 1, True) == ("few_windows", "rising")
    # windows 70 d apart around a 5-day forecast, filters spanning 13 d
    assert iv.forecast_flags(5.0, 9.0, 5, True, width=70.0, span=13.0) == ("scattered",)
    assert iv.forecast_flags(5.0, 9.0, 5, True, width=20.0, span=13.0) == ()


def test_window_set_checks_and_presets() -> None:
    with pytest.raises(ValueError):
        WindowSet("x", 1.0, 3, (4,))
    assert set(PRESETS) >= {"daily", "8h", "rtk"}
    # the 8 h set spans the same days as the daily one
    assert PRESETS["8h"].smooth * PRESETS["8h"].step == pytest.approx(3.0)
    assert [n * PRESETS["8h"].step for n in PRESETS["8h"].velocity] == pytest.approx(
        [2, 4, 6, 8, 10]
    )


# --- the chain ----------------------------------------------------------------


@pytest.mark.parametrize("kind", ["daily", "8h"])
def test_forecast_converges_on_the_known_failure_time(kind: str) -> None:
    ws = PRESETS[kind]
    t, d = creep(0.5, seed=3, step=ws.step)
    res = iv.forecast(t, d, ws, lag_correct=True)  # ideal hyperbola: correct it
    assert res.onset is not None and res.declared is not None
    assert 120.0 < t[res.onset] < 178.0
    assert res.declared - res.onset == ws.smooth  # m + 1 rows, as the R tool
    late = t >= 174.0
    tof = t[late] + res.ttf_mean[late]
    # lag-corrected: on the failure day, not late by the filter lag
    assert np.nanmean(tof) == pytest.approx(180.0, abs=2.0)
    assert res.ttf_low[-1] < 180.0 - t[-1] < res.ttf_high[-1]
    assert res.flags() == ()
    # the first rows after the onset are marked as not yet converged
    width = (res.ttf_high - res.ttf_low)[np.isfinite(res.ttf_mean)]
    assert width[-3:].mean() < width[:3].mean()


def test_without_lag_correction_the_forecast_is_late_by_the_lag() -> None:
    """On an IDEAL hyperbola the uncorrected forecast is late by about the
    lag. The default is uncorrected anyway: on real run-ups the paper's
    uncorrected numbers are the validated ones (review 2026-12-13)."""
    t, d = creep(0.0005, seed=1)  # nearly noise-free
    raw = iv.forecast(t, d, DAILY)
    assert raw.lag_corrected is False
    fixed = iv.forecast(t, d, DAILY, lag_correct=True)
    np.testing.assert_allclose(raw.tof[-1] - fixed.tof[-1], fixed.lag)
    np.testing.assert_allclose(fixed.tof[-1], 180.0, atol=0.6)
    assert np.all(raw.tof[-1] > 180.5)


def test_most_noise_seeds_converge() -> None:
    hits = 0
    for seed in range(20):
        t, d = creep(0.5, seed)
        res = iv.forecast(t, d, DAILY, lag_correct=True)
        late = t >= 174.0
        if (
            res.onset is not None
            and abs(np.nanmean(t[late] + res.ttf_mean[late]) - 180.0) < 2.5
        ):
            hits += 1
    assert hits >= 18


def test_no_look_ahead() -> None:
    """A run on the first k samples equals the first k rows of the full run."""
    t, d = creep(0.5, seed=3)
    full = iv.forecast(t, d, DAILY)
    assert full.declared is not None
    for k in (full.declared, full.declared + 1, full.declared + 5, t.size - 1):
        part = iv.forecast(t[:k], d[:k], DAILY)
        if k <= full.declared:
            assert part.onset is None and np.isnan(part.ttf_mean).all()
            continue
        assert (part.onset, part.declared) == (full.onset, full.declared)
        for name in ("smooth", "velocity", "inverse", "tof", "ttf_mean", "ttf_low"):
            np.testing.assert_allclose(
                getattr(part, name), getattr(full, name)[:k], equal_nan=True, rtol=1e-9
            )


def test_steady_creep_has_no_onset() -> None:
    t = np.arange(400.0)
    for seed in range(10):
        d = 0.5 * t + np.random.default_rng(seed).normal(0.0, 1.0, t.size)
        res = iv.forecast(t, d, DAILY)
        assert res.onset is None
        assert res.flags() == ("no_onset",)
        assert res.record()["valid"] is False


def test_velocity_step_is_flagged() -> None:
    """A jump to a new constant velocity. The onset rule does not fire on it;
    an onset forced onto the step gives at most a few clean rows before
    ``past`` ("reached") or a blocking flag takes over (the page shows the
    velocity beside the state, review 2026-12-13 finding 1)."""
    t = np.arange(360.0)
    rows = range(303, t.size)
    for seed in range(6):
        d = np.where(t < 300, 0.05 * t, 15.0 + 2.5 * (t - 300))
        d = d + np.random.default_rng(seed).normal(0.0, 1.0, t.size)
        auto = iv.forecast(t, d, DAILY)
        assert auto.onset is None
        assert all(auto.flags(i) == ("no_onset",) for i in rows)
        forced = iv.forecast(t, d, DAILY, onset=300)
        clean = sum(forced.state(i) in ("forecast", "provisional") for i in rows)
        assert clean <= 8, seed
        assert forced.record(-1)["valid"] is False, seed


def test_record_is_json_ready() -> None:
    t, d = creep(0.5, seed=3)
    res = iv.forecast(t, d, DAILY)
    rec = json.loads(json.dumps(res.record()))
    assert rec["valid"] is True and rec["flags"] == []
    assert len(rec["windows"]) == 5 and rec["windows"][0]["samples"] == 2
    assert rec["ttf_low"] < rec["ttf_mean"] < rec["ttf_high"]
    early = json.loads(json.dumps(res.record(10)))  # NaN rows serialize as null
    assert early["ttf_mean"] is None and early["flags"] == ["no_onset"]


def test_forecast_needs_the_grid_of_the_window_set() -> None:
    with pytest.raises(ValueError, match="equally spaced"):
        iv.forecast([0.0, 1.0, 3.0], [0.0, 1.0, 2.0], DAILY)


# --- the GNSS layer ------------------------------------------------------------


def test_forecast_series_projects_grids_and_dates() -> None:
    t, d = creep(0.5, seed=3)
    az = 292.0
    e = iv.direction_vector(az)
    neu = np.outer(d, e) + np.outer(np.sin(t), iv.direction_vector(az + 90.0))
    neu[:, 2] = np.nan  # no Up: the horizontal projection does not need it
    times = np.datetime64("2026-06-01T12:00:00") + (t * 86400).astype("timedelta64[s]")
    keep = np.ones(t.size, dtype=bool)
    keep[[40, 41, 90]] = False  # missing days become NaN cells
    order = np.random.default_rng(0).permutation(np.flatnonzero(keep))
    res = iv.forecast_series(
        times[order], neu[order], az, kind="daily", lag_correct=True
    )
    assert res.t.size == t.size and np.isnan(res.displacement[[40, 41, 90]]).all()
    rec = iv.series_record(res)
    assert rec["time"] == "2026-11-26T12:00:00"
    assert rec["onset"] is not None and rec["valid"] is True
    # failure on day 180 = 2026-11-28 12:00, within two days
    tof = np.datetime64(rec["tof_mean"])
    assert (
        abs((tof - np.datetime64("2026-11-28T12:00:00")) / np.timedelta64(1, "D")) < 2
    )
    assert rec["windows"][1]["days"] == 4.0
    json.dumps(rec)


def test_forecast_series_sigma_screen_and_manual_onset() -> None:
    t, d = creep(0.5, seed=3)
    neu = np.outer(d, iv.direction_vector(0.0))
    sig = np.ones_like(neu)
    sig[50] = 30.0
    times = np.datetime64("2026-06-01T12:00:00") + (t * 86400).astype("timedelta64[s]")
    res = iv.forecast_series(
        times, neu, 0.0, sigma=sig, max_sigma=10.0,
        onset=np.datetime64("2026-11-08T12:00:00"),
    )  # fmt: skip
    assert np.isnan(res.displacement[50])
    assert res.onset == 160 and res.declared is None
    assert np.isfinite(res.ttf_mean[165])


# --- cross-check against the port of the authors' R tool -----------------------


def _port() -> Any:
    if not PORT.is_file():
        pytest.skip(f"the R-tool port is not at {PORT}")
    pytest.importorskip("pandas")
    spec = importlib.util.spec_from_file_location("inv_velocity_port", PORT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up
    spec.loader.exec_module(module)
    return module


def test_agrees_with_the_port_of_the_r_tool() -> None:
    """Same filters and same fit; the detected onsets mostly identical.

    The filters and the line fit are fixed by the paper, so they must agree
    to rounding. Criterion 4 and the m + 1-row run follow the R tool since
    2026-12-13; criterion 1 (rates for odd m) and the v > 0 guards remain
    this module's reading, so a few onsets still differ by days. Forecasts
    beyond the horizon are dropped here and kept by the port.
    """
    port = _port()
    exact = 0
    for seed in range(5):
        t, d = creep(0.5, seed)
        ours = iv.forecast(t, d, DAILY, lag_correct=False)
        theirs = port.pftf(t, d, DAILY.smooth, DAILY.velocity)
        table = theirs.table
        np.testing.assert_allclose(
            ours.smooth, table["displ_smooth"], equal_nan=True, rtol=1e-10
        )
        for k, n in enumerate(DAILY.velocity):
            np.testing.assert_allclose(
                ours.inverse[:, k], table[f"iv_{n}"], equal_nan=True, rtol=1e-7
            )
        assert ours.onset is not None and theirs.ooa_index is not None
        assert 120 < ours.onset < 178 and 120 < theirs.ooa_index < 178
        assert abs(ours.onset - theirs.ooa_index) <= 10
        exact += ours.onset == theirs.ooa_index
        # the same onset given to both: the same failure times
        fixed = iv.forecast(t, d, DAILY, onset=theirs.ooa_index, lag_correct=False)
        forced = port.pftf(
            t, d, DAILY.smooth, DAILY.velocity, ooa_index=theirs.ooa_index
        )
        for k, n in enumerate(DAILY.velocity):
            ref = np.asarray(forced.table[f"tof_{n}"], dtype=float)
            ref = np.where(ref - t > fixed.horizon, np.nan, ref)
            ref[: theirs.ooa_index + DAILY.smooth] = np.nan  # first m rows: none
            np.testing.assert_allclose(fixed.tof[:, k], ref, equal_nan=True, rtol=1e-7)
        near = (fixed.n_far == 0) & (
            np.arange(t.size) >= theirs.ooa_index + DAILY.smooth
        )
        np.testing.assert_allclose(
            fixed.ttf_low[near],
            np.asarray(forced.table["fw_low"], dtype=float)[near],
            equal_nan=True,
            rtol=1e-6,
            atol=1e-6,
        )
    assert exact >= 3


# --- review 2026-12-13 ----------------------------------------------------------


def test_far_forecasts_are_dropped_not_shown() -> None:
    """A barely rising velocity (2.0 → 2.3 mm/d over 60 d, noise-free) fitted
    from a forced onset points at a failure about a year away: every window
    is beyond the horizon, so the row is ``far`` and not valid."""
    t = np.arange(240.0)
    v = np.where(t < 180, 2.0, 2.0 + 0.3 * (t - 180) / 60.0)
    d = np.concatenate([[0.0], np.cumsum(v[1:])])
    res = iv.forecast(t, d, DAILY, onset=180)
    assert res.horizon == pytest.approx(iv.HORIZON_SPANS * 13.0)
    assert res.flags() == ("far",)
    assert res.state() == "far"
    assert res.record()["valid"] is False and res.record()["n_far"] == 5


def test_past_is_a_state_not_a_rejection() -> None:
    nan = float("nan")
    flags = iv.forecast_flags(-1.0, -0.5, 5, True, span=13.0)
    assert flags == ("past",)
    assert not iv.BLOCKING_FLAGS.intersection(flags)
    assert iv.forecast_flags(nan, nan, 0, True, n_far=3) == ("far",)
    # at the very end of an ideal run-up the paper's (uncorrected) forecast
    # is on time or slightly early: "reached" or "forecast", valid either way
    t, d = creep(0.0005, seed=1)
    res = iv.forecast(t, d, DAILY)
    assert res.state() in ("forecast", "reached", "provisional")
    assert res.record()["valid"] is True


CASES = Path.home() / "gps-data/curation/inverse-velocity/review-fable"


@pytest.mark.skipif(
    not (CASES / "cases/ohto.csv").exists(), reason="review case files not present"
)
def test_ohto_matches_the_r_tool() -> None:
    """Ohto (daily, Leinauer et al. 2023 data set): same onset and declaration
    as the authors' R scripts (review 2026-12-13, ``out/r/ohto_3.*``), and the
    same per-window failure times."""
    import csv

    with open(CASES / "cases/ohto.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    times = np.array([r["timestamp"].replace(" ", "T") for r in rows], "datetime64[s]")
    days = iv.days_since_epoch(times)
    disp = np.array([float(r["displ"]) if r["displ"] else np.nan for r in rows])
    t, grid = iv.regular_grid(days, disp, 1.0)
    res = iv.forecast(t, grid, DAILY)
    assert res.onset is not None and res.declared is not None
    assert str(iv.iso_time(res.t[res.onset])).startswith("2004-08-01")
    assert str(iv.iso_time(res.t[res.declared])).startswith("2004-08-04")
    with open(CASES / "out/r/ohto_3.csv", encoding="utf-8") as fh:
        rr = list(csv.DictReader(fh))
    r_days = iv.days_since_epoch(
        np.array([r["timestamp"].replace(" ", "T") for r in rr], "datetime64[s]")
    )
    for k, n in enumerate(DAILY.velocity):
        col = np.array(
            [
                float(r[f"ttf_{n}"]) if r[f"ttf_{n}"] not in ("NA", "") else np.nan
                for r in rr
            ]
        )
        ours = np.interp(
            r_days, res.t, res.tof[:, k] - res.t, left=np.nan, right=np.nan
        )
        has = np.interp(r_days, res.t, np.isfinite(res.displacement).astype(float)) == 1
        # rows with data only: gaps are filled differently (documented)
        both = np.isfinite(col) & np.isfinite(ours) & has
        assert both.sum() >= 3
        # R's ttf is in hours
        np.testing.assert_allclose(ours[both], col[both] / 24.0, atol=1e-6)
