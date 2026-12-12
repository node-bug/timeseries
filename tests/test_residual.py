"""Tests for residual (idiosyncratic) matching.

The claims under test, in the order the module makes them:

1. **No lookahead.**  The trailing beta at bar ``t`` is estimated from bars
   strictly before ``t``.  A full-sample beta would leak the future into every
   historical residual -- the one defect that makes a residual backtest lie
   confidently.  Perturbing the future must not move an earlier beta.
2. **The residual is what it says it is.**  With a known beta and a known
   idiosyncratic series, the regression residual recovers the idiosyncratic
   series; the excess return (beta = 1) recovers it only when beta really is 1.
3. **Alignment is by the clock.**  A benchmark bar at a different timestamp
   contributes nothing -- never a neighbouring bar's return.
4. **The amplitude term measures the residual move.**  A residual pipeline's
   ``amplitude_returns`` is the residual series, so the size-of-move penalty
   cannot reintroduce the market move the residualisation removed.
5. **An unformable residual is not-ready, never raw.**  A benchmark sharing no
   timestamps yields a not-ready pipeline with the reason stated, rather than
   a pipeline that matches on raw tape under a residual name.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from timeseries.features import build_residual_features, finalize_features
from timeseries.pipeline import Pipeline
from timeseries.residual import (
    ResidualSpec,
    align_benchmark_returns,
    build_residual_pipeline,
    residual_close_series,
    residual_returns,
    trailing_betas,
)

from session_bars import session_bars


def _planted(n: int = 4000, *, beta: float = 1.5, seed: int = 7):
    """Returns with a known market leg and a known idiosyncratic leg."""
    rng = np.random.default_rng(seed)
    r_m = rng.normal(0.0, 0.001, n)
    eps = rng.normal(0.0, 0.0005, n)
    r_i = beta * r_m + eps
    r_m[0] = np.nan
    r_i[0] = np.nan
    return r_i, r_m, eps


class TestTrailingBetas:
    def test_no_lookahead_perturbing_the_future_moves_no_earlier_beta(self):
        r_i, r_m, _ = _planted()
        before = trailing_betas(r_i, r_m, window=100, shrinkage=0.0)
        r_i2 = r_i.copy()
        r_i2[2000:] = 99.0
        after = trailing_betas(r_i2, r_m, window=100, shrinkage=0.0)
        assert np.allclose(before[:2000], after[:2000], equal_nan=True)

    def test_the_estimate_recovers_the_planted_beta(self):
        r_i, r_m, _ = _planted(beta=1.5)
        beta = trailing_betas(r_i, r_m, window=200, shrinkage=0.0)
        assert np.nanmedian(beta[500:]) == pytest.approx(1.5, abs=0.15)

    def test_warmup_bars_have_no_beta(self):
        r_i, r_m, _ = _planted()
        beta = trailing_betas(r_i, r_m, window=100, shrinkage=0.0)
        assert np.isnan(beta[:100]).all()
        assert np.isfinite(beta[100])

    def test_shrinkage_pulls_toward_one(self):
        r_i, r_m, _ = _planted(beta=2.0)
        raw = trailing_betas(r_i, r_m, window=200, shrinkage=0.0)
        shrunk = trailing_betas(r_i, r_m, window=200, shrinkage=0.5)
        mid = slice(500, 1500)
        assert np.nanmedian(shrunk[mid]) == pytest.approx(
            0.5 * np.nanmedian(raw[mid]) + 0.5, abs=0.05
        )

    def test_full_shrinkage_is_the_excess_beta(self):
        r_i, r_m, _ = _planted()
        beta = trailing_betas(r_i, r_m, window=100, shrinkage=1.0)
        assert np.allclose(beta[100:], 1.0)

    def test_misaligned_inputs_raise(self):
        with pytest.raises(ValueError):
            trailing_betas(np.zeros(10), np.zeros(9), window=5)


class TestResidualReturns:
    def test_excess_is_stock_minus_benchmark(self):
        r_i, r_m, _ = _planted()
        eps = residual_returns(r_i, r_m, spec=ResidualSpec("excess"))
        assert np.allclose(eps[1:], r_i[1:] - r_m[1:])

    def test_regression_recovers_the_idiosyncratic_leg(self):
        r_i, r_m, eps_true = _planted(beta=1.5)
        eps = residual_returns(
            r_i, r_m, spec=ResidualSpec("regression", beta_window=200, shrinkage=0.1)
        )
        mask = np.isfinite(eps)
        corr = np.corrcoef(eps[mask], eps_true[mask])[0, 1]
        assert corr > 0.95

    def test_excess_cannot_recover_a_beta_away_from_one(self):
        """The control: with beta = 1.5 the excess residual still carries market."""
        r_i, r_m, eps_true = _planted(beta=1.5)
        eps = residual_returns(r_i, r_m, spec=ResidualSpec("excess"))
        mask = np.isfinite(eps)
        corr = np.corrcoef(eps[mask], eps_true[mask])[0, 1]
        assert corr < 0.9

    def test_sector_leg_removes_the_sector_move(self):
        rng = np.random.default_rng(3)
        n = 4000
        r_m = rng.normal(0.0, 0.001, n)
        r_s = rng.normal(0.0, 0.0008, n)
        eps_true = rng.normal(0.0, 0.0005, n)
        r_i = 1.2 * r_m + 0.8 * r_s + eps_true
        for arr in (r_m, r_s, r_i):
            arr[0] = np.nan
        eps = residual_returns(
            r_i, r_m,
            spec=ResidualSpec("sector", beta_window=200, shrinkage=0.1),
            sector_returns=r_s,
        )
        mask = np.isfinite(eps)
        assert np.corrcoef(eps[mask], eps_true[mask])[0, 1] > 0.95

    def test_sector_variant_needs_sector_returns(self):
        r_i, r_m, _ = _planted()
        with pytest.raises(ValueError):
            residual_returns(r_i, r_m, spec=ResidualSpec("sector"))

    def test_undefined_inputs_stay_undefined(self):
        r_i, r_m, _ = _planted()
        eps = residual_returns(r_i, r_m, spec=ResidualSpec("excess"))
        assert np.isnan(eps[0])
        r_i2 = r_i.copy()
        r_i2[500] = np.nan
        eps2 = residual_returns(r_i2, r_m, spec=ResidualSpec("excess"))
        assert np.isnan(eps2[500])


class TestAlignment:
    def test_alignment_is_by_timestamp_not_position(self):
        stock = session_bars(4290, seed=11)
        bench = session_bars(4290, seed=12)
        aligned = align_benchmark_returns(stock, bench)
        assert aligned.index.equals(stock.index)
        assert np.isfinite(aligned.to_numpy()).mean() > 0.99

    def test_a_shifted_benchmark_aligns_to_nothing(self):
        stock = session_bars(4290, seed=11)
        bench = session_bars(4290, seed=12)
        bench = bench.assign(
            timestamp=bench["timestamp"] + pd.Timedelta(days=365)
        )
        aligned = align_benchmark_returns(stock, bench)
        assert np.isnan(aligned.to_numpy()).all()


class TestResidualCloseSeries:
    def test_percent_moves_are_cumulative_residual_returns(self):
        _, _, eps_true = _planted()
        close = residual_close_series(eps_true)
        a, h = 1000, 50
        got = close[a + h] / close[a] - 1.0
        want = np.expm1(np.nansum(eps_true[a + 1:a + h + 1]))
        assert got == pytest.approx(want, rel=1e-9)

    def test_nan_residuals_carry_the_level_forward(self):
        eps = np.array([np.nan, 0.01, np.nan, 0.01])
        close = residual_close_series(eps)
        assert np.isfinite(close).all()
        assert close[2] == pytest.approx(close[1])


class TestResidualFeatures:
    def test_the_legs_mirror_the_raw_construction(self):
        bars = session_bars(4290, seed=11)
        rng = np.random.default_rng(0)
        eps = pd.Series(rng.normal(0.0, 0.001, len(bars)), index=bars.index)
        feats = build_residual_features(bars, eps, timeframe="1m")
        assert "resid_return_z" in feats.columns
        assert "resid_path_z" in feats.columns
        frame, matrix, _ = finalize_features(feats, prefix="resid_", how="drop")
        assert matrix.shape[1] == 2
        assert np.isfinite(matrix).all()
        # The path leg is the cumulative residual, mean-removed: its first
        # difference over the retained frame is the residual return itself.
        got = frame["resid_path_z"].to_numpy(dtype=float)
        kept_eps = frame["resid_return"].to_numpy(dtype=float)
        assert np.allclose(np.diff(got), kept_eps[1:])


@pytest.fixture(scope="module")
def stock():
    return session_bars(4290, seed=11)


@pytest.fixture(scope="module")
def bench():
    return session_bars(4290, seed=12)


class TestResidualPipeline:

    def test_excess_pipeline_is_ready_and_aligned(self, stock, bench):
        pipe = build_residual_pipeline(
            stock, bench, length=60, spec=ResidualSpec("excess"), timeframe="1m"
        )
        assert pipe.ready
        # The whole ticker tape is kept in ``bars``; ``matrix`` holds only the
        # scored rows (the warm-up head has no residual yet).
        assert pipe.n_bars == len(stock)
        assert pipe.matrix.shape[1] == 2
        assert pipe.matrix.shape[0] < pipe.n_bars
        assert pipe.residual_returns.shape == (pipe.n_bars,)
        assert np.isfinite(pipe.residual_returns).mean() > 0.99
        assert pipe.matrix_offset > 0

    def test_the_amplitude_term_measures_the_residual_move(self, stock, bench):
        pipe = build_residual_pipeline(
            stock, bench, length=60, spec=ResidualSpec("excess"), timeframe="1m"
        )
        assert np.allclose(
            pipe.amplitude_returns, pipe.residual_returns, equal_nan=True
        )
        raw = Pipeline.from_frame(stock, length=60, timeframe="1m")
        assert not np.allclose(
            pipe.amplitude_returns[: raw.n_bars],
            raw.log_returns[: pipe.n_bars],
            equal_nan=True,
        )

    def test_a_raw_pipeline_is_unaffected(self, stock):
        raw = Pipeline.from_frame(stock, length=60, timeframe="1m")
        assert raw.residual_returns is None
        assert np.allclose(raw.amplitude_returns, raw.log_returns, equal_nan=True)

    def test_regression_pipeline_needs_the_beta_warmup(self, stock, bench):
        pipe = build_residual_pipeline(
            stock, bench, length=60,
            spec=ResidualSpec("regression", beta_window=390), timeframe="1m",
        )
        assert pipe.ready
        # The first residual bar is after the beta window, not at bar 0: the
        # warm-up rows stay on the tape with NaN residuals (the chart draws
        # them), and the scored rows start at ``matrix_offset`` -- the beta
        # window plus the rolling-z warm-up on top of it.
        first = int(np.argmax(np.isfinite(pipe.residual_returns)))
        assert first >= 390
        assert pipe.matrix_offset >= first
        assert np.isnan(pipe.residual_returns[:first]).all()

    def test_a_misaligned_benchmark_is_not_ready_not_raw(self, stock, bench):
        bad = bench.assign(timestamp=bench["timestamp"] + pd.Timedelta(days=365))
        pipe = build_residual_pipeline(
            stock, bad, length=60, spec=ResidualSpec("excess"), timeframe="1m"
        )
        assert not pipe.ready
        assert pipe.warnings

    def test_the_residual_matcher_finds_matches(self, stock, bench):
        pipe = build_residual_pipeline(
            stock, bench, length=60, spec=ResidualSpec("excess"), timeframe="1m"
        )
        result = pipe.match(pipe.query_latest(), k=5)
        assert result.matches
        assert all(m.start != pipe.n_bars - 60 for m in result.matches)

    def test_spec_validation(self):
        with pytest.raises(ValueError):
            ResidualSpec("nonsense")
        with pytest.raises(ValueError):
            ResidualSpec("regression", shrinkage=1.5)

    def test_a_lagging_benchmark_does_not_truncate_the_tape(self, stock, bench):
        """The rolling-tape regression: bars past the benchmark tail stay.

        The benchmark frame routinely lags the ticker (the panel archive is
        synced from the sidebar, not per poll).  Dropping every bar past the
        benchmark's last timestamp -- what a plain ``finalize(how="drop")``
        does -- ends the pipeline's tape at the last sync, and the chart
        stops rolling there however fresh the ticker fetch is.  The whole
        tape must survive in ``bars``; only the scored rows are trimmed.
        """
        stale_bench = bench.iloc[:1170].reset_index(drop=True)
        pipe = build_residual_pipeline(
            stock, stale_bench, length=60,
            spec=ResidualSpec("excess"), timeframe="1m",
        )
        assert pipe.ready
        assert pipe.n_bars == len(stock)
        assert pipe.bars["timestamp"].iloc[-1] == stock["timestamp"].iloc[-1]
        # The scored rows end at the benchmark's tail, not the tape's.
        last_scored = pipe.bar_index(pipe.n_matrix_rows - 1)
        assert pipe.bars["timestamp"].iloc[last_scored] == \
            stale_bench["timestamp"].iloc[-1]
        assert last_scored < pipe.n_bars - 1
        # Bars past the benchmark tail carry no residual but stay on the tape.
        assert np.isnan(pipe.residual_returns[last_scored + 1:]).all()
        assert np.isfinite(pipe.matrix).all()

    def test_match_starts_are_in_bar_space(self, stock, bench):
        """A match start must index ``bars``/``close``, not ``matrix`` rows."""
        stale_bench = bench.iloc[:1170].reset_index(drop=True)
        pipe = build_residual_pipeline(
            stock, stale_bench, length=60,
            spec=ResidualSpec("excess"), timeframe="1m",
        )
        result = pipe.match(pipe.query_latest(), k=5)
        assert result.matches
        for m in result.matches:
            assert pipe.matrix_offset <= m.start < pipe.n_bars
            assert m.stop - m.start == 60
            # The matched window's bars are the scored rows it was found on.
            assert np.isfinite(pipe.residual_returns[m.start:m.stop]).all()

    def test_run_works_on_a_whole_tape_residual_pipeline(self, stock, bench):
        stale_bench = bench.iloc[:1170].reset_index(drop=True)
        pipe = build_residual_pipeline(
            stock, stale_bench, length=60,
            spec=ResidualSpec("excess"), timeframe="1m",
        )
        out = pipe.run(k=30)
        assert out["ok"], out.get("reason")
        assert out["result"].matches

    def test_a_mid_tape_benchmark_hole_does_not_refuse_the_pipeline(
        self, stock, bench
    ):
        """A hole in the benchmark alignment splits the scored span -- allowed.

        Measured live: AAPL (archive tape) against a live SPY fetch has a
        33-bar hole over the Thanksgiving-shortened Friday, which NaNs the
        rolling z and splits the scored rows in two.  Refusing the pipeline
        for that made the tab unusable on the common case; the hole bars
        simply carry no scored row.
        """
        holed = bench.copy()
        holed = holed.drop(index=holed.index[2000:2033]).reset_index(drop=True)
        pipe = build_residual_pipeline(
            stock, holed, length=60,
            spec=ResidualSpec("excess"), timeframe="1m",
        )
        assert pipe.ready, pipe.warnings
        pos = pipe.matrix_positions
        assert pos is not None
        assert (np.diff(pos) > 1).any(), "the hole must be present in the mapping"
        # Hole bars are on the tape but unscored.
        hole_bar = int(pos[np.flatnonzero(np.diff(pos) > 1)[0]] + 1)
        assert not pipe.is_scored_bar(hole_bar)
        assert np.isnan(pipe.residual_returns[hole_bar])
        # Translation is exact on both sides of the hole.
        for row in (0, pos.size // 2, pos.size - 1):
            assert pipe.bar_index(row) == int(pos[row])
            assert pipe.matrix_index(int(pos[row])) == row

    def test_matches_are_consecutive_scored_rows(self, stock, bench):
        """A matched window is 60 consecutive *scored* rows, hole or not.

        In bar space such a window can straddle the hole -- its scored rows
        are consecutive in ``matrix`` while the hole bars between them carry
        no residual and are simply not part of the window.  That is the
        correct semantics: the window was scored on 60 residual bars that
        exist, in order.
        """
        holed = bench.drop(index=bench.index[2000:2033]).reset_index(drop=True)
        pipe = build_residual_pipeline(
            stock, holed, length=60,
            spec=ResidualSpec("excess"), timeframe="1m",
        )
        assert pipe.ready
        result = pipe.match(pipe.query_latest(), k=10)
        assert result.matches
        for m in result.matches:
            rows = [pipe.matrix_index(b) for b in range(m.start, m.stop)
                    if pipe.is_scored_bar(b)]
            assert len(rows) == 60
            assert rows == list(range(rows[0], rows[0] + 60))
