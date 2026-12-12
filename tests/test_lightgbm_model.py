"""Tests for the walk-forward LightGBM direction classifier.

The classifier's promises are the same three the matcher backtest makes --
no lookahead, purged labels, session-censored horizons -- plus the one this
module adds: when LightGBM is absent the result is a stated
``sufficient=False`` verdict, never a fabricated accuracy or a silent
fallback model.  The walk-forward tests therefore run on synthetic
session-structured bars (``session_bars``) and assert the *structure* --
out-of-sample indices, purge, censoring -- rather than any accuracy number,
which on a random walk is noise by construction.
"""

from __future__ import annotations

import numpy as np
import pytest

from timeseries import lightgbm_model as L
from timeseries.pipeline import Pipeline
from timeseries.residual import ResidualSpec, build_residual_pipeline

from session_bars import session_bars


def _pipe(n_bars: int = 4290, seed: int = 11) -> Pipeline:
    return Pipeline.from_frame(session_bars(n_bars, seed=seed), length=60,
                               timeframe="1m")


class TestFeatures:
    def test_every_feature_is_computable_at_its_own_bar(self):
        """No lookahead: truncating the tape must not change earlier features."""
        frame = session_bars(1170, seed=11)
        full = L.build_ml_features(frame, timeframe="1m")
        cut = L.build_ml_features(frame.iloc[:800].reset_index(drop=True),
                                  timeframe="1m")
        common = full.iloc[:800].reset_index(drop=True)
        for col in full.columns:
            a = common[col].to_numpy(dtype=float)
            b = cut[col].to_numpy(dtype=float)
            both = np.isfinite(a) & np.isfinite(b)
            assert np.allclose(a[both], b[both], atol=1e-12), col

    def test_daily_drops_the_calendar_pair(self):
        frame = session_bars(390, seed=3)
        feats = L.build_ml_features(frame, timeframe="1d")
        assert "minutes_since_open" not in feats.columns
        assert "tod_bucket" not in feats.columns
        assert "ret_lag0" in feats.columns

    def test_close_only_tape_still_builds(self):
        """A close-only archive has all-NaN volume features, not an error."""
        frame = session_bars(390, seed=3)[["timestamp", "close"]]
        feats = L.build_ml_features(frame, timeframe="1m")
        assert feats["vol_z"].isna().all()
        assert feats["ret_lag0"].notna().sum() > 300


class TestLabels:
    def test_label_is_the_forward_return_after_the_bar(self):
        close = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
        y, fwd = L.make_labels(close, horizon=2)
        # y[0]: log(102/100) > 0; y[2]: log(104/102) > 0; y[3:] undefined.
        assert y[0] == 1.0 and y[2] == 1.0
        assert np.isnan(y[3]) and np.isnan(fwd[4])
        assert fwd[0] == pytest.approx(np.log(102.0 / 100.0))

    def test_a_flat_forward_return_is_not_up(self):
        y, _ = L.make_labels(np.array([100.0, 100.0, 100.0]), horizon=1)
        assert y[0] == 0.0

    def test_the_valid_mask_censors_rows(self):
        close = np.array([100.0, 101.0, 102.0, 103.0])
        mask = np.array([True, False, True, True])
        y, fwd = L.make_labels(close, horizon=1, valid_mask=mask)
        assert np.isnan(y[1]) and np.isnan(fwd[1])
        assert y[0] == 1.0

    def test_session_censoring_drops_overnight_labels(self):
        """A label whose horizon crosses the close measures the gap, not trading."""
        frame = session_bars(780, seed=5)  # two full sessions
        valid = L._session_valid_mask(frame["timestamp"], horizon=15,
                                      timeframe_key="1m")
        # The last 15 bars of session 1 (indices 375..389) cross into session 2.
        assert not valid[389]
        assert not valid[375]
        assert valid[100]
        # Daily: no interior to cross, every in-range bar is valid.
        daily_valid = L._session_valid_mask(frame["timestamp"], horizon=15,
                                            timeframe_key="1d")
        assert daily_valid[389]


class TestPurge:
    def test_no_training_label_overlaps_the_test_block(self):
        purge = L._purge_mask(1000, horizon=15, test_start=500)
        # t + h < 500  <=>  t < 485.
        assert purge[484]
        assert not purge[485]
        assert not purge[499]


class TestWalkForward:
    def test_predictions_are_out_of_sample_only(self):
        if not L.lightgbm_available():
            pytest.skip("lightgbm not installed")
        pipe = _pipe()
        res = L.walk_forward_lgbm(pipe, horizon=15, train_bars=2000,
                                  block_bars=390, n_perm=50)
        assert res.sufficient, res.warnings
        assert res.n_predictions > 0
        # No prediction index precedes the first test block.
        assert res.indices.min() >= 2000
        # Every scored row has a finite label and a probability in [0, 1].
        assert np.isfinite(res.labels).all()
        assert ((res.probs >= 0.0) & (res.probs <= 1.0)).all()
        # The evaluation is the shared harness's object.
        assert res.evaluation is not None
        assert res.evaluation.n_predictions == res.n_predictions
        assert res.evaluation.horizon == 15

    def test_too_little_data_is_a_verdict_not_a_number(self):
        pipe = _pipe(n_bars=390)
        res = L.walk_forward_lgbm(pipe, horizon=15, train_bars=2000,
                                  block_bars=390, n_perm=10)
        assert not res.sufficient
        assert res.n_predictions == 0
        assert res.warnings

    def test_a_residual_pipeline_carries_the_residual_leg(self):
        if not L.lightgbm_available():
            pytest.skip("lightgbm not installed")
        frame = session_bars(4290, seed=11)
        bench = session_bars(4290, seed=12)
        pipe = build_residual_pipeline(
            frame, bench, length=60, spec=ResidualSpec("excess"),
            timeframe="1m")
        assert pipe.ready
        res = L.walk_forward_lgbm(pipe, horizon=15, train_bars=2000,
                                  block_bars=390, n_perm=50)
        assert res.sufficient, res.warnings
        assert "resid_ret_lag0" in res.feature_importance


class TestLiveFit:
    def test_live_probability_is_in_range(self):
        if not L.lightgbm_available():
            pytest.skip("lightgbm not installed")
        live = L.fit_live_classifier(_pipe(), horizon=15)
        assert live.sufficient, live.warnings
        assert 0.0 <= live.p_up <= 1.0
        assert live.train_rows >= L.MIN_TRAIN_ROWS

    def test_short_tape_refuses(self):
        # session_bars rounds up to whole sessions, so the shortest tape it
        # makes is one 390-bar session -- which clears the 200-row floor.
        # Slice below one session instead: 150 bars cannot supply 200 purged
        # training rows at any horizon.
        frame = session_bars(390, seed=11).iloc[:150].reset_index(drop=True)
        pipe = Pipeline.from_frame(frame, length=60, timeframe="1m")
        live = L.fit_live_classifier(pipe, horizon=15)
        assert not live.sufficient
        assert live.warnings


class TestMetrics:
    def test_auc_of_a_perfect_ranking_is_one(self):
        y = np.array([0.0, 0.0, 1.0, 1.0])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        assert L.auc_score(y, p) == pytest.approx(1.0)
        assert L.auc_score(y, p[::-1]) == pytest.approx(0.0)

    def test_calibration_bins_report_realised_rates(self):
        y = np.array([0.0, 1.0, 1.0, 1.0])
        p = np.array([0.05, 0.15, 0.85, 0.95])
        rows = L.calibration_bins(y, p, n_bins=10)
        assert rows[0]["n"] == 1
        assert rows[0]["realised_rate"] == 0.0
        assert rows[-1]["realised_rate"] == 1.0


class TestMissingLightgbmDegrades:
    def test_absence_is_a_stated_verdict(self, monkeypatch):
        monkeypatch.setattr(L, "_lgb", None)
        assert not L.lightgbm_available()
        res = L.walk_forward_lgbm(_pipe(), horizon=15, n_perm=10)
        assert not res.sufficient
        assert any("lightgbm" in w.lower() for w in res.warnings)
        live = L.fit_live_classifier(_pipe(), horizon=15)
        assert not live.sufficient
        assert any("lightgbm" in w.lower() for w in live.warnings)
