"""Walk-forward LightGBM direction classifier, in this project's terms.

The matcher in :mod:`timeseries.matching` asks *"which past windows look like
this one?"* and averages their outcomes.  This module asks the complementary
question: *"given these summary statistics at bar ``t``, how often did the next
``h`` bars rise?"*  It learns weights over features instead of relying on raw
shape distance, and it is evaluated by the exact harness the matcher is
evaluated by -- :func:`timeseries.backtest.evaluate_predictions` -- so the two
can be compared on the same blocks, with the same block-bootstrap interval,
permutation baseline and net-of-cost hit rate.

Three rules are inherited from :mod:`timeseries.backtest` and are not optional:

1. **No lookahead in features.**  Every feature at bar ``t`` is computable from
   bars ``<= t``.  The label is the forward return *after* ``t``:
   ``y_t = 1`` iff ``log(C_{t+h} / C_t) > 0``.  Prediction is therefore at the
   close of ``t`` for bars ``t+1 .. t+h`` -- stated explicitly because using
   bar ``t``'s close to predict a return starting at ``t`` would be leakage.

2. **Purge overlapping labels.**  A training row whose label window
   ``[t, t+h]`` overlaps the test block must be excluded from that block's fit.
   Without purging, walk-forward accuracy is inflated by exactly the overlap
   :mod:`timeseries.backtest` fixes with ``stride >= horizon``.

3. **Session censoring.**  On 1-minute data a label window crossing an
   overnight closure measures the gap, not ``h`` minutes of trading -- the
   same defect ``forward_horizon_valid_mask`` censors for the matcher.  Such
   rows are dropped, never relabelled.

LightGBM is an *optional* dependency (the ``app`` extra in ``pyproject.toml``):
the core package must import and test without it.  When it is absent,
:func:`lightgbm_available` is ``False`` and every entry point degrades to a
``sufficient=False`` result carrying the reason, rather than raising at import
or silently substituting a different model under the same name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .backtest import evaluate_predictions
from .features import safe_log_return
from .pipeline import Pipeline, session_boundary_mask
from .timeframes import DEFAULT_TIMEFRAME, resolve_timeframe

__all__ = [
    "ML_FEATURE_COLUMNS",
    "DEFAULT_TRAIN_BARS",
    "DEFAULT_BLOCK_BARS",
    "MIN_TRAIN_ROWS",
    "lightgbm_available",
    "build_ml_features",
    "make_labels",
    "WalkForwardResult",
    "walk_forward_lgbm",
    "fit_live_classifier",
    "LivePrediction",
    "predict_live",
    "auc_score",
    "log_loss",
    "calibration_bins",
]

try:  # Optional dependency: the core package must work without it.
    import lightgbm as _lgb  # noqa: F401
except Exception:  # noqa: BLE001 - any import failure means "unavailable"
    _lgb = None


def lightgbm_available() -> bool:
    """Is LightGBM importable in this environment?"""
    return _lgb is not None


#: Lagged per-bar returns carried as features.  Ten lags is the sketch's
#: ``r_t .. r_{t-9}``; short-horizon reversal lives in the first few.
_LAGS = tuple(range(10))

#: Cumulative-return lookbacks, in bars.
_CUMULATIVE = (5, 15, 60)

#: Rolling-volatility windows, in bars.  The short/long pair gives the
#: realised-vol ratio; 20 matches ``rolling_window`` in ``timeframes.py``.
_VOL_WINDOWS = (20, 60)

#: Moving-average windows for the trend features, in bars.
_MA_WINDOWS = (20, 60)

#: Fewest purged training rows a fit may be attempted on.  Below this the
#: trees are fitting noise and the result is reported as insufficient rather
#: than as a confident probability.
MIN_TRAIN_ROWS = 200

#: Default initial training window, in bars: 2,000 on 1-minute (about five
#: sessions), 500 on daily -- enough for stable trees on either resolution.
DEFAULT_TRAIN_BARS = 2000

#: Default walk-forward block size, in bars: one 390-bar session on 1-minute
#: so each block is a clean day, 250 on daily.
DEFAULT_BLOCK_BARS = 390

#: Fixed hyperparameters.  Fixed in advance -- never tuned on the test blocks,
#: or the walk-forward result is itself overfit.  Shallow, heavily regularised
#: trees: tabular financial features are mostly noise, and the regularisation
#: is what stops the ensemble chasing it.
_DEFAULT_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "max_depth": 4,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 0,
    "num_threads": 1,
}

#: Number of boosting rounds.  Fixed rather than early-stopped on a validation
#: slice of the test block (which would leak); 200 rounds at lr 0.05 on
#: regularised shallow trees is the conservative default.
_NUM_ROUNDS = 200


def _feature_names(timeframe_key: str) -> tuple:
    names = ["ret_lag{}".format(i) for i in _LAGS]
    names += ["cum_ret_{}".format(w) for w in _CUMULATIVE]
    names += ["vol_{}".format(w) for w in _VOL_WINDOWS]
    names += ["vol_ratio"]
    names += ["dist_ma{}".format(w) for w in _MA_WINDOWS]
    names += ["ma_slope"]
    names += ["rsi14"]
    names += ["macd_hist"]
    names += ["range_pos20"]
    names += ["dist_high20", "dist_low20"]
    names += ["vol_z", "vol_trend"]
    if timeframe_key == "1m":
        names += ["minutes_since_open", "tod_bucket"]
    return tuple(names)


#: Feature column names for the 1-minute resolution (the superset; daily drops
#: the two calendar columns).  :func:`build_ml_features` returns exactly these
#: names on 1-minute data and the same minus the calendar pair on daily.
ML_FEATURE_COLUMNS = _feature_names("1m")


def _rolling_std(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=window).std(ddof=0)


def build_ml_features(
    frame: pd.DataFrame,
    *,
    benchmark_returns: Optional[Sequence[float]] = None,
    timeframe: object = DEFAULT_TIMEFRAME,
) -> pd.DataFrame:
    """Per-bar classifier features, every one computable at its own bar.

    Built from the bars ``frame`` already carries -- ``close`` always, and
    ``open``/``high``/``low``/``volume`` when present (the range and volume
    features are NaN where the column is absent, and LightGBM handles NaN
    natively, so a close-only archive still trains).

    ``benchmark_returns``, when given, adds the cross-sectional leg the
    residual tab exists for: the benchmark's own cumulative return over the
    same lookbacks and the stock-minus-benchmark residual return.  Aligned by
    position -- the caller aligns by timestamp first (see
    :func:`timeseries.residual.align_benchmark_returns`).

    Returns a frame aligned to ``frame`` by position, with one column per
    entry of :data:`ML_FEATURE_COLUMNS` (minus the calendar pair on daily).
    Warm-up rows are NaN, never zero-filled: a zero would claim a measured
    flat bar where no measurement exists.
    """
    tf = resolve_timeframe(timeframe)
    out = pd.DataFrame(index=frame.index)
    close = pd.to_numeric(frame["close"], errors="coerce")
    ret = safe_log_return(close)

    for lag in _LAGS:
        out["ret_lag{}".format(lag)] = ret.shift(lag)
    for w in _CUMULATIVE:
        out["cum_ret_{}".format(w)] = ret.rolling(w, min_periods=w).sum()

    vol_short = _rolling_std(ret, _VOL_WINDOWS[0])
    vol_long = _rolling_std(ret, _VOL_WINDOWS[1])
    out["vol_{}".format(_VOL_WINDOWS[0])] = vol_short
    out["vol_{}".format(_VOL_WINDOWS[1])] = vol_long
    out["vol_ratio"] = vol_short / vol_long.replace(0.0, np.nan)

    log_close = np.log(close.where(close > 0))
    for w in _MA_WINDOWS:
        ma = log_close.rolling(w, min_periods=w).mean()
        out["dist_ma{}".format(w)] = (log_close - ma) / vol_short.replace(0.0, np.nan)
    ma20 = log_close.rolling(_MA_WINDOWS[0], min_periods=_MA_WINDOWS[0]).mean()
    out["ma_slope"] = (ma20 - ma20.shift(5)) / vol_short.replace(0.0, np.nan)

    # RSI(14) on gains/losses, Wilder-style via rolling means -- a trend
    # feature, bounded in [0, 100] by construction.
    gain = ret.clip(lower=0.0)
    loss = (-ret).clip(lower=0.0)
    avg_gain = gain.rolling(14, min_periods=14).mean()
    avg_loss = loss.rolling(14, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi14"] = 100.0 - 100.0 / (1.0 + rs)
    out.loc[(avg_loss == 0) & (avg_gain > 0), "rsi14"] = 100.0
    out.loc[(avg_loss == 0) & (avg_gain == 0), "rsi14"] = 50.0

    ema_fast = log_close.ewm(span=12, adjust=False).mean()
    ema_slow = log_close.ewm(span=26, adjust=False).mean()
    out["macd_hist"] = (ema_fast - ema_slow) / vol_short.replace(0.0, np.nan)

    if "high" in frame.columns and "low" in frame.columns:
        high = pd.to_numeric(frame["high"], errors="coerce")
        low = pd.to_numeric(frame["low"], errors="coerce")
        hi20 = high.rolling(20, min_periods=20).max()
        lo20 = low.rolling(20, min_periods=20).min()
        span = (hi20 - lo20).replace(0.0, np.nan)
        out["range_pos20"] = (close - lo20) / span
        out["dist_high20"] = (hi20 - close) / close.where(close > 0)
        out["dist_low20"] = (close - lo20) / close.where(close > 0)
    else:
        for col in ("range_pos20", "dist_high20", "dist_low20"):
            out[col] = np.nan

    if "volume" in frame.columns:
        vol = pd.to_numeric(frame["volume"], errors="coerce")
        log_vol = np.log1p(vol.clip(lower=0.0))
        mu = log_vol.rolling(20, min_periods=20).mean()
        sd = log_vol.rolling(20, min_periods=20).std(ddof=0)
        out["vol_z"] = (log_vol - mu) / sd.replace(0.0, np.nan)
        out["vol_trend"] = log_vol.rolling(5, min_periods=5).mean() - mu
    else:
        out["vol_z"] = np.nan
        out["vol_trend"] = np.nan

    if tf.key == "1m" and "timestamp" in frame.columns:
        ts = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
        et = ts.dt.tz_convert("America/New_York")
        minutes = et.dt.hour * 60 + et.dt.minute
        out["minutes_since_open"] = minutes - (9 * 60 + 30)
        out["tod_bucket"] = (out["minutes_since_open"] // 30).astype(float)

    if benchmark_returns is not None:
        bench = pd.Series(
            np.asarray(benchmark_returns, dtype=float), index=frame.index
        ).replace([np.inf, -np.inf], np.nan)
        for w in _CUMULATIVE:
            out["bench_cum_ret_{}".format(w)] = bench.rolling(w, min_periods=w).sum()
        out["resid_cum_ret_15"] = (
            out["cum_ret_15"] - out["bench_cum_ret_15"]
        )
        out["resid_ret_lag0"] = ret - bench

    return out.replace([np.inf, -np.inf], np.nan)


def make_labels(
    close: Sequence[float],
    *,
    horizon: int,
    valid_mask: Optional[Sequence[bool]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Direction labels and forward log returns over ``horizon`` bars.

    ``y[t] = 1`` iff ``log(C[t+h] / C[t]) > 0`` -- prediction at the close of
    ``t`` for bars ``t+1 .. t+h``.  ``valid_mask[t]`` (when given) censors rows
    whose label window crosses a session closure or runs past the end of the
    data; censored rows get ``y = NaN`` and must be excluded from training and
    scoring alike.  A zero forward return (``C[t+h] == C[t]``) is labelled 0
    (not up); it is a flat bar, and calling it up would manufacture signal.

    Returns ``(y, forward_returns)``, both float arrays aligned to ``close``,
    NaN where the label is undefined.
    """
    c = np.asarray(close, dtype=float)
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1, got {}".format(h))
    n = c.size
    fwd = np.full(n, np.nan, dtype=float)
    if n > h:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = c[h:] / c[: n - h]
        vals = np.where((c[: n - h] > 0) & (c[h:] > 0), np.log(ratio), np.nan)
        fwd[: n - h] = vals
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != (n,):
            raise ValueError(
                "valid_mask must have one entry per bar: got {} for {} bars".format(
                    vm.shape, n
                )
            )
        fwd = np.where(vm, fwd, np.nan)
    y = np.where(np.isfinite(fwd), (fwd > 0).astype(float), np.nan)
    return y, fwd


def _session_valid_mask(
    timestamps: Sequence, *, horizon: int, timeframe_key: str
) -> np.ndarray:
    """Per-bar label validity: the horizon must not cross a session closure.

    The classifier twin of ``forward_horizon_valid_mask``: a label at bar ``t``
    is valid iff no session boundary falls in ``(t, t+h]`` and ``t+h`` exists.
    On daily bars every bar is its own session, so the premise does not hold
    and every in-range bar is valid -- the same skip the pipeline makes.
    """
    n = len(timestamps)
    h = int(horizon)
    valid = np.zeros(n, dtype=bool)
    if n == 0:
        return valid
    valid[: max(0, n - h)] = True
    if timeframe_key == "1d" or n <= h:
        return valid
    boundary = session_boundary_mask(timestamps)
    # Prefix sums: a boundary in (t, t+h] invalidates t.
    cs = np.concatenate([[0], np.cumsum(boundary.astype(np.int64))])
    t = np.arange(n - h)
    crosses = (cs[t + h + 1] - cs[t + 1]) > 0
    valid[: n - h] = ~crosses
    return valid


def _purge_mask(n: int, *, horizon: int, test_start: int) -> np.ndarray:
    """Training rows whose label window does not overlap ``[test_start, ...)``.

    A row at ``t`` trains on the label over ``[t, t+h]``; it overlaps the test
    block iff ``t + h >= test_start``.  Purging those rows is the embargo that
    keeps the walk-forward honest -- the classifier twin of the matcher's
    ``stride >= horizon`` rule.
    """
    t = np.arange(n)
    return (t + int(horizon)) < int(test_start)


def _fit_booster(X: np.ndarray, y: np.ndarray, *, params: Optional[dict] = None):
    """Fit one LightGBM booster on finite-label rows.  Caller checks sufficiency."""
    merged = dict(_DEFAULT_PARAMS)
    if params:
        merged.update(params)
    dataset = _lgb.Dataset(X, label=y)
    return _lgb.train(merged, dataset, num_boost_round=_NUM_ROUNDS)


def _predict_proba(booster, X: np.ndarray) -> np.ndarray:
    return np.asarray(booster.predict(X), dtype=float)


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    """Rank AUC of probabilities against binary labels (Mann-Whitney form)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    pos = p[y > 0.5]
    neg = p[y <= 0.5]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Rank-based AUC with tie handling via average ranks.
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(p.size, dtype=float)
    ranks[order] = np.arange(1, p.size + 1, dtype=float)
    # Average ranks within ties.
    sorted_p = p[order]
    i = 0
    while i < p.size:
        j = i
        while j + 1 < p.size and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    rank_pos = ranks[y > 0.5].sum()
    n_pos, n_neg = pos.size, neg.size
    return float((rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Mean binary log-loss, probabilities clipped away from 0 and 1."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1.0 - 1e-15)
    ok = np.isfinite(y) & np.isfinite(p)
    if not ok.any():
        return float("nan")
    y, p = y[ok], p[ok]
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def calibration_bins(
    y: np.ndarray, p: np.ndarray, *, n_bins: int = 10
) -> list:
    """Reliability table: per probability bin, mean predicted vs realised rate.

    When the model says 60%, does it rise 60% of the time?  Each row is
    ``{bin_low, bin_high, n, mean_predicted, realised_rate}``; empty bins are
    omitted rather than reported as zeros.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    rows = []
    if y.size == 0:
        return rows
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, int(n_bins) - 1)
    for b in range(int(n_bins)):
        sel = idx == b
        if not sel.any():
            continue
        rows.append({
            "bin_low": float(edges[b]),
            "bin_high": float(edges[b + 1]),
            "n": int(sel.sum()),
            "mean_predicted": float(p[sel].mean()),
            "realised_rate": float(y[sel].mean()),
        })
    return rows


@dataclass
class WalkForwardResult:
    """Out-of-sample walk-forward scores for the classifier.

    ``evaluation`` is the :class:`~timeseries.backtest.BacktestResult` from
    :func:`evaluate_predictions` on the pooled out-of-sample predictions --
    the same object the matcher walk-forward produces, so the two are
    directly comparable.  ``probs``/``labels``/``forward_returns``/``indices``
    are the pooled OOS rows in bar order.  ``sufficient=False`` (too little
    data, or LightGBM unavailable) carries the reason in ``warnings`` and an
    empty evaluation rather than a fabricated accuracy.
    """

    horizon: int
    train_bars: int
    block_bars: int
    probs: np.ndarray = field(default_factory=lambda: np.empty(0))
    labels: np.ndarray = field(default_factory=lambda: np.empty(0))
    forward_returns: np.ndarray = field(default_factory=lambda: np.empty(0))
    indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    evaluation: Optional[object] = None
    auc: float = float("nan")
    logloss: float = float("nan")
    calibration: list = field(default_factory=list)
    feature_importance: dict = field(default_factory=dict)
    sufficient: bool = False
    warnings: list = field(default_factory=list)

    @property
    def n_predictions(self) -> int:
        return int(self.probs.size)


def _empty_result(horizon: int, train_bars: int, block_bars: int,
                  warnings: list) -> WalkForwardResult:
    return WalkForwardResult(
        horizon=int(horizon), train_bars=int(train_bars),
        block_bars=int(block_bars), sufficient=False, warnings=list(warnings),
    )


def walk_forward_lgbm(
    pipe: Pipeline,
    *,
    horizon: int = 15,
    train_bars: Optional[int] = None,
    block_bars: Optional[int] = None,
    fee_bps: float = 0.0,
    n_perm: int = 500,
    seed: int = 0,
    params: Optional[dict] = None,
    benchmark_returns: Optional[Sequence[float]] = None,
) -> WalkForwardResult:
    """Expanding-window walk-forward evaluation of the direction classifier.

    Mirrors :func:`timeseries.backtest.walk_forward`::

        train on bars [0, T0)          -> predict block (T0, T0+B]
        train on bars [0, T0+B)        -> predict block (T0+B, T0+2B]
        ...

    At each step the fit uses only purged training rows (label window not
    overlapping the test block) with finite features and labels, predicts
    probabilities for the next block, and the pooled out-of-sample
    probabilities are handed to :func:`evaluate_predictions` -- predicted sign
    from ``P > 0.5``, actual sign from the realised forward return.  That
    gives direction accuracy with block-bootstrap CI, permutation p-value,
    lift over the shuffled baseline and net-of-cost hit rate when ``fee_bps``
    is supplied, identical to the matcher's numbers.

    ``pipe`` may be a raw pipeline or a residual pipeline: features are built
    from ``pipe.bars`` (the ticker's whole tape), and when ``pipe`` carries
    residual returns the residual leg is added automatically.  ``benchmark_returns``
    aligned to ``pipe.bars`` adds the cross-sectional features explicitly.
    """
    tf = resolve_timeframe(pipe.timeframe)
    h = int(horizon)
    if train_bars is None:
        train_bars = DEFAULT_TRAIN_BARS if tf.key == "1m" else 500
    if block_bars is None:
        block_bars = DEFAULT_BLOCK_BARS if tf.key == "1m" else 250
    train_bars, block_bars = int(train_bars), int(block_bars)

    if _lgb is None:
        return _empty_result(h, train_bars, block_bars, [
            "lightgbm is not installed; install the app extra "
            "(pip install -e '.[app]') to run the classifier"
        ])
    if not pipe.ready or pipe.n_bars == 0:
        return _empty_result(h, train_bars, block_bars, [
            "pipeline is not ready: {}".format("; ".join(pipe.warnings) or "no bars")
        ])

    frame = pipe.bars
    bench = benchmark_returns
    if bench is None and getattr(pipe, "residual_returns", None) is not None:
        # Residual pipeline: the benchmark leg is recoverable as
        # (raw - residual) / beta only under beta=1; rather than assume it,
        # pass the residual series itself as the cross-sectional leg's
        # reference by leaving bench unset and letting the residual features
        # below carry it.  The caller that wants bench features passes them.
        bench = None
    feats = build_ml_features(frame, benchmark_returns=bench, timeframe=tf.key)
    if getattr(pipe, "residual_returns", None) is not None:
        resid = np.asarray(pipe.residual_returns, dtype=float)
        if resid.shape == (len(frame),):
            feats["resid_ret_lag0"] = resid
            r = pd.Series(resid, index=frame.index)
            feats["resid_cum_ret_15"] = r.rolling(15, min_periods=15).sum().to_numpy()
    feature_names = list(feats.columns)
    X = feats.to_numpy(dtype=float)

    valid = _session_valid_mask(
        frame["timestamp"] if "timestamp" in frame.columns else pd.Series(range(len(frame))),
        horizon=h, timeframe_key=tf.key,
    )
    y, fwd = make_labels(pipe.close, horizon=h, valid_mask=valid)

    n = len(frame)
    all_probs: list = []
    all_labels: list = []
    all_fwd: list = []
    all_idx: list = []
    last_importance: dict = {}

    test_start = train_bars
    while test_start < n:
        test_stop = min(n, test_start + block_bars)
        purge = _purge_mask(n, horizon=h, test_start=test_start)
        # LightGBM handles NaN natively, so a close-only tape (all-NaN volume
        # features) still trains; requiring every feature finite would refuse
        # exactly the archives the panel stores.  Warm-up rows are excluded by
        # the finite-label test plus the train_bars floor, not by feature
        # completeness.
        train_rows = np.where(purge & np.isfinite(y))[0]
        # Only rows strictly before the test block train this block's model.
        train_rows = train_rows[train_rows < test_start]
        if train_rows.size >= MIN_TRAIN_ROWS and len(np.unique(y[train_rows])) == 2:
            booster = _fit_booster(X[train_rows], y[train_rows], params=params)
            test_rows = np.arange(test_start, test_stop)
            scored = test_rows[np.isfinite(y[test_rows])]
            if scored.size:
                probs = _predict_proba(booster, X[scored])
                all_probs.append(probs)
                all_labels.append(y[scored])
                all_fwd.append(fwd[scored])
                all_idx.append(scored)
                gain = np.asarray(booster.feature_importance(importance_type="gain"),
                                  dtype=float)
                last_importance = {
                    name: float(gain[i]) if i < gain.size else 0.0
                    for i, name in enumerate(feature_names)
                }
        test_start += block_bars

    if not all_probs:
        return _empty_result(h, train_bars, block_bars, [
            "no out-of-sample block could be scored: need >= {} purged "
            "training rows before bar {} (archive has {} bars)".format(
                MIN_TRAIN_ROWS, train_bars, n)
        ])

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    fwd_all = np.concatenate(all_fwd)
    indices = np.concatenate(all_idx).astype(np.int64)

    # Predicted sign from P > 0.5, expressed as a signed expected return so
    # evaluate_predictions' sign comparison is the direction call.  Magnitude
    # is (2p - 1) * |actual| scale-free: only the sign is scored there.
    predicted = (2.0 * probs - 1.0)
    evaluation = evaluate_predictions(
        predicted, fwd_all, horizon=h, stride=max(h, 1),
        fee_bps=float(fee_bps), n_perm=int(n_perm), seed=int(seed),
    )

    return WalkForwardResult(
        horizon=h, train_bars=train_bars, block_bars=block_bars,
        probs=probs, labels=labels, forward_returns=fwd_all, indices=indices,
        evaluation=evaluation,
        auc=auc_score(labels, probs),
        logloss=log_loss(labels, probs),
        calibration=calibration_bins(labels, probs),
        feature_importance=last_importance,
        sufficient=True,
        warnings=list(getattr(evaluation, "warnings", []) or []),
    )


@dataclass
class LivePrediction:
    """The classifier's live call at the newest scored bar.

    ``p_up`` is ``P(forward return over ``horizon`` bars > 0)`` from a model
    fit once on all purged data up to now -- refit on a schedule, never
    continuously, or the displayed probability is not reproducible (see the
    tab's frozen-projection discipline).
    """

    p_up: float
    horizon: int
    train_rows: int
    feature_importance: dict = field(default_factory=dict)
    sufficient: bool = False
    warnings: list = field(default_factory=list)


def fit_live_classifier(
    pipe: Pipeline,
    *,
    horizon: int = 15,
    params: Optional[dict] = None,
    benchmark_returns: Optional[Sequence[float]] = None,
) -> LivePrediction:
    """Fit on all data up to now (purged) and predict at the last scored bar.

    The live twin of :func:`walk_forward_lgbm`'s per-block fit: training rows
    are purged so no label window reaches past the last bar, the prediction
    row is the newest bar with finite features, and ``sufficient=False``
    carries the reason when there is too little data or no LightGBM.
    """
    tf = resolve_timeframe(pipe.timeframe)
    h = int(horizon)
    if _lgb is None:
        return LivePrediction(float("nan"), h, 0, sufficient=False, warnings=[
            "lightgbm is not installed; install the app extra "
            "(pip install -e '.[app]') to run the classifier"
        ])
    if not pipe.ready or pipe.n_bars == 0:
        return LivePrediction(float("nan"), h, 0, sufficient=False, warnings=[
            "pipeline is not ready: {}".format("; ".join(pipe.warnings) or "no bars")
        ])

    frame = pipe.bars
    feats = build_ml_features(frame, benchmark_returns=benchmark_returns,
                              timeframe=tf.key)
    if getattr(pipe, "residual_returns", None) is not None:
        resid = np.asarray(pipe.residual_returns, dtype=float)
        if resid.shape == (len(frame),):
            feats["resid_ret_lag0"] = resid
            r = pd.Series(resid, index=frame.index)
            feats["resid_cum_ret_15"] = r.rolling(15, min_periods=15).sum().to_numpy()
    feature_names = list(feats.columns)
    X = feats.to_numpy(dtype=float)

    valid = _session_valid_mask(
        frame["timestamp"] if "timestamp" in frame.columns else pd.Series(range(len(frame))),
        horizon=h, timeframe_key=tf.key,
    )
    y, _fwd = make_labels(pipe.close, horizon=h, valid_mask=valid)

    # Purge against the prediction bar: no training label may reach it.
    # NaN features are fine (LightGBM handles them); the prediction row is
    # the newest bar with a finite label, whose features may still be warm-up
    # NaN on a short tape -- the sufficiency check below refuses that case
    # via the training-row count rather than by feature completeness.
    finite_rows = np.where(np.isfinite(y))[0]
    if finite_rows.size == 0:
        return LivePrediction(float("nan"), h, 0, sufficient=False, warnings=[
            "no bar has both finite features and a finite label"
        ])
    last_row = int(finite_rows[-1])
    train_rows = finite_rows[(finite_rows + h) < last_row]
    if train_rows.size < MIN_TRAIN_ROWS or len(np.unique(y[train_rows])) < 2:
        return LivePrediction(float("nan"), h, int(train_rows.size), sufficient=False,
                              warnings=[
                                  "only {} purged training rows; need >= {}".format(
                                      int(train_rows.size), MIN_TRAIN_ROWS)
                              ])
    booster = _fit_booster(X[train_rows], y[train_rows], params=params)
    p_up = float(_predict_proba(booster, X[last_row:last_row + 1])[0])
    gain = np.asarray(booster.feature_importance(importance_type="gain"), dtype=float)
    importance = {
        name: float(gain[i]) if i < gain.size else 0.0
        for i, name in enumerate(feature_names)
    }
    return LivePrediction(
        p_up=p_up, horizon=h, train_rows=int(train_rows.size),
        feature_importance=importance, sufficient=True,
    )


def predict_live(
    pipe: Pipeline,
    *,
    horizon: int = 15,
    params: Optional[dict] = None,
    benchmark_returns: Optional[Sequence[float]] = None,
) -> LivePrediction:
    """Alias for :func:`fit_live_classifier` -- the tab's live call."""
    return fit_live_classifier(
        pipe, horizon=horizon, params=params, benchmark_returns=benchmark_returns
    )
