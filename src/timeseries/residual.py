"""Residual (idiosyncratic) matching: match on what the benchmark cannot explain.

Raw matching scores a ticker's own log returns, so for a large-cap most of any
window's shape is the market's shape.  Over 60 bars an NVDA window up +2.0% with
QQQ up +1.5% and beta ~1.2 is expected to be up +1.8% -- a residual of +0.2%, flat
and unremarkable -- while raw matching sees a strong uptrend and spends its
distance budget re-finding big market days.  The top matches are then often
windows from the same few sessions: one market event wearing fifty hats.

This module residualises first and matches second::

    r_i,t = alpha_i + beta_i * r_m,t + eps_i,t
    eps_i,t = r_i,t - beta_hat_i,t-1 * r_m,t

and builds the same two feature legs from ``eps`` that
:mod:`timeseries.features` builds from raw returns.  The scorer is untouched --
``matrix_profile.py`` and ``matching.py`` operate on any contiguous series -- so
a residual pipeline is an ordinary :class:`~timeseries.pipeline.Pipeline` whose
matrix happens to be residual features and whose amplitude term is measured on
the residual move (see :attr:`Pipeline.amplitude_returns`).

Three variants, in increasing estimation risk:

* **Excess return** (``beta = 1``): ``eps = r_i - r_m``.  No estimation error;
  the minimal first version.
* **Regression residual**: ``eps = r_i - beta_hat * r_m`` with a trailing-only
  ``beta_hat`` shrunk toward 1.  A full-sample beta would leak the future into
  every historical residual, so the estimate at bar ``t`` uses only bars before
  ``t`` -- the same no-peeking rule the backtest enforces.
* **Sector-neutral**: ``eps = r_i - beta_m * r_m - beta_s * r_sector`` with both
  betas trailing-only and shrunk toward 1.  The sector series is supplied by the
  caller (a sector basket or a leave-one-out panel mean); this module does not
  fetch it.

Two forecast targets are reported by the caller: the forward residual (pure
idiosyncratic continuation) and the forward total return, recombined as
``beta * r_m_forward + eps_forward``.  :func:`residual_close_series` turns a
residual return series into the price-like series the existing
:func:`timeseries.forecast.forecast_paths` aggregates, so both targets reuse the
unchanged forecast machinery.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .features import build_residual_features, finalize_features, safe_log_return
from .pipeline import Pipeline, normalize_bars
from .timeframes import DEFAULT_TIMEFRAME, resolve_timeframe

__all__ = [
    "RESIDUAL_VARIANTS",
    "DEFAULT_BETA_WINDOW",
    "DEFAULT_BETA_SHRINKAGE",
    "ResidualSpec",
    "align_benchmark_returns",
    "trailing_betas",
    "residual_returns",
    "residual_close_series",
    "build_residual_pipeline",
]

#: The residual variants, in increasing estimation risk.  ``"excess"`` needs no
#: estimation at all; ``"regression"`` estimates one trailing beta; ``"sector"``
#: estimates two.
RESIDUAL_VARIANTS = ("excess", "regression", "sector")

#: Trailing bars used to estimate beta.  390 bars is one full 1-minute session --
#: long enough for a stable covariance, short enough to track a beta that jumps
#: around earnings.  On daily bars the same count is ~1.5 years of sessions,
#: which is the conventional daily-beta window scaled down; callers on daily
#: should pass a smaller window explicitly.
DEFAULT_BETA_WINDOW = 390

#: Shrinkage of the trailing beta toward 1: ``beta_used = (1 - s) * beta_hat + s``.
#: A noisy beta manufactures fake residuals -- every bar of benchmark noise the
#: estimate gets wrong lands in ``eps`` -- so the estimate is pulled a quarter of
#: the way to the no-estimation-error excess-return beta.
DEFAULT_BETA_SHRINKAGE = 0.25


@dataclass(frozen=True)
class ResidualSpec:
    """Which residual to build, and how its betas are estimated.

    Attributes
    ----------
    variant
        ``"excess"``, ``"regression"`` or ``"sector"`` -- see
        :data:`RESIDUAL_VARIANTS`.
    beta_window
        Trailing bars per beta estimate.  Ignored by ``"excess"``.
    shrinkage
        Pull toward 1 applied to every estimated beta, in ``[0, 1]``.  Ignored
        by ``"excess"``.
    """

    variant: str = "excess"
    beta_window: int = DEFAULT_BETA_WINDOW
    shrinkage: float = DEFAULT_BETA_SHRINKAGE

    def __post_init__(self) -> None:
        if self.variant not in RESIDUAL_VARIANTS:
            raise ValueError(
                "variant must be one of {}, got {!r}".format(RESIDUAL_VARIANTS, self.variant)
            )
        if int(self.beta_window) < 2:
            raise ValueError(
                "beta_window must be >= 2, got {}".format(self.beta_window)
            )
        if not 0.0 <= float(self.shrinkage) <= 1.0:
            raise ValueError(
                "shrinkage must be in [0, 1], got {}".format(self.shrinkage)
            )


def _log_returns_of(frame: pd.DataFrame) -> pd.Series:
    """Per-bar log returns of a bar frame, NaN where undefined.

    Prefers a ``log_return`` column the frame already carries (the panel archive
    stores one) and falls back to differencing the log close, mirroring
    :attr:`Pipeline.log_returns`.  Non-positive closes yield NaN rather than inf.
    """
    if "log_return" in frame.columns:
        r = pd.to_numeric(frame["log_return"], errors="coerce")
        return r.replace([np.inf, -np.inf], np.nan)
    return safe_log_return(frame["close"])


def align_benchmark_returns(
    bars: pd.DataFrame,
    benchmark: pd.DataFrame,
) -> pd.Series:
    """Benchmark log returns aligned to ``bars`` by timestamp.

    The benchmark's return at bar ``t`` is ``log(close_t / close_{t-1})`` over
    the benchmark's *own* consecutive bars, reindexed onto the ticker's
    timestamps.  A ticker bar with no benchmark bar at the same timestamp gets
    NaN -- never a neighbouring bar's return -- because a misaligned benchmark
    manufactures a residual out of the alignment error itself.

    Both frames are normalised first (UTC, sorted, de-duplicated), so the join
    is on the clock both series share rather than on positions that happen to
    line up today.
    """
    bench = normalize_bars(benchmark)
    if bench.empty or "close" not in bench.columns:
        return pd.Series(np.nan, index=bars.index, dtype=float)
    bench_ret = _log_returns_of(bench)
    bench_ret.index = pd.to_datetime(bench["timestamp"], utc=True)
    out = bench_ret.reindex(pd.to_datetime(bars["timestamp"], utc=True))
    out.index = bars.index
    return out.astype(float)


def trailing_betas(
    stock_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    *,
    window: int = DEFAULT_BETA_WINDOW,
    shrinkage: float = DEFAULT_BETA_SHRINKAGE,
) -> np.ndarray:
    """Trailing-only beta of stock on benchmark, shrunk toward 1.

    ``beta_hat[t]`` is estimated from bars ``[t - window, t)`` -- strictly before
    ``t`` -- so the residual at ``t`` never sees its own bar, let alone a future
    one.  A full-sample beta would leak the future into every historical
    residual; this is the walk-forward rule applied to feature construction.

    The estimate is ``cov(r_i, r_m) / var(r_m)`` over the trailing window using
    pairwise-finite bars, pulled toward 1 by ``shrinkage``:
    ``(1 - s) * beta_hat + s``.  Bars before a full window exists, and bars whose
    window has no benchmark variance, are NaN -- the caller treats them as
    "residual undefined" rather than as beta = 1 by stealth.
    """
    r_i = np.asarray(stock_returns, dtype=float)
    r_m = np.asarray(benchmark_returns, dtype=float)
    if r_i.shape != r_m.shape:
        raise ValueError(
            "stock and benchmark returns must align: got {} and {}".format(
                r_i.shape, r_m.shape
            )
        )
    window = int(window)
    if window < 2:
        raise ValueError("window must be >= 2, got {}".format(window))
    if not 0.0 <= float(shrinkage) <= 1.0:
        raise ValueError("shrinkage must be in [0, 1], got {}".format(shrinkage))

    n = r_i.size
    out = np.full(n, np.nan, dtype=float)
    if n <= window:
        return out

    finite = np.isfinite(r_i) & np.isfinite(r_m)
    x = np.where(finite, r_m, 0.0)
    y = np.where(finite, r_i, 0.0)
    cnt = np.concatenate([[0.0], np.cumsum(finite.astype(float))])
    sx = np.concatenate([[0.0], np.cumsum(x)])
    sy = np.concatenate([[0.0], np.cumsum(y)])
    sxx = np.concatenate([[0.0], np.cumsum(x * x)])
    sxy = np.concatenate([[0.0], np.cumsum(x * y)])

    # Window for bar t is [t - window, t): prefix sums up to t, minus up to t-window.
    t = np.arange(window, n, dtype=np.int64)
    lo = t - window
    c = cnt[t] - cnt[lo]
    ok = c >= 2
    if not ok.any():
        return out
    tt = t[ok]
    cc = c[ok]
    mx = (sx[tt] - sx[lo[ok]]) / cc
    my = (sy[tt] - sy[lo[ok]]) / cc
    var = (sxx[tt] - sxx[lo[ok]]) / cc - mx * mx
    cov = (sxy[tt] - sxy[lo[ok]]) / cc - mx * my
    beta = np.full(tt.size, np.nan, dtype=float)
    good = var > 1e-18
    beta[good] = cov[good] / var[good]
    beta = (1.0 - float(shrinkage)) * beta + float(shrinkage)
    out[tt] = beta
    return out


def residual_returns(
    stock_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    *,
    spec: Optional[ResidualSpec] = None,
    sector_returns: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Residual returns ``eps = r_i - beta_hat * r_m`` (minus the sector leg).

    ``beta_hat`` is trailing-only and shrunk toward 1 (see
    :func:`trailing_betas`); the excess variant fixes it at 1 with no estimation.
    The sector variant subtracts a second trailing leg,
    ``beta_s * r_sector``, estimated the same way on the residual left after the
    market leg -- sequential residualisation, so each beta is estimated against
    what the previous leg could not explain.

    NaN wherever any input is NaN or a beta is still warming up: an undefined
    residual must stay undefined rather than silently becoming the raw return.
    """
    spec = spec or ResidualSpec()
    r_i = np.asarray(stock_returns, dtype=float)
    r_m = np.asarray(benchmark_returns, dtype=float)
    if r_i.shape != r_m.shape:
        raise ValueError(
            "stock and benchmark returns must align: got {} and {}".format(
                r_i.shape, r_m.shape
            )
        )

    if spec.variant == "excess":
        beta_m = np.ones(r_i.shape, dtype=float)
    else:
        beta_m = trailing_betas(
            r_i, r_m, window=spec.beta_window, shrinkage=spec.shrinkage
        )
    eps = r_i - beta_m * r_m

    if spec.variant == "sector":
        if sector_returns is None:
            raise ValueError("the sector variant needs sector_returns")
        r_s = np.asarray(sector_returns, dtype=float)
        if r_s.shape != r_i.shape:
            raise ValueError(
                "sector returns must align with stock returns: got {} and {}".format(
                    r_s.shape, r_i.shape
                )
            )
        beta_s = trailing_betas(
            eps, r_s, window=spec.beta_window, shrinkage=spec.shrinkage
        )
        eps = eps - beta_s * r_s
    elif sector_returns is not None:
        raise ValueError("sector_returns is only used by the sector variant")

    return np.where(np.isfinite(eps), eps, np.nan)


def residual_close_series(resid: Sequence[float], start: float = 100.0) -> np.ndarray:
    """A price-like series whose log returns are the residual returns.

    ``forecast_paths`` aggregates forward paths as percent from an anchor close,
    so a residual forecast needs a close series to aggregate over.  Compounding
    ``eps`` from ``start`` gives one whose percent moves are the residual moves:
    ``close[t] / close[a] - 1`` is the cumulative residual return after ``a``.
    NaN residuals carry the last level forward (a missing bar contributes no
    move) rather than poisoning every later level with NaN.
    """
    eps = np.asarray(resid, dtype=float)
    steps = np.where(np.isfinite(eps), eps, 0.0)
    levels = float(start) * np.exp(np.cumsum(steps))
    if levels.size:
        levels[0] = float(start)
    return levels


def build_residual_pipeline(
    bars: pd.DataFrame,
    benchmark: pd.DataFrame,
    *,
    length: int = 60,
    spec: Optional[ResidualSpec] = None,
    sector: Optional[pd.DataFrame] = None,
    rolling: Optional[int] = None,
    timeframe: object = DEFAULT_TIMEFRAME,
) -> Pipeline:
    """A :class:`Pipeline` that matches on residual features over the ticker's tape.

    The returned pipeline's ``bars``/``close`` are the ticker's own *whole*
    tape (the chart draws real tape and the tape rolls exactly as on the Live
    tab, to the newest bar), its ``matrix`` is the residual feature matrix
    over the rows whose residual is defined, and its ``residual_returns`` are
    aligned to ``bars`` so the amplitude term measures the residual move.
    ``matrix_positions`` records where the scored rows sit inside ``bars``;
    see :attr:`Pipeline.matrix_positions`.  The readiness floor is the raw
    pipeline's -- ``length + 100`` bars -- plus the beta warm-up the variant
    needs, because a residual that is undefined for its first ``beta_window``
    bars cannot support a window that starts there.

    **Bars past the benchmark's tail stay on the tape.**  The benchmark frame
    routinely lags the ticker (the panel archive is synced from the sidebar,
    not per poll), so its last timestamp is behind the ticker's newest bar.
    Those bars have no residual -- they cannot be scored -- but they are real
    tape the chart must show rolling.  Dropping them, as a plain
    ``finalize_features(how="drop")`` would, ends the pipeline's tape at the
    benchmark's tail and the chart stops rolling at the last archive sync.
    They are therefore kept in ``bars`` with NaN residuals and excluded from
    ``matrix`` only.

    ``benchmark`` (and ``sector``, for the sector variant) are bar frames aligned
    by timestamp; see :func:`align_benchmark_returns`.  A benchmark that shares
    no timestamps with the ticker yields an all-NaN residual and a not-ready
    pipeline with the reason in ``warnings`` -- never a pipeline that quietly
    matches on raw tape under a residual name.
    """
    spec = spec or ResidualSpec()
    tf = resolve_timeframe(timeframe)
    frame = normalize_bars(bars)
    bench = normalize_bars(benchmark) if benchmark is not None else frame.iloc[0:0]

    warmup = 0 if spec.variant == "excess" else int(spec.beta_window)
    needed = int(length) + 100 + warmup
    if len(frame) < needed:
        return Pipeline(
            bars=frame, features=frame, matrix=np.empty((0, 2)), length=int(length),
            ready=False, timeframe=tf.key,
            warnings=[
                "only {} bars; residual matching needs >= {} "
                "(window + 100 + beta warm-up)".format(len(frame), needed)
            ],
        )

    r_i = _log_returns_of(frame).to_numpy(dtype=float)
    r_m = align_benchmark_returns(frame, bench).to_numpy(dtype=float)
    r_s = None
    if spec.variant == "sector":
        if sector is None:
            raise ValueError("the sector variant needs a sector frame")
        r_s = align_benchmark_returns(frame, normalize_bars(sector)).to_numpy(dtype=float)

    eps = residual_returns(r_i, r_m, spec=spec, sector_returns=r_s)
    if not np.isfinite(eps).any():
        return Pipeline(
            bars=frame, features=frame, matrix=np.empty((0, 2)), length=int(length),
            ready=False, timeframe=tf.key,
            warnings=[
                "no residual return could be formed: the benchmark shares no "
                "timestamps with the ticker"
            ],
        )

    feats = build_residual_features(frame, eps, rolling=rolling, timeframe=tf.key)
    # Score only the rows whose residual features are defined, but keep the
    # ticker's whole tape in ``bars``: bars past the benchmark's tail (and the
    # warm-up head) have no residual to score, yet they are real tape the
    # chart draws rolling.  ``finalize_features(how="drop")`` on the whole
    # frame would end the tape at the benchmark's last bar -- the chart would
    # stop rolling at the last archive sync however fresh the ticker fetch.
    scored, matrix, _ = finalize_features(feats, prefix="resid_", how="drop")
    if matrix.shape[0] < int(length) + 100:
        return Pipeline(
            bars=frame, features=frame, matrix=matrix, length=int(length),
            ready=False, timeframe=tf.key,
            warnings=[
                "only {} bars survive the residual warm-up; need >= {}".format(
                    matrix.shape[0], int(length) + 100
                )
            ],
        )

    # Where the scored rows sit inside the whole tape.  ``scored`` is a
    # positional subset of ``frame`` (finalize only drops rows), so its row
    # positions are the mapping.  The scored set need not be contiguous: a
    # mid-tape benchmark hole (a holiday-shortened session the benchmark
    # fetch missed, a halt) NaNs the rolling z for ``rolling`` bars and
    # splits the span.  That is not a reason to refuse the pipeline -- the
    # hole bars simply carry no scored row, windows are scored over
    # consecutive matrix rows and so never span the hole, and the explicit
    # positions keep every bar<->row translation exact around it.  (A ticker
    # trading hours the benchmark does not -- BTC-USD against SPY -- holes
    # every night; the scored rows are then the market-hours blocks, still
    # one matrix, still correctly aligned.)
    positions = frame.index.get_indexer(scored.index).astype(np.int64)
    if positions.size == 0:
        return Pipeline(
            bars=frame, features=frame, matrix=matrix, length=int(length),
            ready=False, timeframe=tf.key,
            warnings=["no residual row could be formed on the tape"],
        )

    # ``resid_return`` rode along on the whole frame; read it back over the
    # whole tape so the pipeline's residual series is aligned to ``bars``
    # by construction -- NaN where undefined, finite where scored.
    resid_all = pd.to_numeric(
        feats["resid_return"], errors="coerce"
    ).to_numpy(dtype=float)
    return Pipeline(
        bars=frame, features=feats, matrix=matrix, length=int(length),
        ready=True, timeframe=tf.key,
        residual_returns=np.where(np.isfinite(resid_all), resid_all, np.nan),
        matrix_positions=positions,
    )
