"""Discretised Markov-chain forecast, with the same baseline discipline as the rest.

A Markov model is the simplest thing that can honestly be called a *model* here: the
return series is discretised into a fixed number of quantile states, the chain's
transition counts are estimated on a **training prefix only**, and the distribution over
next-bar states is propagated ``horizon`` steps forward.  There is no pattern search and
no matrix profile -- which is the point.  It is the null the pattern matcher has to
beat, written down as its own forecast rather than as a claim in prose.

Three rules are inherited from :mod:`timeseries.forecast` and are not optional:

1. **No peeking.**  ``fit_markov`` takes the bars it is given and nothing else.  The
   caller passes a prefix; the engine never reaches for the tail.  A walk-forward
   driver (:func:`markov_walk_forward`) is what turns that into an out-of-sample
   number, and it re-fits at every step rather than once.

2. **A baseline beside every number.**  The chain's own stationary distribution is the
   "what if I ignored the current state entirely" control.  Reporting a next-state
   distribution without it would let a nearly-uniform transition matrix look like
   information.

3. **Too few observations is a verdict, not a number.**  A transition matrix estimated
   from a handful of bars is mostly zeros, and a mostly-zero matrix produces confident
   one-hot forecasts.  :func:`fit_markov` therefore reports ``sufficient=False`` below
   :data:`MIN_TRAIN_BARS` and callers are expected to show the note instead.

The state boundaries are quantiles of the **training** returns, never of the whole
series: a boundary computed over the full sample is a boundary that already knows the
future's distribution, which is a subtler leak than reading the next bar and just as
fatal to the number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

__all__ = [
    "MIN_TRAIN_BARS",
    "DEFAULT_STATES",
    "MarkovModel",
    "MarkovForecast",
    "markov_states",
    "fit_markov",
    "propagate",
    "forecast_markov",
    "markov_walk_forward",
]

#: Fewest training bars a transition matrix may be estimated from.
#:
#: ``states ** 2`` cells have to be filled, and a chain whose matrix is mostly zeros
#: predicts one-hot.  Twenty bars per state is the floor at which the *estimated*
#: matrix still has more non-zero cells than not for a 4-state chain; below it the
#: model is reporting its own sparsity as confidence.
MIN_TRAIN_BARS = 200

#: Default number of quantile states.
#:
#: Eight is deliberate.  The cell count grows as ``states ** 2``, so eight states needs
#: four times the data of four for the same confidence per cell -- which is why
#: :data:`MIN_TRAIN_BARS` is a floor rather than a target, and why a short archive is
#: reported as *insufficient* rather than answered with a confident one-hot forecast.
#: The finer buckets resolve a lean the coarse ones average away.
DEFAULT_STATES = 8


@dataclass
class MarkovModel:
    """A fitted chain: quantile edges, transition counts and their row-normalisation.

    ``edges`` are the return values that separate the states, so state ``i`` is
    ``edges[i-1] <= r < edges[i]`` with the outer states open-ended.  They are stored
    rather than recomputed because the *same* edges must be applied to the live bar and
    to every bar the walk-forward driver scores -- recomputing them per call would
    define a different chain each time.
    """

    edges: np.ndarray
    counts: np.ndarray
    probs: np.ndarray
    stationary: np.ndarray
    train_bars: int
    states: int
    sufficient: bool = True
    warnings: list = field(default_factory=list)

    @property
    def n_states(self) -> int:
        return self.states


@dataclass
class MarkovForecast:
    """The propagated distribution, plus the two things it must be read against."""

    probs: np.ndarray
    baseline: np.ndarray
    expected_state: float
    expected_return: float
    horizon: int
    start_state: int
    sufficient: bool
    note: str = ""


def markov_states(returns: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Discretise ``returns`` into state indices under ``edges``.

    ``np.searchsorted`` with ``side="right"`` puts a return exactly on an edge into the
    upper state, so the states partition the line with no gap and no overlap.  A NaN
    return becomes ``-1`` rather than silently landing in state 0 -- a missing bar is
    not a small return, and callers filter on ``>= 0``.
    """
    r = np.asarray(returns, dtype=float)
    state = np.searchsorted(np.asarray(edges, dtype=float), r, side="right")
    return np.where(np.isfinite(r), state, -1)


def fit_markov(returns: np.ndarray, *, states: int = DEFAULT_STATES,
               min_train: int = MIN_TRAIN_BARS) -> MarkovModel:
    """Estimate a ``states``-state chain from ``returns``.

    The caller is responsible for passing a *training* prefix.  This function does not
    look at the end of the array it is given, but it also cannot know that the array is
    a prefix -- the no-peeking guarantee lives in :func:`markov_walk_forward` and in
    every caller that slices before calling.

    ``sufficient=False`` is returned below ``min_train`` bars, with a transition matrix
    that is still well-formed (rows sum to 1) so a caller can draw it while showing the
    note.  Returning ``None`` instead would make "not enough data" a different *type*
    and force every caller into a branch that has nothing to render.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    states = max(2, int(states))

    if n < min_train:
        # A uniform chain is the honest stand-in: it says "I have no evidence", and its
        # stationary distribution is uniform too, so the baseline and the forecast agree
        # rather than one of them implying information the other does not have.
        probs = np.full((states, states), 1.0 / states)
        return MarkovModel(
            edges=np.linspace(0.0, 1.0, states + 1)[1:-1],
            counts=np.zeros((states, states)),
            probs=probs,
            stationary=np.full(states, 1.0 / states),
            train_bars=n,
            states=states,
            sufficient=False,
            warnings=["only {} training bars; need >= {}".format(n, min_train)],
        )

    # Quantile edges from the training sample only.  ``np.quantile`` on a constant
    # series returns the constant, which would make every edge equal and collapse the
    # chain; that case is detected below by the state count actually observed.
    edges = np.unique(np.quantile(r, np.linspace(0.0, 1.0, states + 1)[1:-1]))
    if edges.size == 0:
        # Degenerate (all returns identical).  One state is the truthful model, but the
        # matrix is kept square at ``states`` so the shape never changes under a caller.
        # np.unique(np.quantile(...)) returns size 1 for a constant series, not 0.
        if edges.size <= 1:
            edges = np.zeros(0)
            effective = 1
    else:
        effective = edges.size + 1

    state = markov_states(r, edges)
    ok = state >= 0
    state = state[ok]

    counts = np.zeros((states, states), dtype=float)
    if state.size >= 2:
        # ``np.add.at`` rather than a bincount: the pair index is 2-D and the number of
        # states is a runtime value, so a reshape-and-bincount would need the row
        # offsets computed by hand.
        np.add.at(counts, (state[:-1], state[1:]), 1.0)

    row_sums = counts.sum(axis=1, keepdims=True)
    # A state never seen as a *source* has no row to normalise.  It gets the uniform
    # row rather than a zero row, because a zero row would make the chain absorbing at
    # nothing and the propagation would leak probability mass out of the distribution.
    probs = np.divide(counts, row_sums, out=np.full_like(counts, 1.0 / states),
                      where=row_sums > 0)

    stationary = _stationary(probs)
    warnings = []
    if effective < states:
        warnings.append(
            "only {} distinct states were observed; the remaining rows are uniform"
            .format(effective)
        )

    return MarkovModel(
        edges=edges,
        counts=counts,
        probs=probs,
        stationary=stationary,
        train_bars=n,
        states=states,
        sufficient=True,
        warnings=warnings,
    )


def _stationary(probs: np.ndarray) -> np.ndarray:
    """The chain's stationary distribution, by power iteration.

    Power iteration rather than an eigenvector solve because the matrix is small, may
    be reducible (a state with no outgoing transitions), and the answer only has to be
    a probability vector -- ``np.linalg.eig`` on a reducible chain can return a
    complex vector whose real part does not sum to 1, which then gets normalised into
    something that is not a distribution at all.
    """
    n = probs.shape[0]
    vec = np.full(n, 1.0 / n)
    for _ in range(1000):
        nxt = vec @ probs
        total = nxt.sum()
        if not np.isfinite(total) or total <= 0:
            return np.full(n, 1.0 / n)
        nxt = nxt / total
        if np.max(np.abs(nxt - vec)) < 1e-12:
            return nxt
        vec = nxt
    return vec


def propagate(model: MarkovModel, start_state: int, horizon: int) -> np.ndarray:
    """The distribution over states ``horizon`` steps after ``start_state``.

    ``horizon`` of 0 returns the one-hot start, which is the correct answer and not a
    special case worth an exception: a caller asking for a zero-bar projection is asking
    "where am I now".
    """
    h = max(0, int(horizon))
    vec = np.zeros(model.states)
    s = int(start_state)
    if 0 <= s < model.states:
        vec[s] = 1.0
    else:
        # An out-of-range start (a live return beyond every training edge) falls back to
        # the stationary distribution rather than to state 0: the chain has no opinion
        # about a bar outside its training range, and saying "state 0" would be an
        # opinion.
        return model.stationary.copy()
    for _ in range(h):
        vec = vec @ model.probs
    return vec


def _expected_return(model: MarkovModel, probs: np.ndarray) -> float:
    """The mean return implied by a state distribution.

    Each state is represented by the mean of the training returns that fell in it,
    which is recoverable from the counts only if the sums were kept -- they were not, so
    the state's *centre* is approximated by the midpoint of its edges, with the outer
    states using the nearest observed value.  This is a summary for display, not an
    input to the chain, so an approximation here cannot contaminate the forecast.
    """
    edges = model.edges
    if edges.size == 0:
        centres = np.zeros(model.states)
        return float(centres @ probs)
    if edges.size == 1:
        # Only one effective state; all mass is on that single state.
        # Its centre is the observed return value (edges[0]).
        centres = np.full(model.states, edges[0])
        return float(centres @ probs)
    centres = np.empty(model.states)
    centres[0] = edges[0] / 2.0
    for i in range(1, model.states - 1):
        centres[i] = (edges[i - 1] + edges[i]) / 2.0
    centres[-1] = edges[-1] * 1.5
    return float(centres @ probs)


def forecast_markov(model: MarkovModel, last_return: float, *,
                    horizon: int) -> MarkovForecast:
    """Propagate from the state ``last_return`` falls in.

    ``sufficient=False`` on the model short-circuits to a forecast that carries the
    model's own note, so a caller has one shape to render in both cases.
    """
    if not model.sufficient:
        uniform = np.full(model.states, 1.0 / model.states)
        return MarkovForecast(
            probs=uniform, baseline=model.stationary.copy(),
            expected_state=float(model.states - 1) / 2.0,
            expected_return=0.0, horizon=int(horizon), start_state=-1,
            sufficient=False, note="; ".join(model.warnings) or "insufficient data",
        )

    state = markov_states(np.array([last_return]), model.edges)[0]
    probs = propagate(model, int(state), horizon)
    return MarkovForecast(
        probs=probs,
        baseline=model.stationary.copy(),
        expected_state=float(probs @ np.arange(model.states)),
        expected_return=_expected_return(model, probs),
        horizon=int(horizon),
        start_state=int(state),
        sufficient=True,
    )


def markov_walk_forward(returns: np.ndarray, *, horizon: int = 1,
                        states: int = DEFAULT_STATES,
                        warmup: int = MIN_TRAIN_BARS,
                        max_steps: int = 40) -> dict:
    """Out-of-sample directional accuracy of the chain, one step at a time.

    At each step the model is re-fitted on ``returns[:i]`` -- never on ``returns[:i+1]``
    -- and asked for the distribution over the state ``i + horizon - 1`` lands in.  The
    prediction is scored against what actually happened, then ``i`` advances by
    ``max(horizon, 1)`` so consecutive predictions share no bar (the same stride rule
    the Backtest tab documents, for the same reason: overlapping predictions are not
    independent observations).

    Returns the per-step rows plus the pooled hit rate.  The caller decides what to do
    with a hit rate near 0.5; this function deliberately does not editorialise, because
    "better than chance" needs a sample size and a baseline that belong to the caller's
    framing.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    rows = []
    if n < warmup + horizon:
        return {"rows": rows, "hits": 0, "steps": 0, "hit_rate": float("nan"),
                "note": "not enough bars for a single step"}

    stride = max(int(horizon), 1)
    i = int(warmup)
    steps = 0
    while i + horizon <= n and steps < int(max_steps):
        model = fit_markov(r[:i], states=states)
        start = markov_states(r[i - 1:i], model.edges)[0]
        probs = propagate(model, int(start), horizon)
        # The state the outcome actually lands in, under the *training* edges -- the
        # same edges the prediction was made with, or the two would be scored on
        # different scales.
        actual = markov_states(r[i + horizon - 1:i + horizon], model.edges)[0]
        predicted = int(np.argmax(probs))
        rows.append({
            "step": steps,
            "index": i,
            "predicted_state": predicted,
            "actual_state": int(actual),
            "hit": bool(predicted == int(actual)),
            "p_predicted": float(probs[predicted]),
            "expected_return": _expected_return(model, probs),
        })
        steps += 1
        i += stride

    hits = sum(1 for row in rows if row["hit"])
    return {
        "rows": rows,
        "hits": hits,
        "steps": steps,
        "hit_rate": (hits / steps) if steps else float("nan"),
        "note": "",
    }