"""Markov-tab figures and label helpers.

These builders lived in ``app.py`` and were ``exec``d out of it by the test
suite (``tests/apphelpers.py``); they are pure functions of a fitted
:mod:`timeseries.markov` model/forecast plus numpy/plotly, so they belong
with the engine.  ``app.py`` re-exports them under their original names, so
the tab body and every existing call site are unchanged -- only the
definition moved.  ``render_markov_tab`` itself stays in ``app.py``: it is
Streamlit wiring, not a figure builder.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import plotly.graph_objects as go

from .markov import MIN_TRAIN_BARS, markov_states

__all__ = [
    "MARKOV_HISTORY_BARS",
    "MARKOV_RUN_KEY",
    "MARKOV_SIGNATURE_KEY",
    "MARKOV_STATE_RAMP",
    "_markov_return_label",
    "_markov_states",
    "build_markov_figure",
    "build_markov_matrix_figure",
    "build_markov_strip_figure",
    "build_markov_walk_forward_figure",
    "markov_state_labels",
    "markov_train_bars",
]


#: How many trailing bars the state strip charts.
#:
#: Fixed rather than a control: it is a *view* width, and the tab's question is about
#: the fitted chain rather than about how much tape is on screen.
MARKOV_HISTORY_BARS = 400

#: Session-state key holding the last completed walk-forward run.
MARKOV_RUN_KEY = "markov_run"

#: Session-state key holding the signature that run was computed against.
MARKOV_SIGNATURE_KEY = "markov_signature"

#: The state ramp, **pale to dark**, indexed by state number.
#:
#: A literal list rather than ``px.colors.sample_colorscale("Viridis", ...)``: a
#: module-level call would make importing this module pay for plotly's colourscale
#: machinery.  Ordered pale
#: first so the lowest state is the palest bar, which is what the tab's copy says, and
#: sampled from Viridis so lightness falls monotonically and the ramp still reads in
#: greyscale.
MARKOV_STATE_RAMP: List[str] = [
    "#fde725", "#dfe318", "#c8e020", "#addc30",
    "#8fd744", "#6ece58", "#4ac16d", "#2eb37c",
    "#25a488", "#1e958c", "#2a788e", "#3e4989",
]


def _markov_return_label(x: float) -> str:
    """A return as basis points, or an em dash when it is not a finite number.

    ``nan`` is the one value that must not reach the ``format`` -- it would print
    as ``nan bps``, which reads as a number rather than as a missing one.
    """
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return "{:+.2f} bps".format(v * 1e4)


def markov_train_bars(train_pct: float, n_bars: int) -> int:
    """The training prefix a *Training bars (% of bars)* choice resolves to.

    Floored at :data:`MIN_TRAIN_BARS` -- but never above the archive itself.  Both
    halves of that sentence matter: a share that falls under the floor would hand
    :func:`fit_markov` a sample it is required to report as *insufficient*, which is a
    control that silently does nothing; and a floor applied to an archive shorter than
    itself would ask for more bars than exist, which is a prefix the caller cannot
    slice.  In that case the archive *is* the prefix, and the engine says so.
    """
    n = max(0, int(n_bars))
    share = int(round(n * max(0.0, min(100.0, float(train_pct))) / 100.0))
    return max(min(int(MIN_TRAIN_BARS), n), min(share, n))


def markov_state_labels(states: int, edges: np.ndarray) -> List[str]:
    """One label per state, describing the return band it covers.

    Built from the fitted edges rather than from the state index, because the index
    means nothing to a reader: state 3 is "the fourth eighth of the training returns",
    which is only useful once it says which eighth.  The outer states are open-ended,
    so they are labelled with the tail rather than with a bound they do not have.
    """
    edges = np.asarray(edges, dtype=float)
    labels = []
    for i in range(int(states)):
        lo = "−∞" if i == 0 else "{:+.3%}".format(float(edges[i - 1]))
        hi = "+∞" if i >= edges.size else "{:+.3%}".format(float(edges[i]))
        labels.append("[{}, {})".format(lo, hi))
    return labels


def build_markov_figure(model: Any, forecast: Any, *,
                        labels: Optional[List[str]] = None) -> go.Figure:
    """The propagated distribution, drawn **beside** the stationary baseline.

    The baseline is not decoration and must not be dropped: any chain looks
    predictive next to nothing, and the stationary distribution is the "what if I
    ignored the current state entirely" control.  A forecast that barely departs from
    it is the chain reporting that it has no opinion, which is the most common and
    most useful thing this tab has to say.

    Bars rather than a line, because the x axis is *categorical* -- states are buckets,
    not a scale -- and a line between two buckets implies an ordering the buckets do
    not have.
    """
    labels = labels or [str(i) for i in range(len(forecast.probs))]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=np.asarray(forecast.probs, dtype=float),
        name="forecast",
        marker_color="#1f77b4",
        hovertemplate="%{x}<br>%{y:.2%}<extra>forecast</extra>",
    ))
    fig.add_trace(go.Bar(
        x=labels, y=np.asarray(forecast.baseline, dtype=float),
        name="baseline (stationary)",
        marker_color="#9ca3af",
        hovertemplate="%{x}<br>%{y:.2%}<extra>baseline</extra>",
    ))
    fig.update_layout(
        barmode="group",
        height=420,
        margin=dict(l=8, r=8, t=44, b=8),
        title=dict(
            text="Where the chain puts the next {} bars, from state {}".format(
                int(forecast.horizon), forecast.start_state),
            font=dict(size=13),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title_text="return state (from the training quantiles)"),
        yaxis=dict(title_text="probability", tickformat=".0%"),
    )
    return fig


def build_markov_matrix_figure(model: Any) -> go.Figure:
    """The fitted transition matrix, annotated with its probabilities.

    Annotated because the shape alone is not readable: a row that is nearly uniform
    and a row that is nearly one-hot look similar at a glance, and the difference
    between them is the whole question -- "does the chain have an opinion from this
    state" -- so the numbers are printed on the cells rather than left to a colour
    scale.
    """
    probs = np.asarray(model.probs, dtype=float)
    labels = markov_state_labels(model.states, model.edges)
    fig = go.Figure(go.Heatmap(
        z=probs,
        x=["to " + s for s in labels],
        y=["from " + s for s in labels],
        zmin=0.0, zmax=1.0,
        colorscale="Blues",
        texttemplate="%{z:.2f}",
        textfont=dict(size=10),
        hovertemplate="%{y}<br>%{x}<br>%{z:.2%}<extra></extra>",
        colorbar=dict(tickformat=".0%"),
    ))
    fig.update_layout(
        height=520,
        margin=dict(l=8, r=8, t=44, b=8),
        title=dict(
            text="Transition probabilities · {} states · fitted on {:,} bars".format(
                model.states, model.train_bars),
            font=dict(size=13),
        ),
        xaxis=dict(tickangle=-30),
    )
    return fig


def build_markov_walk_forward_figure(result: Dict[str, Any]) -> go.Figure:
    """Per-step hits, the running hit rate, and **chance for this many states**.

    The chance line is read off the run rather than written down, and it is
    ``1 / states`` rather than a flat 50%: an eight-state prediction guesses right an
    eighth of the time, so a 50% reference would make a useless chain look like a
    losing coin flip -- the wrong verdict, in the direction that flatters the matcher.
    """
    rows = result.get("rows") or []
    steps = list(range(len(rows)))
    fig = go.Figure()

    if not steps:
        fig.update_layout(
            height=320,
            annotations=[dict(
                text=result.get("note") or "no steps were scored",
                showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5,
            )],
            xaxis=dict(visible=False), yaxis=dict(visible=False),
        )
        return fig

    hits = [1.0 if row["hit"] else 0.0 for row in rows]
    running = np.cumsum(hits) / np.arange(1, len(hits) + 1)

    fig.add_trace(go.Bar(
        x=steps, y=hits, name="hit",
        marker_color="#d1d5db",
        hovertemplate="step %{x}<br>%{y:.0f}<extra>hit</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=steps, y=running, mode="lines+markers",
        name="running hit rate",
        line=dict(color="#1f77b4", width=2),
        hovertemplate="step %{x}<br>%{y:.2%}<extra>running</extra>",
    ))
    chance = result.get("chance")
    if chance is not None and np.isfinite(chance):
        fig.add_hline(
            y=float(chance), line_dash="dash", line_color="#b91c1c",
            annotation_text="chance (1 / {} states) = {:.1%}".format(
                result.get("states", 0), float(chance)),
            annotation_position="top left",
        )
    fig.update_layout(
        height=380,
        margin=dict(l=8, r=8, t=44, b=8),
        title=dict(text="Walk-forward: does the chain beat guessing?", font=dict(size=13)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title_text="step"),
        yaxis=dict(title_text="hit rate", tickformat=".0%", range=[-0.05, 1.05]),
    )
    return fig


def _markov_states(returns: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Discretise ``returns`` under ``edges`` -- the engine's rule, one call site.

    The *rule* is not restated -- :func:`timeseries.markov.markov_states` is the
    one definition of which side of an edge a return falls on.
    """
    return markov_states(returns, edges)


def build_markov_strip_figure(returns: np.ndarray, edges: np.ndarray,
                              model: Any, symbol: str) -> go.Figure:
    """The trailing returns, coloured by the state the fitted chain assigns them.

    The one chart that ties the abstract matrices back to the tape: a reader can see
    which bars the chain calls "the top eighth" and check that the buckets mean
    something.  Bars are coloured by state rather than drawn as a line, because the
    state is the *category* the chain reasons over and a line would hide it.
    """
    r = np.asarray(returns, dtype=float)
    n = r.size
    hist = max(1, min(int(MARKOV_HISTORY_BARS), n))
    start = n - hist
    window = r[start:n]
    state = _markov_states(window, np.asarray(edges, dtype=float))

    finite = np.isfinite(window)
    colours = ["#d1d5db"] * hist
    for i, s in enumerate(state):
        if 0 <= int(s) < model.states and finite[i]:
            colours[i] = MARKOV_STATE_RAMP[int(s)]

    fig = go.Figure(go.Bar(
        x=list(range(start, n)),
        y=np.where(finite, window, 0.0),
        marker_color=colours,
        name="return",
        hovertemplate="bar %{x}<br>%{y:.3%}<extra></extra>",
    ))
    fig.update_layout(
        height=320,
        margin=dict(l=8, r=8, t=44, b=8),
        title=dict(
            text="{} · the last {:,} returns, coloured by fitted state".format(
                symbol, hist),
            font=dict(size=13),
        ),
        xaxis=dict(title_text="bar"),
        yaxis=dict(title_text="log return", tickformat=".2%"),
        showlegend=False,
    )
    return fig
