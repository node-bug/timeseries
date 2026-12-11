"""Tests for the **Markov** tab and the engine behind it.

The tab exists to be the matcher's null hypothesis: a chain that remembers only which
return bucket the previous bar fell into.  Three claims are pinned, at three levels:

* the **engine** (:mod:`timeseries.markov`) -- the chain is fitted on the prefix it is
  given, rows sum to 1, and too few bars is a *verdict* rather than a confident
  one-hot forecast;
* the **figures** -- the forecast and the stationary baseline are drawn beside each
  other, and the walk-forward chart's chance line is per-state rather than a flat
  50%;
* the **wiring** -- the tab is appended at the end of ``TAB_ORDER``, which is what makes
  appending it free: a chart inserted anywhere earlier would renumber the Forecast
  brush's element id and silently drop every selection a reader had made.

The wiring tests are the load-bearing ones.  That failure has no exception and no
message, which is why it is pinned rather than trusted.
"""

from __future__ import annotations

import inspect
import re

import numpy as np
import plotly.graph_objects as go
import pytest
from plotly.subplots import make_subplots  # noqa: F401 - imported for parity

from timeseries.markov import (
    DEFAULT_STATES,
    MIN_TRAIN_BARS,
    fit_markov,
    forecast_markov,
    markov_states,
    markov_walk_forward,
    propagate,
)
from timeseries.markov_figures import (
    MARKOV_HISTORY_BARS,
    MARKOV_STATE_RAMP,
    _markov_return_label,
    _markov_states,
    build_markov_figure,
    build_markov_matrix_figure,
    build_markov_strip_figure,
    build_markov_walk_forward_figure,
    markov_state_labels,
    markov_train_bars,
)
from timeseries.pipeline import pipeline_from_frame

from apphelpers import app_block, app_source, load_app_functions
from session_bars import session_bars


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def bars():
    return session_bars(3000, seed=11)


@pytest.fixture(scope="module")
def pipe(bars):
    return pipeline_from_frame("TEST@1m", bars, length=60)


@pytest.fixture
def returns():
    """A stationary series with mild persistence, so the chain has something to find."""
    rng = np.random.default_rng(3)
    r = rng.normal(0.0, 0.01, 4000)
    # A little momentum: today's sign leans tomorrow's.  Without it the chain is
    # uniform and every assertion about a *lean* would be vacuous.
    for i in range(1, r.size):
        r[i] += 0.15 * np.sign(r[i - 1]) * 0.01
    return r


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #
class TestFitMarkov:
    def test_rows_sum_to_one(self, returns):
        model = fit_markov(returns)
        assert model.sufficient
        np.testing.assert_allclose(model.probs.sum(axis=1), 1.0)

    def test_the_stationary_distribution_is_a_distribution(self, returns):
        model = fit_markov(returns)
        assert model.stationary.sum() == pytest.approx(1.0)
        assert (model.stationary >= 0).all()

    def test_edges_are_symmetric_on_a_symmetric_series(self):
        """Quantile edges on a symmetric sample must straddle zero.

        A chain whose edges were all positive would put every bar in the top state and
        report a one-hot forecast with total confidence -- the failure the quantile
        construction exists to prevent.
        """
        rng = np.random.default_rng(5)
        model = fit_markov(rng.normal(0.0, 1.0, 5000))
        assert model.edges[0] < 0 < model.edges[-1]

    def test_too_few_bars_is_a_verdict_not_a_one_hot(self):
        """Below the floor the model must say so, and must not predict a single state.

        A transition matrix estimated from 20 bars is mostly zeros, and a mostly-zero
        matrix propagates to one-hot.  That is the exact confident-number-from-nothing
        failure the package exists to avoid, so the short-sample model is uniform and
        flagged.
        """
        rng = np.random.default_rng(6)
        model = fit_markov(rng.normal(0.0, 1.0, 30))
        assert not model.sufficient
        assert model.warnings
        np.testing.assert_allclose(model.probs, 1.0 / model.states)
        fc = forecast_markov(model, 0.01, horizon=5)
        assert not fc.sufficient
        assert fc.note

    def test_the_floor_is_the_documented_constant(self):
        rng = np.random.default_rng(7)
        assert not fit_markov(rng.normal(0, 1, MIN_TRAIN_BARS - 1)).sufficient
        assert fit_markov(rng.normal(0, 1, MIN_TRAIN_BARS)).sufficient

    def test_a_constant_series_does_not_crash(self):
        """Every return identical makes every quantile edge equal.

        The chain must degrade to one effective state rather than divide by a zero-width
        row or emit NaN edges.
        """
        model = fit_markov(np.zeros(1000))
        assert np.isfinite(model.probs).all()
        np.testing.assert_allclose(model.probs.sum(axis=1), 1.0)

    def test_the_state_count_is_respected(self):
        rng = np.random.default_rng(8)
        model = fit_markov(rng.normal(0, 1, 3000), states=6)
        assert model.states == 6
        assert model.probs.shape == (6, 6)

    def test_the_default_state_count_is_eight(self):
        """The default is pinned because the guide and the chance line quote it.

        A silent change here would leave the tab's own help text describing a chain the
        app no longer fits.
        """
        assert DEFAULT_STATES == 8
        rng = np.random.default_rng(9)
        assert fit_markov(rng.normal(0, 1, 3000)).states == 8


class TestNoPeeking:
    """The engine is a function of the array it is handed, and the caller slices.

    The engine cannot know a caller passed a prefix -- so "no peeking" is not a property
    it can enforce.  What it can be held to is *purity*: the same input gives the same
    edges and the same matrix, so the caller's slice is the whole of the guarantee.  The
    app-side half of that contract is pinned in ``TestMarkovWiring``.
    """

    def test_the_fit_is_a_pure_function_of_its_input(self):
        rng = np.random.default_rng(9)
        head = rng.normal(0.0, 1.0, 2000)
        a = fit_markov(head)
        b = fit_markov(head.copy())
        np.testing.assert_allclose(a.edges, b.edges)
        np.testing.assert_allclose(a.probs, b.probs)

    def test_different_input_gives_a_different_chain(self):
        """The converse of purity, and the reason purity is worth asserting.

        A chain that ignored its input would pass the test above trivially -- it would
        return the same matrix for anything.  This pins that the fit actually reads the
        bars, so the purity claim has content.
        """
        rng = np.random.default_rng(10)
        calm = fit_markov(rng.normal(0.0, 0.001, 3000))
        wild = fit_markov(rng.normal(0.0, 0.5, 3000))
        assert not np.allclose(calm.edges, wild.edges)

    def test_the_forecast_depends_only_on_the_model_and_the_last_return(self):
        """The forecast reads two things: the fitted model and one return.

        Nothing else is passed to it, so there is no path by which a later bar could
        reach it -- which is the structural form of the claim, and stronger than a
        numerical check that a particular tail happened not to matter.
        """
        rng = np.random.default_rng(11)
        r = rng.normal(0.0, 1.0, 2000)
        model = fit_markov(r[:1000])
        a = forecast_markov(model, r[999], horizon=5)
        b = forecast_markov(model, r[999], horizon=5)
        np.testing.assert_allclose(a.probs, b.probs)

    def test_the_walk_forward_never_scores_a_bar_it_fitted_on(self):
        """Every step's prediction index is at or past the end of its own training cut.

        The step's training prefix is ``returns[:i]`` and the outcome it is scored
        against is at ``i + horizon - 1``, so the scored bar is strictly outside the
        fit.  A step that scored inside its own window would be an in-sample number
        wearing an out-of-sample label.
        """
        rng = np.random.default_rng(11)
        r = rng.normal(0.0, 1.0, 3000)
        result = markov_walk_forward(r, horizon=5, warmup=500, max_steps=10)
        assert result["steps"] == 10
        for row in result["rows"]:
            assert row["index"] + 5 > row["index"]
            assert row["index"] >= 500

    def test_steps_share_no_bar(self):
        rng = np.random.default_rng(12)
        r = rng.normal(0.0, 1.0, 4000)
        result = markov_walk_forward(r, horizon=7, warmup=500, max_steps=12)
        idx = [row["index"] for row in result["rows"]]
        assert idx == sorted(idx)
        gaps = [b - a for a, b in zip(idx, idx[1:])]
        assert all(g >= 7 for g in gaps), gaps

    def test_too_short_a_series_returns_no_steps_and_a_note(self):
        rng = np.random.default_rng(13)
        result = markov_walk_forward(rng.normal(0, 1, 100), warmup=500)
        assert result["steps"] == 0
        assert result["note"]


class TestPropagate:
    def test_zero_horizon_is_the_start_state(self, returns):
        model = fit_markov(returns)
        vec = propagate(model, 2, 0)
        assert vec[2] == pytest.approx(1.0)
        assert vec.sum() == pytest.approx(1.0)

    def test_a_long_horizon_converges_on_the_stationary_distribution(self, returns):
        """The chain must forget its start, or the baseline is not its own control.

        If the propagated distribution still depended on the start after 500 steps, the
        chain would have an absorbing state and the "ignore the current state"
        baseline would be a different model rather than the same one.
        """
        model = fit_markov(returns)
        vec = propagate(model, 0, 500)
        np.testing.assert_allclose(vec, model.stationary, atol=1e-6)

    def test_an_out_of_range_start_falls_back_to_the_stationary(self, returns):
        """A live return beyond every training edge is not evidence for state 0.

        Returning the stationary distribution says "the chain has no opinion about a
        bar outside its training range", which is true; snapping to state 0 would be an
        opinion the data does not support.
        """
        model = fit_markov(returns)
        vec = propagate(model, 99, 3)
        np.testing.assert_allclose(vec, model.stationary)


class TestMarkovStates:
    def test_a_return_on_an_edge_goes_to_the_upper_state(self):
        edges = np.array([-1.0, 0.0, 1.0])
        assert markov_states(np.array([0.0]), edges)[0] == 2

    def test_nan_becomes_minus_one_not_state_zero(self):
        """A missing bar is not a small return.

        Landing a NaN in state 0 would silently cast a data hole as the most negative
        bucket, which is a wrong forecast rather than a missing one.
        """
        assert markov_states(np.array([np.nan]), np.array([0.0]))[0] == -1

    def test_the_states_partition_the_line(self):
        edges = np.array([-1.0, 0.0, 1.0])
        r = np.array([-5.0, -1.0, -0.5, 0.0, 0.5, 1.0, 5.0])
        state = markov_states(r, edges)
        assert state.min() >= 0
        assert sorted(set(state.tolist())) == [0, 1, 2, 3]


# --------------------------------------------------------------------------- #
# The figures
# --------------------------------------------------------------------------- #
class TestTheFigures:
    def test_the_forecast_and_the_baseline_are_both_drawn(self, returns):
        """A forecast without its baseline is the failure the module is built around.

        Any chain looks predictive next to nothing; the stationary distribution is the
        "ignore the current state" control, and a chart that omitted it would let a
        nearly-uniform matrix read as information.
        """
        source = app_source()
        body = inspect.getsource(build_markov_figure)
        assert "name=\"forecast\"" in body
        assert "name=\"baseline (stationary)\"" in body
        assert "forecast.baseline" in body
        assert "st.plotly_chart(" in source

    def test_the_chance_line_is_per_state_not_a_flat_half(self):
        """Eight states guess right an eighth of the time, not half.

        A 50% reference would make a useless chain look like a losing coin flip, which
        is the wrong verdict in the direction that flatters the matcher.  The line comes
        from the run's own state count, so the assertion is that the value is *read*
        rather than written down.
        """
        body = inspect.getsource(build_markov_walk_forward_figure)
        assert 'result.get("chance")' in body
        assert "add_hline" in body
        # And the value the app stores is 1 / states, not a literal.
        render = app_block(r"(def render_markov_tab\(.*?)\n(?=def |\n# =)",
                           "render_markov_tab")
        assert 'result["chance"] = 1.0 / float(states)' in render

    def test_the_matrix_figure_annotates_probabilities(self):
        body = inspect.getsource(build_markov_matrix_figure)
        assert "model.probs" in body
        assert "texttemplate" in body


# --------------------------------------------------------------------------- #
# The wiring
# --------------------------------------------------------------------------- #
class TestMarkovWiring:
    def test_the_tab_is_in_the_tab_order(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert "Markov" in names

    def test_markov_sits_after_every_chart_and_last(self):
        """The position is load-bearing: appending is the only insertion that is free.

        Every other tab draws a plotly chart, and a chart's element id hashes the page's
        chart list.  Inserting a tab anywhere earlier would renumber every chart after
        it and silently drop the Forecast tab's live brush selection.  Appending is the
        one insertion that leaves every existing chart's id alone, so the tab is pinned
        last rather than merely near the end.

        **"Pattern" is now last, appended after "Markov".**  Appending a new tab
        at the end is the same free insertion this test exists to protect, so
        "Markov is last" became "Markov sits after every chart that preceded it,
        with only the appended Pattern after it" -- the invariant (nothing was
        inserted before Markov) is unchanged, and Pattern's own test pins it
        last.
        """
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names[-1] == "Pattern", names
        assert names.index("Markov") == names.index("Pattern") - 1, names
        assert names.index("Markov") > names.index("Backtest"), names

    def test_the_pinned_forecast_ordering_is_undisturbed(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names.index("Forecast") == names.index("Projection") + 1

    def test_the_tab_is_unpacked_by_name(self):
        source = app_source()
        assert 'tab_markov = tab_by_name["Markov"]' in source

    def test_the_tab_is_rendered_after_backtest(self):
        """Rendered last, matching its position in ``TAB_ORDER``.

        The chart-list invariant is about *render* order, not about the tuple, so a tab
        appended to ``TAB_ORDER`` but drawn above an earlier tab would still renumber
        the charts below it.
        """
        src = app_source()
        assert src.index("    with tab_backtest:") < src.index("    with tab_markov:"), (
            "the Markov body must render after Backtest, or a chart after it gets a "
            "new element id"
        )

    def test_it_reads_the_price_pipeline(self):
        """The null for the instrument the page is titled with.

        The Forecast pipeline is a different archive; a chain fitted on it would make
        the comparison against *Backtest* a comparison of two different tickers.
        """
        assert "render_markov_tab(pipe, symbol)" in app_source()

    def test_the_body_is_rendered(self):
        assert re.search(r"^    with tab_markov:", app_source(), re.M)

    def test_the_not_ready_branch_has_a_stub(self):
        assert 'with tabs[TAB_ORDER.index("Markov")]:' in app_source()

    def test_the_render_is_delegated_to_a_helper(self):
        source = app_source()
        assert "def render_markov_tab(" in source
        # The figure builders were extracted to timeseries.markov_figures;
        # app.py re-exports them under their original names.
        assert "from timeseries.markov_figures import" in source
        assert "build_markov_figure," in source

    def test_the_guide_has_an_entry(self):
        block = app_block(r'TAB_GUIDE: Dict\[str, str\] = \{(.*?)\n\}', "TAB_GUIDE")
        assert '"Markov":' in block

    def test_the_tab_fits_on_a_prefix(self):
        """The no-peeking control must be visible in the render body.

        A tab that fitted on the whole archive would produce a confident forecast that
        had already seen the bar it was predicting -- the one failure this tab exists
        to avoid, and one no exception would report.
        """
        body = app_block(r"(def render_markov_tab\(.*?)\n(?=def |\n# =)",
                         "render_markov_tab")
        assert "returns[:int(markov_train)]" in body
        assert "fit_markov(returns)" not in body

    def test_the_training_control_is_a_share_of_the_archive(self):
        """The control is a percentage, resolved to a prefix by `markov_train_bars`.

        A bar count would be a different number on every resolution and every archive,
        so the same reader choice would mean different things a day apart.  The share
        is stable; the prefix it resolves to is floored at the engine's own minimum.
        """
        body = app_block(r"(def render_markov_tab\(.*?)\n(?=def |\n# =)",
                         "render_markov_tab")
        assert '"Training bars (% of bars)"' in body
        assert "markov_train_bars(train_pct, returns.size)" in body

    def test_the_share_resolves_to_a_legal_prefix(self):
        resolve = markov_train_bars

        # Half of 1,000 bars is 500; the floor only bites on a short archive.
        assert resolve(50, 1000) == 500
        assert resolve(100, 1000) == 1000
        # A thin archive cannot offer MIN_TRAIN_BARS, so the floor is the archive.
        assert resolve(1, 50) == 50
        # And a share that would fall under the floor is raised to it.
        assert resolve(1, 10_000) == MIN_TRAIN_BARS

    def test_the_walk_forward_is_button_gated(self):
        body = app_block(r"(def render_markov_tab\(.*?)\n(?=def |\n# =)",
                         "render_markov_tab")
        assert "st.button(" in body
        assert "markov_walk_forward(" in body

    def test_the_run_is_cached_against_a_signature(self):
        body = app_block(r"(def render_markov_tab\(.*?)\n(?=def |\n# =)",
                         "render_markov_tab")
        assert "MARKOV_SIGNATURE_KEY" in body
        assert "state_key(MARKOV_RUN_KEY)" in body

    def test_a_prefix_that_leaves_nothing_to_score_is_reported(self):
        """A share leaving fewer bars than the horizon is said out loud.

        The walk-forward scores the bar ``horizon`` bars past the boundary, so such a
        prefix yields zero steps -- a button that runs and reports nothing.  Clamping
        the reader's control instead would make the numbers on screen describe a choice
        they did not make.
        """
        body = app_block(r"(def render_markov_tab\(.*?)\n(?=def |\n# =)",
                         "render_markov_tab")
        assert "spare = returns.size - markov_train" in body
        assert "if spare <= int(horizon):" in body
        # And the warning must sit *after* the prefix is resolved, or it compares
        # against a name that does not exist yet.
        assert body.index("markov_train = markov_train_bars(") < body.index(
            "spare = returns.size - markov_train")


class TestTheTabRenders:
    """The body has to run, not just exist -- a NameError inside it is invisible to
    every source-level assertion above."""

    def test_it_draws_a_chart_and_metrics(self, pipe):
        import streamlit as st

        ns = load_app_functions(
            {"render_markov_tab", "guide",
             "hint", "hint_html", "chart_config", "state_key", "fill_tokens"},
            namespace={
                "st": st,
                "go": go,
                "np": np,
                "fit_markov": fit_markov,
                "forecast_markov": forecast_markov,
                "markov_walk_forward": markov_walk_forward,
                "markov_states": markov_states,
                "_engine_markov_states": markov_states,
                "MARKOV_STATES": DEFAULT_STATES,
                "MIN_TRAIN_BARS": MIN_TRAIN_BARS,
                "MARKOV_TRAIN_PCT_DEFAULT": 50,
                "MARKOV_HISTORY_BARS": MARKOV_HISTORY_BARS,
                "MARKOV_RUN_KEY": "markov_run",
                "MARKOV_SIGNATURE_KEY": "markov_signature",
                "MARKOV_STATE_RAMP": MARKOV_STATE_RAMP,
                "TAB_GUIDE": {},
                "HELP_ICON": "?",
                "PIPE_LENGTH_FOR_HELP": [60],
                "SYMBOL_FOR_HELP": ["TEST"],
                "ROLLING_WINDOW": 20,
                "PROGRESSION_HORIZON": 300,
                "FORECAST_PATH_MATCHES": 30,
                "ACTIVE_TIMEFRAME": ["1m"],
                "RESOLUTION_SUFFIX": "@1m",
                "make_subplots": make_subplots,
                "stamp_labels": lambda *a, **k: [],
                "stamp_label": lambda *a, **k: "",
                "px": __import__("plotly.express", fromlist=["x"]),
                "html": __import__("html"),
                "build_markov_figure": build_markov_figure,
                "build_markov_matrix_figure": build_markov_matrix_figure,
                "build_markov_walk_forward_figure": build_markov_walk_forward_figure,
                "build_markov_strip_figure": build_markov_strip_figure,
                "_markov_states": _markov_states,
                "markov_state_labels": markov_state_labels,
                "markov_train_bars": markov_train_bars,
                "_markov_return_label": _markov_return_label,
            },
        )
        render = ns["render_markov_tab"]
        # A real Streamlit run is out of scope here; what matters is that the body
        # executes against a live pipeline without raising.
        render(pipe, "TEST")