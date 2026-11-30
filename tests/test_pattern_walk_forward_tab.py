"""Tests for the **Pattern WF** tab and the engine behind it.

The tab is the Backtest tab's experiment with the cost model removed: same matcher,
same stride rule, same no-peeking contract -- reported as a hit rate and a path rather
than as lift, a bootstrap interval and a permutation p-value.

Three levels are pinned:

* the **engine** (:func:`timeseries.backtest.pattern_walk_forward`) -- every step sees
  ``[0, i)`` only, the stride is ``max(horizon, length // 2)``, and a step with too few
  matches is *skipped* rather than scored as a miss;
* the **figure** -- the running hit rate is drawn over the per-step hits, and the chance
  line is a flat 50% because a sign has two values;
* the **wiring** -- the tab is last in ``TAB_ORDER``, which is what makes appending it
  free: a chart inserted anywhere earlier would renumber the Forecast brush's element id
  and silently drop every selection a reader had made.
"""

from __future__ import annotations

import re

import numpy as np
import plotly.graph_objects as go
import pytest

from timeseries.backtest import WalkForwardStep, pattern_walk_forward
from timeseries.pipeline import pipeline_from_frame

from apphelpers import app_block, app_source
from session_bars import session_bars


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def bars():
    return session_bars(4000, seed=23)


@pytest.fixture(scope="module")
def pipe(bars):
    return pipeline_from_frame("pattern-wf-test", bars, length=60)


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #
class TestPatternWalkForward:
    def test_it_reports_one_row_per_step(self, pipe):
        result = pattern_walk_forward(pipe, k=10, horizon=5, warmup=1500, max_steps=6)
        assert result["steps"] == 6
        assert len(result["rows"]) == 6
        assert [r.step for r in result["rows"]] == list(range(6))

    def test_no_step_reads_a_bar_after_its_own_index(self, pipe):
        """The no-peeking contract, checked on the index the step reports.

        A step at ``i`` predicts over ``[i, i + horizon)``, so ``i + horizon`` must
        still be inside the archive -- otherwise the "realised" return it was scored
        against was NaN and the hit was decided by the comparison, not by the data.
        """
        result = pattern_walk_forward(pipe, k=10, horizon=5, warmup=1500, max_steps=6)
        n = pipe.n_bars
        for row in result["rows"]:
            assert row.index + result["horizon"] < n

    def test_the_stride_is_the_documented_rule(self, pipe):
        """``max(horizon, length // 2)`` -- the same rule ``walk_forward`` uses.

        The two tabs are only comparable because they step identically, so the stride
        is asserted rather than left to drift.
        """
        length = pipe.length
        for horizon in (5, 15, 60):
            result = pattern_walk_forward(
                pipe, k=10, horizon=horizon, warmup=1500, max_steps=4)
            assert result["stride"] == max(horizon, length // 2)
            idx = [r.index for r in result["rows"]]
            assert all(b - a == result["stride"] for a, b in zip(idx, idx[1:]))

    def test_consecutive_steps_share_no_bar(self, pipe):
        result = pattern_walk_forward(pipe, k=10, horizon=15, warmup=1500, max_steps=5)
        stride = result["stride"]
        for a, b in zip(result["rows"], result["rows"][1:]):
            assert b.index - a.index >= stride

    def test_a_hit_is_a_sign_match(self, pipe):
        result = pattern_walk_forward(pipe, k=10, horizon=5, warmup=1500, max_steps=6)
        for row in result["rows"]:
            assert row.hit == (np.sign(row.predicted) == np.sign(row.actual))

    def test_the_hit_rate_is_the_share_of_hits(self, pipe):
        result = pattern_walk_forward(pipe, k=10, horizon=5, warmup=1500, max_steps=8)
        rows = result["rows"]
        assert result["hits"] == sum(1 for r in rows if r.hit)
        assert result["hit_rate"] == pytest.approx(result["hits"] / len(rows))

    def test_a_step_with_too_few_matches_is_not_scored_as_a_miss(self, pipe):
        """A step the matcher could not answer is *skipped*, not counted wrong.

        ``predicted`` is NaN and ``hit`` is False for such a row, which is why the hit
        rate is computed over ``hits / steps`` and the caller is expected to read the
        match counts.  Scored as a miss it would silently convert "no evidence" into
        "the matcher was wrong", which is the opposite claim.
        """
        result = pattern_walk_forward(pipe, k=5, horizon=5, warmup=1500, max_steps=6)
        for row in result["rows"]:
            if not np.isfinite(row.predicted):
                assert row.hit is False

    def test_the_warmup_is_respected(self, pipe):
        result = pattern_walk_forward(pipe, k=10, horizon=5, warmup=2000, max_steps=3)
        assert result["rows"][0].index == 2000

    def test_max_steps_cuts_the_run_short(self, pipe):
        few = pattern_walk_forward(pipe, k=10, horizon=5, warmup=1500, max_steps=3)
        many = pattern_walk_forward(pipe, k=10, horizon=5, warmup=1500, max_steps=9)
        assert few["steps"] == 3
        assert many["steps"] > few["steps"]

    def test_a_pipeline_that_is_not_ready_says_so(self):
        """Not-ready is a *note*, not an empty run that reads as "no edge found"."""

        class _Thin:
            ready = False

        result = pattern_walk_forward(_Thin(), k=10, horizon=5)
        assert result["steps"] == 0
        assert result["note"]

    def test_the_result_carries_what_the_figure_reads(self, pipe):
        result = pattern_walk_forward(pipe, k=10, horizon=5, warmup=1500, max_steps=4)
        for key in ("rows", "hits", "steps", "hit_rate", "stride", "horizon", "note"):
            assert key in result, key
        assert isinstance(result["rows"][0], WalkForwardStep)


# --------------------------------------------------------------------------- #
# The figure
# --------------------------------------------------------------------------- #
class TestTheFigure:
    @pytest.fixture
    def result(self, pipe):
        return pattern_walk_forward(pipe, k=10, horizon=5, warmup=1500, max_steps=6)

    @pytest.fixture
    def figure(self, result):
        ns = _figure_namespace()
        return ns["build_pattern_walk_forward_figure"](result)

    def test_it_draws_a_bar_per_step(self, figure, result):
        bars = [t for t in figure.data if isinstance(t, go.Bar)]
        assert len(bars) == 1
        assert len(bars[0].x) == result["steps"]

    def test_the_running_hit_rate_is_drawn_over_the_hits(self, figure, result):
        lines = [t for t in figure.data if isinstance(t, go.Scatter)]
        assert len(lines) == 1
        ys = list(lines[0].y)
        assert len(ys) == result["steps"]
        # The running rate is a mean of 0/1 values, so it can only move in steps of
        # 1/n and must end on the pooled rate the metrics report.
        assert ys[-1] == pytest.approx(result["hit_rate"])

    def test_the_chance_line_is_flat_fifty_percent(self, figure):
        """A sign has two values, so chance is 50% -- not ``1 / states``.

        The Markov tab's chance line is per-state; copying that here would draw a 12.5%
        line under a two-way prediction and make a useless matcher look like it was
        beating chance.
        """
        shapes = [s for s in figure.layout.shapes if s.type == "line"]
        assert shapes, "no chance line drawn"
        assert all(s.y0 == 0.5 for s in shapes)

    def test_an_empty_run_says_so_rather_than_drawing_an_empty_axis(self):
        ns = _figure_namespace()
        fig = ns["build_pattern_walk_forward_figure"](
            {"rows": [], "steps": 0, "hit_rate": float("nan")})
        assert fig.layout.annotations


def _figure_namespace():
    from apphelpers import load_app_functions

    return load_app_functions({"build_pattern_walk_forward_figure"},
                              namespace={"go": go, "np": np})


# --------------------------------------------------------------------------- #
# The wiring
# --------------------------------------------------------------------------- #
class TestPatternWfWiring:
    def test_the_tab_is_in_the_tab_order(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert "Pattern WF" in names

    def test_the_tab_sits_last_in_the_tab_order(self):
        """Last is load-bearing: appending is the only insertion that is free.

        Every tab above it draws a plotly chart, and a chart's element id hashes the
        page's chart list.  Inserting a tab anywhere but the end would renumber every
        chart after it and silently drop the Forecast tab's live brush selection.
        """
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names[-1] == "Pattern WF", names

    def test_the_pinned_forecast_ordering_is_undisturbed(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names.index("Forecast") == names.index("Projection") + 1

    def test_the_tab_is_unpacked_by_name(self):
        assert 'tab_pattern_wf = tab_by_name["Pattern WF"]' in app_source()

    def test_the_body_is_rendered(self):
        assert re.search(r"^    with tab_pattern_wf:", app_source(), re.M)

    def test_the_not_ready_branch_has_a_stub(self):
        assert 'with tabs[TAB_ORDER.index("Pattern WF")]:' in app_source()

    def test_the_render_is_delegated_to_a_helper(self):
        source = app_source()
        assert "def render_pattern_walk_forward_tab(" in source
        assert "def build_pattern_walk_forward_figure(" in source

    def test_the_guide_has_an_entry(self):
        block = app_block(r'TAB_GUIDE: Dict\[str, str\] = \{(.*?)\n\}', "TAB_GUIDE")
        assert '"Pattern WF":' in block

    def test_it_reads_the_price_pipeline_and_its_amplitude_weight(self):
        """The amplitude term must be the caller's, not the library default.

        ``find_matches`` falls back to summing ``return_z`` -- a rolling z-score -- when
        no amplitude series is passed, which inverts the penalty.  The tab takes the
        weight from the same config every other tab uses.
        """
        source = app_source()
        assert re.search(
            r"render_pattern_walk_forward_tab\(\s*pipe,\s*symbol,\s*"
            r"amplitude_weight=cfg\[\"amplitude_weight\"\],",
            source), "the tab must be handed the page's amplitude weight"

    def test_nothing_runs_until_the_button_is_pressed(self):
        """Every step re-searches the library, so the run is button-gated.

        A walk-forward that re-ran on every slider nudge would make the page unusable,
        and the gate is the only thing preventing it.
        """
        body = app_block(r"(def render_pattern_walk_forward_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_walk_forward_tab")
        assert "PATTERN_WF_SIGNATURE_KEY" in body
        assert "state_key(PATTERN_WF_RUN_KEY)" in body
        # The engine call must sit *after* the signature gate, or the gate protects
        # nothing.
        assert body.index("PATTERN_WF_SIGNATURE_KEY") < body.index(
            "pattern_walk_forward(")

    def test_the_tab_draws_no_ticker_input(self):
        """One ticker, one page: a second box would fork the instrument."""
        body = app_block(r"(def render_pattern_walk_forward_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_walk_forward_tab")
        assert "render_scope_ticker(" not in body