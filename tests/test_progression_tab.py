"""Tests for the **Progression** section.

The section asks one question at many lookbacks: for every length ``L`` from 10 bars to
500, find the historical windows most similar to the archive's *last* ``L`` bars, and
project what happened next.  All of those projections are drawn on one chart at once.

Progression is **not a tab**.  It has no entry in ``TAB_ORDER`` and never did:
it shipped as content under the Live chart, inside the Live poll fragment.
The wiring tests below therefore pin the section's *behaviour* -- what
:func:`render_progression_section` draws for a ready, not-ready and
unanswerable pipeline -- rather than a tab's position, which does not exist
to pin.  The one ordering invariant that does exist, Forecast immediately
after Projection, is pinned in ``test_forecast_path.py`` where the brush
lives.

Three things are worth pinning here, and they are pinned at three different levels:

* the **library** (:mod:`timeseries.progression`) -- the sweep produces one path per
  length, each of the requested length, with the shortfall reported rather than
  hidden;
* the **figure** -- fifty traces are drawn, in percent from the anchor, with the
  consensus on top;
* the **section** -- the Live fragment delegates to
  :func:`render_progression_section`, which draws the sweep, its table and
  its guide, and draws no widget of its own.
"""

from __future__ import annotations

import re
from contextlib import contextmanager

import numpy as np
import pytest
import streamlit as st

from timeseries import matching as M
from timeseries.pipeline import pipeline_from_frame
from timeseries.progression import (
    MAX_PROGRESSION_LENGTH,
    ProgressionSweep,
    default_lengths,
    progression_paths,
)
from timeseries.timeframes import get_timeframe

from apphelpers import app_block, app_source, load_app_functions
from session_bars import session_bars


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def bars():
    """Synthetic session-structured bars: real sessions, real overnight closures.

    The session structure is what matters, not the price path: the §BX forward-
    horizon mask keys on session boundaries, so a fixture without closures cannot
    exercise the censoring this tab reports on.
    """
    return session_bars(4000, seed=7)


@pytest.fixture(scope="module")
def pipe(bars):
    """A pipeline over the synthetic archive."""
    return pipeline_from_frame(
        "TEST@1m", bars, 240, timeframe=get_timeframe("1m"),
    )


@pytest.fixture(scope="module")
def sweep(pipe):
    """A real sweep over the synthetic archive, at a short horizon for speed.

    The horizon is short here purely so the suite stays quick; the *lengths* are the
    real ones, because the length range is the thing under test.
    """
    lengths = default_lengths(pipe.n_bars, step=50)
    return progression_paths(pipe, lengths=lengths, horizon=60, k=10)


# --------------------------------------------------------------------------- #
# The library
# --------------------------------------------------------------------------- #
class TestDefaultLengths:
    """The lookback lengths the sweep asks for."""

    def test_it_starts_at_ten_and_reaches_the_ceiling(self):
        lengths = default_lengths(8000, step=10)
        assert lengths[0] == 10
        assert lengths[-1] == MAX_PROGRESSION_LENGTH
        assert MAX_PROGRESSION_LENGTH == 500

    def test_it_covers_the_requested_range_in_ten_bar_steps(self):
        lengths = default_lengths(8000, step=10)
        assert lengths[:3] == [10, 20, 30]
        # The range is *not* truncated by the archive's length: the sweep's point is
        # to show how the answer changes with the lookback, and a range that moved
        # with the archive would answer a different question on a short archive.
        assert 500 in lengths

    def test_a_short_archive_still_gets_the_whole_range(self):
        lengths = default_lengths(600, step=10)
        assert lengths[-1] == MAX_PROGRESSION_LENGTH

    def test_the_step_is_honoured(self):
        lengths = default_lengths(8000, step=25)
        assert lengths[:4] == [10, 35, 60, 85]

    def test_a_step_that_skips_the_ceiling_still_includes_it(self):
        # 10 + 10*k never lands on 500, so the ceiling is appended explicitly: the
        # longest lookback in range is the one that most often differs from the one
        # before it.
        lengths = default_lengths(8000, step=10, max_length=500)
        assert lengths[-1] == 500
        assert lengths == sorted(set(lengths))


class TestProgressionPaths:
    """The sweep itself."""

    def test_it_returns_one_entry_per_requested_length(self, pipe, sweep):
        assert len(sweep.paths) == len(sweep.lengths)

    def test_every_path_is_the_length_that_was_asked_for(self, sweep):
        for p, length in zip(sweep.paths, sweep.lengths):
            assert p.length == length

    def test_each_path_projects_the_whole_horizon(self, sweep):
        for p in sweep.answered:
            assert p.path.median.shape == (sweep.horizon + 1,)
            assert p.path.offsets[-1] == sweep.horizon

    def test_the_median_is_finite_and_starts_at_zero(self, sweep):
        # Offset 0 is the anchor bar itself, exactly 0.0 by construction -- the bar
        # history and projection share.
        for p in sweep.answered:
            assert np.isfinite(p.path.median).all()
            assert p.path.median[0] == 0.0

    def test_a_path_carries_the_best_match_too(self, sweep):
        answered = sweep.answered
        assert answered, "the sweep answered nothing at all"
        for p in answered:
            assert p.best is not None
            assert p.best.shape == (sweep.horizon + 1,)
            assert p.best[0] == 0.0
            assert np.isfinite(p.best).all()

    def test_the_best_match_is_identified(self, sweep):
        for p in sweep.answered:
            assert np.isfinite(p.distance)
            assert 0.0 <= p.percentile <= 1.0
            assert p.n_candidates > 0

    def test_the_matrix_is_one_row_per_length(self, sweep):
        assert sweep.matrix.shape == (len(sweep.paths), sweep.horizon + 1)

    def test_the_consensus_is_finite_wherever_the_lengths_answered(self, sweep):
        consensus = sweep.consensus
        assert consensus.shape == (sweep.horizon + 1,)
        assert np.isfinite(consensus).all()

    def test_the_consensus_is_the_median_of_the_answered_lengths(self, sweep):
        mat = sweep.matrix
        finite = mat[np.isfinite(mat).all(axis=1)]
        if finite.size:
            assert np.allclose(sweep.consensus, np.median(finite, axis=0))


class TestProgressionShortfalls:
    """What the sweep says when it cannot answer.

    The rule the whole app is built on is that a number is never shown without the
    sample behind it, and that a missing number is stated rather than drawn as a
    flat line.  These tests are the library half of that.
    """

    def test_a_length_past_the_archive_is_reported_not_guessed(self, pipe):
        sweep = progression_paths(
            pipe, lengths=[10, pipe.n_bars + 100], horizon=30, k=5,
        )
        assert sweep.paths[1].ok is False
        assert sweep.paths[1].reason == "archive too short"

    def test_a_failed_length_is_still_listed(self, pipe):
        sweep = progression_paths(
            pipe, lengths=[10, pipe.n_bars + 100], horizon=30, k=5,
        )
        assert len(sweep.paths) == 2
        assert sweep.failed and sweep.failed[0].length == pipe.n_bars + 100

    def test_the_shortfall_is_reported_when_matches_are_lost(self, sweep):
        # A long lookback on 1-minute data cannot fill thirty slots: non-max
        # suppression needs one full lookback of separation between accepted
        # windows.  The count is reported rather than hidden, because a median over
        # seven windows is a thinner claim than one over thirty.
        for p in sweep.answered:
            assert p.n_matches <= p.n_requested
            assert p.n_found <= p.n_requested

    def test_the_requested_count_is_the_callers_k(self, pipe):
        sweep = progression_paths(pipe, lengths=[60], horizon=30, k=7)
        assert sweep.paths[0].n_requested == 7

    def test_a_match_failure_is_logged_not_silent(self, pipe, caplog):
        # A length whose match raises is reported as "no match" so one bad
        # length cannot lose the sweep -- but a code bug in one length must
        # not present exactly like a data shortfall.  The failure is logged
        # with its traceback; the sweep still answers the other lengths.
        import logging

        class _BoomPipe:
            n_bars = pipe.n_bars
            close = pipe.close

            def query_span(self, start, end):
                raise RuntimeError("boom")

            def match(self, *args, **kwargs):
                raise AssertionError("unreachable")

        with caplog.at_level(logging.WARNING, logger="timeseries.progression"):
            sweep = progression_paths(
                _BoomPipe(), lengths=[60], horizon=30, k=5,
            )
        assert sweep.paths[0].ok is False
        assert sweep.paths[0].reason == "no match"
        assert any("progression match failed for length 60" in r.message
                   for r in caplog.records), (
            "the match failure was not logged: %r"
            % [r.message for r in caplog.records]
        )


class TestProgressionSweep:
    """The container's own summaries."""

    def test_answered_and_failed_partition_the_paths(self, sweep):
        assert len(sweep.answered) + len(sweep.failed) == len(sweep.paths)

    def test_an_empty_sweep_has_no_failures(self):
        empty = ProgressionSweep(paths=[], lengths=[], horizon=0, n_bars=0)
        assert empty.answered == []
        assert empty.failed == []
        assert empty.matrix.shape == (0, 1)

    def test_the_dict_view_reports_the_counts(self, sweep):
        d = sweep.as_dict()
        assert d["n_answered"] == len(sweep.answered)
        assert d["n_failed"] == len(sweep.failed)
        assert d["horizon"] == sweep.horizon


# --------------------------------------------------------------------------- #
# The figure
# --------------------------------------------------------------------------- #
def _figure_and_sweep(pipe, sweep):
    """Build the chart with the app's own helper, loaded out of ``app.py``."""
    ns = load_app_functions(
        {
            "build_progression_figure",
            "_proj_ticktext",
            "stamp_label",
            "chart_config",
        },
        namespace={
            "go": __import__("plotly.graph_objects", fromlist=["go"]),
            "px": __import__("plotly.express", fromlist=["px"]),
            "pd": __import__("pandas"),
        },
    )
    fig = ns["build_progression_figure"](pipe, sweep, history_bars=500)
    return fig


class TestProgressionFigure:
    """What the chart draws."""

    @pytest.fixture(scope="class")
    @classmethod
    def figure(cls, request):
        pipe = request.getfixturevalue("pipe")
        sweep = request.getfixturevalue("sweep")
        return _figure_and_sweep(pipe, sweep)

    def test_it_draws_one_trace_per_answered_length(self, figure, sweep):
        # The history, the per-length projections, and the consensus.
        assert len(figure.data) == 1 + len(sweep.answered) + 1

    def test_every_projection_trace_is_the_horizon_long(self, figure, sweep):
        for trace in figure.data[1:-1]:
            assert len(trace.x) == sweep.horizon + 1
            assert len(trace.y) == sweep.horizon + 1

    def test_the_projections_are_in_percent_from_the_anchor(self, figure, sweep):
        # Every projection starts at exactly 0% -- the anchor bar -- so the fifty
        # traces share one axis and one origin.
        for trace in figure.data[1:-1]:
            assert trace.y[0] == 0.0

    def test_the_history_is_drawn_first(self, figure):
        assert "recent tape" in figure.data[0].name

    def test_the_consensus_is_drawn_last(self, figure, sweep):
        assert "median across" in figure.data[-1].name

    def test_the_boundary_line_stands_on_the_first_projected_bar(self, figure, pipe):
        # The anchor is the archive's last bar, and offset 0 *is* the anchor, so the
        # first bar that belongs to the projection alone is the one after it.
        shapes = [s for s in figure.layout.shapes if s.type == "line"]
        assert shapes, "the chart has no boundary line"
        assert shapes[0].x0 == pipe.n_bars

    def test_the_axis_covers_the_history_and_the_projection(self, figure, pipe, sweep):
        # The history is the archive's *last* 500 bars -- not the whole archive --
        # so the axis starts just before that span's left edge, not at zero.
        lo, hi = figure.layout.xaxis.range
        assert lo <= pipe.n_bars - 500
        assert hi >= pipe.n_bars + sweep.horizon

    def test_the_history_is_the_recent_bars_not_the_whole_archive(self, figure, pipe):
        # 500 recent bars, as asked for -- not the archive, which would squash the
        # projections into a sliver at the right-hand edge.
        hist = figure.data[0]
        assert len(hist.x) == 500
        assert hist.x[0] == pipe.n_bars - 500
        assert hist.x[-1] == pipe.n_bars - 1

    def test_the_y_axis_is_named_in_percent(self, figure):
        assert "percent" in figure.layout.yaxis.title.text.lower()


# --------------------------------------------------------------------------- #
# The section: behaviour, not source shape
# --------------------------------------------------------------------------- #
class _RecordingSt:
    """A ``st`` stand-in that records what the section draws.

    ``cache_resource``/``cache_data`` pass through to the real decorators so
    ``progression_sweep_for`` keeps its caching behaviour; everything the
    section *draws* is recorded instead, which is the behaviour under test.
    """

    cache_resource = staticmethod(st.cache_resource)
    cache_data = staticmethod(st.cache_data)

    def __init__(self):
        self.session_state: dict = {}
        self.calls: list = []

    def subheader(self, value, **kwargs):
        self.calls.append(("subheader", value))

    def info(self, value, **kwargs):
        self.calls.append(("info", value))

    def warning(self, value, **kwargs):
        self.calls.append(("warning", value))

    def markdown(self, value, **kwargs):
        self.calls.append(("markdown", value))

    def plotly_chart(self, fig, **kwargs):
        self.calls.append(("plotly_chart", kwargs.get("key"), fig))

    def dataframe(self, frame, **kwargs):
        self.calls.append(("dataframe", frame))

    @contextmanager
    def spinner(self, value, **kwargs):
        self.calls.append(("spinner", value))
        yield

    @contextmanager
    def expander(self, value, **kwargs):
        self.calls.append(("expander", value))
        yield

    def kinds(self):
        return [kind for kind, *_ in self.calls]

    def values(self, kind):
        return [rest[0] for k, *rest in self.calls if k == kind]


def _section_namespace(fake_st):
    """The section and everything it calls, exec'd out of ``app.py``."""
    import plotly.express as px
    import plotly.graph_objects as go

    return load_app_functions(
        {
            "render_progression_section",
            "progression_lengths",
            "progression_length_step",
            "progression_sweep_for",
            "build_progression_figure",
            "_render_progression_table",
            "guide",
            "fill_tokens",
            "hint",
            "hint_html",
            "chart_config",
        },
        namespace={
            "M": M,
            "st": fake_st,
            "go": go,
            "px": px,
            "html": __import__("html"),
            "MAX_PROGRESSION_LENGTH": MAX_PROGRESSION_LENGTH,
            "ProgressionSweep": ProgressionSweep,
            "default_lengths": default_lengths,
            "progression_paths": progression_paths,
            "HELP_ICON": "?",
            "PIPE_LENGTH_FOR_HELP": [240],
            "SYMBOL_FOR_HELP": ["TEST"],
            "ROLLING_WINDOW": 20,
        },
    )


class _NotReadyPipe:
    ready = False
    n_bars = 0
    timeframe = "1m"


class TestProgressionSection:
    """What the section draws, exercised directly.

    The section lives inside the Live poll fragment, which re-fetches from
    Yahoo on every poll and therefore cannot be driven by a test.  Calling
    :func:`render_progression_section` itself is the behavioural level: it
    is the code the fragment runs, with the fetch already done.
    """

    def test_there_is_no_progression_tab(self):
        # The demotion is the contract: Progression is Live content, so no
        # tab bar may ever list it.  Read off the app's own TAB_ORDER rather
        # than restated, so adding the tab back fails here by name.
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert "Progression" not in names
        assert "Live" in names

    def test_the_live_fragment_delegates_to_the_section(self):
        # The one wiring fact that cannot be exercised behaviourally: the
        # fragment re-fetches, so no test can run it.  Asserted on the AST
        # call graph rather than on text, so a comment quoting the call
        # cannot satisfy it and a rename cannot slip past it.
        import ast

        from apphelpers import app_source

        tree = ast.parse(app_source())
        live = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "render_live_tab")
        called = {c.func.id for c in ast.walk(live)
                  if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        assert "render_progression_section" in called, (
            "the Live fragment must delegate the sweep to "
            "render_progression_section; inlining it there again would put "
            "the section back behind the Yahoo re-fetch, untestable"
        )

    def test_a_not_ready_pipeline_draws_the_stub_and_no_chart(self, pipe):
        fake = _RecordingSt()
        ns = _section_namespace(fake)
        ns["render_progression_section"](_NotReadyPipe(), "TEST")
        assert fake.values("subheader") == ["Progression"]
        assert any("unavailable" in v for v in fake.values("info"))
        assert "plotly_chart" not in fake.kinds()
        assert "dataframe" not in fake.kinds()

    def test_a_ready_pipeline_draws_the_sweep_chart_and_table(self, pipe, sweep):
        fake = _RecordingSt()
        ns = _section_namespace(fake)
        # The sweep is the fixture's, at the fixture's short horizon: the
        # section's own cache key names the real horizon, but the chart and
        # table under test are the section's rendering of whatever sweep it
        # is handed, so the cached helper is replaced with the fixture.
        ns["progression_sweep_for"] = lambda *a, **k: sweep
        ns["render_progression_section"](pipe, "TEST")

        charts = [(rest[0], rest[1]) for kind, *rest in fake.calls
                  if kind == "plotly_chart"]
        assert len(charts) == 1
        key, fig = charts[0]
        assert key == "progression_paths"
        assert len(fig.data) == 1 + len(sweep.answered) + 1
        assert "TEST" in fig.layout.title.text

        tables = fake.values("dataframe")
        assert len(tables) == 1
        assert len(tables[0]) == len(sweep.paths)

    def test_the_guide_renders_with_the_horizon_substituted(self, pipe):
        fake = _RecordingSt()
        ns = _section_namespace(fake)
        ns["render_progression_section"](_NotReadyPipe(), "TEST")
        assert "expander" in fake.kinds(), (
            "the section must draw its guide; an orphaned TAB_GUIDE entry "
            "renders nothing and ships with no explanation"
        )
        guide_text = "\n".join(fake.values("markdown"))
        assert "fifty different lookbacks" in guide_text
        assert "[[PROGRESSION_HORIZON]]" not in guide_text, (
            "the horizon token must be substituted by fill_tokens; a raw "
            "token on screen is a stale-number bug"
        )
        assert "300 bars" in guide_text

    def test_the_section_draws_no_widget(self, pipe):
        # Behavioural form of the old source grep: run the section and
        # assert no widget was drawn.  A widget here would register its key
        # on every Live poll -- the fragment re-runs every 60 seconds -- and
        # collide with the Live tab's own controls.
        fake = _RecordingSt()
        ns = _section_namespace(fake)
        ns["render_progression_section"](_NotReadyPipe(), "TEST")
        for widget in ("slider", "number_input", "button", "selectbox",
                       "text_input", "radio", "checkbox"):
            assert not hasattr(fake, widget) or widget not in fake.kinds(), widget
        # The recording fake has no widget methods at all, so reaching this
        # line already proves none was called; assert the draw list instead.
        assert set(fake.kinds()) <= {
            "subheader", "info", "warning", "markdown", "plotly_chart",
            "dataframe", "spinner", "expander",
        }
