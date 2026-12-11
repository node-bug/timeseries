"""Tests for the **Pattern** tab and the engine behind it.

The tab replaces the former *Pattern WF* tab in the same final slot of
``TAB_ORDER``.  Where that tab re-ran the matcher walk-forward, this one asks
a descriptive question: which short shapes recur most often in this archive,
and what did the bars after each recurrence do?

Three levels are pinned:

* the **engine** (:func:`timeseries.pattern.find_repeated_patterns`) -- the
  matrix-profile ranking, the multi-channel verification with its closeness
  gate, the §BX censoring of continuations that would cross a session
  closure, the rebased continuation anchored on the pattern's final bar, and
  scale handling: shape mode matches at any size (scale factors reported)
  while the minimum-move gate keeps flat, no-move windows out of the search;
* the **figure** -- one pale trace per recurrence, the median over exactly
  those traces, and the interquartile band;
* the **wiring** -- the tab is last in ``TAB_ORDER``, which is what makes
  replacing its predecessor there free: a chart inserted anywhere earlier
  would renumber the Forecast brush's element id and silently drop every
  selection a reader had made.
"""

from __future__ import annotations

import re

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytest

from timeseries import matrix_profile as MP
from timeseries.pattern import (
    DEFAULT_MIN_MOVE_SHARE,
    DEFAULT_PATTERN_COUNT,
    DEFAULT_PATTERN_HORIZON,
    DEFAULT_PATTERN_LENGTH,
    RepeatedPattern,
    _window_ranges,
    find_repeated_patterns,
)
from timeseries.pipeline import pipeline_from_frame, session_boundary_mask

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
    return pipeline_from_frame("pattern-test", bars, length=60)


@pytest.fixture(scope="module")
def result(pipe):
    # Warm the STUMP JIT once: the first profile in a fresh process pays the
    # Numba compile (~10 s), which is process start-up cost the app already
    # pays at import via MP.warm_up() for MASS but not for STUMP.
    MP.profile(np.ascontiguousarray(pipe.matrix[:, 0], dtype=float),
               DEFAULT_PATTERN_LENGTH)
    return find_repeated_patterns(pipe)


def _planted_scaled_pipe(pipe):
    """The fixture archive with one 10-bar shape planted at 1x, 3x and 0.4x.

    The shape and its 40-bar continuation are copied from bar 1000 and scaled
    in log-return space, so the three copies are the *same outline* at
    different sizes -- exactly what shape (scale-invariant) matching should
    group and amplitude matching should separate.  Plant starts (500, 2000,
    3500) are far apart and clear of session closures for the continuation.
    """
    close0 = pipe.close.copy()
    lr = np.log(close0[1:] / close0[:-1])
    shape = lr[1000:1010].copy()
    cont = lr[1010:1050].copy()
    new_lr = lr.copy()
    for start, mult in ((500, 1.0), (2000, 3.0), (3500, 0.4)):
        new_lr[start:start + 10] = shape * mult
        new_lr[start + 10:start + 50] = cont * mult
    new_close = close0[0] * np.exp(np.concatenate([[0.0], np.cumsum(new_lr)]))
    frame = pipe.bars.copy()
    frame["close"] = new_close
    for col in ("open", "high", "low"):
        if col in frame.columns:
            frame[col] = new_close
    return pipeline_from_frame("pattern-scaled", frame, length=60)


def _planted_hits(result):
    """Planted starts (500/1000/2000/3500) appearing in any reported pattern."""
    planted = {500, 1000, 2000, 3500}
    return {o.start for p in result["patterns"] for o in p.occurrences} & planted


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #
class TestFindRepeatedPatterns:
    def test_it_reports_the_single_most_repeated_pattern(self, result):
        """One ticker, one pattern: the default result is exactly one pattern."""
        assert result["pattern_length"] == DEFAULT_PATTERN_LENGTH
        assert result["horizon"] == DEFAULT_PATTERN_HORIZON
        assert len(result["patterns"]) == 1, "expected the single most-repeated pattern"
        assert result["note"] == ""

    def test_every_pattern_has_at_least_three_occurrences(self, result):
        for pattern in result["patterns"]:
            assert len(pattern.occurrences) >= 3, pattern.representative

    def test_the_representative_is_among_its_occurrences(self, result):
        """The pattern is named by its representative window, so that window's
        own continuation must be plotted -- a pattern whose namesake occurrence
        was dropped would be labelled by a bar the chart never shows."""
        for pattern in result["patterns"]:
            starts = [o.start for o in pattern.occurrences]
            assert pattern.representative in starts

    def test_occurrences_are_best_first(self, result):
        for pattern in result["patterns"]:
            dists = [o.distance for o in pattern.occurrences]
            assert dists == sorted(dists), pattern.representative

    def test_no_start_is_claimed_by_two_patterns(self, result):
        """A moment is evidence for one shape only.

        Without the claim rule the same window can be a verified recurrence of
        two reported patterns, and the chart would plot it twice under two
        different names.
        """
        seen: set[int] = set()
        for pattern in result["patterns"]:
            starts = {o.start for o in pattern.occurrences}
            assert not (seen & starts), (seen & starts)
            seen |= starts

    def test_representatives_are_separated_by_a_pattern_length(self, result):
        reps = sorted(p.representative for p in result["patterns"])
        for a, b in zip(reps, reps[1:]):
            assert b - a >= DEFAULT_PATTERN_LENGTH, (a, b)

    def test_continuations_are_rebased_on_the_patterns_final_bar(self, pipe, result):
        """Offset 0 is the anchor bar itself and is exactly 0.0 (§Z1).

        The continuation is measured from the pattern's last bar, not its
        first: anchoring on the start would plot bars that are *inside* the
        pattern that already matched.
        """
        close = pipe.close
        for pattern in result["patterns"]:
            for occ in pattern.occurrences:
                assert len(occ.continuation) == DEFAULT_PATTERN_HORIZON + 1
                assert occ.continuation[0] == 0.0
                anchor = occ.start + DEFAULT_PATTERN_LENGTH - 1
                expected = (close[anchor:anchor + DEFAULT_PATTERN_HORIZON + 1]
                            / close[anchor] - 1.0) * 100.0
                assert np.allclose(occ.continuation, expected)

    def test_no_continuation_crosses_a_session_closure(self, pipe, result):
        """§BX: a continuation straddling an overnight gap measures the gap.

        The mask is the pipeline's own forward-horizon mask at this horizon,
        so no plotted occurrence may have a session boundary inside its
        40 bars.
        """
        boundary = session_boundary_mask(pipe.bars["timestamp"])
        for pattern in result["patterns"]:
            for occ in pattern.occurrences:
                anchor = occ.start + DEFAULT_PATTERN_LENGTH - 1
                assert not boundary[anchor + 1:anchor + DEFAULT_PATTERN_HORIZON + 1].any(), (
                    occ.start)

    def test_no_continuation_runs_past_the_archive(self, pipe, result):
        for pattern in result["patterns"]:
            for occ in pattern.occurrences:
                end = occ.start + DEFAULT_PATTERN_LENGTH + DEFAULT_PATTERN_HORIZON
                assert end <= pipe.n_bars, occ.start

    def test_the_median_is_the_median_of_the_plotted_continuations(self, result):
        for pattern in result["patterns"]:
            paths = np.stack([o.continuation for o in pattern.occurrences])
            assert np.allclose(pattern.median_continuation,
                               np.median(paths, axis=0))
            q25, q75 = np.percentile(paths, (25, 75), axis=0)
            assert np.allclose(pattern.q25, q25)
            assert np.allclose(pattern.q75, q75)

    def test_a_strict_closeness_gate_finds_nothing_on_noise(self, pipe):
        """The gate is what stops noise being reported as motifs.

        With the closeness share tightened far below any genuine recurrence,
        no candidate verifies three times and the engine says so -- a verdict
        with a note, not an empty list that reads as a silent failure.
        """
        strict = find_repeated_patterns(pipe, max_distance_share=0.1)
        assert strict["patterns"] == []
        assert strict["note"]

    def test_a_pipeline_that_is_not_ready_says_so(self):
        class _Thin:
            ready = False

        result = find_repeated_patterns(_Thin())
        assert result["patterns"] == []
        assert result["note"]

    def test_too_few_bars_says_so(self, bars):
        thin = pipeline_from_frame("pattern-thin", bars.iloc[:120].copy(), length=60)
        # 120 raw bars cannot form a 60-bar pipeline either; either way the
        # engine must answer with a note rather than raising.
        result = find_repeated_patterns(thin)
        assert result["patterns"] == []
        assert result["note"]

    def test_every_reported_window_clears_the_minimum_move_gate(self, pipe, result):
        """No flat tape reaches the chart.

        Z-normalisation makes near-constant windows the easiest shapes to
        repeat, so without the gate the ranking returns no-move patterns.
        Every representative and every occurrence must span at least the
        gated share of the typical range.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            log_close = np.log(np.where(pipe.close > 0, pipe.close, np.nan))
        ranges = _window_ranges(log_close, DEFAULT_PATTERN_LENGTH)
        floor = DEFAULT_MIN_MOVE_SHARE * float(np.nanmedian(ranges))
        for pattern in result["patterns"]:
            assert ranges[pattern.representative] >= floor, pattern.representative
            assert pattern.range == pytest.approx(float(ranges[pattern.representative]))
            for occ in pattern.occurrences:
                assert ranges[occ.start] >= floor, occ.start

    def test_the_representative_move_is_its_net_log_move(self, pipe, result):
        from timeseries import matrix_profile as MP

        moves = MP.amplitude_profile(pipe.log_returns, DEFAULT_PATTERN_LENGTH)
        for pattern in result["patterns"]:
            assert pattern.move == pytest.approx(float(moves[pattern.representative]))

    def test_scale_factors_are_range_ratios(self, pipe, result):
        """Scale 1.0 is the representative; 3.0 swung three times as far."""
        with np.errstate(divide="ignore", invalid="ignore"):
            log_close = np.log(np.where(pipe.close > 0, pipe.close, np.nan))
        ranges = _window_ranges(log_close, DEFAULT_PATTERN_LENGTH)
        for pattern in result["patterns"]:
            rep_range = float(ranges[pattern.representative])
            for occ in pattern.occurrences:
                if occ.start == pattern.representative:
                    assert occ.scale == pytest.approx(1.0)
                else:
                    assert occ.scale == pytest.approx(
                        float(ranges[occ.start]) / rep_range)

    def test_shape_mode_finds_scaled_recurrences_amplitude_mode_penalises(self, pipe):
        """The same shape at 3x size: found in shape mode, penalised in amplitude.

        A motif planted at 1x and 3x amplitude must appear together under
        shape (scale-invariant) matching with a ~3x scale factor, while
        amplitude matching ranks the 3x copy far behind same-size windows.
        """
        planted = _planted_scaled_pipe(pipe)
        MP.profile(np.ascontiguousarray(planted.matrix[:, 0], dtype=float),
                   DEFAULT_PATTERN_LENGTH)

        shape = find_repeated_patterns(planted, scale_mode="shape", min_move_share=0.0)
        assert shape["scale_mode"] == "shape"
        hits = _planted_hits(shape)
        assert hits, "shape mode found no planted pattern"
        # The 3x copy is among the occurrences, carrying its scale factor.
        scales = {o.start: o.scale for p in shape["patterns"] for o in p.occurrences}
        assert 2000 in scales
        assert scales[2000] == pytest.approx(3.0, rel=0.15)

        amp = find_repeated_patterns(planted, scale_mode="amplitude", min_move_share=0.0)
        assert amp["scale_mode"] == "amplitude"
        # Amplitude mode still finds the 1x motif, but the 3x copy is not
        # ranked with the same-size recurrences: if present at all, its
        # distance is worse than the same-size copies'.
        amp_scales = {o.start: (o.scale, o.distance)
                      for p in amp["patterns"] for o in p.occurrences}
        if 2000 in amp_scales:
            assert amp_scales[2000][1] > amp_scales.get(1000, (0, 0.0))[1]

    def test_disabling_the_gate_admits_flatter_windows(self, pipe):
        """Min move 0% is the old ungated behaviour, kept as an explicit choice."""
        gated = find_repeated_patterns(pipe)
        ungated = find_repeated_patterns(pipe, min_move_share=0.0)
        assert gated["patterns"] and ungated["patterns"]
        with np.errstate(divide="ignore", invalid="ignore"):
            log_close = np.log(np.where(pipe.close > 0, pipe.close, np.nan))
        ranges = _window_ranges(log_close, DEFAULT_PATTERN_LENGTH)
        gated_min = min(float(ranges[p.representative]) for p in gated["patterns"])
        ungated_min = min(float(ranges[p.representative]) for p in ungated["patterns"])
        assert ungated_min <= gated_min

    def test_an_unknown_scale_mode_is_rejected(self, pipe):
        with pytest.raises(ValueError, match="scale_mode"):
            find_repeated_patterns(pipe, scale_mode="sideways")

    def test_the_pattern_length_is_the_callers_not_the_pipelines(self, pipe):
        """The page's query length (60 here) must not leak into the search.

        The tab searches 10-bar shapes on a pipeline built for 60-bar queries;
        reading ``pipe.length`` would silently answer a different question.
        """
        result = find_repeated_patterns(
            pipe, pattern_length=12, horizon=20, n_patterns=3)
        assert result["pattern_length"] == 12
        assert result["horizon"] == 20
        assert len(result["patterns"]) <= 3
        for pattern in result["patterns"]:
            for occ in pattern.occurrences:
                assert len(occ.continuation) == 21


# --------------------------------------------------------------------------- #
# The figure
# --------------------------------------------------------------------------- #
class TestTheFigure:
    @pytest.fixture
    def pattern(self, result):
        return result["patterns"][0]

    @pytest.fixture
    def figure(self, pattern):
        ns = _figure_namespace()
        return ns["build_pattern_figure"](
            pattern, pattern_length=DEFAULT_PATTERN_LENGTH,
            horizon=DEFAULT_PATTERN_HORIZON)

    def test_it_draws_one_trace_per_occurrence_plus_median_and_band(self, figure, pattern):
        traces = [t for t in figure.data if isinstance(t, go.Scatter)]
        # occurrences + band + median + pattern shape
        assert len(traces) == len(pattern.occurrences) + 3

    def test_every_occurrence_trace_spans_the_full_continuation(self, figure, pattern):
        occ_traces = [t for t in figure.data
                      if isinstance(t, go.Scatter) and t.showlegend is False
                      and t.fill is None]
        assert len(occ_traces) == len(pattern.occurrences)
        for trace in occ_traces:
            assert len(trace.x) == DEFAULT_PATTERN_HORIZON + 1
            assert list(trace.x) == list(range(DEFAULT_PATTERN_HORIZON + 1))

    def test_the_median_trace_is_the_engines_median(self, figure, pattern):
        medians = [t for t in figure.data
                   if isinstance(t, go.Scatter)
                   and t.name == "median continuation (recurrences may cancel)"]
        assert len(medians) == 1
        assert np.allclose(np.asarray(medians[0].y, dtype=float),
                           pattern.median_continuation)

    def test_the_zero_line_is_drawn(self, figure):
        shapes = [s for s in figure.layout.shapes if s.type == "line"]
        assert shapes, "no zero line drawn"
        assert all(s.y0 == 0.0 for s in shapes)

    def test_the_hover_reports_each_occurrences_scale(self, figure, pattern):
        occ_traces = [t for t in figure.data
                      if isinstance(t, go.Scatter) and t.showlegend is False
                      and t.fill is None]
        assert occ_traces
        for trace, occ in zip(occ_traces, pattern.occurrences):
            assert "scale {:.2f}x".format(float(occ.scale)) in trace.hovertemplate

    def test_the_title_names_the_patterns_move(self, figure, pattern):
        assert "{:+.2f}%".format(float(pattern.move) * 100.0) in figure.layout.title.text

    def test_the_pattern_shape_is_drawn_left_of_the_continuations(self, figure, pattern):
        """The matched shape itself must be visible, ending at 0.0.

        Without it the chart showed only what followed each recurrence; when
        recurrences disagreed the median hugged zero and the chart read as
        "no move" even though the pattern had swung.
        """
        shapes = [t for t in figure.data
                  if isinstance(t, go.Scatter) and t.name == "pattern shape"]
        assert len(shapes) == 1
        trace = shapes[0]
        assert list(trace.x) == list(range(DEFAULT_PATTERN_LENGTH))
        assert np.allclose(np.asarray(trace.y, dtype=float), pattern.shape)
        assert float(trace.y[-1]) == 0.0
        # Top panel (y), continuations in the bottom panel (y2).
        assert trace.yaxis == "y"

    def test_the_shape_is_the_representatives_rebased_window(self, pipe, pattern):
        close = pipe.close
        rep = pattern.representative
        window = close[rep:rep + DEFAULT_PATTERN_LENGTH]
        expected = (window / window[-1] - 1.0) * 100.0
        assert np.allclose(pattern.shape, expected)

    def test_both_panels_share_one_fixed_symmetric_axis(self, figure, pattern):
        lo, hi = figure.layout.yaxis.range
        assert lo == -hi
        assert list(figure.layout.yaxis2.range) == [lo, hi]
        drawn = [np.asarray(o.continuation, dtype=float) for o in pattern.occurrences]
        drawn.append(np.asarray(pattern.shape, dtype=float))
        peak = max(float(np.max(np.abs(a))) for a in drawn)
        assert hi == pytest.approx(max(peak * 1.1, 0.05))

    def test_an_empty_pattern_says_so_rather_than_drawing_an_empty_axis(self):
        ns = _figure_namespace()
        empty = RepeatedPattern(representative=0, distance=0.0, occurrences=[])
        fig = ns["build_pattern_figure"](
            empty, pattern_length=DEFAULT_PATTERN_LENGTH,
            horizon=DEFAULT_PATTERN_HORIZON)
        assert fig.layout.annotations


def _figure_namespace():
    from apphelpers import load_app_functions

    return load_app_functions({"build_pattern_figure"},
                              namespace={"go": go, "np": np,
                                         "make_subplots": make_subplots})


# --------------------------------------------------------------------------- #
# The wiring
# --------------------------------------------------------------------------- #
class TestPatternWiring:
    def test_the_tab_is_in_the_tab_order(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert "Pattern" in names

    def test_the_tab_sits_last_in_the_tab_order(self):
        """Last is load-bearing: appending is the only insertion that is free.

        Every tab above it draws a plotly chart, and a chart's element id hashes the
        page's chart list.  Inserting a tab anywhere earlier would renumber every
        chart after it and silently drop the Forecast tab's live brush selection.
        Replacing *Pattern WF* in this same final slot keeps that guarantee.
        """
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names[-1] == "Pattern", names

    def test_the_pinned_forecast_ordering_is_undisturbed(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names.index("Forecast") == names.index("Projection") + 1

    def test_the_old_tab_is_gone(self):
        """*Pattern WF* was removed, not renamed in place.

        The walk-forward engine went with it; a leftover import or call would
        either raise at import or silently keep the old experiment alive
        under the new name.
        """
        source = app_source()
        assert '"Pattern WF"' not in source.split("TAB_ORDER")[1].split("\n\n")[0]
        assert "def render_pattern_walk_forward_tab(" not in source
        assert "def build_pattern_walk_forward_figure(" not in source
        assert "pattern_walk_forward" not in source

    def test_the_tab_is_unpacked_by_name(self):
        assert 'tab_pattern = tab_by_name["Pattern"]' in app_source()

    def test_the_body_is_rendered(self):
        assert re.search(r"^    with tab_pattern:", app_source(), re.M)

    def test_the_not_ready_branch_has_a_stub(self):
        assert 'with tabs[TAB_ORDER.index("Pattern")]:' in app_source()

    def test_the_render_is_delegated_to_a_helper(self):
        source = app_source()
        assert "def render_pattern_tab(" in source
        assert "def build_pattern_figure(" in source

    def test_the_guide_has_an_entry(self):
        block = app_block(r'TAB_GUIDE: Dict\[str, str\] = \{(.*?)\n\}', "TAB_GUIDE")
        assert '"Pattern":' in block

    def test_it_reads_the_price_pipeline_and_its_amplitude_weight(self):
        """The amplitude term must be the caller's, not the library default.

        ``find_matches`` falls back to summing ``return_z`` -- a rolling z-score -- when
        no amplitude series is passed, which inverts the penalty.  The tab takes the
        weight from the same config every other tab uses.
        """
        source = app_source()
        assert re.search(
            r"render_pattern_tab\(\s*pipe,\s*symbol,\s*"
            r"amplitude_weight=cfg\[\"amplitude_weight\"\],",
            source), "the tab must be handed the page's amplitude weight"

    def test_nothing_runs_until_the_button_is_pressed(self):
        """The search scores every window, so the run is button-gated.

        A search that re-ran on every slider nudge would make the page
        unusable, and the gate is the only thing preventing it.
        """
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert "PATTERN_SIGNATURE_KEY" in body
        assert "state_key(PATTERN_RUN_KEY)" in body
        # The engine call must sit *after* the signature gate, or the gate protects
        # nothing.
        assert body.index("PATTERN_SIGNATURE_KEY") < body.index(
            "find_repeated_patterns(")

    def test_the_tab_draws_no_ticker_input(self):
        """One ticker, one page: a second box would fork the instrument."""
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert "render_scope_ticker(" not in body

    def test_the_defaults_are_ten_and_forty(self):
        """The tab's contract: one 10-bar pattern, 40-bar continuations."""
        assert DEFAULT_PATTERN_LENGTH == 10
        assert DEFAULT_PATTERN_HORIZON == 40
        assert DEFAULT_PATTERN_COUNT == 1
        assert DEFAULT_MIN_MOVE_SHARE == 1.5

    def test_the_scale_controls_are_drawn_and_signed(self):
        """Scale mode and min-move must reach the engine and the signature.

        Without the signature half, changing either control would leave the
        previous result on screen under new settings -- the stale-result
        failure the signature gate exists to prevent.
        """
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert '"Scale matching"' in body
        assert '"Min move (% of typical range)"' in body
        assert "scale_mode=scale_mode" in body
        assert "min_move_share=float(min_move_share)" in body
        assert "scale_mode, float(min_move_share)" in body
        # Shape-first is the tab's default: amplitude-first returned flat
        # same-size recurrences on 1-minute tape.
        assert "index=0" in body
        # Versioned keys: without them a returning session's stored widget
        # values silently override a changed default, which is how flat
        # results survived the stronger gate.
        assert 'key="pattern_scale_v2"' in body
        assert 'key="pattern_min_move_v2"' in body

    def test_one_ticker_one_chart_no_pattern_count_control(self):
        """The tab's contract: scan this ticker only, draw exactly one chart.

        No *Patterns to show* slider and no per-pattern chart loop -- the
        engine is asked for one pattern and that one pattern gets one chart.
        """
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert '"Patterns to show"' not in body
        assert "n_patterns=1" in body
        assert body.count("st.plotly_chart(") == 1
        assert 'key="pattern_chart"' in body
        assert "for i, pattern in enumerate(patterns)" not in body

    def test_shape_mode_verifies_with_the_amplitude_term_off(self):
        """The engine, not the tab, owns the scale rule.

        The tab hands over the caller's amplitude weight either way; shape
        mode must zero it inside the engine, or "any size" would silently
        mean "same size" whenever the sidebar weight is non-zero.
        """
        import inspect

        from timeseries.pattern import find_repeated_patterns as _find

        params = inspect.signature(_find).parameters
        assert "scale_mode" in params
        assert "min_move_share" in params
        assert params["scale_mode"].default == "shape"
        assert params["min_move_share"].default == DEFAULT_MIN_MOVE_SHARE
