"""Tests for the **Pattern** tab and the motif engine behind it.

The tab answers the question every other tab presupposes -- *which* shape repeats
most in this archive -- without a window the reader chose.  Three claims are pinned,
at three levels:

* the **engine** (:mod:`timeseries.matrix_profile`) -- the closest pair of
  non-overlapping windows is the most repeated pattern; pairs are unordered and
  counted once; flat windows are never candidates, because two constant stretches
  score as identical and would otherwise always win;
* the **wiring** -- the tab is appended at the end of ``TAB_ORDER``, which is what
  makes appending it free: a chart inserted anywhere earlier would renumber the
  Forecast brush's element id and silently drop every selection a reader had made;
* the **render** -- the body executes against a live pipeline, the length slider is
  bounded by the query floor/ceiling and by half the archive, and a too-thin archive
  is reported rather than handed an inverted slider range.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from timeseries.matrix_profile import (
    motif_max_distance,
    motif_occurrences,
    motif_report,
    panel_motif_report,
)
from timeseries.pipeline import pipeline_from_frame

from apphelpers import app_block, app_source, load_app_functions
from session_bars import session_bars


class _StubSearch:
    """A two-ticker stand-in for ``PanelSearch`` in render tests.

    ``panel`` maps ticker to ``(matrix, aligned_frame)`` -- the shape
    :func:`timeseries.panel.build_panel` returns -- and ``close_aligned``
    returns the frame's close column, as the real search does.
    """

    def __init__(self, pipe):
        self.panel = {
            "TEST": (pipe.matrix, pipe.bars),
            "OTHER": (pipe.matrix, pipe.bars),
        }

    def close_aligned(self, ticker):
        entry = self.panel.get(ticker)
        if entry is None:
            return np.array([])
        return entry[1]["close"].to_numpy(dtype=float)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def bars():
    return session_bars(3000, seed=11)


@pytest.fixture(scope="module")
def pipe(bars):
    return pipeline_from_frame("TEST@1m", bars, length=60)


def _planted(seed: int = 0, n: int = 400, length: int = 20):
    """Noise with one shape planted twice, near-identically, well apart."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    motif = rng.normal(size=length)
    x[10:10 + length] = motif
    x[200:200 + length] = motif + 0.01 * rng.normal(size=length)
    return x


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #
class TestMotifReport:
    def test_the_planted_repeat_is_the_closest_pair(self):
        report = motif_report(_planted(), 20)
        assert report["pairs"], "a planted repeat must produce a pair"
        a, b, distance = report["pairs"][0]
        assert (a, b) == (10, 200)
        assert distance < 0.1

    def test_pairs_are_ordered_and_non_overlapping(self):
        report = motif_report(_planted(), 20, top=5)
        for a, b, _ in report["pairs"]:
            assert a < b
            assert b - a >= 20

    def test_a_mutual_pair_is_counted_once(self):
        """The profile sees a mutual pair from both ends; the report must not.

        Without dedupe the top of the list is the same evidence twice, and the
        "other closest pairs" table would be one pair wearing two rows.
        """
        report = motif_report(_planted(), 20, top=5)
        pairs = [(a, b) for a, b, _ in report["pairs"]]
        assert len(pairs) == len(set(pairs))

    def test_pairs_are_closest_first(self):
        report = motif_report(_planted(), 20, top=5)
        distances = [d for _, _, d in report["pairs"]]
        assert distances == sorted(distances)

    def test_the_percentile_ranks_the_motif_against_every_window(self):
        report = motif_report(_planted(), 20)
        assert 0.0 < report["percentile"] < 0.05
        assert report["n_windows"] == 400 - 20 + 1

    def test_flat_windows_are_never_candidates(self):
        """Two constant stretches score distance 0 -- and must still lose.

        This is the guard that keeps "nothing happened" from being reported as
        the most repeated pattern of every quiet archive.
        """
        rng = np.random.default_rng(1)
        x = rng.normal(size=400)
        x[100:200] = 5.0  # a long flat stretch: many identical windows
        motif = rng.normal(size=20)
        x[10:30] = motif
        x[300:320] = motif + 0.01 * rng.normal(size=20)
        report = motif_report(x, 20)
        a, b, _ = report["pairs"][0]
        assert (a, b) == (10, 300)

    def test_an_all_flat_series_has_no_motif(self):
        report = motif_report(np.ones(200), 20)
        assert report["pairs"] == []
        assert np.isnan(report["percentile"])

    def test_a_series_too_short_to_repeat_reports_empty(self):
        report = motif_report(np.arange(30.0), 20)
        assert report["pairs"] == []
        assert report["n_windows"] == 11

    def test_a_single_occurrence_is_not_a_repeat(self):
        """One planted shape, seen once, must not pair with its own neighbours."""
        rng = np.random.default_rng(2)
        x = rng.normal(size=300)
        x[50:70] = rng.normal(size=20)
        report = motif_report(x, 20)
        for a, b, _ in report["pairs"]:
            assert b - a >= 20
        # And nothing in the result is suspiciously identical to the plant.
        assert all(d > 0.5 for _, _, d in report["pairs"][:1])

    def test_an_explicit_separation_is_respected(self):
        report = motif_report(_planted(), 20, min_separation=100)
        for a, b, _ in report["pairs"]:
            assert b - a >= 100

    def test_invalid_length_raises(self):
        with pytest.raises(ValueError):
            motif_report(np.arange(100.0), 0)

    def test_non_finite_series_raises(self):
        x = _planted()
        x[5] = np.nan
        with pytest.raises(ValueError):
            motif_report(x, 20)


class TestMotifOccurrences:
    def test_the_other_occurrence_is_found_first(self):
        occurrences = motif_occurrences(_planted(), 20, 10)
        assert occurrences[0][0] == 200
        assert occurrences[0][1] < 0.1

    def test_the_query_itself_is_excluded(self):
        occurrences = motif_occurrences(_planted(), 20, 10)
        starts = [s for s, _ in occurrences]
        assert 10 not in starts
        assert all(abs(s - 10) >= 20 for s in starts)

    def test_occurrences_are_closest_first_and_separated(self):
        occurrences = motif_occurrences(_planted(), 20, 10, top=5)
        distances = [d for _, d in occurrences]
        assert distances == sorted(distances)
        starts = [s for s, _ in occurrences]
        for i, s in enumerate(starts):
            assert all(abs(s - t) >= 20 for t in starts[:i])

    def test_an_out_of_range_start_raises(self):
        with pytest.raises(ValueError):
            motif_occurrences(_planted(), 20, 999)


class TestMotifDistanceGate:
    """The gate is what separates a repetition from the least-bad pair.

    Every length has a closest pair by construction, so without a cutoff the
    tab would name one on pure noise.  The gate scales with length because
    STUMPY's distance between z-scored windows grows with the window: 0.65
    at 50 bars, 1.25 at ~100.
    """

    def test_the_gate_scales_with_length(self):
        assert motif_max_distance(50) == pytest.approx(0.65)
        assert motif_max_distance(100) == pytest.approx(1.30)
        assert motif_max_distance(10) == pytest.approx(0.13)
        # Linear in length: doubling the window doubles the allowance.
        assert motif_max_distance(100) == pytest.approx(2 * motif_max_distance(50))

    def test_the_report_echoes_the_gate_it_applied(self):
        report = motif_report(_planted(), 20)
        assert report["max_distance"] == pytest.approx(motif_max_distance(20))

    def test_a_planted_repeat_passes_at_50_and_100_bars(self):
        rng = np.random.default_rng(0)
        for length in (50, 100):
            x = rng.normal(size=4000)
            motif = rng.normal(size=length)
            x[100:100 + length] = motif
            x[2000:2000 + length] = motif + 0.02 * rng.normal(size=length)
            report = motif_report(x, length)
            assert report["pairs"], f"planted repeat at L={length} must pass the gate"
            assert report["pairs"][0][2] <= report["max_distance"]

    def test_noise_has_no_motif_at_50_or_100_bars(self):
        """On noise the closest pair exists but must not be reported.

        This is the failure the gate exists to prevent: a ranking with no
        cutoff dresses the least-bad pair up as a finding.
        """
        rng = np.random.default_rng(7)
        for length in (50, 100):
            x = rng.normal(size=4000)
            report = motif_report(x, length)
            assert report["pairs"] == [], (
                f"noise at L={length} produced a motif past the gate"
            )
            assert np.isnan(report["percentile"])

    def test_an_explicit_gate_overrides_the_default(self):
        x = _planted()
        # A gate below the planted distance (0.043) rejects even the plant.
        assert motif_report(x, 20, max_distance=0.01)["pairs"] == []
        # A generous gate admits the plant again.
        assert motif_report(x, 20, max_distance=5.0)["pairs"]

    def test_occurrences_only_include_qualifying_matches(self):
        """Occurrences past the gate are not repetitions of the shape.

        The planted partner qualifies; the next-closest windows on noise sit
        at distance ~7 and must not be listed as occurrences.
        """
        rng = np.random.default_rng(0)
        x = rng.normal(size=4000)
        motif = rng.normal(size=50)
        x[100:150] = motif
        x[2000:2050] = motif + 0.02 * rng.normal(size=50)
        occurrences = motif_occurrences(x, 50, 100, top=10)
        assert [s for s, _ in occurrences] == [2000]
        assert all(d <= motif_max_distance(50) for _, d in occurrences)

    def test_occurrences_never_include_the_query_itself(self):
        """Regression: with the gate, NMS pads with the query (distance 0).

        When fewer than ``top`` windows qualify, suppression fills the rest
        of the list with inf-scored candidates -- the query window first
        among them.  The result must contain only genuine occurrences.
        """
        occurrences = motif_occurrences(_planted(), 20, 10, top=10)
        assert 10 not in [s for s, _ in occurrences]


# --------------------------------------------------------------------------- #
# The wiring
# --------------------------------------------------------------------------- #
class TestPatternWiring:
    def test_the_tab_is_in_the_tab_order(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert "Pattern" in names

    def test_pattern_sits_last(self):
        """Appending is the only insertion that is free.

        Every tab before it draws a plotly chart, and a chart's element id hashes
        the page's chart list.  Inserting a tab anywhere earlier would renumber
        every chart after it and silently drop the Forecast tab's live brush
        selection.  Appending leaves every existing chart's id alone, so the tab
        is pinned after every chart that preceded it rather than merely near
        the end.

        **"Last" is now "third-to-last".**  *Residual matching* and then
        *LightGBM* were appended after *Pattern* for the same reason
        *Pattern* was appended after *Backtest*: appending is the only free
        insertion.  What the invariant protects is that no chart precedes
        *Pattern* that did not precede it before, and that *Forecast* still
        sits immediately after *Projection* -- both still hold.
        """
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names.index("Pattern") == len(names) - 3, names
        assert names[-2:] == ["Residual matching", "LightGBM"], names
        assert names.index("Pattern") > names.index("Backtest"), names

    def test_the_pinned_forecast_ordering_is_undisturbed(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names.index("Forecast") == names.index("Projection") + 1

    def test_the_tab_is_unpacked_by_name(self):
        assert 'tab_pattern = tab_by_name["Pattern"]' in app_source()

    def test_pattern_is_the_default_tab(self):
        """The page opens on Residual matching, stated explicitly by position.

        *Residual matching* is second-to-last in ``TAB_ORDER`` -- appending
        is the only insertion that leaves every chart's element id alone --
        so the landing tab and the first tab are deliberately different.
        ``get_default_tab`` is the one place that says which tab the page
        opens on, and both ``st.tabs`` sites must pass it as ``default=`` or
        the promise is only half kept.  *Pattern* was the landing tab until
        *Residual matching* was appended after it and took the default.
        """
        body = app_block(r"(def get_default_tab\(.*?)\n(?=\ndef |\n# |\nclass )",
                         "get_default_tab")
        assert 'return "Residual matching"' in body
        sites = re.findall(
            r"st\.tabs\(list\(TAB_ORDER\),\s*default=get_default_tab\(\)", app_source())
        assert len(sites) == 2, (
            "both st.tabs sites (ready and not-ready) must open on the default "
            "tab; found %d" % len(sites)
        )

    def test_the_tab_is_rendered_after_backtest(self):
        """Rendered after *Backtest*, matching its position in ``TAB_ORDER``.

        The chart-list invariant is about *render* order, not about the tuple, so a
        tab appended to ``TAB_ORDER`` but drawn above an earlier tab would still
        renumber the charts below it.
        """
        src = app_source()
        assert src.index("    with tab_backtest:") < src.index("    with tab_pattern:"), (
            "the Pattern body must render after Backtest, or a chart after it gets a "
            "new element id"
        )

    def test_it_reads_the_price_pipeline(self):
        assert "render_pattern_tab(pipe, symbol)" in app_source()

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

    def test_the_length_control_is_a_slider(self):
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert '"Pattern length (bars)"' in body
        assert "st.slider(" in body

    def test_the_length_opens_at_240_bars(self):
        """The default is a full-session shape, not the query window.

        240 bars is roughly a session intraday and most of a year daily --
        long enough to be a shape rather than a spike, and the length at
        which a repetition is a finding: at ten bars the distance gate
        rejects every closest pair in the live daily archive, so the tab
        would open on "no repeated pattern" for almost every ticker.
        Clamped into the slider's bounds so a thin archive stays legal.
        """
        source = app_source()
        assert "PATTERN_DEFAULT_LENGTH = 240" in source
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert "default = min(max(PATTERN_DEFAULT_LENGTH, low), high)" in body
        assert "int(pipe.length)" not in body.split("Occurrences to plot")[0]

    def test_the_slider_is_bounded_by_the_archive(self):
        """The ceiling is half the archive: a longer pattern cannot repeat.

        Offering a length the archive cannot hold twice would only produce the
        empty result, so the bound is stated in the control rather than
        discovered in the output.
        """
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert "_pattern_bounds(pipe)" in body
        bounds = app_block(r"(def _pattern_bounds\(.*?)\n(?=def |\n# =)",
                           "_pattern_bounds")
        assert "pipe.n_bars) // 2" in bounds
        assert "active_max_query_bars()" in bounds
        assert "active_min_query_bars()" in bounds

    def test_the_analysis_is_cached_against_the_series(self):
        """Dragging the slider must not recompute the profile every tick.

        The cache key is the series itself (``cache_data`` hashes arrays by
        value), so a different archive can never be served another's motif.
        """
        source = app_source()
        assert "@st.cache_data(show_spinner=False, max_entries=16)" in source
        assert "def _cached_pattern_analysis(" in source
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert "_cached_pattern_analysis(series, length)" in body

    def test_the_engine_is_the_matrix_profile(self):
        """The tab must not grow a second scoring path of its own."""
        body = app_block(r"(def _pattern_analysis\(.*?)\n(?=def |\n# =)",
                         "_pattern_analysis")
        assert "MP.motif_report(" in body
        assert "MP.motif_occurrences(" in body

    def test_the_analysis_applies_the_distance_gate(self):
        """Both engine calls take the gate, so the reported number is applied.

        The tab must not recompute its own cutoff: it asks the engine for the
        gate at this length and passes that same value to the pair search and
        the occurrence search.
        """
        body = app_block(r"(def _pattern_analysis\(.*?)\n(?=def |\n# =)",
                         "_pattern_analysis")
        assert "MP.motif_max_distance(" in body
        assert "max_distance=gate" in body
        assert '"max_distance": float(gate)' in body

    def test_the_occurrences_control_is_a_slider_defaulting_to_the_pair(self):
        """Two is the shipped default; the slider only ever widens the chart."""
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert '"Occurrences to plot"' in body
        assert "value=PATTERN_DEFAULT_OCCURRENCES" in body
        assert "max_value=PATTERN_MAX_OCCURRENCES" in body
        # The single-ticker result draws through the shared helper, which is
        # where the figure call now lives.
        helper = app_block(r"(def _render_pattern_ticker_result\(.*?)\n(?=def |\n# =)",
                           "_render_pattern_ticker_result")
        assert "build_pattern_figure(pipe, analysis, n_occurrences)" in helper

    def test_the_analysis_scores_to_the_chart_ceiling_once(self):
        """The slider re-draws; it must never re-search.

        The occurrences are scored once, up to the chart's ceiling, so dragging
        the slider is a redraw of an existing list rather than a new matrix
        profile per tick.
        """
        body = app_block(r"(def _pattern_analysis\(.*?)\n(?=def |\n# =)",
                         "_pattern_analysis")
        assert "top=PATTERN_MAX_OCCURRENCES" in body
        source = app_source()
        assert "PATTERN_DEFAULT_OCCURRENCES = 2" in source
        assert "PATTERN_MAX_OCCURRENCES = 50" in source


# --------------------------------------------------------------------------- #
# The render
# --------------------------------------------------------------------------- #
class TestTheTabRenders:
    """The body has to run, not just exist -- a NameError inside it is invisible to
    every source-level assertion above."""

    def test_it_draws_a_chart_and_metrics(self, pipe):
        import streamlit as st

        ns = load_app_functions(
            {"render_pattern_tab", "build_pattern_figure", "_pattern_bounds",
             "_snap_pattern_length", "_pattern_analysis", "guide", "hint",
             "hint_html", "chart_config", "state_key", "fill_tokens",
             "stamp_labels", "_render_pattern_ticker_result",
             "_render_pattern_database"},
            namespace={
                "st": st,
                "html": __import__("html"),
                "go": __import__("plotly.graph_objects", fromlist=["go"]),
                "np": np,
                "pd": pd,
                "MP": __import__("timeseries.matrix_profile", fromlist=["MP"]),
                "PATTERN_TOP_PAIRS": 5,
                "PATTERN_TOP_OCCURRENCES": 10,
                "PATTERN_DEFAULT_LENGTH": 240,
                "PATTERN_LENGTH_STEP": 10,
                "PATTERN_DEFAULT_OCCURRENCES": 2,
                "PATTERN_MAX_OCCURRENCES": 50,
                "PATTERN_SCOPES": ("Entire database", "This ticker"),
                "PATTERN_DEFAULT_SCOPE": "Entire database",
                "px": __import__("plotly.express", fromlist=["px"]),
                "TAB_GUIDE": {},
                "HELP_ICON": "?",
                "PIPE_LENGTH_FOR_HELP": [60],
                "SYMBOL_FOR_HELP": ["TEST"],
                "ACTIVE_TIMEFRAME": ["1m"],
                "active_min_query_bars": lambda: 8,
                "active_max_query_bars": lambda: 390,
                "tf_key": lambda: "1m",
                "_cached_pattern_analysis": lambda series, length: {
                    "length": int(length),
                    "n_windows": max(0, len(series) - int(length) + 1),
                    "pairs": [(0, 100, 0.25)],
                    "percentile": 0.01,
                    "max_distance": 0.65,
                    "occurrences": [(100, 0.25), (200, 0.5), (300, 0.75),
                                    (400, 1.0)],
                },
                # The database scope is the default, so the render must survive
                # it: stub the anchored analysis to a small canned result and
                # the panel search to a two-ticker stand-in.
                "_cached_anchored_pattern_analysis": lambda root, ticker, length: {
                    "length": int(length),
                    "anchor_ticker": ticker,
                    "anchor": (0, 100, 0.25),
                    "occurrences": [("TEST", 100, 0.25), ("OTHER", 50, 0.4)],
                    "n_windows": 1000,
                    "n_tickers": 2,
                    "max_distance": 0.65,
                },
                "load_panel_search": lambda root: _StubSearch(pipe),
                "panel_root_for": lambda: "/nonexistent",
                "stamp_label": lambda ts, **kw: str(ts),
                "active_label": lambda: "Daily",
                "download_script_name": lambda: "download_daily.py",
            },
        )
        # A real Streamlit run is out of scope here; what matters is that the body
        # executes against a live pipeline without raising.  The analysis is
        # stubbed because the cached wrapper is a Streamlit decorator, and the
        # render body is what is under test.
        ns["render_pattern_tab"](pipe, "TEST")

    def test_the_bounds_collapse_on_a_thin_archive(self, pipe):
        """A thin archive must not hand Streamlit an inverted slider range."""
        ns = load_app_functions(
            {"_pattern_bounds"},
            namespace={
                "PATTERN_LENGTH_STEP": 10,
                "active_min_query_bars": lambda: 8,
                "active_max_query_bars": lambda: 390,
            },
        )
        thin = pipeline_from_frame("THIN@1m", session_bars(40, seed=3), length=8)
        low, high = ns["_pattern_bounds"](thin)
        # 370 bars -> ceiling 185, snapped down to the grid; floor 8 up to 10.
        assert (low, high) == (10, 180)
        # And on the full archive the ceiling is the query ceiling, not half of it.
        low, high = ns["_pattern_bounds"](pipe)
        assert low == 10  # query floor 8 snapped up onto the 10-bar grid
        assert high == min(390, pipe.n_bars // 2) // 10 * 10


class TestThePatternLengthGrid:
    """The slider moves in 10-bar steps, and every value it can hold is on-grid.

    ``step`` only constrains what the widget emits -- a stored off-grid value
    is accepted as-is -- so the bounds and any stored value are snapped by
    the app's own helpers.  These tests pin that discipline directly.
    """

    def _ns(self):
        return load_app_functions(
            {"_pattern_bounds", "_snap_pattern_length"},
            namespace={
                "PATTERN_LENGTH_STEP": 10,
                "active_min_query_bars": lambda: 8,
                "active_max_query_bars": lambda: 390,
            },
        )

    def test_the_step_is_ten_bars(self):
        assert "PATTERN_LENGTH_STEP = 10" in app_source()

    def test_bounds_snap_onto_the_grid(self, pipe):
        low, high = self._ns()["_pattern_bounds"](pipe)
        assert low % 10 == 0
        assert high % 10 == 0
        # Floor snapped up (never below the query floor), ceiling down
        # (never past what the archive holds twice).
        assert low >= 8
        assert high <= min(390, pipe.n_bars // 2)

    def test_the_default_lands_on_a_tick(self, pipe):
        low, high = self._ns()["_pattern_bounds"](pipe)
        default = min(max(240, low), high)
        assert default % 10 == 0

    def test_snap_rounds_to_nearest_and_clamps(self):
        snap = self._ns()["_snap_pattern_length"]
        assert snap(47, 10, 390) == 50
        assert snap(44, 10, 390) == 40
        assert snap(45, 10, 390) == 50
        assert snap(3, 10, 390) == 10
        assert snap(999, 10, 390) == 390
        assert snap(10, 10, 390) == 10

    def test_a_narrow_range_keeps_its_raw_endpoints(self, pipe):
        """Too narrow for the grid: no snapping, and the caller drops the step.

        A stub pipe with 24 bars: the ceiling is half the archive (12), so
        the raw range is (8, 12) -- a span of 4 that cannot hold a 10-bar
        step.  (Stubbing the query ceiling instead would not work:
        ``load_app_functions`` supplies the app's real
        ``active_max_query_bars`` from the timeframe registry, which is the
        point of that helper -- so the narrowness comes from the archive.)
        """
        ns = load_app_functions(
            {"_pattern_bounds"},
            namespace={"PATTERN_LENGTH_STEP": 10},
        )

        class _StubPipe:
            n_bars = 24

        low, high = ns["_pattern_bounds"](_StubPipe())
        assert (low, high) == (8, 12)

    def test_the_slider_uses_the_step_and_repairs_stored_values(self):
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert "step=PATTERN_LENGTH_STEP if high - low >= PATTERN_LENGTH_STEP else 1" in body
        assert "_snap_pattern_length(int(stored_length), low, high)" in body
        assert "st.session_state[length_key] = snapped" in body


class TestThePatternFigure:
    """The chart's trace count is the slider's whole effect -- pin it directly."""

    def _figure_ns(self):
        return load_app_functions(
            {"build_pattern_figure"},
            namespace={
                "go": __import__("plotly.graph_objects", fromlist=["go"]),
                "np": np,
                "px": __import__("plotly.express", fromlist=["px"]),
                "PATTERN_DEFAULT_OCCURRENCES": 2,
            },
        )

    def _analysis(self):
        return {
            "length": 20,
            "pairs": [(10, 200, 0.05)],
            # The pair's second window (200) is also the first occurrence --
            # the figure must not draw it twice.
            "occurrences": [(200, 0.05), (300, 0.4), (350, 0.6), (390, 0.9)],
        }

    def test_two_is_the_default_and_draws_the_pair(self, pipe):
        fig = self._figure_ns()["build_pattern_figure"](pipe, self._analysis())
        assert len(fig.data) == 2
        assert [t.name for t in fig.data] == ["occurrence 1", "occurrence 2"]

    def test_raising_the_count_adds_the_next_closest_occurrences(self, pipe):
        fig = self._figure_ns()["build_pattern_figure"](pipe, self._analysis(), 4)
        assert len(fig.data) == 4
        assert fig.data[-1].name == "occurrence 4"

    def test_the_count_is_capped_at_what_was_found(self, pipe):
        """Asking for more than the archive holds draws what exists, not padding."""
        fig = self._figure_ns()["build_pattern_figure"](pipe, self._analysis(), 50)
        # Pair (2) + the three occurrences that are not already in the pair.
        assert len(fig.data) == 5

    def test_no_start_is_drawn_twice(self, pipe):
        fig = self._figure_ns()["build_pattern_figure"](pipe, self._analysis(), 50)
        # Occurrence traces are rebased windows; a duplicated start would show
        # up as two identical traces.  Compare the drawn series pairwise.
        series = [tuple(np.round(t.y, 10)) for t in fig.data]
        assert len(series) == len(set(series))

    def test_the_database_scope_draws_cross_ticker_traces(self, pipe):
        """With ``panel_close`` the figure draws the anchor plus panel hits.

        The anchor window is trace 1 (the shape itself); each further trace
        is the next-closest occurrence anywhere in the panel, named by its
        ticker, drawn from that ticker's own close series.
        """
        analysis = {
            "length": 20,
            "anchor_ticker": "TEST",
            "anchor": (10, 200, 0.05),
            "occurrences": [("OTHER", 300, 0.4), ("TEST", 200, 0.05),
                            ("OTHER", 350, 0.6)],
        }
        panel_close = {
            "TEST": np.asarray(pipe.close, dtype=float),
            "OTHER": np.asarray(pipe.close, dtype=float) * 2.0,
        }
        fig = self._figure_ns()["build_pattern_figure"](
            pipe, analysis, 3, panel_close=panel_close)
        assert len(fig.data) == 3
        assert fig.data[0].name == "TEST · occurrence 1"
        assert fig.data[1].name == "OTHER · occurrence 2"
        assert fig.data[2].name == "TEST · occurrence 3"
        # The anchor is never drawn twice even though its pair partner is
        # also an occurrence.
        names = [t.name for t in fig.data]
        assert len(names) == len(set(names))


# --------------------------------------------------------------------------- #
# The anchored panel engine
# --------------------------------------------------------------------------- #
def _panel_series(seed: int, n: int = 600):
    """A ``(matrix, frame)`` pair shaped like ``build_panel`` output.

    Channel 1 is the series the motif engine scores; channel 0 is filler the
    engine must ignore.
    """
    rng = np.random.default_rng(seed)
    series = rng.normal(size=n)
    matrix = np.column_stack([rng.normal(size=n), series])
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=n, freq="D"),
        "close": np.exp(np.cumsum(series * 0.01)) * 100.0,
    })
    return matrix, frame


class TestPanelMotifReport:
    """The anchored search: one ticker's motif, scored against the database."""

    def test_the_anchor_shape_is_found_in_another_ticker(self):
        """A shape planted in AAA twice and in BBB once is found in BBB.

        The anchor is AAA's closest pair; the database scan must then surface
        BBB's copy of the same shape, within the gate, closest first.
        """
        rng = np.random.default_rng(7)
        motif = rng.normal(size=20)
        a_mat, a_frame = _panel_series(1)
        b_mat, b_frame = _panel_series(2)
        a_mat[10:30, 1] = motif
        a_mat[300:320, 1] = motif + 0.01 * rng.normal(size=20)
        b_mat[150:170, 1] = motif + 0.01 * rng.normal(size=20)
        panel = {"AAA": (a_mat, a_frame), "BBB": (b_mat, b_frame)}

        report = panel_motif_report(panel, "AAA", 20, top=5)
        assert report["anchor"] is not None
        a, b, _dist = report["anchor"]
        assert {a, b} == {10, 300}
        hits = {(t, s) for t, s, _d in report["occurrences"]}
        assert ("BBB", 150) in hits
        assert ("AAA", 300) in hits
        # Closest first, and every hit within the gate.
        dists = [d for _t, _s, d in report["occurrences"]]
        assert dists == sorted(dists)
        assert all(d <= report["max_distance"] for d in dists)
        assert report["n_tickers"] == 2

    def test_the_anchor_is_ungated_but_hits_are_gated(self):
        """The anchor is the closest shaped pair even past the gate.

        On pure noise the closest pair sits far past the gate; the report
        must still name it (that is the ticker's most repeated pattern), while
        the database occurrences stay empty because nothing repeats within
        the gate.
        """
        panel = {"AAA": _panel_series(3), "BBB": _panel_series(4)}
        report = panel_motif_report(panel, "AAA", 20, top=5)
        assert report["anchor"] is not None
        assert report["anchor"][2] > report["max_distance"]
        assert report["occurrences"] == []

    def test_the_query_never_matches_itself(self):
        """The anchor window's own neighbourhood is suppressed in its ticker."""
        rng = np.random.default_rng(9)
        motif = rng.normal(size=20)
        a_mat, a_frame = _panel_series(5)
        a_mat[10:30, 1] = motif
        a_mat[300:320, 1] = motif + 0.01 * rng.normal(size=20)
        panel = {"AAA": (a_mat, a_frame)}

        report = panel_motif_report(panel, "AAA", 20, top=5)
        a, _b, _d = report["anchor"]
        for ticker, start, _dist in report["occurrences"]:
            assert ticker != "AAA" or abs(start - a) >= 20

    def test_a_ticker_shorter_than_the_pattern_is_skipped(self):
        """A query longer than a ticker's tape has no windows to score there."""
        rng = np.random.default_rng(11)
        motif = rng.normal(size=20)
        a_mat, a_frame = _panel_series(6)
        a_mat[10:30, 1] = motif
        a_mat[300:320, 1] = motif + 0.01 * rng.normal(size=20)
        short_mat, short_frame = _panel_series(7, n=15)
        panel = {"AAA": (a_mat, a_frame), "TINY": (short_mat, short_frame)}

        report = panel_motif_report(panel, "AAA", 20, top=5)
        assert report["n_tickers"] == 1
        assert all(t != "TINY" for t, _s, _d in report["occurrences"])

    def test_flat_windows_are_never_hits(self):
        """A constant stretch in another ticker must not win the scan.

        Two constant windows z-score identically at distance 0, so without
        the shaped filter a flat stretch of BBB would be reported as the
        closest occurrence of AAA's motif.
        """
        rng = np.random.default_rng(13)
        motif = rng.normal(size=20)
        a_mat, a_frame = _panel_series(8)
        b_mat, b_frame = _panel_series(9)
        a_mat[10:30, 1] = motif
        a_mat[300:320, 1] = motif + 0.01 * rng.normal(size=20)
        b_mat[100:200, 1] = 3.14159  # a long flat stretch
        panel = {"AAA": (a_mat, a_frame), "BBB": (b_mat, b_frame)}

        report = panel_motif_report(panel, "AAA", 20, top=5)
        for ticker, start, _dist in report["occurrences"]:
            if ticker == "BBB":
                assert not (100 <= start < 200)

    def test_an_unknown_anchor_reports_no_anchor(self):
        panel = {"AAA": _panel_series(10)}
        report = panel_motif_report(panel, "ZZZ", 20)
        assert report["anchor"] is None
        assert report["occurrences"] == []

    def test_an_explicit_gate_overrides_the_default(self):
        rng = np.random.default_rng(15)
        motif = rng.normal(size=20)
        a_mat, a_frame = _panel_series(16)
        b_mat, b_frame = _panel_series(17)
        a_mat[10:30, 1] = motif
        a_mat[300:320, 1] = motif + 0.01 * rng.normal(size=20)
        b_mat[150:170, 1] = motif + 0.01 * rng.normal(size=20)
        panel = {"AAA": (a_mat, a_frame), "BBB": (b_mat, b_frame)}

        report = panel_motif_report(panel, "AAA", 20, top=5, max_distance=0.01)
        assert report["max_distance"] == 0.01
        assert report["occurrences"] == []


class TestTheDatabaseScopeWiring:
    """The scope toggle, the anchored cache, and the fallback path."""

    def test_the_scope_defaults_to_the_entire_database(self):
        source = app_source()
        assert 'PATTERN_SCOPES = ("Entire database", "This ticker")' in source
        assert "PATTERN_DEFAULT_SCOPE = PATTERN_SCOPES[0]" in source
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert '"Search scope"' in body
        assert "index=PATTERN_SCOPES.index(PATTERN_DEFAULT_SCOPE)" in body
        assert "key=state_key(\"pattern_scope\", tf_key())" in body

    def test_the_database_scope_is_the_default_branch(self):
        body = app_block(r"(def render_pattern_tab\(.*?)\n(?=def |\n# =)",
                         "render_pattern_tab")
        assert "if scope == PATTERN_SCOPES[0]:" in body
        assert "_render_pattern_database(pipe, symbol, length, n_occurrences)" in body

    def test_the_anchored_analysis_is_cached_on_a_signature(self):
        """``PanelSearch`` is unhashable, so the cache keys on root+ticker+length
        and fetches the search inside the body -- the ``_cached_panel_search``
        discipline."""
        source = app_source()
        assert "def _cached_anchored_pattern_analysis(" in source
        assert "def _anchored_pattern_analysis(" in source
        body = app_block(r"(def _anchored_pattern_analysis\(.*?)\n(?=def |\n# =)",
                         "_anchored_pattern_analysis")
        assert "MP.panel_motif_report(" in body
        assert "load_panel_search(root)" in body
        assert "top=PATTERN_MAX_OCCURRENCES" in body

    def test_a_missing_archive_falls_back_to_this_ticker(self):
        """No panel archive must not leave the default tab empty."""
        body = app_block(r"(def _render_pattern_database\(.*?)\n(?=def |\n# =)",
                         "_render_pattern_database")
        assert "_cached_anchored_pattern_analysis(root, str(symbol), length)" in body
        assert "_render_pattern_ticker_result(pipe, fallback, length, n_occurrences)" in body
        assert "_cached_pattern_analysis(series, length)" in body

    def test_the_database_figure_uses_panel_close(self):
        body = app_block(r"(def _render_pattern_database\(.*?)\n(?=def |\n# =)",
                         "_render_pattern_database")
        assert "panel_close=panel_close" in body
        assert "search.close_aligned(t)" in body
        # Stamps come from the aligned frame, not ``timestamp_of`` (raw frame,
        # ~20 rows longer -- the wrong bar for every hit).
        assert 'frame["timestamp"].iloc[int(idx)]' in body
        assert ".timestamp_of(" not in body
