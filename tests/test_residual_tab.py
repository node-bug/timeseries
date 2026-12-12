"""Tests for the **Residual matching** tab: Live behaviour on residual features.

The tab promises the same three things Live does -- the history start stays
put, the projection is frozen, the newest bar is on the chart -- plus the two
things that make it a different tab:

4. **The match is on the residual.**  The query window is scored on residual
   features against residual history, and the drawn projection is the closest
   match's forward *total* return (forward residual recombined with the
   benchmark move that followed it), with the forward residual reported
   alongside.
5. **All three variants are charted at once.**  Excess, regression and
   sector-neutral each draw their own Live-style chart under the shared
   benchmark and sliders, each frozen under its own per-variant state keys.
   There is no variant dropdown: the comparison between the variants is the
   point of the tab.

And the wiring invariant every appended tab carries: it is appended after
*Pattern* in ``TAB_ORDER`` and rendered after it, so no existing chart's
element id moves and the pinned Forecast-after-Projection ordering is
undisturbed.  The classifier that used to ride in these captions lives on
the *LightGBM* tab now (see ``test_lightgbm_tab.py``); this tab is
matcher-only, and the poll test below pins that.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import plotly.graph_objects as go
import pytest
import streamlit as st

from timeseries import matching as M
from timeseries.forecast import forecast_paths
from timeseries.pipeline import Pipeline
from timeseries.residual import (
    ResidualSpec,
    align_benchmark_returns,
    build_residual_pipeline,
    residual_close_series,
    trailing_betas,
)

from apphelpers import (
    app_block,
    app_source,
    live_tape,
    load_app_functions,
    window_over_tape,
)
from session_bars import session_bars


class _FakeSt:
    """A ``st`` stand-in whose ``session_state`` is a plain writable ``dict``."""

    cache_resource = staticmethod(st.cache_resource)
    cache_data = staticmethod(st.cache_data)

    def __init__(self):
        self.session_state: dict = {}


_ST = _FakeSt()
_ns = load_app_functions(
    {
        "build_forecast_path_figure",
        "forecast_path_for",
        "live_pinned_anchor",
        "live_state_key",
        "resolve_bar_index",
        "_live_path_is_stale",
        "_closest_match_path",
        "_closest_match_window",
        "_closest_distance_label",
        "_freeze_closest_match",
        "_frozen_match_is_usable",
        "_frozen_or_rebuilt_match",
        "_frozen_or_rebuilt_match_window",
        "_proj_ticktext",
        "chart_config",
        "resid_pinned_anchor",
        "resid_state_key",
        "resid_variant_key",
        "_resid_params_are_stale",
        "_residual_total_close",
        "_residual_forecast_paths",
        "_draw_residual_variant_chart",
    },
    namespace={
        "st": _ST,
        "go": go,
        "PIPE_LENGTH_FOR_HELP": [240],
        "SYMBOL_FOR_HELP": ["QQQ"],
        "ROLLING_WINDOW": 20,
        "forecast_paths": forecast_paths,
        "M": M,
        "ResidualSpec": ResidualSpec,
        "align_benchmark_returns": align_benchmark_returns,
        "residual_close_series": residual_close_series,
        "trailing_betas": trailing_betas,
        "LIVE_ANCHOR_KEY": "live_anchor_ts",
        "LIVE_HIST_START_KEY": "live_hist_start_ts",
        "LIVE_PATH_KEY": "live_path",
        "LIVE_MATCH_KEY": "live_match",
        "RESID_ANCHOR_KEY": "resid_anchor_ts",
        "RESID_HIST_START_KEY": "resid_hist_start_ts",
        "RESID_PATH_KEY": "resid_path",
        "RESID_MATCH_KEY": "resid_match",
        "RESID_EPS_PATH_KEY": "resid_eps_path",
        "RESID_PARAMS_KEY": "resid_params",
    },
)

resid_pinned_anchor = _ns["resid_pinned_anchor"]
resid_state_key = _ns["resid_state_key"]
resid_variant_key = _ns["resid_variant_key"]
resolve_bar_index = _ns["resolve_bar_index"]
_resid_params_are_stale = _ns["_resid_params_are_stale"]
_residual_total_close = _ns["_residual_total_close"]
_residual_forecast_paths = _ns["_residual_forecast_paths"]
build_forecast_path_figure = _ns["build_forecast_path_figure"]
_freeze_closest_match = _ns["_freeze_closest_match"]


@pytest.fixture(autouse=True)
def _fresh_state():
    _ST.session_state = {}
    yield
    _ST.session_state = {}


_TAPE = live_tape()
_BENCH = session_bars(4290, seed=12)


def _resid_window(start: int, stop: int, *, variant: str = "excess") -> Pipeline:
    """A residual pipeline over ``_TAPE``'s bars ``[start, stop)``."""
    frame = _TAPE.iloc[start:stop].reset_index(drop=True)
    bench = _BENCH.iloc[start:stop].reset_index(drop=True)
    return build_residual_pipeline(
        frame, bench, length=60,
        spec=ResidualSpec(variant), timeframe="1m",
    )


class TestTheResidualPinIsAMoment:
    def test_the_start_bar_does_not_move_when_the_archive_grows(self):
        first = _resid_window(0, 1170)
        later = _resid_window(0, 1560)
        anchor_ts, start_ts = resid_pinned_anchor(first, "QQQ", 10)
        assert anchor_ts is not None and start_ts is not None
        anchor_ts2, start_ts2 = resid_pinned_anchor(later, "QQQ", 10)
        assert anchor_ts2 == anchor_ts
        assert start_ts2 == start_ts
        assert (first.bars["timestamp"].iloc[resolve_bar_index(first, start_ts)]
                == later.bars["timestamp"].iloc[resolve_bar_index(later, start_ts)])

    def test_the_residual_pin_never_collides_with_the_live_pin(self):
        assert resid_state_key("QQQ", "resid_anchor_ts") != \
            _ns["live_state_key"]("QQQ", "live_anchor_ts")

    def test_each_variant_pins_under_its_own_keys(self):
        """Three charts at once need three pins that cannot overwrite each other."""
        keys = {
            resid_variant_key("QQQ", v, "resid_anchor_ts")
            for v in ("excess", "regression", "sector")
        }
        assert len(keys) == 3
        # And a variant pin never collides with the Live pin either.
        assert resid_variant_key("QQQ", "excess", "resid_anchor_ts") != \
            _ns["live_state_key"]("QQQ", "live_anchor_ts")

    def test_each_variant_pins_on_its_own_tape(self):
        """The regression variant's scored rows start after its beta warm-up.

        Pinning every variant on the excess tape would resolve the regression
        anchor to a bar its own pipeline cannot score -- the same
        mis-addressing each Scan ticker's own pin exists to prevent.  All
        variants keep the whole tape; what differs is where scoring starts.
        """
        excess = _resid_window(0, 4290, variant="excess")
        regression = _resid_window(0, 4290, variant="regression")
        assert regression.n_bars == excess.n_bars
        assert regression.matrix_offset > excess.matrix_offset
        anchor_ts, _ = resid_pinned_anchor(regression, "QQQ", 10, variant="regression")
        assert anchor_ts == regression.bars["timestamp"].iloc[-1]


class TestStaleParams:
    def test_nothing_frozen_is_stale(self):
        assert _resid_params_are_stale(
            None, benchmark="SPY", recent_bars=10, projection_bars=40)

    def test_a_benchmark_change_is_stale(self):
        frozen = ("SPY", 10, 40)
        assert _resid_params_are_stale(
            frozen, benchmark="QQQ", recent_bars=10, projection_bars=40)

    def test_a_slider_change_is_stale(self):
        frozen = ("SPY", 10, 40)
        assert _resid_params_are_stale(
            frozen, benchmark="SPY", recent_bars=60, projection_bars=40)
        assert _resid_params_are_stale(
            frozen, benchmark="SPY", recent_bars=10, projection_bars=90)

    def test_the_same_question_is_not_stale(self):
        frozen = ("SPY", 10, 40)
        assert not _resid_params_are_stale(
            frozen, benchmark="SPY", recent_bars=10, projection_bars=40)


class TestTotalCloseRecombination:
    def test_excess_total_is_residual_plus_benchmark(self):
        pipe = _resid_window(0, 4290)
        bench_ret = align_benchmark_returns(
            pipe.bars, _BENCH).to_numpy(dtype=float)
        total = _residual_total_close(pipe, bench_ret, spec=ResidualSpec("excess"))
        # Excess total return per bar is eps + r_m == the stock's own return.
        # ``diff(log(total))[i]`` is bar i+1's return, and the residual
        # pipeline's first retained bar has no residual (its benchmark return
        # is the warm-up bar), so compare from the second step onward.
        steps = np.diff(np.log(total))
        want = pipe.log_returns[2:]
        got = steps[1:]
        mask = np.isfinite(want) & np.isfinite(got)
        assert np.allclose(got[mask], want[mask], atol=1e-9)


class TestResidualForecastPaths:
    def test_both_targets_come_from_the_same_search(self):
        pipe = _resid_window(0, 4290)
        bench_ret = align_benchmark_returns(
            pipe.bars, _BENCH).to_numpy(dtype=float)
        total_path, eps_path = _residual_forecast_paths(
            pipe, length=10, horizon=40, k=1, amplitude_weight=1.0,
            window=(pipe.n_bars - 10, pipe.n_bars),
            benchmark_returns=bench_ret, spec=ResidualSpec("excess"),
        )
        assert total_path is not None and eps_path is not None
        # Same matched windows, same distances -- one search, two aggregations.
        assert np.array_equal(total_path.starts, eps_path.starts)
        assert np.allclose(total_path.distances, eps_path.distances)

    def test_the_chart_draws_like_live(self):
        """The frozen total path renders through Live's figure builder."""
        pipe = _resid_window(0, 4290)
        bench_ret = align_benchmark_returns(
            pipe.bars, _BENCH).to_numpy(dtype=float)
        total_path, _ = _residual_forecast_paths(
            pipe, length=10, horizon=40, k=1, amplitude_weight=1.0,
            window=(pipe.n_bars - 10, pipe.n_bars),
            benchmark_returns=bench_ret, spec=ResidualSpec("excess"),
        )
        assert total_path is not None
        frozen = _freeze_closest_match(
            _residual_total_close(pipe, bench_ret, spec=ResidualSpec("excess")),
            total_path,
        )
        fig = build_forecast_path_figure(
            pipe, total_path, history_bars=10,
            title="Residual Projection for QQQ (excess vs SPY)",
            show_median=False,
            projection_anchor=pipe.n_bars - 1,
            hist_start=pipe.n_bars - 10,
            hist_stop=pipe.n_bars,
            frozen_match=frozen,
            units="price", separator="anchor", show_match_window=True,
        )
        names = [t.name for t in fig.data]
        assert any("closest match" in (n or "") for n in names)
        assert any("history" in (n or "") for n in names)


class TestRenderResidualTabPoll:
    """The real ``render_residual_tab`` under a fragment that runs inline."""

    def _render(self, *, sector_frame, bench_stop=None):
        first_raw = _TAPE.iloc[0:1170].reset_index(drop=True)
        first_pipe = window_over_tape(_TAPE, 0, 1170)
        bench_raw = _BENCH.iloc[0:(bench_stop or 1170)].reset_index(drop=True)

        drawn: dict = {"figs": [], "warnings": [], "errors": [],
                       "captions": [], "subheaders": [], "selects": []}

        class _ResidSt(_FakeSt):
            def slider(self, label, **kwargs):
                return kwargs.get("value", 10)

            def selectbox(self, label, **kwargs):
                drawn["selects"].append(label)
                options = kwargs.get("options") or []
                index = kwargs.get("index", 0)
                return options[index] if options else None

            def subheader(self, *args, **kwargs):
                drawn["subheaders"].append(args[0] if args else "")

            def divider(self, *args, **kwargs):
                pass

            def info(self, *args, **kwargs):
                pass

            def warning(self, *args, **kwargs):
                drawn["warnings"].append(args[0] if args else "")

            def error(self, *args, **kwargs):
                drawn["errors"].append(args[0] if args else "")

            def caption(self, *args, **kwargs):
                drawn["captions"].append(args[0] if args else "")

            def plotly_chart(self, fig, **kwargs):
                drawn["figs"].append(fig)

            def columns(self, spec, **kwargs):
                n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
                return [_Col() for _ in range(n)]

            def fragment(self, func=None, **kwargs):
                def _run(f):
                    f()
                    return f

                return _run(func) if func is not None else _run

        class _Col:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def slider(self, label, **kwargs):
                return kwargs.get("value", 10)

            def selectbox(self, label, **kwargs):
                drawn["selects"].append(label)
                options = kwargs.get("options") or []
                index = kwargs.get("index", 0)
                return options[index] if options else None

        resid_st = _ResidSt()
        resid_st.session_state = _ST.session_state

        def _fake_fetch(symbol, *, refresh=False, timeframe=None, write=False):
            return SimpleNamespace(frame=first_raw)

        ns = load_app_functions(
            {"render_residual_tab", "_draw_residual_variant_chart"},
            namespace={
                "st": resid_st,
                "M": M,
                "Pipeline": Pipeline,
                "fetch_ticker_cached": _fake_fetch,
                "build_residual_pipeline": build_residual_pipeline,
                "align_benchmark_returns": align_benchmark_returns,
                "residual_close_series": residual_close_series,
                "trailing_betas": trailing_betas,
                "ResidualSpec": ResidualSpec,
                "guide": lambda key: None,
                "_residual_benchmark_frame": lambda benchmark, *, refresh=False: bench_raw,
                "_residual_sector_frame": lambda symbol: sector_frame,
                "resid_pinned_anchor": resid_pinned_anchor,
                "resid_state_key": resid_state_key,
                "resid_variant_key": resid_variant_key,
                "resolve_bar_index": resolve_bar_index,
                "_resid_params_are_stale": _resid_params_are_stale,
                "_residual_forecast_paths": _residual_forecast_paths,
                "_residual_total_close": _residual_total_close,
                "_live_path_is_stale": _ns["_live_path_is_stale"],
                "_freeze_closest_match": _freeze_closest_match,
                "_frozen_match_is_usable": _ns["_frozen_match_is_usable"],
                "_closest_distance_label": _ns["_closest_distance_label"],
                "build_forecast_path_figure": build_forecast_path_figure,
                "chart_config": _ns["chart_config"],
                "RESID_VARIANT_LABELS": {
                    "excess": "Excess return (β = 1)",
                    "regression": "Regression residual (trailing β)",
                    "sector": "Sector-neutral (market + sector)",
                },
                "RESID_VARIANTS": ("excess", "regression", "sector"),
                "RESID_BENCHMARKS": ("SPY", "QQQ"),
                "RESID_DEFAULT_BENCHMARK": "SPY",
                "RESID_ANCHOR_KEY": "resid_anchor_ts",
                "RESID_HIST_START_KEY": "resid_hist_start_ts",
                "RESID_PATH_KEY": "resid_path",
                "RESID_MATCH_KEY": "resid_match",
                "RESID_EPS_PATH_KEY": "resid_eps_path",
                "RESID_PARAMS_KEY": "resid_params",
            },
        )
        ns["render_residual_tab"](first_pipe, "QQQ")
        return drawn

    def _chart_titles(self, drawn):
        """Distinct chart titles drawn.

        The fake fragment runs its body twice (once at decoration, once at
        call), so raw call counts double; the set of titles is the chart
        inventory either way.
        """
        titles = set()
        for fig in drawn["figs"]:
            title = fig.layout.title.text if fig.layout.title else ""
            titles.add(title or "")
        return titles

    def test_the_poll_draws_all_three_variants(self):
        drawn = self._render(sector_frame=_BENCH.iloc[0:1170].reset_index(drop=True))

        titles = self._chart_titles(drawn)
        assert len(titles) == 3, (
            "all three variants must chart at once: titles={!r} "
            "warnings={!r} errors={!r}".format(
                titles, drawn["warnings"], drawn["errors"])
        )
        assert any("Excess return" in t for t in titles), titles
        assert any("Regression residual" in t for t in titles), titles
        assert any("Sector-neutral" in t for t in titles), titles
        assert not drawn["warnings"], drawn["warnings"]
        # Matcher-only: no classifier clause rides in these captions any
        # more -- that lives on the LightGBM tab.
        assert "classifier" not in " ".join(drawn["captions"]).lower()
        # No variant dropdown: the only selectbox is the shared benchmark.
        assert set(drawn["selects"]) == {"Benchmark"}, drawn["selects"]
        # Each variant froze its own path/match under per-variant keys.
        for variant in ("excess", "regression", "sector"):
            assert _ST.session_state.get(
                resid_variant_key("QQQ", variant, "resid_path")) is not None, variant
            assert _ST.session_state.get(
                resid_variant_key("QQQ", variant, "resid_match")) is not None, variant
        assert _ST.session_state.get(resid_state_key("QQQ", "resid_params")) is not None
        # Every caption reports both forecast targets.
        captions = " ".join(drawn["captions"])
        assert captions.count("forward total return") >= 3
        assert captions.count("forward residual") >= 3

    def test_a_missing_sector_basket_warns_in_its_own_section_only(self):
        drawn = self._render(sector_frame=None)

        # Excess and regression still draw; only the sector section warns.
        titles = self._chart_titles(drawn)
        assert len(titles) == 2, (titles, drawn["warnings"])
        assert not any("Sector-neutral" in t for t in titles), titles
        assert any("sector" in w.lower() for w in drawn["warnings"]), drawn["warnings"]
        assert _ST.session_state.get(
            resid_variant_key("QQQ", "excess", "resid_path")) is not None
        assert _ST.session_state.get(
            resid_variant_key("QQQ", "regression", "resid_path")) is not None
        assert _ST.session_state.get(
            resid_variant_key("QQQ", "sector", "resid_path")) is None

    def test_the_tape_rolls_past_a_lagging_benchmark(self):
        """The regression: the tape ended at the benchmark's last bar.

        The benchmark frame lags the ticker (archive synced from the sidebar,
        not per poll), so bars past its tail have no residual.  The chart
        must still draw them -- the tape rolls to the ticker's newest bar --
        while the projection grows out of the last *scored* bar.  Before the
        whole-tape fix the pipeline dropped those bars and every chart
        stopped at the benchmark tail.
        """
        drawn = self._render(
            sector_frame=_BENCH.iloc[0:1170].reset_index(drop=True),
            bench_stop=1170,
        )
        # The ticker tape in hand is [0, 1170) raw; the residual pipeline
        # keeps all of it.  The history must reach the tape's last bar even
        # though the scored rows end earlier (warm-up head aside, the excess
        # variant scores to the benchmark tail at 1170 raw bars).
        assert drawn["figs"], drawn["warnings"]
        for fig in drawn["figs"]:
            hist_x = [int(v) for v in fig.data[0].x]
            assert hist_x[-1] == 1169, (
                "history must end on the ticker tape's newest bar, got %d"
                % hist_x[-1]
            )

    def test_the_benchmark_is_refreshed_on_the_poll(self):
        """The poll re-downloads the benchmark, as Live re-downloads the ticker.

        Without ``refresh=True`` the benchmark frame is whatever the last
        sidebar sync left behind, and the residual tape ends there.
        """
        body = app_block(r"(def render_residual_tab\(.*?)\n(?=def |\n# =)",
                         "render_residual_tab")
        assert "_residual_benchmark_frame(benchmark, refresh=True)" in body


# --------------------------------------------------------------------------- #
# The wiring
# --------------------------------------------------------------------------- #
class TestResidualWiring:
    def test_the_tab_is_in_the_tab_order(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert "Residual matching" in names

    def test_residual_sits_after_pattern(self):
        """Appending is the only insertion that is free.

        Every tab before it draws a plotly chart, and a chart's element id
        hashes the page's chart list.  Inserting a tab anywhere earlier would
        renumber every chart after it and silently drop the Forecast tab's
        live brush selection.  Appending leaves every existing chart's id
        alone, so the tab is pinned after *Pattern* (with only the chartless
        *LightGBM* tab after it) rather than merely near the end.
        """
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names[-2] == "Residual matching", names
        assert names[-1] == "LightGBM", names
        assert names.index("Residual matching") > names.index("Pattern"), names

    def test_the_pinned_forecast_ordering_is_undisturbed(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names.index("Forecast") == names.index("Projection") + 1

    def test_the_tab_is_unpacked_by_name(self):
        assert 'tab_residual = tab_by_name["Residual matching"]' in app_source()

    def test_residual_is_the_default_tab(self):
        """The page opens on Residual matching, stated explicitly by position.

        *Residual matching* is second-to-last in ``TAB_ORDER`` -- appending
        is the only insertion that leaves every chart's element id alone --
        so the landing tab and the first tab are deliberately different.
        ``get_default_tab`` is the one place that says which tab the page
        opens on, and both ``st.tabs`` sites must pass it as ``default=`` or
        the promise is only half kept.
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

    def test_residual_is_rendered_after_pattern(self):
        src = app_source()
        assert src.index("    with tab_pattern:") < src.index("    with tab_residual:"), (
            "the Residual body must render after Pattern, or a chart after it "
            "gets a new element id"
        )

    def test_it_reads_the_price_pipeline(self):
        assert "render_residual_tab(pipe, symbol" in app_source()

    def test_the_body_is_rendered(self):
        assert re.search(r"^    with tab_residual:", app_source(), re.M)

    def test_the_not_ready_branch_has_a_stub(self):
        assert 'with tabs[TAB_ORDER.index("Residual matching")]:' in app_source()

    def test_the_render_is_delegated_to_a_helper(self):
        assert "def render_residual_tab(" in app_source()

    def test_the_guide_has_an_entry(self):
        block = app_block(r'TAB_GUIDE: Dict\[str, str\] = \{(.*?)\n\}', "TAB_GUIDE")
        assert '"Residual matching":' in block

    def test_the_controls_are_sliders_and_a_benchmark_select(self):
        body = app_block(r"(def render_residual_tab\(.*?)\n(?=def |\n# =)",
                         "render_residual_tab")
        assert '"Recent bars"' in body
        assert '"Projection bars"' in body
        assert '"Benchmark"' in body
        assert "st.fragment(run_every=60)" in body
        # No variant dropdown: all three variants are always charted.
        assert '"Residual variant"' not in body
        assert "resid_variant_select" not in body

    def test_all_three_variants_are_charted(self):
        """The tab draws excess, regression and sector -- in that order."""
        body = app_block(r"(def render_residual_tab\(.*?)\n(?=def |\n# =)",
                         "render_residual_tab")
        assert "RESID_VARIANTS" in body
        assert "_draw_residual_variant_chart(" in body
        assert "def _draw_residual_variant_chart(" in app_source()
