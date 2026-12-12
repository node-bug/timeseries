"""Tests for the **LightGBM** tab: the walk-forward classifier, standalone.

The classifier used to ride in the Residual matching captions; it lives on
its own tab now, so these tests pin the split from both sides:

* this tab draws **no matcher chart** -- no ``plotly_chart``, no residual
  variant sections -- only the frozen live ``P(up)`` metric and the
  button-gated walk-forward panel;
* its controls are its own (``lgbm_`` widget keys), so moving them never
  re-aims the Residual matching charts;
* the live probability is frozen under ``lgbm_`` keys until the horizon or
  benchmark changes, exactly as the projections on the other tabs are;
* when LightGBM is unavailable the tab says so and still renders -- a
  missing optional dependency must not blank the page.

The classifier engine itself (features, purge, walk-forward) is tested in
``test_lightgbm_model.py`` against the real functions; here the engine is
stubbed unavailable/available at the app boundary, because what is under
test is the tab's wiring, not the trees.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import streamlit as st

from timeseries.pipeline import Pipeline
from timeseries.residual import (
    ResidualSpec,
    align_benchmark_returns,
    build_residual_pipeline,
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


@pytest.fixture(autouse=True)
def _fresh_state():
    _ST.session_state = {}
    yield
    _ST.session_state = {}


_TAPE = live_tape()
_BENCH = session_bars(4290, seed=12)


def _render(*, available: bool, p_up: float = 0.62):
    """The real ``render_lightgbm_tab`` under a fragment that runs inline."""
    first_raw = _TAPE.iloc[0:1170].reset_index(drop=True)
    first_pipe = window_over_tape(_TAPE, 0, 1170)
    bench_raw = _BENCH.iloc[0:1170].reset_index(drop=True)

    drawn: dict = {"figs": [], "warnings": [], "errors": [],
                   "metrics": [], "selects": [], "sliders": [],
                   "buttons": [], "writes": []}

    class _LgbmSt(_FakeSt):
        def slider(self, label, **kwargs):
            drawn["sliders"].append(label)
            return kwargs.get("value", 40)

        def selectbox(self, label, **kwargs):
            drawn["selects"].append(label)
            options = kwargs.get("options") or []
            index = kwargs.get("index", 0)
            return options[index] if options else None

        def subheader(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            drawn["warnings"].append(args[0] if args else "")

        def error(self, *args, **kwargs):
            drawn["errors"].append(args[0] if args else "")

        def info(self, *args, **kwargs):
            pass

        def metric(self, *args, **kwargs):
            drawn["metrics"].append((args[0] if args else "",
                                     args[1] if len(args) > 1 else ""))

        def button(self, label, **kwargs):
            drawn["buttons"].append(label)
            return False

        def write(self, *args, **kwargs):
            drawn["writes"].append(args[0] if args else "")

        def spinner(self, *args, **kwargs):
            from contextlib import nullcontext
            return nullcontext()

        def success(self, *args, **kwargs):
            pass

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
            drawn["sliders"].append(label)
            return kwargs.get("value", 40)

        def metric(self, *args, **kwargs):
            drawn["metrics"].append((args[0] if args else "",
                                     args[1] if len(args) > 1 else ""))

    lgbm_st = _LgbmSt()
    lgbm_st.session_state = _ST.session_state

    def _fake_fetch(symbol, *, refresh=False, timeframe=None, write=False):
        return SimpleNamespace(frame=first_raw)

    def _fake_live(pipe, *, horizon=15, benchmark_returns=None, **kwargs):
        return SimpleNamespace(p_up=p_up, horizon=horizon, sufficient=True,
                               train_rows=1000, warnings=[])

    ns = load_app_functions(
        {"render_lightgbm_tab", "_lgbm_live_p_up", "_render_lightgbm_panel",
         "_lgbm_state_key"},
        namespace={
            "st": lgbm_st,
            "Pipeline": Pipeline,
            "fetch_ticker_cached": _fake_fetch,
            "build_residual_pipeline": build_residual_pipeline,
            "align_benchmark_returns": align_benchmark_returns,
            "ResidualSpec": ResidualSpec,
            "guide": lambda key: None,
            "hint": lambda text: None,
            "_residual_benchmark_frame": lambda benchmark, *, refresh=False: bench_raw,
            "lightgbm_available": lambda: available,
            "fit_live_classifier": _fake_live,
            "walk_forward_lgbm": lambda *a, **k: None,
            "RESID_BENCHMARKS": ("SPY", "QQQ"),
            "RESID_DEFAULT_BENCHMARK": "SPY",
            "LGBM_P_UP_KEY": "lgbm_p_up",
            "LGBM_SIG_KEY": "lgbm_signature",
            "LGBM_RESULT_KEY": "lgbm_result",
        },
    )
    ns["render_lightgbm_tab"](first_pipe, "QQQ")
    return drawn, ns


class TestLightgbmTabPoll:
    def test_no_matcher_chart_is_drawn(self):
        """Standalone means standalone: no residual-match figure on this tab."""
        drawn, _ = _render(available=True)
        assert not drawn["figs"], drawn["figs"]
        assert not drawn["errors"], drawn["errors"]

    def test_the_live_probability_is_shown_and_frozen(self):
        drawn, ns = _render(available=True)
        labels = [m[0] for m in drawn["metrics"]]
        assert any("P(up over next" in label for label in labels), drawn["metrics"]
        # Frozen under the symbol's own lgbm_ key, with horizon + benchmark.
        key = ns["_lgbm_state_key"]("QQQ", "lgbm_p_up")
        frozen = _ST.session_state.get(key)
        assert frozen is not None
        assert frozen[0] == pytest.approx(0.62)
        assert frozen[1] == 40  # the horizon slider's default
        assert frozen[2] == "SPY"

    def test_the_walk_forward_button_is_offered(self):
        drawn, _ = _render(available=True)
        assert "Run classifier walk-forward" in drawn["buttons"]

    def test_missing_lightgbm_says_so_and_still_renders(self):
        drawn, _ = _render(available=False)
        assert any("LightGBM is not installed" in w for w in drawn["warnings"]), \
            drawn["warnings"]
        # No live metric, no walk-forward run -- but no error either.
        assert not drawn["metrics"]
        assert not drawn["errors"]


class TestLightgbmWiring:
    def test_the_tab_is_in_the_tab_order_last(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names[-1] == "LightGBM", names
        assert names.index("LightGBM") > names.index("Residual matching"), names

    def test_the_pinned_forecast_ordering_is_undisturbed(self):
        order = app_block(r"TAB_ORDER\s*=\s*\((.*?)\)", "TAB_ORDER")
        names = re.findall(r'"([^"]+)"', order)
        assert names.index("Forecast") == names.index("Projection") + 1

    def test_the_tab_is_unpacked_by_name(self):
        assert 'tab_lightgbm = tab_by_name["LightGBM"]' in app_source()

    def test_residual_matching_is_still_the_default_tab(self):
        body = app_block(r"(def get_default_tab\(.*?)\n(?=\ndef |\n# |\nclass )",
                         "get_default_tab")
        assert 'return "Residual matching"' in body

    def test_lightgbm_is_rendered_after_residual_matching(self):
        src = app_source()
        assert src.index("    with tab_residual:") < src.index("    with tab_lightgbm:"), (
            "the LightGBM body must render after Residual matching, or a chart "
            "after it gets a new element id"
        )

    def test_it_reads_the_price_pipeline(self):
        assert "render_lightgbm_tab(pipe, symbol)" in app_source()

    def test_the_body_is_rendered(self):
        assert re.search(r"^    with tab_lightgbm:", app_source(), re.M)

    def test_the_not_ready_branch_has_a_stub(self):
        assert 'with tabs[TAB_ORDER.index("LightGBM")]:' in app_source()

    def test_the_render_is_delegated_to_a_helper(self):
        assert "def render_lightgbm_tab(" in app_source()

    def test_the_guide_has_an_entry(self):
        block = app_block(r'TAB_GUIDE: Dict\[str, str\] = \{(.*?)\n\}', "TAB_GUIDE")
        assert '"LightGBM":' in block
        assert '"Residual matching":' in block

    def test_the_controls_are_its_own(self):
        """Benchmark + horizon, under lgbm_ keys -- never the resid_ sliders."""
        body = app_block(r"(def render_lightgbm_tab\(.*?)\n(?=def |\n# =)",
                         "render_lightgbm_tab")
        assert '"Benchmark"' in body
        assert '"Horizon bars"' in body
        assert "lgbm_benchmark_select" in body
        assert "lgbm_horizon_slider" in body
        assert "resid_benchmark_select" not in body
        assert "resid_recent_bars_slider" not in body
        assert "st.fragment(run_every=60)" in body
        # No matcher chart machinery on this tab.
        assert "_draw_residual_variant_chart" not in body
        assert "build_forecast_path_figure" not in body

    def test_the_residual_tab_has_no_classifier(self):
        """The split, from the other side: Residual matching is matcher-only."""
        body = app_block(r"(def render_residual_tab\(.*?)\n(?=def |\n# =)",
                         "render_residual_tab")
        assert "lightgbm" not in body.lower()
        assert "classifier" not in body.lower()
        assert "_render_lightgbm_panel" not in body
        assert "_lgbm_live_p_up" not in body
        # And its chart helper's caption carries no classifier clause.
        chart = app_block(r"(def _draw_residual_variant_chart\(.*?)\n(?=def |\n# =)",
                          "_draw_residual_variant_chart")
        assert "classifier" not in chart.lower()
        assert "clf_clause" not in chart
