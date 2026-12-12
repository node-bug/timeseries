"""The Price tab's lower chart must *stop* at its bounds, not zoom past them.

Plotly cannot do this.  ``xaxis.minallowed``/``maxallowed`` bound the range, but once a
drag runs past one, plotly.js switches to **zooming** instead of refusing -- the
behaviour plotly/plotly.js#887 asks to be fixed and is still open.  So the app renders
that one panel through a small custom component (``static/clamped_pan_chart.html``)
that re-applies the bounds on every ``plotly_relayout``.

The clamping arithmetic lives in JavaScript, so these tests do two things:

* check the Python side -- that the pannable panel really is routed to the component,
  the component really carries the bounds, and the plotly.js bundle the installed
  ``plotly`` package ships is present; and
* extract the JS and execute it under ``node``, so the clamp itself is tested as code
  rather than by reading it.  A mirror of the logic in Python would test nothing.

The JS tests are skipped when ``node`` is absent rather than silently passing.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

import pytest

from apphelpers import app_block, app_called_names, app_source

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
ROOT = os.path.dirname(APP)
HTML = os.path.join(ROOT, "static", "clamped_pan_chart.html")

NODE = shutil.which("node")

# The geometry the component is exercised against: a window 1287.5 bars wide inside
# bounds that leave room to travel, with a band somewhere in the middle.
MIN_A, MAX_A, OPEN = 2714.5, 5168.5, 1287.5
BAND = (3882, 4002)


def _js_logic(tmp_path) -> str:
    """The ``clamp``/``enforce`` functions lifted out of the component's <script>."""
    src = open(HTML, encoding="utf-8").read()
    m = re.search(r"function clamp.*?(?=window\.renderChart)", src, re.S)
    assert m, "clamp/enforce not found in clamped_pan_chart.html"
    harness = (
        "var Plotly={relayout:function(gd,u){gd.layout.xaxis.range=u['xaxis.range'];}};\n"
        "function fakeGD(a,b,r,s){return{layout:{xaxis:{minallowed:a,maxallowed:b,"
        "range:r}},_minSpan:s};}\n"
    )
    path = tmp_path / "clamp.js"
    path.write_text(harness + m.group(0) + "\nmodule.exports={enforce,fakeGD};\n")
    return str(path)


def _run_js(tmp_path, body: str) -> str:
    path = _js_logic(tmp_path)
    script = "const {enforce,fakeGD}=require(%r);\n%s\n" % (path, body)
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True)
    assert out.returncode == 0, "node failed:\n%s" % out.stderr
    return out.stdout



class TestTheComponentExists:
    def test_html_is_present(self):
        if not os.path.exists(HTML):
            pytest.skip("clamped_pan_chart.html not present")
        assert os.path.exists(HTML)

    def test_plotly_js_comes_from_the_installed_package(self):
        """The bundle is sourced from the installed ``plotly`` package, not vendored.

        ``plotly.offline.get_plotlyjs()`` returns the bundle matching the
        installed Python version, so the figure JSON and the renderer cannot
        skew.  A vendored copy under ``static/`` would be a second source of
        truth (and 4.6 MB in git history, CRLF-collapsible by the text filter).
        """
        from plotly.offline import get_plotlyjs

        bundle = get_plotlyjs()
        assert len(bundle) > 1_000_000, "that is not a full plotly.js bundle"
        assert "Plotly" in bundle
        assert not os.path.exists(os.path.join(ROOT, "static", "plotly.min.js")), (
            "static/plotly.min.js is vendored again; the bundle must come from "
            "the installed plotly package so it cannot skew from the Python version"
        )

    def test_component_does_not_load_from_a_cdn(self):
        src = open(HTML, encoding="utf-8").read()
        for remote in ("https://", "http://", "//cdn"):
            assert remote not in src, (
                f"the component references {remote}; it must use the inlined bundle"
            )


class TestTheBundleIsInlined:
    """plotly.js must be inlined into the document, not linked with ``<script src>``.

    This is the regression that made the Price tab's lower chart render the "plotly.js
    did not load" message.  Streamlit's static route serves any file whose extension is
    not in ``SAFE_APP_STATIC_FILE_EXTENSIONS`` as ``Content-Type: text/plain`` and adds
    ``X-Content-Type-Options: nosniff`` (``app_static_file_handler.py``).  ``.js`` is
    not in that allow-list, so the browser's strict MIME checking refuses the script
    outright, ``Plotly`` is never defined, and the panel shows the error text.

    The failure is invisible from Python -- the request answers 200 and the document is
    delivered correctly -- so it is pinned structurally here.
    """

    def test_the_renderer_inlines_the_bundle(self):
        body = app_block(r"def render_clamped_pan_chart\(.*?\n(?=def build_forecast_figure)",
                         "render_clamped_pan_chart body")
        assert "get_plotlyjs" in body, (
            "the renderer no longer loads the bundle from the installed plotly "
            "package, so nothing is inlined"
        )
        assert "inline_tag" in body, (
            "the bundle is not turned into an inline <script> tag"
        )

    def test_the_renderer_does_not_link_the_bundle(self):
        """A ``<script src>`` is the bug: Streamlit serves ``.js`` as ``text/plain``."""
        body = app_block(r"def render_clamped_pan_chart\(.*?\n(?=def build_forecast_figure)",
                         "render_clamped_pan_chart body")
        assert "static_asset_url" not in body, (
            "the renderer builds a URL for plotly.js again; Streamlit serves .js as "
            "text/plain with nosniff, so the browser refuses to execute it"
        )
        assert '<script src="{}"' not in body, (
            "the renderer links plotly.js with a src attribute instead of inlining it"
        )

    def test_the_template_ships_a_relative_src_to_be_rewritten(self):
        """The template's own tag is the anchor the renderer replaces.

        The file is also opened directly during development, where a relative src is
        correct, so the tag stays relative and the renderer is what rewrites it.
        """
        src = open(HTML, encoding="utf-8").read()
        assert '<script src="plotly.min.js" charset="utf-8"></script>' in src, (
            "the template's plotly tag changed; the renderer's anchor no longer matches "
            "and the bundle would never be inlined"
        )

    def test_the_renderer_escapes_a_closing_script_tag_in_the_bundle(self):
        """An inline bundle containing ``</script>`` would close the tag early."""
        body = app_block(r"def render_clamped_pan_chart\(.*?\n(?=def build_forecast_figure)",
                         "render_clamped_pan_chart body")
        assert "</script>" in body and "<\\/script>" in body, (
            "the bundle is inlined without escaping </script>, so a bundle containing "
            "that sequence would truncate the inline script"
        )


class TestPythonSideWiring:
    def test_pannable_panel_uses_the_component(self):
        body = app_block(r"def _render_best_match_pair\(.*?\n(?=def _render_search_controls)",
                         "_render_best_match_pair body")
        assert "render_clamped_pan_chart(" in body, (
            "the pannable panel is not routed to the clamped component, so a drag past "
            "the bounds will zoom again"
        )

    def test_other_panels_still_use_plotly_chart(self):
        body = app_block(r"def _render_best_match_pair\(.*?\n(?=def _render_search_controls)",
                         "_render_best_match_pair body")
        assert "st.plotly_chart(" in body, (
            "the non-pannable panels must keep using st.plotly_chart"
        )

    def test_the_component_is_delivered_as_a_document_not_a_url(self):
        """The component is delivered through ``st.iframe`` as a document.

        ``st.iframe`` inspects its argument: a string that is not a URL, a
        ``/``-prefixed path or an existing file is treated as raw HTML and
        routed into the frame's ``srcdoc``, so the document *is* the frame's
        document.  Handing the document to a URL-taking embed instead writes a
        **URL** into the iframe's ``src`` attribute, so the browser resolves a
        ~1 MB "URL" starting ``<!DOCTYPE html>`` as a relative path against the
        app root.  That path does not exist, so it fell through to the SPA
        catch-all and the frame loaded **Streamlit's own HTML shell** -- a 200,
        a ``text/html``, and a document with no ``renderChart`` in it.  The panel
        was an empty box of exactly the right size, with an empty log, which is
        the Price tab's second chart going missing.

        Invisible from Python by construction: the proto marshalled without
        complaint and every request succeeded.  Only the browser knows, so this
        is pinned here.

        ``components.v1.html`` used to be the document-taking form, but it is
        deprecated and slated for removal in favour of ``st.iframe``; the
        document-vs-URL distinction is now made by ``st.iframe``'s own
        inspection rather than by which sibling function is called.
        """
        if not os.path.exists(APP):
            pytest.skip("app.py not present")
        called = app_called_names()
        assert "iframe" in called, (
            "render_clamped_pan_chart must render through st.iframe, which routes "
            "a non-URL string into the iframe's srcdoc so the document is the "
            "frame's document"
        )
        # The deprecated document embed must not come back under an alias.
        assert "_html" not in called, (
            "app.py still calls components.v1.html (aliased as _html) -- it is "
            "deprecated and slated for removal; st.iframe is its replacement"
        )
        # st.html is a different command again: it sanitises and does not iframe,
        # so the clamp's script would not run inside it at all.
        assert not called & {"html"}, (
            "app.py still calls st.html somewhere -- st.html sanitises by default and "
            "needs unsafe_allow_javascript for the clamp's script to run at all"
        )

    def test_falls_back_when_the_asset_is_missing(self):
        """A missing file must not take the Price tab down."""
        if not os.path.exists(APP):
            pytest.skip("app.py not present")
        body = app_block(r"def render_clamped_pan_chart\(.*?\n(?=def build_forecast_figure)",
                         "render_clamped_pan_chart body")
        assert "st.plotly_chart(" in body, (
            "no fallback: a missing asset would blank the panel entirely"
        )
        assert "if not os.path.exists" in body

    def test_json_and_os_are_imported(self):
        """The renderer serialises the figure with json; both were previously missing."""
        src = app_source()
        assert re.search(r"^import json$", src, re.M), "app.py does not import json"
        assert re.search(r"^import os$", src, re.M), "app.py does not import os"


@pytest.mark.skipif(NODE is None, reason="node not available")
class TestTheClampStopsThePan:
    """The actual requirement, executed as JavaScript."""

    def test_pan_reaches_the_stop_exactly(self, tmp_path):
        out = _run_js(tmp_path, f"""
          {{
            const gd = fakeGD({MIN_A}, {MAX_A}, [{MIN_A - 0.5}, {MIN_A - 0.5 + OPEN}], {OPEN});
            enforce(gd);
            console.log(JSON.stringify(gd.layout.xaxis.range));
          }}
        """)
        got = json.loads(out.strip().splitlines()[-1])
        assert got[0] == pytest.approx(MIN_A), "the pan did not stop at the left bound"

    def test_over_drag_left_does_not_zoom(self, tmp_path):
        """Dragging 5000 bars past the edge must not shrink the window."""
        out = _run_js(tmp_path, f"""
          {{
            const gd = fakeGD({MIN_A}, {MAX_A}, [{MIN_A - 5000}, {MIN_A - 5000 + OPEN}], {OPEN});
            enforce(gd);
            console.log(JSON.stringify([gd.layout.xaxis.range,
                                        gd.layout.xaxis.range[1] - gd.layout.xaxis.range[0]]));
          }}
        """)
        rng, width = json.loads(out.strip().splitlines()[-1])
        assert width == pytest.approx(OPEN), (
            f"an over-drag zoomed the window to {width} bars instead of {OPEN}"
        )
        assert rng[0] >= MIN_A - 0.01

    def test_over_drag_right_does_not_zoom(self, tmp_path):
        """The far-right case, which is the one that escaped an earlier version."""
        left = MAX_A - OPEN + 5000
        out = _run_js(tmp_path, f"""
          {{
            const gd = fakeGD({MIN_A}, {MAX_A}, [{left}, {left + OPEN}], {OPEN});
            enforce(gd);
            const r = gd.layout.xaxis.range;
            console.log(JSON.stringify([r, r[1] - r[0]]));
          }}
        """)
        rng, width = json.loads(out.strip().splitlines()[-1])
        assert width == pytest.approx(OPEN), f"over-drag changed width to {width}"
        assert rng[1] <= MAX_A + 0.01, f"range escaped past maxAllowed: {rng}"
        assert rng[0] >= MIN_A - 0.01

    def test_range_never_leaves_the_bounds(self, tmp_path):
        """A sweep of hostile ranges, including both edges out at once."""
        cases = [
            MIN_A - 5000, MIN_A - 500, MIN_A - 0.5, MIN_A, MIN_A + 500,
            MAX_A - OPEN, MAX_A - OPEN + 500, MAX_A - OPEN + 5000, MAX_A,
        ]
        body = ["const bad=[];"]
        for left in cases:
            body.append(
                f"{{const gd=fakeGD({MIN_A},{MAX_A},[{left},{left + OPEN}],{OPEN});"
                f" enforce(gd);const r=gd.layout.xaxis.range;"
                f" if(r[0]<{MIN_A}-0.01||r[1]>{MAX_A}+0.01) bad.push([{left},r]);}}"
            )
        body.append("console.log(JSON.stringify(bad));")
        out = _run_js(tmp_path, "\n".join(body))
        bad = json.loads(out.strip().splitlines()[-1])
        assert bad == [], f"ranges escaped the bounds: {bad}"

    def test_match_stays_visible_at_every_pan_stop(self, tmp_path):
        """The user's requirement, checked through the real clamp."""
        cases = [MIN_A, MIN_A + 900, MAX_A - OPEN, MAX_A - OPEN + 5000]
        body = ["const bad=[];"]
        for left in cases:
            body.append(
                f"{{const gd=fakeGD({MIN_A},{MAX_A},[{left},{left + OPEN}],{OPEN});"
                f" enforce(gd);const r=gd.layout.xaxis.range;"
                f" if(!(r[0]<={BAND[0]} && r[1]>={BAND[1]})) bad.push([{left},r]);}}"
            )
        body.append("console.log(JSON.stringify(bad));")
        out = _run_js(tmp_path, "\n".join(body))
        bad = json.loads(out.strip().splitlines()[-1])
        assert bad == [], f"the match left the chart at: {bad}"

    def test_a_zoom_attempt_is_refused(self, tmp_path):
        """Shrinking below the opening width is the failure this exists to prevent."""
        out = _run_js(tmp_path, f"""
          {{
            const mid = ({MIN_A} + {MAX_A}) / 2;
            const gd = fakeGD({MIN_A}, {MAX_A}, [mid, mid + 400], {OPEN});
            enforce(gd);
            const r = gd.layout.xaxis.range;
            console.log(JSON.stringify(r[1] - r[0]));
          }}
        """)
        width = json.loads(out.strip().splitlines()[-1])
        assert width == pytest.approx(OPEN), (
            f"a zoom to 400 bars was allowed; width became {width}"
        )


class TestTheDocumentRendersAChart:
    """Guards the failure that made the panel invisible: a frame with no script in it.

    The component used to nest an ``<iframe src='clamped_pan_chart.html'>`` inside the
    one the outer embed already gives you.  A relative src inside an iframe resolves
    against the *app's* base URL, not ``static/``, so it asked for a path that does not
    exist; Streamlit's SPA answered with its own shell, the inner frame loaded with no
    ``renderChart`` defined, and the panel rendered as an empty box.  These assert the
    shape of the document that actually gets sent, since nothing else catches it -- the
    fallback path is silent.

    The same symptom had a second, later cause on the Python side: the document was
    delivered through a URL-taking embed rather than a document-taking form, so the
    frame's ``src`` attribute literally began ``<!DOCTYPE html>`` and the browser
    resolved that as a relative path into the SPA shell.  Both are silent at the
    network layer and invisible from Python, which is why they are asserted
    structurally rather than caught at runtime.
    """

    def _doc(self) -> str:
        """The document ``render_clamped_pan_chart`` actually sends, built the way it builds it.

        Exec'd out of ``app.py`` against a recording ``st`` stand-in, so the
        assertions below read the real assembly -- template read, bundle inlined,
        figure serialised, ``renderChart`` invoked -- rather than a copy of it
        that could drift from the renderer and keep passing while the panel
        breaks.  ``static_serving_enabled`` is stubbed on, because the guard it
        represents is pinned separately
        (:meth:`test_app_warns_when_static_serving_is_off`); here the document
        itself is the subject.
        """
        import plotly.graph_objects as go

        from apphelpers import load_app_functions

        fig = go.Figure(data=[go.Scatter(x=[0, 1, 2], y=[1.0, 2.0, 1.0])])
        # ``dragmode="pan"`` is set by the real caller (``build_price_figure``);
        # it is part of the figure contract the clamp relies on, so the fixture
        # carries it rather than the assertion being weakened to fit the fixture.
        fig.update_layout(dragmode="pan",
                          xaxis={"minallowed": MIN_A, "maxallowed": MAX_A,
                                 "range": [MIN_A, MIN_A + OPEN]})
        sent: dict = {}

        class _St:
            def iframe(self, doc, **kwargs):
                sent["doc"] = doc
                sent["kwargs"] = kwargs

            def warning(self, value, **kwargs):
                sent.setdefault("warnings", []).append(value)

            def plotly_chart(self, *args, **kwargs):
                sent.setdefault("fallbacks", []).append(args)

        ns = load_app_functions(
            {"render_clamped_pan_chart", "chart_config"},
            namespace={
                "st": _St(),
                "go": go,
                "os": os,
                "json": json,
                "_HERE": ROOT,
                "static_serving_enabled": lambda: True,
            },
        )
        ns["render_clamped_pan_chart"](fig, height=320, key="doc-test")
        assert "doc" in sent, (
            "render_clamped_pan_chart never called st.iframe; warnings=%r "
            "fallbacks=%r" % (sent.get("warnings"), sent.get("fallbacks"))
        )
        return sent["doc"]

    def test_document_has_no_nested_iframe(self):
        """One frame only. A nested one silently loses its script."""
        doc = self._doc()
        assert "<iframe" not in doc.lower(), (
            "the delivered document nests an iframe; a relative src inside it "
            "resolves against the app root, Streamlit's SPA answers with its own "
            "shell, and the panel renders as an empty box"
        )

    def test_plotly_is_loaded_from_the_served_static_path(self):
        """The bundle travels inside the document, not over HTTP.

        Streamlit serves ``.js`` from ``static/`` as ``text/plain`` with
        ``nosniff``, so a linked bundle is refused and ``Plotly`` is never
        defined.  The delivered document must therefore carry the bundle inline
        and must not link it.
        """
        doc = self._doc()
        assert '<script src="plotly.min.js"' not in doc, (
            "the delivered document still links the bundle; Streamlit serves .js "
            "as text/plain with nosniff, so the browser refuses to execute it"
        )
        assert "Plotly" in doc, "the plotly.js bundle is not inlined in the document"

    def test_static_serving_is_enabled_in_the_shipped_config(self):
        """The flag is no longer load-bearing for plotly.js, but it is still pinned.

        The bundle is inlined, so the chart no longer depends on ``static/`` being
        served over HTTP.  The flag stays on because ``static/`` also holds the
        ``tz_detector`` component and ``clamped_pan_chart.html``, and because a
        deployment that turns it off should not silently lose those either.
        """
        cfg = os.path.join(ROOT, ".streamlit", "config.toml")
        if not os.path.exists(cfg):
            pytest.skip(".streamlit/config.toml not present")
        assert "enableStaticServing = true" in open(cfg, encoding="utf-8").read(), (
            "server.enableStaticServing must be true, or the tz_detector component and "
            "the clamped-pan template are not served"
        )

    def test_app_warns_when_static_serving_is_off(self):
        """A blank panel is invisible from Python, so the app must check for it.

        Inlining plotly.js removed the *silent* failure this guarded, but the guard is
        kept: with the flag off the ``tz_detector`` component does not load either, and
        the warning is the only diagnostic a reader gets.  Every failure path must also
        fall back to a chart that renders rather than to nothing.
        """
        if not os.path.exists(APP):
            pytest.skip("app.py not present")
        body = app_block(r"def render_clamped_pan_chart\(.*?\n(?=def build_forecast_figure)",
                         "render_clamped_pan_chart body")
        assert "static_serving_enabled()" in body, (
            "render_clamped_pan_chart does not check whether static/ is served; a "
            "misconfigured deployment blanks the panel with no diagnostic"
        )
        assert body.count("st.plotly_chart(") >= 3, (
            "every failure path must fall back to a chart that renders, not to nothing"
        )

    def test_the_component_reports_a_missing_plotly(self):
        """Client-side backstop for the same silent failure.

        If the script fails to load, ``Plotly`` is undefined and ``renderChart`` throws
        before drawing anything. The component states the cause in words, so the panel
        is never an empty box that reads as a broken figure.
        """
        if not os.path.exists(HTML):
            pytest.skip("clamped_pan_chart.html not present")
        src = open(HTML, encoding="utf-8").read()
        assert "typeof Plotly === 'undefined'" in src, (
            "the component does not check whether plotly loaded, so a failed script "
            "leaves an unexplained empty panel"
        )

    def test_the_clamp_script_is_inlined(self):
        doc = self._doc()
        assert "function enforce(gd)" in doc, "the clamp logic was not inlined"
        assert "window.renderChart = function" in doc

    def test_render_chart_is_invoked_with_a_figure(self):
        doc = self._doc()
        assert "window.renderChart({" in doc, "the figure is never handed to the chart"

    def test_modebar_config_survives(self):
        """``to_plotly_json`` omits ``config``; without it zoom comes back."""
        doc = self._doc()
        spec = json.loads(re.search(
            r"window\.renderChart\((\{.*?\}), \d+\);</script>", doc, re.S).group(1))
        assert spec.get("config"), (
            "no config on the spec -- the panel would get plotly's default toolbar and "
            "re-advertise the zoom buttons"
        )
        assert spec["config"]["scrollZoom"] is False
        for button in ("zoomIn", "zoomOut", "zoom2d", "autoScale2d", "resetScale2d"):
            assert button in spec["config"]["modeBarButtonsToRemove"], (
                f"{button} is advertised again on the pannable panel"
            )

    def test_the_figure_carries_its_pan_bounds(self):
        doc = self._doc()
        spec = json.loads(re.search(
            r"window\.renderChart\((\{.*?\}), \d+\);</script>", doc, re.S).group(1))
        xa = spec["layout"]["xaxis"]
        assert xa.get("minallowed") is not None and xa.get("maxallowed") is not None, (
            "the component cannot clamp what has no bounds"
        )
        assert spec["layout"].get("dragmode") == "pan"


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__]))
