"""Tests for the **Scan** tab's per-ticker scoring: ``_scan_one_ticker``.

The bug these guard: the scan enumerated tickers from the on-disk panel
archive (``_scan_tickers``) and then re-downloaded every one of them from
Yahoo (``fetch_ticker_cached(refresh=True)``).  Any Yahoo outage, rate limit
or missing ``yfinance`` install therefore emptied every ticker, and the tab
reported "No ticker could be scored with these settings. Try shorter Recent
bars…" -- advice about sliders for a failure that had nothing to do with
them, while the archive already held the bars.

The fix reads bars from the archive the ticker list came from
(:func:`_scan_frame`) -- and nothing else -- and counts *why* each ticker was
skipped so an empty scan names its cause.

The scan also **never updates** the archive: pressing Scan neither syncs
missing sessions nor fetches a ticker the archive cannot serve.  Updating
the archive is possible only from the sidebar (``Sync archive now`` and
``Fetch``), so ``TestScanNeverUpdatesArchive`` pins both halves of that --
no ``run_sync`` on a Scan press, and no Yahoo fallback in ``_scan_frame``.

These tests exec the app's own ``_scan_one_ticker`` / ``_scan_frame`` bodies
(via :mod:`apphelpers`) against a synthetic archive in ``tmp_path``, with the
Yahoo fetch stubbed to fail -- the offline condition that produced the bug.
"""

from __future__ import annotations

import pandas as pd
import pytest
import streamlit as st

from timeseries.forecast import forecast_paths
from timeseries.pipeline import Pipeline
from timeseries.pipeline import pipeline_from_frame as _pkg_pipeline_from_frame
from timeseries.store import PanelStore

from apphelpers import load_app_functions
from daily_bars import daily_bars
from session_bars import session_bars


class _FakeSt:
    """A ``st`` stand-in whose ``session_state`` is a plain writable ``dict``."""

    cache_resource = staticmethod(st.cache_resource)
    cache_data = staticmethod(st.cache_data)

    def __init__(self):
        self.session_state: dict = {}
        self.warnings: list = []
        self.charts: list = []
        self.captions: list = []
        self.successes: list = []
        self.infos: list = []
        self.progress_calls: list = []

    def warning(self, msg, *a, **k):
        self.warnings.append(str(msg))

    def caption(self, msg, *a, **k):
        self.captions.append(str(msg))

    def success(self, msg, *a, **k):
        self.successes.append(str(msg))

    def info(self, msg, *a, **k):
        self.infos.append(str(msg))

    def plotly_chart(self, fig, **k):
        self.charts.append(fig)

    def progress(self, value, *a, **k):
        bar = self

        class _Bar:
            def progress(self_, v, *a, **k):
                bar.progress_calls.append((v, k.get("text", "")))

            def empty(self_):
                bar.progress_calls.append((None, ""))

        self.progress_calls.append((value, k.get("text", "")))
        return _Bar()


_ST = _FakeSt()


def _failing_fetch(symbol, *, refresh=False, timeframe=None, write=False):
    """The Yahoo fetch, failing the way it does without ``yfinance``/network.

    ``fetch_ticker`` reports a missing dependency as an empty ``FetchResult``
    rather than raising, so the stub mirrors that: an object with ``ok`` False
    and an empty frame.  A scan that still scores under this stub is reading
    the archive, not the network.
    """

    class _Result:
        ok = False
        frame = pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        )

    return _Result()


def _load_scan_namespace(root: str, timeframe_key: str) -> dict:
    """The scan helpers, exec'd from ``app.py`` against one archive root.

    ``panel_root_for`` resolves through ``PANEL_ROOT`` / ``DAILY_ROOT``, so
    both are pointed at ``root`` *after* loading: ``load_app_functions``
    seeds the real ``data/`` roots itself (later than the caller's
    namespace), so the synthetic root is applied to the returned namespace
    -- which is the globals dict the exec'd bodies actually read.
    ``ACTIVE_TIMEFRAME`` is likewise re-seeded with the resolution under
    test so ``_tf()`` / ``active_length()`` agree with the bars written.
    """
    ns = load_app_functions(
        {"_scan_frame", "_scan_one_ticker", "forecast_path_for",
         "pipeline_from_frame"},
        namespace={
            "st": _ST,
            "PanelStore": PanelStore,
            "Pipeline": Pipeline,
            "forecast_paths": forecast_paths,
            "fetch_ticker_cached": _failing_fetch,
        },
    )
    ns["PANEL_ROOT"] = root
    ns["DAILY_ROOT"] = root
    ns["ACTIVE_TIMEFRAME"] = [timeframe_key]
    ns["FORECAST_TIMEFRAME"] = [timeframe_key]
    return ns


@pytest.fixture(autouse=True)
def _fresh_state():
    _ST.session_state = {}
    _ST.warnings = []
    _ST.charts = []
    _ST.captions = []
    _ST.successes = []
    _ST.infos = []
    _ST.progress_calls = []
    yield
    _ST.session_state = {}
    _ST.warnings = []
    _ST.charts = []
    _ST.captions = []
    _ST.successes = []
    _ST.infos = []
    _ST.progress_calls = []


def _write_archive(root: str, ticker: str, frame: pd.DataFrame, tf_key: str) -> None:
    PanelStore(root).write(ticker, frame, timeframe=tf_key)


class TestScanScoresFromArchive:
    """A ticker the archive holds scores even when Yahoo is unavailable."""

    def test_intraday_defaults_score_offline(self, tmp_path):
        root = str(tmp_path)
        _write_archive(root, "AAPL", session_bars(4290, seed=11), "1m")
        ns = _load_scan_namespace(root, "1m")
        reasons: dict = {}

        result = ns["_scan_one_ticker"](
            "AAPL", 10, 40, 1.0, reasons=reasons)

        assert result is not None, (
            "archive-backed ticker must score with Yahoo failing; "
            "reasons={!r}".format(reasons))
        ticker, path, pipe = result
        assert ticker == "AAPL"
        assert path is not None and path.n_matches >= 1
        assert pipe.ready
        assert reasons == {}

    def test_daily_defaults_score_offline(self, tmp_path):
        root = str(tmp_path)
        _write_archive(root, "AAPL", daily_bars(400, seed=3), "1d")
        ns = _load_scan_namespace(root, "1d")
        reasons: dict = {}

        result = ns["_scan_one_ticker"](
            "AAPL", 10, 40, 1.0, reasons=reasons)

        assert result is not None, (
            "daily archive-backed ticker must score offline; "
            "reasons={!r}".format(reasons))
        assert result[1].n_matches >= 1
        assert reasons == {}


class TestScanSkipReasons:
    """An unscorable ticker says why, instead of blaming the sliders."""

    def test_missing_ticker_counts_no_bars(self, tmp_path):
        root = str(tmp_path)
        _write_archive(root, "AAPL", session_bars(4290, seed=11), "1m")
        ns = _load_scan_namespace(root, "1m")
        reasons: dict = {}

        result = ns["_scan_one_ticker"](
            "ZZZZ", 10, 40, 1.0, reasons=reasons)

        assert result is None
        assert reasons == {"no_bars": 1}

    def test_short_archive_counts_not_ready(self, tmp_path):
        # 100 bars is below the pipeline's length+100 readiness floor (340 on
        # 1-minute), so the ticker is skipped as not_ready -- the reason the
        # empty-scan warning must be able to name.  ``session_bars`` rounds up
        # to whole sessions, so the short frame is cut explicitly.
        root = str(tmp_path)
        short = session_bars(390, seed=5).iloc[:100].reset_index(drop=True)
        _write_archive(root, "AAPL", short, "1m")
        ns = _load_scan_namespace(root, "1m")
        reasons: dict = {}

        result = ns["_scan_one_ticker"](
            "AAPL", 10, 40, 1.0, reasons=reasons)

        assert result is None
        assert reasons == {"not_ready": 1}

    def test_recent_bars_beyond_archive_counts_too_short(self, tmp_path):
        # A ready archive (390 bars clean to 370) asked for a 600-bar pattern:
        # the pipeline is ready, but the pattern is longer than the tape.
        root = str(tmp_path)
        _write_archive(root, "AAPL", session_bars(390, seed=5), "1m")
        ns = _load_scan_namespace(root, "1m")
        reasons: dict = {}

        result = ns["_scan_one_ticker"](
            "AAPL", 600, 40, 1.0, reasons=reasons)

        assert result is None
        assert reasons == {"too_short": 1}


class TestScanPinResolvesPerTicker:
    """Each scan ticker pins its own anchor, on its own tape.

    ``scan_pinned_anchor`` used to pin the *sidebar* symbol's last bars and
    ``_draw_scan_chart`` resolved that foreign moment in every ticker's
    tape.  Where it resolved, the anchor sat at the sidebar symbol's last
    bar and slid forward relative to a ticker whose tape ends earlier;
    where it did not, the chart fell back to the ticker's tail and
    re-anchored on every poll.  Either way the tape did not roll the way
    the Live tab's does.  The pin is now taken per ticker, from the tape
    the ticker was scored on, so a ticker whose tape ends a week before
    the sidebar symbol's still anchors on its own last bar -- and holds
    still while its tape grows past it.
    """

    def _load_draw_namespace(self, root: str, tf_key: str) -> dict:
        ns = load_app_functions(
            {"_draw_scan_chart", "_scan_frame", "_scan_poll_frame",
             "build_forecast_path_figure",
             "forecast_path_for", "pipeline_from_frame", "scan_pinned_anchor",
             "scan_state_key",
             "resolve_bar_index", "_live_path_is_stale",
             "_freeze_closest_match", "_frozen_match_is_usable",
             "_closest_match_path", "_closest_match_window",
             "_closest_distance_label",
             "_frozen_or_rebuilt_match", "_frozen_or_rebuilt_match_window",
             "_proj_ticktext", "chart_config"},
            namespace={
                "st": _ST,
                "go": __import__("plotly.graph_objects", fromlist=["go"]),
                "PanelStore": PanelStore,
                "Pipeline": Pipeline,
                "forecast_paths": forecast_paths,
                "fetch_ticker_cached": _failing_fetch,
                # The package's uncached builder, under the alias ``app.py``
                # imports it as: the poll must rebuild from the frame it just
                # read, not serve the cached wrapper's first frame.
                "_uncached_pipeline_from_frame": _pkg_pipeline_from_frame,
                "PIPE_LENGTH_FOR_HELP": [240],
                "SYMBOL_FOR_HELP": ["QQQ"],
                "ROLLING_WINDOW": 20,
                "SCAN_ANCHOR_KEY": "scan_anchor_ts",
                "SCAN_HIST_START_KEY": "scan_hist_start_ts",
                "SCAN_PATH_KEY": "scan_path",
                "SCAN_MATCH_KEY": "scan_match",
            },
        )
        ns["PANEL_ROOT"] = root
        ns["DAILY_ROOT"] = root
        ns["ACTIVE_TIMEFRAME"] = [tf_key]
        ns["FORECAST_TIMEFRAME"] = [tf_key]
        # ``_draw_scan_chart`` records warnings/charts on ``st``; capture them.
        ns["_warnings"] = []
        ns["_charts"] = []
        return ns

    def test_each_ticker_pins_on_its_own_tape(self, tmp_path):
        root = str(tmp_path)
        # EARLY's tape ends a week before LATE's (same tape, truncated).
        # Under the old shared pin, LATE's anchor moment was past EARLY's
        # last bar and EARLY's chart re-anchored on its tail every poll.
        # Now each ticker pins on its own tape, so EARLY anchors on its own
        # last bar with no foreign moment involved at all.
        tape = session_bars(4290, seed=11)
        _write_archive(root, "LATE", tape, "1m")
        _write_archive(root, "EARLY", tape.iloc[:3900].reset_index(drop=True), "1m")
        ns = self._load_draw_namespace(root, "1m")

        early_pipe = Pipeline.from_frame(
            PanelStore(root).load(tickers=["EARLY"]), length=240, timeframe="1m")

        drawn = {}
        real_build = ns["build_forecast_path_figure"]

        def _capture(pipe, path, **kw):
            drawn.update(kw)
            drawn["pipe"] = pipe
            return real_build(pipe, path, **kw)

        ns["build_forecast_path_figure"] = _capture
        ns["_draw_scan_chart"](
            10, 40, 1.0,
            force_rescan=True, ticker="EARLY", scan_pipe=early_pipe)

        assert drawn, "chart must be drawn anchored on EARLY's own tape"
        assert drawn["projection_anchor"] == early_pipe.n_bars - 1
        assert drawn["hist_start"] == early_pipe.n_bars - 10
        # The pin stored for EARLY is EARLY's own last bar, not LATE's.
        anchor_key = ns["scan_state_key"]("EARLY", ns["SCAN_ANCHOR_KEY"])
        assert _ST.session_state[anchor_key] == \
            early_pipe.bars["timestamp"].iloc[-1]

    def test_the_pin_is_honoured_when_it_resolves(self, tmp_path):
        root = str(tmp_path)
        _write_archive(root, "AAPL", session_bars(4290, seed=11), "1m")
        ns = self._load_draw_namespace(root, "1m")

        pipe = Pipeline.from_frame(
            PanelStore(root).load(tickers=["AAPL"]), length=240, timeframe="1m")

        drawn = {}
        real_build = ns["build_forecast_path_figure"]

        def _capture(p, path, **kw):
            drawn.update(kw)
            return real_build(p, path, **kw)

        ns["build_forecast_path_figure"] = _capture
        ns["_draw_scan_chart"](
            10, 40, 1.0,
            force_rescan=True, ticker="AAPL", scan_pipe=pipe)

        assert drawn["projection_anchor"] == pipe.n_bars - 1
        assert drawn["hist_start"] == pipe.n_bars - 10

    def test_the_scan_chart_draws_the_matched_window_left_of_the_anchor(self, tmp_path):
        """The scan chart gets the Live chart's faint left half too.

        A scan chart is a live-style chart for one ticker -- frozen
        projection, rolling tape, single closest match -- so the dotted line
        runs through the matched window on the left of the anchor bar exactly
        as it does on Live: thinner and translucent, ending on the anchor
        where the full-strength projection begins.
        """
        root = str(tmp_path)
        _write_archive(root, "AAPL", session_bars(4290, seed=11), "1m")
        ns = self._load_draw_namespace(root, "1m")

        pipe = Pipeline.from_frame(
            PanelStore(root).load(tickers=["AAPL"]), length=240, timeframe="1m")

        drawn = {}
        real_build = ns["build_forecast_path_figure"]

        def _capture(p, path, **kw):
            drawn.update(kw)
            return real_build(p, path, **kw)

        ns["build_forecast_path_figure"] = _capture
        ns["_draw_scan_chart"](
            10, 40, 1.0,
            force_rescan=True, ticker="AAPL", scan_pipe=pipe)

        assert drawn.get("show_match_window") is True, (
            "the scan chart must ask for the matched window on the left of "
            "the anchor bar, as the Live chart does"
        )
        assert _ST.charts, "the scan chart must actually be drawn"
        fig = _ST.charts[-1]
        window_trace, proj_trace = fig.data[-2], fig.data[-1]
        assert window_trace.line.color == "rgba(255,127,14,0.45)"
        assert window_trace.line.width == 1
        assert window_trace.showlegend is False
        assert proj_trace.line.color == "#ff7f0e"
        assert proj_trace.line.width == 1.5
        anchor = drawn["projection_anchor"]
        assert int(window_trace.x[-1]) == anchor
        assert int(proj_trace.x[0]) == anchor
        assert float(window_trace.y[-1]) == pytest.approx(
            float(proj_trace.y[0]), abs=1e-9)

    def test_new_bars_reach_the_chart_on_an_auto_refresh_poll(self, tmp_path):
        """The regression: polls served the cached wrapper's first frame.

        ``_draw_scan_chart`` rebuilt its pipeline through the cached
        ``pipeline_from_frame`` wrapper, keyed on the ticker string alone.
        The first poll's pipeline was therefore served for every later poll,
        however many bars the archive had gained -- the tape stopped growing
        while the projection stayed frozen, which reads as "new data stopped
        showing".  The poll must use the package's uncached builder, as the
        Live poll already does.

        The cached wrapper is seeded with a stale pipeline built from the
        short tape, so routing the poll through it would draw the short
        history; the uncached builder draws the grown one.
        """
        root = str(tmp_path)
        tape = session_bars(4290, seed=11)
        _write_archive(root, "AAPL", tape.iloc[:3900].reset_index(drop=True), "1m")
        ns = self._load_draw_namespace(root, "1m")

        short_pipe = Pipeline.from_frame(
            PanelStore(root).load(tickers=["AAPL"]), length=240, timeframe="1m")

        # Freeze the projection against the short tape, as a Scan click would.
        ns["_draw_scan_chart"](
            10, 40, 1.0,
            force_rescan=True, ticker="AAPL", scan_pipe=short_pipe)
        assert _ST.charts, "the initial scan chart must draw"
        _ST.charts.clear()

        # Seed the cached wrapper with the stale pipeline: a poll routed
        # through it would serve this frame forever.
        stale = ns["pipeline_from_frame"](
            "scan_AAPL@1m", PanelStore(root).load(tickers=["AAPL"]),
            240, timeframe="1m")
        assert stale.n_bars == short_pipe.n_bars

        # The archive gains bars, then a poll redraws the chart.  The poll
        # fetch is stubbed to fail, so the tape comes from the archive --
        # the fallback ``_scan_poll_frame`` exists for.
        _write_archive(root, "AAPL", tape, "1m")
        grown_pipe = Pipeline.from_frame(
            PanelStore(root).load(tickers=["AAPL"]), length=240, timeframe="1m")
        assert grown_pipe.n_bars > stale.n_bars

        ns["_draw_scan_chart"](
            10, 40, 1.0,
            force_rescan=False, ticker="AAPL")

        assert _ST.charts, "the poll must redraw the chart"
        fig = _ST.charts[-1]
        hist_x = [int(v) for v in fig.data[0].x]
        assert hist_x[-1] == grown_pipe.n_bars - 1, (
            "the poll chart must reach the archive's newest bar, not the "
            "cached pipeline's tail"
        )
        # Rolling like Live: the left edge holds on the pinned start bar
        # while the tape grows to the right past the frozen anchor.
        assert hist_x[0] == short_pipe.n_bars - 10, (
            "the poll chart's left edge must stay on the pinned start bar"
        )
        proj_x = [int(v) for v in fig.data[-1].x]
        assert min(proj_x) == short_pipe.n_bars - 1, (
            "the frozen projection must stay on the pinned anchor bar"
        )

    def test_the_poll_fetches_fresh_tape_like_live(self, tmp_path):
        """The poll's tape comes from Yahoo, not only from the archive.

        The Live poll re-fetches every minute (``refresh=True``,
        ``write=False``) so its tape rolls with the market.  The scan poll
        used to re-read the static archive, so a charted tape only grew
        when the sidebar happened to sync -- which reads as "the scan
        charts don't update".  The poll must fetch fresh bars for display,
        and must not write them back to the archive it ranked.
        """
        root = str(tmp_path)
        tape = session_bars(4290, seed=11)
        _write_archive(root, "AAPL", tape.iloc[:3900].reset_index(drop=True), "1m")
        ns = self._load_draw_namespace(root, "1m")

        short_pipe = Pipeline.from_frame(
            PanelStore(root).load(tickers=["AAPL"]), length=240, timeframe="1m")
        ns["_draw_scan_chart"](
            10, 40, 1.0,
            force_rescan=True, ticker="AAPL", scan_pipe=short_pipe)
        assert _ST.charts, "the initial scan chart must draw"
        _ST.charts.clear()

        calls: list = []

        def _fresh_fetch(symbol, *, refresh=False, timeframe=None, write=False):
            calls.append({"symbol": symbol, "refresh": refresh,
                          "timeframe": timeframe, "write": write})

            class _Result:
                ok = True
                frame = tape

            return _Result()

        ns["fetch_ticker_cached"] = _fresh_fetch

        ns["_draw_scan_chart"](
            10, 40, 1.0, force_rescan=False, ticker="AAPL")

        assert calls == [{"symbol": "AAPL", "refresh": True,
                          "timeframe": "1m", "write": False}], (
            "the poll must re-fetch fresh bars for display only, as Live does"
        )
        assert _ST.charts, "the poll must redraw the chart"
        fig = _ST.charts[-1]
        hist_x = [int(v) for v in fig.data[0].x]
        grown_pipe = Pipeline.from_frame(tape, length=240, timeframe="1m")
        assert hist_x[-1] == grown_pipe.n_bars - 1, (
            "the poll chart must reach the freshly fetched tape's newest bar"
        )
        # Display only: the archive still holds the short tape the scan
        # ranked, untouched by the poll's fetch.
        archived = PanelStore(root).load_scan_frame("AAPL")
        assert archived is not None
        assert len(archived) == 3900, (
            "the poll must not write fetched bars back to the archive"
        )

    def test_an_aged_out_pin_re_pins_and_refreezes(self, tmp_path):
        """A pin the rolling window has dropped must not blank the chart.

        Yahoo's 29-day minute window eventually drops the pinned bars.
        ``resolve_bar_index`` then returns ``None`` -- correctly -- and the
        Live tab drops the pin and the frozen projection and re-takes both
        against the refreshed tape.  The scan chart must do the same,
        per ticker, rather than warning forever.
        """
        root = str(tmp_path)
        tape = session_bars(4290, seed=11)
        _write_archive(root, "AAPL", tape.iloc[:1170].reset_index(drop=True), "1m")
        ns = self._load_draw_namespace(root, "1m")

        first_pipe = Pipeline.from_frame(
            PanelStore(root).load(tickers=["AAPL"]), length=240, timeframe="1m")
        ns["_draw_scan_chart"](
            10, 40, 1.0,
            force_rescan=True, ticker="AAPL", scan_pipe=first_pipe)
        assert _ST.charts, "the initial scan chart must draw"
        path_key = ns["scan_state_key"]("AAPL", ns["SCAN_PATH_KEY"])
        first_path = _ST.session_state[path_key]
        _ST.charts.clear()

        # The refreshed tape has rolled entirely past the pinned bars.
        # A fresh archive root: ``write`` merges by session, so rewriting
        # the same root would keep the old sessions and the pin would
        # still resolve -- the rolled window must *replace* the archive,
        # as Yahoo's rolling window replaces the frame the poll fetches.
        rolled = tape.iloc[2000:4290].reset_index(drop=True)
        rolled_root = str(tmp_path / "rolled")
        _write_archive(rolled_root, "AAPL", rolled, "1m")
        ns["PANEL_ROOT"] = rolled_root
        ns["DAILY_ROOT"] = rolled_root
        rolled_pipe = Pipeline.from_frame(rolled, length=240, timeframe="1m")
        anchor_key = ns["scan_state_key"]("AAPL", ns["SCAN_ANCHOR_KEY"])
        assert ns["resolve_bar_index"](
            rolled_pipe, _ST.session_state[anchor_key]) is None

        ns["_draw_scan_chart"](
            10, 40, 1.0, force_rescan=False, ticker="AAPL")

        assert _ST.charts, "the aged-out poll must re-pin and draw"
        assert not _ST.warnings, (
            "a re-pinnable aged-out pin must not warn: {!r}".format(_ST.warnings)
        )
        assert _ST.session_state[anchor_key] == \
            rolled_pipe.bars["timestamp"].iloc[-1], (
            "the re-pin must take the refreshed tape's newest bar"
        )
        assert _ST.session_state[path_key] is not first_path, (
            "the re-pinned poll must freeze a fresh projection"
        )


class TestScanFrameArchiveOnly:
    """``_scan_frame`` reads the archive and nothing else -- never Yahoo."""

    def test_archive_frame_returned_without_fetch(self, tmp_path):
        root = str(tmp_path)
        _write_archive(root, "AAPL", session_bars(4290, seed=11), "1m")
        ns = _load_scan_namespace(root, "1m")

        frame = ns["_scan_frame"]("AAPL", ns["_tf"]())

        assert frame is not None and len(frame) > 0

    def test_unknown_ticker_returns_none(self, tmp_path):
        ns = _load_scan_namespace(str(tmp_path), "1m")

        assert ns["_scan_frame"]("ZZZZ", ns["_tf"]()) is None


class _RecordingFetch:
    """A Yahoo fetch stub that records whether the scan ever called it.

    The scan must not download at all, so the point of the stub is that its
    call list stays empty -- for a ticker the archive holds and for one it
    does not alike.  A regression that reintroduces a fallback fetch (with
    or without ``write=True``) fails here loudly.
    """

    def __init__(self, frame):
        self.frame = frame
        self.calls: list = []

    def __call__(self, symbol, *, refresh=False, timeframe=None, write=False):
        self.calls.append(
            {"symbol": symbol, "refresh": refresh,
             "timeframe": timeframe, "write": write})

        class _Result:
            ok = True
            frame = self.frame

        return _Result()


class TestScanNeverUpdatesArchive:
    """Pressing Scan scores the archive as it stands -- it never updates it.

    Two halves: no bulk sync (there is no ``_scan_sync_archive`` for a Scan
    press to run, and ``render_scan_tab`` contains no ``run_sync`` call) and
    no per-ticker fallback fetch in :func:`_scan_frame` (a ticker the archive
    cannot serve is skipped, not downloaded).  Updating the archive is
    possible only from the sidebar -- ``Sync archive now`` and ``Fetch``.

    The *poll* is the one place the tab downloads, and only for display:
    ``_scan_poll_frame`` fetches fresh bars with ``write=False``, exactly
    as the Live poll does, so the charted tapes roll without rewriting the
    archive the ranking was computed from.  That half is pinned by
    ``test_the_poll_fetches_fresh_tape_like_live`` above; the source guard
    below therefore scopes its no-download assertion to the click path
    (``render_scan_tab`` itself), not to the poll helper it calls.
    """

    def test_there_is_no_scan_sync_to_run(self):
        # The bulk update is gone entirely: no helper remains for a Scan
        # press to call, and the tab body itself never reaches the
        # downloader.  Asserted on the source so a reintroduced sync fails
        # here rather than quietly resuming behind the reader's back.
        import pathlib

        src = pathlib.Path(__file__).resolve().parent.parent.joinpath(
            "app.py").read_text()
        assert "_scan_sync_archive" not in src, (
            "the scan must not sync the archive; that is the sidebar's job"
        )
        tab = src[src.index("def render_scan_tab"):src.index("def _scan_poll_frame")]
        assert "run_sync" not in tab, (
            "render_scan_tab must not run the downloader"
        )
        # The click path itself must not download: no fetch call in the tab
        # body.  (The display poll's fetch lives in ``_scan_poll_frame``,
        # after the tab body, and is pinned separately.  The tab's
        # docstring names that helper, so the check is on call sites -- a
        # line that *calls* the fetch -- not on mentions.)
        fetch_calls = [
            line for line in tab.splitlines()
            if "fetch_ticker_cached(" in line and not line.lstrip().startswith("#")
            and "``" not in line
        ]
        assert fetch_calls == [], (
            "the Scan click must not download; only the display poll may, "
            "and only with write=False (see _scan_poll_frame): {!r}".format(
                fetch_calls)
        )

    def test_the_scan_frame_never_fetches(self, tmp_path):
        # A ticker the archive holds nothing for is skipped (None), not
        # fetched from Yahoo -- and the archive is left exactly as it was.
        root = str(tmp_path)
        stub = _RecordingFetch(daily_bars(400, seed=3))
        ns = load_app_functions(
            {"_scan_frame"},
            namespace={
                "st": _ST,
                "PanelStore": PanelStore,
                "fetch_ticker_cached": stub,
            },
        )
        ns["PANEL_ROOT"] = root
        ns["DAILY_ROOT"] = root
        ns["ACTIVE_TIMEFRAME"] = ["1d"]
        ns["FORECAST_TIMEFRAME"] = ["1d"]

        assert ns["_scan_frame"]("NEWCO", ns["_tf"]()) is None
        assert stub.calls == [], "the scan must never download"
        assert PanelStore(root).tickers() == [], (
            "the scan must never write to the archive"
        )

    def test_the_scan_frame_never_fetches_for_an_archived_ticker(self, tmp_path):
        root = str(tmp_path)
        _write_archive(root, "AAPL", daily_bars(400, seed=3), "1d")
        stub = _RecordingFetch(daily_bars(400, seed=3))
        ns = load_app_functions(
            {"_scan_frame"},
            namespace={
                "st": _ST,
                "PanelStore": PanelStore,
                "fetch_ticker_cached": stub,
            },
        )
        ns["PANEL_ROOT"] = root
        ns["DAILY_ROOT"] = root
        ns["ACTIVE_TIMEFRAME"] = ["1d"]
        ns["FORECAST_TIMEFRAME"] = ["1d"]

        frame = ns["_scan_frame"]("AAPL", ns["_tf"]())

        assert frame is not None and len(frame) > 0
        assert stub.calls == [], "the scan must never download"


class TestScanSlimFrame:
    """The scan's slim read scores identically to the full archive read.

    ``_scan_frame`` reads only ``[timestamp, close]`` (see
    ``PanelStore.load_scan_frame``) because the full ``load`` walks the
    whole archive tree per ticker.  That is only a safe trade if the
    pipeline -- and therefore the match and the forecast path -- built
    from the slim frame is the same pipeline the full frame built.  These
    tests pin that equivalence on both layouts, plus the two edges the
    slim reader must not get wrong: a missing ticker is ``None`` (the
    ``no_bars`` skip), and a corrupt partition is skipped rather than
    failing the ticker.
    """

    def _score(self, frame, tf_key):
        pipe = Pipeline.from_frame(frame, length=60, timeframe=tf_key)
        assert pipe.ready
        result = pipe.match(
            pipe.query_span(pipe.n_bars - 10, pipe.n_bars), k=1)
        assert result.matches
        path = forecast_paths(
            pipe.close,
            [m.start for m in result.matches],
            10, 40,
            distances=[m.distance for m in result.matches],
        )
        return pipe, result.matches[0], path

    def test_slim_frame_matches_full_load_intraday(self, tmp_path):
        root = str(tmp_path)
        _write_archive(root, "AAPL", session_bars(4290, seed=11), "1m")
        store = PanelStore(root)

        slim = store.load_scan_frame("AAPL")
        assert slim is not None
        assert list(slim.columns) == ["timestamp", "close"]

        full = store.load(tickers=["AAPL"])
        slim_pipe, slim_match, slim_path = self._score(slim, "1m")
        full_pipe, full_match, full_path = self._score(full, "1m")

        assert slim_pipe.n_bars == full_pipe.n_bars
        assert slim_match.start == full_match.start
        assert slim_match.distance == full_match.distance
        assert slim_path.starts.tolist() == full_path.starts.tolist()
        assert slim_path.median.tolist() == full_path.median.tolist()

    def test_slim_frame_matches_full_load_daily(self, tmp_path):
        root = str(tmp_path)
        _write_archive(root, "AAPL", daily_bars(400, seed=3), "1d")
        store = PanelStore(root)

        slim = store.load_scan_frame("AAPL")
        assert slim is not None
        assert list(slim.columns) == ["timestamp", "close"]

        full = store.load(tickers=["AAPL"])
        slim_pipe, slim_match, slim_path = self._score(slim, "1d")
        full_pipe, full_match, full_path = self._score(full, "1d")

        assert slim_pipe.n_bars == full_pipe.n_bars
        assert slim_match.start == full_match.start
        assert slim_match.distance == full_match.distance
        assert slim_path.starts.tolist() == full_path.starts.tolist()
        assert slim_path.median.tolist() == full_path.median.tolist()

    def test_missing_ticker_returns_none(self, tmp_path):
        assert PanelStore(str(tmp_path)).load_scan_frame("ZZZZ") is None

    def test_corrupt_partition_is_skipped_not_fatal(self, tmp_path):
        # One unreadable partition must not fail the ticker: the readable
        # sessions still score, exactly as scan_partitions behaves.
        import os

        root = str(tmp_path)
        _write_archive(root, "AAPL", session_bars(4290, seed=11), "1m")
        store = PanelStore(root)
        from timeseries.store import _iter_partition_files

        victim = sorted(
            p for p in _iter_partition_files(root) if p[1] is not None
        )[0][2]
        with open(victim, "wb") as fh:
            fh.write(b"not parquet")

        slim = store.load_scan_frame("AAPL")
        assert slim is not None and len(slim) > 0
        assert os.path.isfile(victim)  # the corrupt file was left in place

    def test_scan_pool_is_bounded(self):
        # The scan pool must stay small: the STUMPY kernels are already
        # parallel and serialised by numba_guard, so a large pool only
        # queues on the lock.  Asserted on the source so a return to
        # max_workers=64 fails here rather than quietly re-slowing the scan.
        import pathlib

        src = pathlib.Path(__file__).resolve().parent.parent.joinpath(
            "app.py").read_text()
        tab = src[src.index("def render_scan_tab"):src.index("def _draw_scan_chart")]
        assert "max_workers=64" not in tab
        assert "min(4, os.cpu_count()" in tab


class TestScanRunsOnlyOnClick:
    """Moving the sliders must not re-score; only the Scan button does.

    The sliders are live widgets, so dragging one reruns the scan fragment
    with the new values.  Two paths used to turn that rerun into work: the
    poll passed the *current* slider values to the chart, and the chart
    recomputed whenever the frozen path's length/horizon no longer matched
    them (``_live_path_is_stale``).  Together they re-scored the top tickers
    on every slider move -- and, before the click-freeze, the poll's values
    were the sliders' own, so the frozen projection silently changed under
    a drag.  The fix freezes the clicked parameters in session state and
    gates recompute on ``force_rescan`` alone.
    """

    def _load_draw_namespace(self, root: str, tf_key: str) -> dict:
        # Reuse the pin-test loader: it execs _draw_scan_chart with the real
        # forecast_path_for, which the counting wrapper below replaces.
        return TestScanPinResolvesPerTicker()._load_draw_namespace(root, tf_key)

    def test_poll_with_changed_sliders_reuses_frozen_path(self, tmp_path):
        root = str(tmp_path)
        _write_archive(root, "AAPL", session_bars(4290, seed=11), "1m")
        ns = self._load_draw_namespace(root, "1m")

        pipe = Pipeline.from_frame(
            PanelStore(root).load(tickers=["AAPL"]), length=240, timeframe="1m")

        # Freeze at the click's parameters (recent=10, proj=40).
        ns["_draw_scan_chart"](
            10, 40, 1.0,
            force_rescan=True, ticker="AAPL", scan_pipe=pipe)
        assert _ST.charts, "the initial scan chart must draw"
        path_key = ns["scan_state_key"]("AAPL", ns["SCAN_PATH_KEY"])
        frozen_path = _ST.session_state[path_key]
        assert frozen_path.length == 10 and frozen_path.horizon == 40
        _ST.charts.clear()

        # Count any recompute: a poll must never reach the matcher.
        calls: list = []
        real_forecast = ns["forecast_path_for"]

        def _counting(*a, **kw):
            calls.append(kw)
            return real_forecast(*a, **kw)

        ns["forecast_path_for"] = _counting

        # A poll carrying *different* slider values (recent=60, proj=120):
        # the chart redraws, but with the frozen path untouched.
        ns["_draw_scan_chart"](
            60, 120, 1.0,
            force_rescan=False, ticker="AAPL")

        assert calls == [], (
            "a slider-change poll must not re-score; only a Scan click may"
        )
        assert _ST.session_state[path_key] is frozen_path, (
            "the frozen path object must survive a slider-change poll"
        )
        assert _ST.charts, "the poll must still redraw the chart"

    def test_scan_click_recomputes_at_new_parameters(self, tmp_path):
        root = str(tmp_path)
        _write_archive(root, "AAPL", session_bars(4290, seed=11), "1m")
        ns = self._load_draw_namespace(root, "1m")

        pipe = Pipeline.from_frame(
            PanelStore(root).load(tickers=["AAPL"]), length=240, timeframe="1m")

        ns["_draw_scan_chart"](
            10, 40, 1.0,
            force_rescan=True, ticker="AAPL", scan_pipe=pipe)
        path_key = ns["scan_state_key"]("AAPL", ns["SCAN_PATH_KEY"])
        first_path = _ST.session_state[path_key]
        _ST.charts.clear()

        # The next Scan click at the new slider values re-scores: a new
        # frozen path at the new length/horizon replaces the old one.
        ns["_draw_scan_chart"](
            60, 120, 1.0,
            force_rescan=True, ticker="AAPL", scan_pipe=pipe)

        second_path = _ST.session_state[path_key]
        assert second_path is not first_path
        assert second_path.length == 60 and second_path.horizon == 120
        assert _ST.charts, "the click must redraw the chart"

    def test_poll_fragment_freezes_params_only_on_click(self):
        # Source-level guard for the fragment wiring the draw tests cannot
        # reach without rendering Streamlit: the non-click branch must read
        # the frozen snapshot, the click branch must write it, and the
        # chart's recompute gate must not consult slider staleness.
        import pathlib

        src = pathlib.Path(__file__).resolve().parent.parent.joinpath(
            "app.py").read_text()
        tab = src[src.index("def render_scan_tab"):src.index("def _draw_scan_chart")]
        assert "SCAN_PARAMS_KEY" in tab
        assert "st.session_state[SCAN_PARAMS_KEY] = (" in tab, (
            "only the Scan click may freeze new parameters"
        )
        draw = src[src.index("def _draw_scan_chart"):]
        gate = draw[draw.index("path_key = scan_state_key"):]
        gate = gate[:gate.index("if path is not None:")]
        assert "_live_path_is_stale" not in gate, (
            "slider staleness must not recompute the scan chart; "
            "only force_rescan (the click) may"
        )
