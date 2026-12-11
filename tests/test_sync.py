"""Tests for :mod:`timeseries.sync` — the daily archive-sync path.

What is worth testing here
--------------------------
``run_sync`` shells out to the downloader and reads its result out of *text*.  That
parsing layer is the only genuinely new logic: the subprocess plumbing either works
or it raises, but the mapping from log lines to "how many bars were written" is
where a silent wrong answer could hide.  ``SyncResult.summary`` is the second
candidate — it is what the user reads, so "already up to date" must not be reported
as "0 new bars" without context.

The network is never touched.  ``run_sync`` is exercised against a fake ``python``
that prints canned downloader output, which keeps these tests fast and hermetic
while still covering the real subprocess path end to end.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from timeseries import sync  # noqa: E402
from timeseries.store import EASTERN  # noqa: E402


# --------------------------------------------------------------------------- #
# parse_progress
# --------------------------------------------------------------------------- #
class TestParseProgress:
    def test_a_batch_line_yields_done_and_total(self):
        assert sync.parse_progress("  batch 3/21: 25/25 symbols, 45,890 bars") == (
            "batch",
            3,
            21,
        )

    def test_batch_counts_are_found_even_with_extra_whitespace(self):
        # The downloader pads its labels so the numbers line up in a terminal.  A
        # parser that assumed single spaces would silently report zero progress and
        # the progress bar would sit at 0% while a real sync was running.
        assert sync.parse_progress("  batch  7 / 21 :  24 / 25  symbols") == (
            "batch",
            7,
            21,
        )

    def test_the_daily_batch_line_yields_done_and_total(self):
        # ``download_daily`` logs a bare ``batch N/M`` (its write callback adds
        # nothing after the counts), unlike the minute downloader's
        # ``batch N/M: X/Y symbols, ...``.  Requiring the ``symbols`` tail froze
        # the Scan/sidebar bar for an entire daily sync -- "batch 5 of 22" that
        # never moved while bars were landing.
        assert sync.parse_progress("  batch 5/11") == ("batch", 5, 11)
        assert sync.parse_progress("  batch 5/22") == ("batch", 5, 22)

    def test_a_failed_batch_line_still_counts_as_done(self):
        # A batch that raised is reported and skipped by the downloader, so it
        # is done for progress purposes: not counting it would strand the bar
        # short of 100% on a run that otherwise completed.
        assert sync.parse_progress("  batch 5/11 failed: RuntimeError('boom')") == (
            "batch",
            5,
            11,
        )

    @pytest.mark.parametrize(
        "line,name,value",
        [
            ("  bars written      920,611", "bars_written", 920611),
            ("  sessions written  2,515", "sessions_written", 2515),
            ("  sessions extended 503   (still accumulating; bars merged)", "sessions_extended", 503),
            ("  sessions revised  0   (content changed; stored copy kept)", "sessions_revised", 0),
            ("  sessions rejected 3   (failed the quality gate)", "sessions_rejected", 3),
        ],
    )
    def test_summary_counters_are_parsed_with_thousands_separators(self, line, name, value):
        # The comma is load-bearing: without stripping it "920,611" would raise
        # ValueError and a successful sync would be reported as a crash.
        assert sync.parse_progress(line) == ("stat", name, value)

    def test_elapsed_is_parsed_as_a_float(self):
        assert sync.parse_progress("Done in 108.2s") == ("elapsed", 108.2)

    def test_the_daily_one_line_summary_yields_all_four_counters(self):
        # ``download_daily`` prints one ``key=value`` line where the minute
        # downloader prints a padded block.  Without this shape every daily
        # counter stayed zero, so a catch-up that wrote 9,702 bars reported
        # "already up to date" -- the bars landed, but nothing said so.
        line = ("sessions written=9702 extended=0 unchanged=95 "
                "revised=0 rejected=0 bars=9702")
        assert sync.parse_progress(line) == ("stats", {
            "sessions_written": 9702,
            "sessions_extended": 0,
            "sessions_revised": 0,
            "sessions_rejected": 0,
            "bars_written": 9702,
        })

    def test_the_daily_summary_tolerates_thousands_separators(self):
        line = ("sessions written=1,234 extended=0 unchanged=0 "
                "revised=5 rejected=2 bars=12,340")
        kind, stats = sync.parse_progress(line)
        assert kind == "stats"
        assert stats["sessions_written"] == 1234
        assert stats["bars_written"] == 12340
        assert stats["sessions_revised"] == 5
        assert stats["sessions_rejected"] == 2

    @pytest.mark.parametrize(
        "line",
        [
            "Fetching 2026-09-03..2026-09-10 (6 session(s))",
            "  AAPL: +5 new, 0 extended, 0 unchanged, 1,822 bars",
            "",
            "some entirely unrecognised output",
        ],
    )
    def test_unrecognised_lines_are_ignored_rather_than_raising(self, line):
        # The downloader prints far more than these four shapes -- one line per
        # ticker, quality notes, constituent counts.  A parser that raised on
        # anything else would break the sync on a harmless log line.
        assert sync.parse_progress(line) is None


# --------------------------------------------------------------------------- #
# archive_status
# --------------------------------------------------------------------------- #
def _write_panel(root, sessions, bars=390):
    """Create a minimal on-disk archive: ``sessions`` = list of YYYY-MM-DD strings."""
    import pandas as pd

    os.makedirs(root, exist_ok=True)
    rows = []
    idx = pd.date_range("2026-09-01 13:30", periods=bars, freq="1min", tz="UTC")
    for day in sessions:
        part = os.path.join(root, "ticker=AAA", "date={}".format(day))
        os.makedirs(part, exist_ok=True)
        pd.DataFrame(
            {
                "timestamp": idx,
                "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                "session": day,
                "ticker": "AAA",
            }
        ).to_parquet(os.path.join(part, "bars.parquet"))
        rows.append(
            {
                "ticker": "AAA", "session": day, "bars": bars,
                "fingerprint": "x", "observed_fingerprint": "x",
                "first_bar": str(idx[0]), "last_bar": str(idx[-1]), "n_revisions": 0,
            }
        )
    pd.DataFrame(rows).to_csv(os.path.join(root, "manifest.csv"), index=False)


def _write_cohort(root, per_ticker, bars=390):
    """Create an archive holding ``{ticker: [session, ...]}``.

    Each ticker gets its own ``ticker=`` directory, and a session in the mapping
    becomes one ``date=`` partition holding ``bars`` rows.
    """
    import pandas as pd

    os.makedirs(root, exist_ok=True)
    rows = []
    idx = pd.date_range("2026-09-01 13:30", periods=bars, freq="1min", tz="UTC")
    for sym, days in per_ticker.items():
        for day in days:
            part = os.path.join(root, "ticker={}".format(sym), "date={}".format(day))
            os.makedirs(part, exist_ok=True)
            pd.DataFrame(
                {
                    "timestamp": idx,
                    "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                    "session": day,
                    "ticker": sym,
                }
            ).to_parquet(os.path.join(part, "bars.parquet"))
            rows.append(
                {
                    "ticker": sym, "session": day, "bars": bars,
                    "fingerprint": "x", "observed_fingerprint": "x",
                    "first_bar": str(idx[0]), "last_bar": str(idx[-1]), "n_revisions": 0,
                }
            )
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(root, "manifest.csv"), index=False)
    return root


def _write_bars(root, per_ticker_last):
    """Create an intraday archive whose newest bar per ticker is given.

    ``per_ticker_last`` maps a symbol to the UTC timestamp its newest
    partition ends at; the partition holds that bar plus the one before
    it, under the Eastern session of the last bar.  This is the fixture
    ``needs_sync``'s timestamp comparisons need: ``_write_cohort`` stamps
    every partition with the same September index, which cannot express
    "synced at 09:35 today".
    """
    import pandas as pd

    from timeseries.store import session_et

    os.makedirs(root, exist_ok=True)
    rows = []
    for sym, last in per_ticker_last.items():
        last = pd.Timestamp(last)
        idx = pd.DatetimeIndex([last - pd.Timedelta(minutes=1), last])
        day = str(session_et(idx[-1:])[0].date())
        part = os.path.join(root, "ticker={}".format(sym), "date={}".format(day))
        os.makedirs(part, exist_ok=True)
        pd.DataFrame(
            {
                "timestamp": idx,
                "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                "session": day,
                "ticker": sym,
            }
        ).to_parquet(os.path.join(part, "bars.parquet"))
        rows.append(
            {
                "ticker": sym, "session": day, "bars": len(idx),
                "fingerprint": "x", "observed_fingerprint": "x",
                "first_bar": str(idx[0]), "last_bar": str(idx[-1]), "n_revisions": 0,
            }
        )
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(root, "manifest.csv"), index=False)
    return root


class TestArchiveStatus:
    def test_a_missing_archive_reports_never_synced_rather_than_raising(self, tmp_path):
        # The sidebar renders on first load, long before any sync has run.  Raising
        # here would take down the whole page instead of showing an empty state.
        st = sync.archive_status(str(tmp_path / "nope"))
        assert st["exists"] is False
        assert st["never_synced"] is True
        assert st["stale"] is True
        assert st["bars"] == 0

    def test_an_archive_synced_today_is_not_stale(self, tmp_path):
        root = str(tmp_path / "panel")
        today = datetime.now(tz=EASTERN).date()
        _write_panel(root, [today.isoformat()])
        st = sync.archive_status(root, today=datetime.combine(today, datetime.min.time(), tzinfo=EASTERN))
        assert st["never_synced"] is False
        assert st["stale"] is False

    def test_an_archive_behind_the_staleness_threshold_is_flagged(self, tmp_path):
        root = str(tmp_path / "panel")
        now = datetime(2026, 10, 2, 12, 0, tzinfo=EASTERN)
        old = (now.date() - timedelta(days=sync.STALE_AFTER_DAYS + 1)).isoformat()
        _write_panel(root, [old])
        st = sync.archive_status(root, today=now)
        assert st["stale"] is True
        assert st["age_days"] > sync.STALE_AFTER_DAYS

    def test_age_is_measured_from_the_newest_session_not_the_oldest(self, tmp_path):
        # A month-old archive that was synced *today* is current.  Measuring from
        # the oldest session would report it as stale and train the user to ignore
        # the warning, which is worse than having no warning at all.
        root = str(tmp_path / "panel")
        now = datetime(2026, 10, 2, 12, 0, tzinfo=EASTERN)
        _write_panel(root, ["2026-09-03", now.date().isoformat()])
        st = sync.archive_status(root, today=now)
        assert st["oldest"].date() == datetime(2026, 9, 3).date()
        assert st["newest"].date() == datetime(2026, 10, 2).date()
        assert st["age_days"] == 0
        assert st["stale"] is False


class TestArchiveStatusCohort:
    """The cohort frontier: the date *most* tickers have reached.

    The bug these cover is not hypothetical.  The archive holds three instruments
    that trade 24/7 (``BTC-USD``, ``HO=F``, ``NG=F``) alongside the equity
    cohort, so the *union* of sessions is always ahead of the cohort -- and the
    old status reported the union's maximum, which said "up to date" while 500 of
    503 equity tickers were nine sessions behind.
    """

    def test_the_frontier_is_the_mode_of_the_newest_sessions_not_the_maximum(self, tmp_path):
        # 10 tickers reached Friday; one 24/7 instrument reached Sunday.
        root = str(tmp_path / "panel")
        cohort = {sym: ["2026-10-02", "2026-10-09"] for sym in
                  ["A{}".format(i) for i in range(10)]}
        cohort["BTC-USD"] = ["2026-10-02", "2026-10-09", "2026-10-11"]
        _write_cohort(root, cohort)
        st = sync.archive_status(root, today=datetime(2026, 10, 12, 12, 0, tzinfo=EASTERN))
        assert st["frontier"].date() == datetime(2026, 10, 9).date()
        assert st["newest"].date() == datetime(2026, 10, 11).date()
        assert st["at_frontier"] == 10
        assert st["ahead_frontier"] == 1
        assert st["behind_frontier"] == 0

    def test_a_ticker_behind_the_frontier_is_named_and_counted(self, tmp_path):
        root = str(tmp_path / "panel")
        cohort = {sym: ["2026-10-02", "2026-10-09"] for sym in
                  ["A{}".format(i) for i in range(5)]}
        cohort["LAGGARD"] = ["2026-10-02"]
        _write_cohort(root, cohort)
        st = sync.archive_status(root, today=datetime(2026, 10, 12, 12, 0, tzinfo=EASTERN))
        assert st["behind_frontier"] == 1
        assert st["lagging_tickers"] == ["LAGGARD"]
        assert st["at_frontier"] == 5

    def test_the_archive_is_stale_even_though_some_ticker_is_current(self, tmp_path):
        # The exact failure the old code had: a 24/7 ticker's recent session
        # made the union fresh, so the sidebar said "up to date" while the
        # cohort was seven sessions behind.  The cohort's age decides staleness.
        root = str(tmp_path / "panel")
        cohort = {sym: ["2026-10-01"] for sym in ["A{}".format(i) for i in range(10)]}
        cohort["BTC-USD"] = ["2026-10-01", "2026-10-02", "2026-10-11"]
        _write_cohort(root, cohort)
        st = sync.archive_status(root, today=datetime(2026, 10, 12, 12, 0, tzinfo=EASTERN))
        assert st["stale"] is True
        assert st["age_sessions"] == 7
        assert st["newest"].date() == datetime(2026, 10, 11).date()
        assert st["frontier"].date() == datetime(2026, 10, 1).date()

    def test_age_is_counted_in_trading_sessions_not_calendar_days(self, tmp_path):
        # Friday -> Monday is three calendar days but one trading session.  A
        # calendar-day count made a perfectly current Friday archive look three
        # days stale on Monday morning, which teaches people to ignore warnings.
        root = str(tmp_path / "panel")
        _write_cohort(root, {"A": ["2026-10-09"]})   # a Friday
        st = sync.archive_status(root, today=datetime(2026, 10, 12, 12, 0, tzinfo=EASTERN))
        assert st["age_days"] == 3
        assert st["age_sessions"] == 1
        assert st["stale"] is False

    def test_a_weekend_gap_does_not_make_a_current_archive_look_stale(self, tmp_path):
        root = str(tmp_path / "panel")
        _write_cohort(root, {"A": ["2026-10-09"]})
        st = sync.archive_status(root, today=datetime(2026, 10, 12, 9, 0, tzinfo=EASTERN))
        assert st["age_sessions"] == 1
        assert st["stale"] is False

    def test_the_missing_sessions_are_the_weekdays_the_cohort_has_not_reached(self, tmp_path):
        # The cohort is at Friday 2026-10-09; a 24/7 instrument has reached
        # Monday 2026-10-12 and Tuesday 2026-10-13.  Those two weekdays are what
        # the cohort is missing, and the weekend in between is not -- the equity
        # cohort does not trade on a weekend, and reporting "missing Saturday"
        # is the kind of false alarm that makes people stop reading the warning.
        root = str(tmp_path / "panel")
        cohort = {sym: ["2026-10-09"] for sym in ["A{}".format(i) for i in range(5)]}
        cohort["BTC-USD"] = ["2026-10-09", "2026-10-10", "2026-10-11", "2026-10-12", "2026-10-13"]
        _write_cohort(root, cohort)
        st = sync.archive_status(root, today=datetime(2026, 10, 14, 12, 0, tzinfo=EASTERN))
        assert st["missing_sessions"] == ["2026-10-12", "2026-10-13"]

    def test_a_single_ticker_archive_has_its_own_frontier(self, tmp_path):
        root = str(tmp_path / "panel")
        _write_cohort(root, {"A": ["2026-10-01", "2026-10-02"]})
        st = sync.archive_status(root, today=datetime(2026, 10, 5, 12, 0, tzinfo=EASTERN))
        assert st["frontier"].date() == datetime(2026, 10, 2).date()
        assert st["at_frontier"] == 1
        assert st["behind_frontier"] == 0

    def test_a_non_constituent_extra_counts_towards_the_frontier(self, tmp_path):
        # Extras are cohort members: a stale BTC-USD is *behind*, named as
        # such, rather than invisible because no constituent list names it.
        root = str(tmp_path / "panel")
        cohort = {sym: ["2026-10-02", "2026-10-09"] for sym in
                  ["A{}".format(i) for i in range(5)]}
        cohort["BTC-USD"] = ["2026-10-02"]
        _write_cohort(root, cohort)
        st = sync.archive_status(root, today=datetime(2026, 10, 12, 12, 0, tzinfo=EASTERN))
        assert st["cohort"] == 6
        assert st["behind_frontier"] == 1
        assert st["lagging_tickers"] == ["BTC-USD"]

    def test_a_registered_symbol_with_no_bars_is_behind_not_absent(self, tmp_path):
        # In the registry, nothing readable on disk: still the sync's
        # responsibility, so it counts as behind instead of vanishing from
        # the denominator and flattering the coverage number.
        root = str(tmp_path / "panel")
        cohort = {sym: ["2026-10-02", "2026-10-09"] for sym in
                  ["A{}".format(i) for i in range(5)]}
        _write_cohort(root, cohort)
        from timeseries.store import register_symbols
        register_symbols(root, ["GHOST"])
        st = sync.archive_status(root, today=datetime(2026, 10, 12, 12, 0, tzinfo=EASTERN))
        assert st["cohort"] == 6
        assert st["behind_frontier"] == 1
        assert st["lagging_tickers"] == ["GHOST"]

    def test_duplicate_class_share_spellings_are_one_cohort_member(self, tmp_path):
        # ``BRK-B`` current, its ``BRK.B`` duplicate stale: one instrument,
        # current -- not one at the frontier and one permanently behind.
        root = str(tmp_path / "panel")
        cohort = {sym: ["2026-10-02", "2026-10-09"] for sym in
                  ["A{}".format(i) for i in range(5)]}
        cohort["BRK-B"] = ["2026-10-02", "2026-10-09"]
        cohort["BRK.B"] = ["2026-10-02"]
        _write_cohort(root, cohort)
        st = sync.archive_status(root, today=datetime(2026, 10, 12, 12, 0, tzinfo=EASTERN))
        assert st["cohort"] == 6
        assert st["behind_frontier"] == 0
        assert st["lagging_tickers"] == []


class TestLatestAvailableBar:
    """``latest_available_bar``: the newest bar Yahoo could serve right now.

    The freshness target ``needs_sync`` compares against.  Intraday it is
    the last completed minute (or the final bar after the close); daily it
    is today's open-stamped bar once the session has opened.  Weekends and
    pre-open mornings belong to the previous weekday.
    """

    def test_mid_session_intraday_is_the_last_completed_minute(self):
        # Friday 10:00:30 ET -> the 09:59 bar is the last completed minute.
        got = sync.latest_available_bar(
            timeframe="1m", now=datetime(2026, 10, 9, 10, 0, 30, tzinfo=EASTERN))
        assert str(got) == "2026-10-09 13:59:00+00:00"

    def test_after_the_close_intraday_is_the_final_bar(self):
        got = sync.latest_available_bar(
            timeframe="1m", now=datetime(2026, 10, 9, 16, 30, tzinfo=EASTERN))
        assert str(got) == "2026-10-09 19:59:00+00:00"   # 15:59 ET

    def test_before_the_open_is_the_previous_weekdays_final_bar(self):
        got = sync.latest_available_bar(
            timeframe="1m", now=datetime(2026, 10, 12, 8, 0, tzinfo=EASTERN))
        assert str(got) == "2026-10-09 19:59:00+00:00"   # Friday 15:59 ET

    def test_on_a_weekend_is_the_previous_weekdays_bar(self):
        got = sync.latest_available_bar(
            timeframe="1m", now=datetime(2026, 10, 10, 12, 0, tzinfo=EASTERN))
        assert str(got) == "2026-10-09 19:59:00+00:00"

    def test_daily_mid_session_is_todays_bar(self):
        # Yahoo publishes today's daily bar during the session, stamped at
        # the 09:30 open -- so mid-session the target is today, not yesterday.
        got = sync.latest_available_bar(
            timeframe="1d", now=datetime(2026, 10, 12, 10, 0, tzinfo=EASTERN))
        assert str(got) == "2026-10-12 13:30:00+00:00"

    def test_daily_before_the_open_is_the_previous_weekdays_bar(self):
        got = sync.latest_available_bar(
            timeframe="1d", now=datetime(2026, 10, 12, 8, 0, tzinfo=EASTERN))
        assert str(got) == "2026-10-09 13:30:00+00:00"


class TestNeedsSync:
    """``needs_sync``: is the archive behind the latest available bar?

    It compares **bar timestamps**, not session dates: the cohort frontier
    (mode of per-ticker newest bars) against ``latest_available_bar``.  A
    date check called an archive synced at 09:35 "current" all day, so a
    15:00 scan scored a tape five hours stale -- the failure these cover.
    """

    def test_a_missing_archive_needs_sync(self, tmp_path):
        assert sync.needs_sync(str(tmp_path / "nope")) is True

    def test_an_empty_archive_needs_sync(self, tmp_path):
        root = str(tmp_path / "panel")
        os.makedirs(root)
        assert sync.needs_sync(root) is True

    def test_an_archive_at_the_latest_bar_does_not_need_sync(self, tmp_path):
        # Friday after the close, newest bar = Friday's final bar (15:59 ET).
        root = str(tmp_path / "panel")
        _write_bars(root, {"A": "2026-10-09 19:59:00+00:00"})
        assert sync.needs_sync(
            root, timeframe="1m",
            now=datetime(2026, 10, 9, 16, 30, tzinfo=EASTERN)) is False

    def test_a_partial_today_needs_sync_intraday(self, tmp_path):
        # Synced at 09:35 ET today (13:35 UTC), checked at 15:00 ET: the
        # session *date* is current, the tape is five hours stale.  This is
        # the case a date check cannot see.
        root = str(tmp_path / "panel")
        _write_bars(root, {"A": "2026-10-09 13:35:00+00:00"})
        assert sync.needs_sync(
            root, timeframe="1m",
            now=datetime(2026, 10, 9, 15, 0, tzinfo=EASTERN)) is True

    def test_a_tape_ending_yesterday_needs_sync_intraday(self, tmp_path):
        root = str(tmp_path / "panel")
        _write_bars(root, {"A": "2026-10-08 19:59:00+00:00"})   # Thursday close
        assert sync.needs_sync(
            root, timeframe="1m",
            now=datetime(2026, 10, 9, 10, 0, tzinfo=EASTERN)) is True

    def test_a_daily_tape_without_today_needs_sync_mid_session(self, tmp_path):
        # Daily bars are stamped at the open, so a tape ending yesterday is
        # one bar behind by 10:00 today -- Yahoo already serves today's bar.
        root = str(tmp_path / "panel")
        _write_bars(root, {"A": "2026-10-09 13:30:00+00:00"})   # Friday open
        assert sync.needs_sync(
            root, timeframe="1d",
            now=datetime(2026, 10, 12, 10, 0, tzinfo=EASTERN)) is True

    def test_a_daily_tape_at_today_does_not_need_sync(self, tmp_path):
        root = str(tmp_path / "panel")
        _write_bars(root, {"A": "2026-10-12 13:30:00+00:00"})   # Monday open
        assert sync.needs_sync(
            root, timeframe="1d",
            now=datetime(2026, 10, 12, 10, 0, tzinfo=EASTERN)) is False

    def test_the_frontier_is_the_mode_not_the_maximum(self, tmp_path):
        # Ten tickers at Thursday's close, one 24/7 instrument at Friday's:
        # the union maximum is current, the cohort is a session behind, and
        # it is the cohort that decides -- the same trap archive_status
        # documents.  (Checked Friday mid-session, when the latest bar is
        # Friday's, so the cohort genuinely lags it.)
        root = str(tmp_path / "panel")
        per_ticker = {"A{}".format(i): "2026-10-08 19:59:00+00:00"
                      for i in range(10)}
        per_ticker["BTC-USD"] = "2026-10-09 19:59:00+00:00"
        _write_bars(root, per_ticker)
        assert sync.needs_sync(
            root, timeframe="1m",
            now=datetime(2026, 10, 9, 15, 0, tzinfo=EASTERN)) is True
        # ...and on Thursday after the close the cohort is at the latest bar.
        assert sync.needs_sync(
            root, timeframe="1m",
            now=datetime(2026, 10, 8, 16, 30, tzinfo=EASTERN)) is False


class TestArchiveIntegrity:
    """A partition that cannot be read must be *reportable*.

    A Parquet file whose bytes were altered still has a valid footer: the footer
    records *where* the data pages are, not *what* they contain.  So a file that
    has lost a byte anywhere in its data region parses cleanly and only fails
    when the pages are decoded -- which every reader in this project caught and
    moved on from, silently.  That is how 442 of 504 daily archives became
    unreadable while the archive reported itself as holding 191,181 rows instead
    of 4,164,637, with no error anywhere.
    """

    def test_a_corrupt_partition_is_reported_rather_than_counted_as_absent(self, tmp_path):
        root = str(tmp_path / "panel")
        _write_cohort(root, {"AAA": ["2026-10-01"], "BBB": ["2026-10-01"]})
        # Truncate one partition so its data pages are gone.
        victim = os.path.join(root, "ticker=BBB", "date=2026-10-01", "bars.parquet")
        with open(victim, "r+b") as fh:
            fh.truncate(64)
        rep = sync.archive_integrity(root)
        assert rep["n_partitions"] == 2
        assert rep["n_unreadable"] == 1
        assert rep["unreadable_tickers"] == ["BBB"]
        assert rep["ok"] is False

    def test_a_healthy_archive_reports_no_unreadable_partitions(self, tmp_path):
        root = str(tmp_path / "panel")
        _write_cohort(root, {"AAA": ["2026-10-01"], "BBB": ["2026-10-01"]})
        rep = sync.archive_integrity(root)
        assert rep["n_unreadable"] == 0
        assert rep["ok"] is True

    def test_an_unreadable_partition_is_logged_not_silent(self, tmp_path, caplog):
        # archive_integrity already *reports* the bad partition in its result;
        # the log line is what makes a recurring corruption diagnosable from
        # the server log alone, without anyone running the check by hand.
        import logging

        root = str(tmp_path / "panel")
        _write_cohort(root, {"AAA": ["2026-10-01"], "BBB": ["2026-10-01"]})
        victim = os.path.join(root, "ticker=BBB", "date=2026-10-01", "bars.parquet")
        with open(victim, "r+b") as fh:
            fh.truncate(64)
        with caplog.at_level(logging.WARNING, logger="timeseries.sync"):
            rep = sync.archive_integrity(root)
        assert rep["n_unreadable"] == 1
        assert any("unreadable partition" in r.message and "BBB" in r.message
                   for r in caplog.records), (
            "the unreadable partition was not logged: %r"
            % [r.message for r in caplog.records]
        )

    def test_the_reader_reports_the_corrupt_partition_instead_of_dropping_it_silently(self, tmp_path):
        # The reader still *skips* an unreadable partition -- one bad file must
        # not stop the other 500 from being served.  But the skip is now
        # reportable, so the loss cannot be invisible.
        from timeseries.store import PanelStore

        root = str(tmp_path / "panel")
        _write_cohort(root, {"AAA": ["2026-10-01"], "BBB": ["2026-10-01"]})
        victim = os.path.join(root, "ticker=BBB", "date=2026-10-01", "bars.parquet")
        with open(victim, "r+b") as fh:
            fh.truncate(64)

        seen = []
        df = PanelStore(root).load(on_unreadable=lambda sym, day, path: seen.append((sym, day)))
        assert len(seen) == 1
        assert seen[0][0] == "BBB"
        # The healthy ticker's rows are still served.
        assert set(df["ticker"]) == {"AAA"}

    def test_a_reader_without_the_callback_still_works(self, tmp_path):
        # The default is to stay quiet, so existing callers are unaffected.
        from timeseries.store import PanelStore

        root = str(tmp_path / "panel")
        _write_cohort(root, {"AAA": ["2026-10-01"], "BBB": ["2026-10-01"]})
        victim = os.path.join(root, "ticker=BBB", "date=2026-10-01", "bars.parquet")
        with open(victim, "r+b") as fh:
            fh.truncate(64)
        df = PanelStore(root).load()
        assert set(df["ticker"]) == {"AAA"}

    def test_a_skipped_partition_is_logged_not_silent(self, tmp_path, caplog):
        # The skip itself is correct (one bad file must not stop the other 500),
        # but it used to be invisible: corruption presented as absence.  The
        # store now logs the path with its traceback, so a recurring skip is
        # diagnosable from the server log alone.
        import logging

        from timeseries.store import PanelStore

        root = str(tmp_path / "panel")
        _write_cohort(root, {"AAA": ["2026-10-01"], "BBB": ["2026-10-01"]})
        victim = os.path.join(root, "ticker=BBB", "date=2026-10-01", "bars.parquet")
        with open(victim, "r+b") as fh:
            fh.truncate(64)
        with caplog.at_level(logging.WARNING, logger="timeseries.store"):
            df = PanelStore(root).load()
        assert set(df["ticker"]) == {"AAA"}
        assert any("unreadable partition skipped" in r.message
                   and "BBB" in r.message for r in caplog.records), (
            "the skipped partition was not logged: %r" % [r.message for r in caplog.records]
        )


class TestSessionMap:
    def test_the_map_is_per_ticker_not_a_union(self, tmp_path):
        from timeseries.store import PanelStore

        root = str(tmp_path / "panel")
        _write_cohort(root, {"AAA": ["2026-10-01", "2026-10-02"],
                             "BBB": ["2026-10-01"]})
        m = PanelStore(root).session_map()
        assert m == {"AAA": ["2026-10-01", "2026-10-02"], "BBB": ["2026-10-01"]}

    def test_the_union_still_answers_the_union_question(self, tmp_path):
        from timeseries.store import PanelStore

        root = str(tmp_path / "panel")
        _write_cohort(root, {"AAA": ["2026-10-01", "2026-10-02"],
                             "BBB": ["2026-10-01"]})
        assert PanelStore(root).sessions() == ["2026-10-01", "2026-10-02"]


# --------------------------------------------------------------------------- #
# SyncResult.summary
# --------------------------------------------------------------------------- #
class TestSummary:
    def test_a_run_that_stored_nothing_does_not_say_zero_bars(self):
        # "0 new bars" reads like a failure.  The common case -- pressing the button
        # twice in a day -- must read as confirmation, not failure.
        res = sync.SyncResult(ok=True, bars_written=0)
        assert "up to date" in res.summary()

    def test_a_successful_run_reports_bars_and_sessions(self):
        res = sync.SyncResult(ok=True, bars_written=920611, sessions_written=2515, elapsed_s=108.2)
        s = res.summary()
        assert "920,611" in s and "2,515" in s

    def test_an_intraday_run_that_only_extended_sessions_does_not_say_zero_sessions(self):
        # Re-syncing while today is still trading extends today's sessions
        # instead of writing new ones, so sessions_written is 0 while bars
        # plainly landed -- "32,131 new bars across 0 sessions" was the bug.
        res = sync.SyncResult(ok=True, bars_written=32131, sessions_written=0,
                              sessions_extended=503, elapsed_s=195)
        s = res.summary()
        assert "32,131" in s and "503" in s and "0 sessions" not in s

    def test_a_failed_run_leads_with_the_error(self):
        res = sync.SyncResult(ok=False, error="timed out after 900s")
        assert res.summary() == "timed out after 900s"


# --------------------------------------------------------------------------- #
# run_sync, against a fake downloader
# --------------------------------------------------------------------------- #
@pytest.fixture()
def fake_downloader(tmp_path, monkeypatch):
    """A stub ``python`` that prints canned downloader output.

    Patched in *as the downloader itself* rather than mocking ``subprocess``, so the
    real argument construction, the real pipe and the real parsing are all still
    exercised -- only the network call is replaced.
    """
    stub = tmp_path / "fake_downloader.py"
    stub.write_text(
        textwrap.dedent(
            """
            import sys
            sys.stdout.write("Incremental: 2 of 22 session(s) missing.\\n")
            sys.stdout.write("Fetching 2026-09-03..2026-09-10 (2 session(s))\\n")
            sys.stdout.write("  batch 1/2: 25/25 symbols, 46,520 bars\\n")
            sys.stdout.write("  batch 2/2: 25/25 symbols, 45,851 bars\\n")
            sys.stdout.write("=============================================\\n")
            sys.stdout.write("Done in 7.5s\\n")
            sys.stdout.write("  sessions written  503\\n")
            sys.stdout.write("  sessions extended 7   (still accumulating; bars merged)\\n")
            sys.stdout.write("  sessions revised  1\\n")
            sys.stdout.write("  sessions rejected 2\\n")
            sys.stdout.write("  bars written      92,371\\n")
            """
        )
    )
    monkeypatch.setattr(sync, "stock_script_path", lambda: str(stub))
    return str(stub)


@pytest.fixture()
def fake_daily_downloader(tmp_path, monkeypatch):
    """A stub downloader for the **daily** branch, which uses a different path.

    Separate from :func:`fake_downloader` because ``run_sync`` resolves the script
    by timeframe: patching only ``stock_script_path`` leaves the daily branch looking
    for the real ``scripts/download_daily.py``, which would then hit the network.
    """
    stub = tmp_path / "fake_daily.py"
    stub.write_text(
        textwrap.dedent(
            """
            import sys
            sys.stdout.write("incremental: 3 session(s) held\\n")
            sys.stdout.write("  batch 1/1: 50/50 symbols\\n")
            sys.stdout.write("Done in 4.0s\\n")
            sys.stdout.write("sessions written=503 extended=0 unchanged=0 revised=1 rejected=2 bars=1000\\n")
            """
        )
    )
    monkeypatch.setattr(sync, "daily_script_path", lambda: str(stub))
    return str(stub)


@pytest.fixture()
def argv():
    """Record the argv the downloader is actually handed.

    A fixture rather than a hand-rolled try/finally in each test, because the
    monkeypatch has to be installed *around* the ``run_sync`` call and several tests
    here also need the downloader patched -- doing that by hand in six places is how
    one of them ends up leaking a patched ``Popen`` into another test.
    """
    seen = {}
    real = subprocess.Popen

    def spy(cmd, *a, **kw):
        seen["cmd"] = list(cmd)
        return real(cmd, *a, **kw)

    sync.subprocess.Popen = spy
    try:
        yield seen
    finally:
        sync.subprocess.Popen = real


def flag(argv_seen, name):
    """The value passed to ``name`` in the recorded argv, or ``None`` if absent."""
    if name not in argv_seen["cmd"]:
        return None
    return argv_seen["cmd"][argv_seen["cmd"].index(name) + 1]


# --------------------------------------------------------------------------- #
# The daily window: a first build must not be clipped to the lookback
# --------------------------------------------------------------------------- #
class TestDailyWindowWidths:
    """``run_sync`` decides how wide a daily fetch to ask for.

    The defect these guard was invisible in the one case that was already tested:
    on a populated archive a narrow window is *correct*, because ``--incremental``
    drops the held sessions regardless of the span requested.  On an empty archive
    that same 29-day window becomes the entire run, and the archive comes out as
    ~20 sessions per ticker -- a shape indistinguishable from a short listing, and
    one nothing on the page reported.
    """

    def test_a_first_build_asks_for_full_history(self, fake_daily_downloader, tmp_path, argv):
        res = sync.run_sync(str(tmp_path / "never_built"), python_exe=sys.executable,
                            timeframe="1d")
        assert res.ok is True
        # No --days and no --start: the downloader then applies its own 17,000-day
        # default, which is the only way to reach the full listing history.
        assert "--days" not in argv["cmd"]
        assert "--start" not in argv["cmd"]
        assert "--incremental" in argv["cmd"]

    def test_a_populated_archive_keeps_the_narrow_lookback(self, fake_daily_downloader,
                                                           tmp_path, argv):
        # The cheap path has to stay cheap: a kept-up-to-date archive should not
        # re-request full listing history on every daily press.
        root = tmp_path / "built"
        (root / "ticker=AAPL").mkdir(parents=True)
        sync.run_sync(str(root), python_exe=sys.executable, timeframe="1d")
        assert flag(argv, "--days") == str(sync.DEFAULT_LOOKBACK_DAYS)

    def test_an_empty_archive_is_told_to_build_in_full(self, tmp_path):
        root = tmp_path / "empty"
        root.mkdir()  # exists, but holds no ticker= partition: never synced
        assert sync._daily_archive_is_empty(str(root)) is True

    def test_a_populated_archive_is_not_empty(self, tmp_path):
        root = tmp_path / "built"
        (root / "ticker=AAPL").mkdir(parents=True)
        assert sync._daily_archive_is_empty(str(root)) is False

    def test_a_missing_root_is_treated_as_empty_rather_than_raising(self, tmp_path):
        # The sidebar renders before the first sync, so this path runs against a root
        # that does not exist yet.  It must not raise, and "empty" is the safe answer
        # because the wide window can only over-fetch, never under-fetch.
        assert sync._daily_archive_is_empty(str(tmp_path / "absent")) is True

    def test_the_minute_branch_is_untouched_by_the_daily_rule(self, fake_downloader, argv):
        # The whole point of the branch is that the two archives get different
        # arguments; a change that leaked across would put daily bars in the minute
        # archive or the reverse, and both look fine on disk.
        sync.run_sync("unused-root", python_exe=sys.executable, timeframe="1m")
        assert flag(argv, "--start") is not None
        assert "--days" not in argv["cmd"]

    def test_the_default_resolution_still_takes_the_minute_branch(self, fake_downloader, argv):
        # Guards against the branch being inverted: nothing about the daily rule may
        # change what an unqualified call does.
        sync.run_sync("unused-root", python_exe=sys.executable)
        assert "--start" in argv["cmd"]
        assert "--days" not in argv["cmd"]


class TestRunSync:
    def test_counters_are_read_out_of_the_downloader_output(self, fake_downloader):
        res = sync.run_sync("unused-root", python_exe=sys.executable)
        assert res.ok is True
        assert res.bars_written == 92371
        assert res.sessions_written == 503
        assert res.sessions_extended == 7
        assert res.sessions_revised == 1
        assert res.sessions_rejected == 2
        assert res.elapsed_s == pytest.approx(7.5)
        assert res.batches_done == 2 and res.batches_total == 2

    def test_daily_counters_are_read_out_of_the_one_line_summary(
            self, fake_daily_downloader):
        # The daily downloader's summary is one ``key=value`` line, not the
        # minute downloader's padded block.  Unparsed, every counter stayed
        # zero and a 9,702-bar catch-up reported "already up to date".
        res = sync.run_sync("unused-root", python_exe=sys.executable,
                            timeframe="1d")
        assert res.ok is True
        assert res.bars_written == 1000
        assert res.sessions_written == 503
        assert res.sessions_extended == 0
        assert res.sessions_revised == 1
        assert res.sessions_rejected == 2

    def test_incremental_is_always_passed_so_the_button_is_idempotent(self, fake_downloader, tmp_path):
        # This is what makes the button safe as an unconditional daily step: without
        # --incremental the script would re-download every session already stored.
        seen = {}

        real_popen = subprocess.Popen

        def spy(cmd, *a, **kw):
            seen["cmd"] = cmd
            return real_popen(cmd, *a, **kw)

        sync.subprocess.Popen = spy
        try:
            sync.run_sync("unused-root", python_exe=sys.executable)
        finally:
            sync.subprocess.Popen = real_popen
        assert "--incremental" in seen["cmd"]

    def test_a_lookback_window_wider_than_one_day_is_requested(self, fake_downloader):
        # One day of lookback would fetch only yesterday, so a run missed for a week
        # would silently stay a week behind forever.
        seen = {}
        real_popen = subprocess.Popen

        def spy(cmd, *a, **kw):
            seen["cmd"] = cmd
            return real_popen(cmd, *a, **kw)

        sync.subprocess.Popen = spy
        try:
            sync.run_sync("unused-root", python_exe=sys.executable)
        finally:
            sync.subprocess.Popen = real_popen
        start = seen["cmd"][seen["cmd"].index("--start") + 1]
        requested = datetime.strptime(start, "%Y-%m-%d").date()
        expected = datetime.now(tz=EASTERN).date() - timedelta(days=sync.DEFAULT_LOOKBACK_DAYS)
        assert requested == expected

    def test_a_consistent_manifest_is_not_rebuilt_after_a_sync(
            self, fake_downloader, tmp_path, monkeypatch):
        # The downloader flushes its batched manifest on exit and verifies it
        # before returning, so a successful run leaves a consistent index.
        # Rebuilding it anyway re-reads every partition to recompute
        # fingerprints the flush just wrote -- measured at 134s of a 160s
        # two-ticker sync on the daily archive, which is why a Scan-triggered
        # update looked like it had done nothing: the bars landed in the
        # first ~20s and the tab then sat silent through the rebuild.
        root = tmp_path / "panel"
        _write_panel(str(root), ["2026-10-01"])
        rebuilt = []
        monkeypatch.setattr(
            sync.PanelStore, "rebuild_manifest",
            lambda self: rebuilt.append(self.root) or {"rebuilt": 0, "dropped": []})
        res = sync.run_sync(str(root), python_exe=sys.executable)
        assert res.ok is True
        assert rebuilt == [], "a consistent manifest must not be rebuilt"

    def test_a_drifted_manifest_is_rebuilt_after_a_sync(
            self, fake_downloader, tmp_path, monkeypatch):
        # The repair still happens when it is needed: an interrupted earlier
        # run can leave partitions the manifest does not index, and a
        # button-driven sync must not leave that drift behind.
        root = tmp_path / "panel"
        _write_panel(str(root), ["2026-10-01"])
        # A partition on disk with no manifest row: drift by construction.
        extra = root / "ticker=ZZZ" / "date=2026-10-02"
        extra.mkdir(parents=True)
        import pandas as pd
        idx = pd.date_range("2026-09-01 13:30", periods=390, freq="1min", tz="UTC")
        pd.DataFrame({
            "timestamp": idx, "open": 1.0, "high": 1.0, "low": 1.0,
            "close": 1.0, "session": "2026-10-02", "ticker": "ZZZ",
        }).to_parquet(extra / "bars.parquet")
        rebuilt = []
        monkeypatch.setattr(
            sync.PanelStore, "rebuild_manifest",
            lambda self: rebuilt.append(self.root) or {"rebuilt": 0, "dropped": []})
        res = sync.run_sync(str(root), python_exe=sys.executable)
        assert res.ok is True
        assert rebuilt == [str(root)], "a drifted manifest must be rebuilt"

    def test_a_nonzero_exit_is_reported_as_a_failure(self, tmp_path, monkeypatch):
        stub = tmp_path / "boom.py"
        stub.write_text("import sys; sys.stdout.write('boom\\n'); sys.exit(3)")
        monkeypatch.setattr(sync, "stock_script_path", lambda: str(stub))
        res = sync.run_sync("unused-root", python_exe=sys.executable)
        assert res.ok is False
        assert res.returncode == 3
        assert "3" in res.error

    def test_a_missing_downloader_is_reported_not_raised(self, tmp_path, monkeypatch):
        # The app must survive an incomplete checkout; a traceback would blank the
        # page rather than explain what is missing.
        monkeypatch.setattr(sync, "stock_script_path", lambda: str(tmp_path / "absent.py"))
        res = sync.run_sync("unused-root", python_exe=sys.executable)
        assert res.ok is False
        assert "not found" in res.error

    def test_progress_is_reported_to_the_callback_as_it_arrives(self, fake_downloader):
        seen = []
        sync.run_sync("unused-root", on_progress=lambda d, t, line: seen.append((d, t)), python_exe=sys.executable)
        assert (1, 2) in seen and (2, 2) in seen

    def test_batch_progress_accumulates_across_date_chunks(
            self, tmp_path, monkeypatch):
        # The minute downloader numbers batches per ~7-day date chunk, so a
        # 29-day lookback prints ``batch 1/22 … 22/22`` four times.  Reporting
        # the raw last line sawtoothed the UI bar back to 1/22 at every chunk
        # boundary -- "batch 5 of 22" appearing again and again mid-download.
        # The pump must bank each finished chunk so progress is monotonic.
        stub = tmp_path / "fake_chunked.py"
        lines = []
        for chunk in range(2):
            lines.append(
                "Fetching 2026-11-{:02d}..2026-11-{:02d} (5 session(s))".format(
                    1 + chunk * 7, 5 + chunk * 7))
            for n in (1, 2):
                lines.append(
                    "  batch {}/2: 25/25 symbols, 1,000 bars".format(n))
        lines += ["Done in 3.0s", "  bars written      4,000",
                  "  sessions written  10"]
        stub.write_text(
            "import sys\n" + "".join(
                "sys.stdout.write({!r} + '\\n')\n".format(line) for line in lines))
        monkeypatch.setattr(sync, "stock_script_path", lambda: str(stub))

        seen = []
        res = sync.run_sync(
            "unused-root",
            on_progress=lambda d, t, line: seen.append((d, t)),
            python_exe=sys.executable)
        assert res.ok is True
        assert res.batches_done == 4 and res.batches_total == 4
        batch_seen = [(d, t) for d, t in seen if t]
        assert batch_seen[0] == (1, 2)
        assert batch_seen[-1] == (4, 4)
        dones = [d for d, _t in batch_seen]
        assert dones == sorted(dones), "progress must never go backwards"

    def test_a_failing_callback_does_not_kill_the_sync(self, fake_downloader):
        # The callback renders UI.  An exception in it must not abort a download that
        # is 90 seconds in and has already stored most of its bars.

        def bad(d, t, line):
            raise RuntimeError("boom")

        res = sync.run_sync("unused-root", on_progress=bad, python_exe=sys.executable)
        assert res.ok is True
        assert res.bars_written == 92371

    def test_a_failing_callback_is_logged_not_silent(self, fake_downloader, caplog):
        # The skip itself is correct (a bad UI callback must not kill a sync),
        # but it used to be invisible: a callback raising on every line would
        # present as a frozen progress bar with no diagnostic anywhere.
        import logging

        def bad(d, t, line):
            raise RuntimeError("boom")

        with caplog.at_level(logging.WARNING, logger="timeseries.sync"):
            res = sync.run_sync("unused-root", on_progress=bad,
                                python_exe=sys.executable)
        assert res.ok is True
        assert any("sync progress callback failed" in r.message
                   for r in caplog.records), (
            "the callback failure was not logged: %r"
            % [r.message for r in caplog.records]
        )

    def test_the_pump_thread_inherits_the_callers_script_run_context(
        self, fake_downloader
    ):
        # The callback renders a Streamlit progress bar, and elements enqueue
        # through the *calling* thread's script-run context.  ``run_sync``
        # invokes the callback from its pump thread, which starts with no
        # context at all -- every update raised ``NoSessionContext`` and the
        # bar sat frozen while the sync ran fine underneath.  The pump must
        # be attached to the caller's context before it starts, the same
        # pattern Streamlit's own spinner uses for its timer thread.
        import threading  # noqa: PLC0415 - test-local thread plumbing

        pytest.importorskip("streamlit")
        from streamlit.runtime.scriptrunner_utils.script_run_context import (  # noqa: PLC0415
            SCRIPT_RUN_CONTEXT_ATTR_NAME,
            FragmentThreadState,
            _thread_state,
            get_script_run_ctx,
        )

        sentinel_ctx = object()
        seen_ctx = []

        def probe(d, t, line):
            seen_ctx.append(get_script_run_ctx(suppress_warning=True))

        # Seed the caller (this test thread) the way ScriptRunner does: a
        # context attribute plus an initialized ThreadState.  Both are
        # restored afterwards so no fake context leaks into other tests.
        main = threading.current_thread()
        had_ctx = hasattr(main, SCRIPT_RUN_CONTEXT_ATTR_NAME)
        prev_ctx = getattr(main, SCRIPT_RUN_CONTEXT_ATTR_NAME, None)
        setattr(main, SCRIPT_RUN_CONTEXT_ATTR_NAME, sentinel_ctx)
        token = _thread_state.set(FragmentThreadState(fragment_id="test-frag"))
        try:
            res = sync.run_sync(
                "unused-root", on_progress=probe, python_exe=sys.executable
            )
        finally:
            _thread_state.reset(token)
            if had_ctx:
                setattr(main, SCRIPT_RUN_CONTEXT_ATTR_NAME, prev_ctx)
            else:
                delattr(main, SCRIPT_RUN_CONTEXT_ATTR_NAME)
        assert res.ok is True
        assert seen_ctx, "the callback never ran"
        assert all(ctx is sentinel_ctx for ctx in seen_ctx), (
            "the pump thread ran without the caller's script-run context; "
            "Streamlit element updates from it raise NoSessionContext"
        )

    def test_a_missing_streamlit_does_not_block_the_sync(
        self, fake_downloader, monkeypatch
    ):
        # Streamlit is an optional [app] extra: a core-only install has no
        # ``streamlit.runtime.scriptrunner`` to attach from.  The attach is
        # best-effort progress plumbing, so its absence must degrade to the
        # old behaviour (callback still invoked, sync still completes)
        # rather than failing a download that is already running.
        import sys as _sys  # noqa: PLC0415 - test-local module stubbing

        class _Boom:
            def find_spec(self, name, path=None, target=None):  # noqa: ARG002
                if name.startswith("streamlit"):
                    raise ImportError("no streamlit in a core-only install")
                return None

        monkeypatch.setattr(_sys, "meta_path", [_Boom(), *_sys.meta_path])
        seen = []
        res = sync.run_sync(
            "unused-root",
            on_progress=lambda d, t, line: seen.append((d, t)),
            python_exe=sys.executable,
        )
        assert res.ok is True
        assert (2, 2) in seen

    def test_output_is_truncated_to_the_tail(self, fake_downloader, tmp_path, monkeypatch):
        # A 503-ticker run logs thousands of lines; none of it belongs in a browser.
        stub = tmp_path / "chatty.py"
        stub.write_text("for i in range(5000): print('  TICKER%05d: +1 new' % i)\nprint('bars written 1,000')\n")
        monkeypatch.setattr(sync, "stock_script_path", lambda: str(stub))
        res = sync.run_sync("unused-root", python_exe=sys.executable)
        assert len(res.output.splitlines()) <= 40
        assert res.output.splitlines()[-1] == "bars written 1,000"

class TestSyncButtonIsWired:
    """The sidebar button must actually run the sync it advertises.

    ``render_archive_sync``'s fragment defined a progress callback and stopped:
    the button set ``archive_sync_result_running`` and nothing called
    ``run_sync``, cleared the flag, or stored a result -- so the sidebar sat on
    "Syncing…" forever.  ``run_sync`` itself was well tested; the wiring between
    the button and it was not, which is how the button shipped dead.
    """

    def test_the_fragment_calls_run_sync_and_clears_the_flag(self):
        from apphelpers import app_source

        body = app_source()
        start = body.index("def _sync_block")
        fragment = body[start:start + 4000]
        assert "SYNC.run_sync(" in fragment, (
            "the sync fragment never calls run_sync; the button is decorative"
        )
        assert 'SYNC_RESULT_KEY + "_running"] = False' in fragment, (
            "the running flag is never cleared; the button wedges on 'Syncing…'"
        )
        assert "st.session_state[SYNC_RESULT_KEY] = outcome" in fragment, (
            "the result is never stored for the caption below the button"
        )
        assert "load_panel_search.clear()" in fragment, (
            "a successful sync must invalidate the cached panel search"
        )
