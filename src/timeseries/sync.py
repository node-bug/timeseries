"""Run the archive sync from inside the app.  Implements PLAN.md §B as a daily step.

Why this module exists
----------------------
Yahoo serves 1-minute bars only for roughly the **last 30 days**.  That is a
*fetch* limit, not a *retention* limit: whatever is downloaded is written to
``data/sp500_panel`` and stays there forever.  The consequence is that the archive
is a one-way ratchet -- roughly five sessions are added per trading day, and a
session that is never downloaded while it is still within the window is gone for
good.

That makes "download every day" a real operational requirement rather than a
convenience, and an operational requirement that lives only in a README is one
people stop doing.  This module exists so the requirement can be discharged from
the same place the data is read: one button in the sidebar.

Why a subprocess
----------------
The downloader is :mod:`scripts.download_sp500`, a ``__main__`` module with its own
argument parsing and logging.  Re-implementing that logic here would let the button
and the command line drift apart, which is the one failure mode a "same thing,
two entry points" design actually produces.

So the button *shells out* to the script and streams its output.  Two properties
fall out of that choice:

* the CLI stays the single source of truth for how an archive is grown -- the
  button is a front end to it, never a second implementation of it;
* the work happens in a child process, so a 90-second sync cannot block the
  Streamlit script run, cannot corrupt the parent's import state on a partial
  failure, and cannot leave the UI thread holding a half-written archive.

The trade-off is that progress is reported by parsing the script's stdout, which
is text rather than a structured event stream.  :func:`parse_progress` therefore
takes the conservative view: it reports what it can *prove*, and never guesses.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterator, Optional, Sequence

import pyarrow.parquet as pq

from .store import (
    EASTERN,
    PanelStore,
    _iter_partition_files,
    _session_settled_after,
    cohort_symbols,
    read_manifest,
    session_bounds,
    verify_manifest,
)
from .timeframes import DEFAULT_TIMEFRAME, resolve_timeframe

# The ``except Exception`` guards below deliberately degrade (empty status,
# safe window, bars kept) rather than raise, so one bad archive cannot take
# down the sidebar or a sync.  Each one logs: without that, a corrupt archive
# presents as an empty one and a failed manifest rebuild presents as success.
logger = logging.getLogger(__name__)

__all__ = [
    "SyncResult",
    "archive_integrity",
    "archive_status",
    "daily_script_path",
    "latest_available_bar",
    "needs_sync",
    "parse_progress",
    "run_sync",
    "stock_script_path",
    "DEFAULT_LOOKBACK_DAYS",
    "STALE_AFTER_DAYS",
    "STALE_AFTER_SESSIONS",
]

#: Days back the sync looks for missing sessions.
#:
#: One would be enough to fetch yesterday.  The margin is deliberate: Yahoo's window
#: is 30 days, so a run that was skipped for a few days -- or that failed on a
#: throttled batch -- has to be able to catch up in one invocation.  At ~5 sessions
#: per trading day the extra 29 days cost nothing when there is nothing to fetch,
#: because ``--incremental`` skips every session the archive already holds.
DEFAULT_LOOKBACK_DAYS = 29

#: A session older than this is considered missing rather than merely absent from
#: the manifest, and is what makes "the archive is stale" a computable statement.
#:
#: Two calendar days of slack rather than zero: today is *always* short (the market
#: is still trading, so today has ~150 bars instead of 390), and a session that was
#: downloaded before the close stays short forever unless it is re-fetched.  Waiting
#: a day before calling anything stale avoids flagging a healthy archive as overdue
#: every morning.
STALE_AFTER_DAYS = 2

#: The same threshold, counted in **trading sessions** rather than calendar days.
#:
#: The calendar version of this constant was mis-calibrated, and mis-calibrated in
#: the direction that hides the problem: a Friday-to-Monday gap is three calendar
#: days but zero trading sessions, so a perfectly current Friday archive was
#: reported as three days stale on Monday morning.  A stale archive therefore
#: looked stale for the wrong reason, and a healthy one looked stale too -- which
#: is the failure mode that teaches a user to ignore a warning.
#:
#: Two sessions of slack for the same reason as :data:`STALE_AFTER_DAYS`: today is
#: always partially downloaded, and the previous session is settled only after the
#: close.
STALE_AFTER_SESSIONS = 2

# Log lines emitted per batch of tickers.  Matched rather than parsed positionally
#: so an added or reordered field does not silently shift the counts.  The spacing
# is deliberately loose: the downloader pads its labels so the numbers align in a
# terminal, and a parser pinned to single spaces would report zero progress --
# leaving the bar at 0% through an entire real download.
#
# Two shapes share the ``batch N/M`` head:
#
# * minute (``download_sp500``): ``batch 3/21: 25/25 symbols, 45,890 bars`` --
#   the ``symbols`` tail is what used to be required, which is why only the
#   minute downloader ever moved the bar;
# * daily (``download_daily``): ``batch 5/11`` alone (its ``_write_batch``
#   logs nothing after the counts), plus ``batch 5/11 failed: ...`` when a
#   batch raises.  Neither matched the old pattern, so a daily sync's bar
#   froze at whatever the last minute-shaped line had set -- or at 0% -- for
#   the whole run, reading exactly like a hung download.
#
# The ``symbols`` tail stays optional and the failure suffix is consumed, so
# both downloaders' lines (and a failed batch, which still counts as done)
# yield the same ``("batch", done, total)``.
_BATCH_RE = re.compile(
    r"batch\s+(\d+)\s*/\s*(\d+)"
    r"(?:\s*:?\s*\d+\s*/\s*\d+\s+symbols|\s+failed\b)?"
)
_DONE_RE = re.compile(r"^Done in\s+([\d.]+)s")
_BARS_RE = re.compile(r"^\s*bars written\s+([\d,]+)")
_SESSIONS_RE = re.compile(r"^\s*sessions written\s+([\d,]+)")
_EXTENDED_RE = re.compile(r"^\s*sessions extended\s+([\d,]+)")
_REVISED_RE = re.compile(r"^\s*sessions revised\s+([\d,]+)")
_REJECTED_RE = re.compile(r"^\s*sessions rejected\s+([\d,]+)")
# The daily downloader's one-line summary instead of the minute one's padded
# block: ``sessions written=9702 extended=0 unchanged=95 revised=0
# rejected=0 bars=9702``.  Without this shape every daily counter stayed at
# its zero default, so a catch-up that wrote 9,702 bars reported "already up
# to date" -- the bars landed, but nothing on the page said so.
_DAILY_SUMMARY_RE = re.compile(
    r"sessions written=([\d,]+).*?extended=([\d,]+).*?revised=([\d,]+).*?rejected=([\d,]+).*?bars=([\d,]+)"
)


def _int(text: str) -> int:
    return int(text.replace(",", ""))


def _repo_root() -> str:
    """The project root: two levels up from ``src/timeseries/sync.py``."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def stock_script_path() -> str:
    """Absolute path to the stock ``scripts/download_sp500.py``.

    Kept as a function rather than a module constant so a test can monkeypatch a
    single name, and so the path is resolved against *this file* rather than the
    process working directory -- Streamlit may be started from anywhere.
    """
    return os.path.join(_repo_root(), "scripts", "download_sp500.py")


def daily_script_path() -> str:
    """Absolute path to the stock ``scripts/download_daily.py``.

    A second script rather than a flag on the first, because the two downloads are
    genuinely different jobs rather than one job with a switch: the minute downloader
    chunks a bounded window because Yahoo refuses to serve more, while the daily one
    makes one unbounded request per symbol.  A shared code path would mean one of
    them carrying the other's constraints -- and the chunking would silently cap the
    daily history at a window Yahoo never imposed on it.

    Resolved against *this file* rather than the process working directory, for the
    reason given on :func:`stock_script_path`: Streamlit may be started from
    anywhere.
    """
    return os.path.join(_repo_root(), "scripts", "download_daily.py")


@dataclass
class SyncResult:
    """Outcome of one sync run."""

    ok: bool = False
    returncode: Optional[int] = None
    #: Tail of the script's stdout, for display when something needs explaining.
    output: str = ""
    bars_written: int = 0
    sessions_written: int = 0
    sessions_extended: int = 0
    sessions_revised: int = 0
    sessions_rejected: int = 0
    elapsed_s: float = 0.0
    error: str = ""
    #: Batches seen, so a stalled run can report "12 of 21" rather than nothing.
    #: Cumulative across the downloader's date chunks (see ``run_sync``): the
    #: minute downloader restarts its ``batch N/M`` numbering for every
    #: ~7-day chunk Yahoo allows, so a raw last-line value would sawtooth
    #: 1..22, 1..22, … and the bar would visibly restart several times a run.
    batches_done: int = 0
    batches_total: int = 0

    def summary(self) -> str:
        """One-line human summary, used in the button's success caption."""
        if not self.ok:
            return self.error or "sync failed"
        touched = self.sessions_written + self.sessions_extended
        if self.bars_written == 0 and touched == 0:
            return "already up to date - nothing new to store"
        if self.sessions_extended:
            # An intraday re-sync extends today's still-accumulating sessions
            # instead of writing new ones, so ``sessions_written`` alone read
            # "32,131 new bars across 0 sessions" for a run that had plainly
            # landed bars.  Report both kinds, and total them in the headline.
            return "{:,} new bars across {:,} sessions ({:,} new, {:,} extended) in {:.0f}s".format(
                self.bars_written, touched, self.sessions_written,
                self.sessions_extended, self.elapsed_s,
            )
        return "{:,} new bars across {:,} sessions in {:.0f}s".format(
            self.bars_written, self.sessions_written, self.elapsed_s
        )


def parse_progress(line: str) -> Optional[tuple]:
    """Pull progress out of one line of downloader output.

    Returns ``None`` for anything not recognised, so the caller can pass every line
    through harmlessly.  Recognised shapes:

    * ``("batch", done, total)`` from a per-batch log line
    * ``("batches", done, total)`` from the final archive line
    * ``("stat", name, value)`` for one of the summary counters
    * ``("elapsed", seconds)`` from the ``Done in`` line
    * ``("stats", {name: value, ...})`` for the daily downloader's one-line
      summary, which carries four counters at once
    """
    m = _BATCH_RE.search(line)
    if m:
        return ("batch", int(m.group(1)), int(m.group(2)))

    m = _DONE_RE.search(line)
    if m:
        return ("elapsed", float(m.group(1)))

    for name, pattern in (
        ("bars_written", _BARS_RE),
        ("sessions_written", _SESSIONS_RE),
        ("sessions_extended", _EXTENDED_RE),
        ("sessions_revised", _REVISED_RE),
        ("sessions_rejected", _REJECTED_RE),
    ):
        m = pattern.match(line)
        if m:
            return ("stat", name, _int(m.group(1)))

    m = _DAILY_SUMMARY_RE.search(line)
    if m:
        return ("stats", {
            "sessions_written": _int(m.group(1)),
            "sessions_extended": _int(m.group(2)),
            "sessions_revised": _int(m.group(3)),
            "sessions_rejected": _int(m.group(4)),
            "bars_written": _int(m.group(5)),
        })
    return None


def _is_weekday(day: str) -> bool:
    """True when ``day`` (``YYYY-MM-DD``) is a Monday-Friday.

    A weekday filter, **not** a trading calendar: market holidays count as
    trading days.  The project carries no holiday table, and a count that is
    right only when a dependency is installed is worse than a count that is
    consistently one or two off in a known direction.
    """
    try:
        return datetime.strptime(day, "%Y-%m-%d").weekday() < 5
    except (TypeError, ValueError):
        return False


def _trading_sessions_between(start: datetime, end: datetime) -> int:
    """Weekdays strictly after ``start`` up to and including ``end``.

    A **weekday count**, not an exchange calendar: market holidays are counted as
    trading days.  That is a deliberate limitation and it is stated rather than
    hidden -- the alternative needs a holiday calendar this project does not
    carry, and a wrong-but-close count is more useful than a count that is right
    only when a dependency is installed.

    Why a session count at all: the archive is measured in **trading sessions**
    (one session = one day of bars for one ticker), so "three days old" is
    ambiguous over a weekend -- a Friday-to-Monday gap is zero trading sessions
    but three calendar days.  Reporting the calendar number made a healthy Friday
    archive look stale on Monday morning, which trains the user to ignore the
    warning.
    """
    if end <= start:
        return 0
    day = start.date() + timedelta(days=1)
    last = end.date()
    count = 0
    while day <= last:
        if day.weekday() < 5:  # Mon-Fri
            count += 1
        day += timedelta(days=1)
    return count


def archive_status(root: str, *, today: Optional[datetime] = None) -> dict:
    """Summarise an archive: how current it is, and how complete it is.

    Two questions, and the old version of this function answered only the first
    while *appearing* to answer both:

    1. **How current is the archive?**  Answered from the **cohort frontier** --
       the *mode* of the per-ticker newest sessions -- not from the union maximum.
    2. **How complete is it?**  Answered from the per-ticker coverage behind that
       frontier, plus the count of partitions that cannot be read at all.

    Why the frontier is a mode and not a maximum
    --------------------------------------------
    The archive holds three instruments that trade 24/7 (``BTC-USD``, ``HO=F``,
    ``NG=F``) alongside the 503-name equity cohort.  A *union* of sessions is
    therefore always at least as new as the equity cohort, and usually newer by a
    weekend, because those three tick in on days the equities do not.  Taking the
    union's maximum made the sidebar say "Up to date" while 500 of 503 equity
    tickers were **nine trading sessions** behind.  The union is the wrong
    statistic for the question being asked, and the mode is the right one: it is
    the date that *most* tickers have reached.

    ``root`` may not exist at all -- that is reported as "never synced" rather
    than raised, because the sidebar must render before the first sync.
    """
    now = today or datetime.now(tz=EASTERN)
    out = {
        "exists": os.path.isdir(root),
        "tickers": 0,
        "sessions": [],
        "bars": 0,
        "newest": None,
        "oldest": None,
        "age_days": None,
        "stale": True,
        "never_synced": True,
        # --- cohort-aware additions ------------------------------------- #
        #: Symbols the frontier is measured over: the registry unioned with
        #: the partitions on disk (see :func:`timeseries.store.cohort_symbols`).
        #: Non-constituent extras are cohort members, so they count towards
        #: the frontier and are named when behind it -- they are synced by
        #: every default run, so "not a constituent" is no longer a reason a
        #: stale extra goes unreported.
        "cohort": 0,
        #: The date most tickers have reached (the mode of per-ticker newest).
        "frontier": None,
        #: Tickers whose newest session is exactly the frontier.
        "at_frontier": 0,
        #: Tickers whose newest session is *behind* the frontier.
        "behind_frontier": 0,
        #: Those tickers, by symbol.
        "lagging_tickers": [],
        #: Tickers whose newest session is *ahead* of the frontier (the 24/7
        #: instruments, and anyone else ahead of the crowd).
        "ahead_frontier": 0,
        #: Trading sessions between the frontier and now.
        "age_sessions": None,
        #: Trading sessions in which the cohort is behind the frontier.
        "missing_sessions": [],
        #: Number of partition files that exist but cannot be read.
        "unreadable": 0,
        #: Tickers with at least one unreadable partition.
        "unreadable_tickers": [],
    }
    if not out["exists"]:
        return out

    try:
        store = PanelStore(root)
        per_ticker = store.session_map()
        out["tickers"] = len(store.tickers())
    except Exception:  # noqa: BLE001 - a bad archive must still render the sidebar
        logger.warning("archive status unreadable: %s", root, exc_info=True)
        return out

    if not per_ticker:
        return out

    out["never_synced"] = False

    # --- per-ticker newest sessions ------------------------------------- #
    # Measured over the **cohort** (registry ∪ disk), not over whatever
    # partitions happen to be readable.  The two differ in both directions:
    # a registered symbol whose partitions are all unreadable is in the
    # cohort but has no newest session, so it counts as behind rather than
    # vanishing from the denominator; and the class-share duplicate
    # spellings on disk (``BRK.B`` beside ``BRK-B``) collapse to one member
    # through :func:`yahoo_symbol`, instead of reporting the stale duplicate
    # as a lagging ticker forever.  ``tickers`` above stays the raw held
    # count -- it answers "how many ticker dirs are on disk", a different
    # question from "how many symbols must a sync keep current".
    cohort = cohort_symbols(root)
    out["cohort"] = len(cohort)
    newest_per_ticker: dict[str, str] = {}
    for sym in cohort:
        days = per_ticker.get(sym) or per_ticker.get(sym.replace("-", "."))
        if days:
            newest_per_ticker[sym] = days[-1]
    out["sessions"] = sorted({d for days in per_ticker.values() for d in days})

    # The frontier is the mode of the newest-session distribution.  Ties are
    # broken towards the *older* date, because the older date is the one the
    # cohort as a whole is safely known to have reached.
    counts: dict[str, int] = {}
    for day in newest_per_ticker.values():
        counts[day] = counts.get(day, 0) + 1
    frontier_day = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    out["at_frontier"] = counts[frontier_day]
    # Cohort members with no readable session at all are behind by
    # definition: they are in the registry, a sync is responsible for them,
    # and "no bars" must not read as "not counted".
    no_sessions = [sym for sym in cohort if sym not in newest_per_ticker]
    out["behind_frontier"] = (
        sum(c for d, c in counts.items() if d < frontier_day) + len(no_sessions)
    )
    out["ahead_frontier"] = sum(c for d, c in counts.items() if d > frontier_day)
    out["lagging_tickers"] = sorted(
        [sym for sym, day in newest_per_ticker.items() if day < frontier_day]
        + no_sessions)

    # --- newest / oldest, and the two ages -------------------------------- #
    try:
        out["newest"] = datetime.strptime(out["sessions"][-1], "%Y-%m-%d").replace(tzinfo=EASTERN)
        out["oldest"] = datetime.strptime(out["sessions"][0], "%Y-%m-%d").replace(tzinfo=EASTERN)
        frontier_dt = datetime.strptime(frontier_day, "%Y-%m-%d").replace(tzinfo=EASTERN)
    except ValueError:
        logger.warning("archive status dates unparseable: %s", root, exc_info=True)
        return out
    out["frontier"] = frontier_dt

    # The age that matters is the frontier's age, not the union's: the union's
    # age is measured from a weekend session that the equity cohort never
    # reached, so it reads as zero while the cohort is nine sessions behind.
    out["age_days"] = (now - frontier_dt).days
    out["age_sessions"] = _trading_sessions_between(frontier_dt, now)
    out["stale"] = out["age_sessions"] > STALE_AFTER_SESSIONS

    # --- which sessions the cohort is missing ----------------------------- #
    # The sessions the *cohort* should have reached but has not: the weekdays
    # between the frontier and the newest session any ticker holds.  Restricted to
    # weekdays because the equity cohort does not trade on a weekend, and
    # reporting "missing Saturday" for a 5-day holiday weekend is the kind of
    # false alarm that makes people stop reading the warning.
    #
    # The count of these is deliberately the same number as ``age_sessions``:
    # the cohort is behind by exactly the sessions it has not caught up on.
    if out["sessions"]:
        newest_session = out["sessions"][-1]
        if newest_session > frontier_day:
            out["missing_sessions"] = [
                d for d in out["sessions"]
                if frontier_day < d <= newest_session and _is_weekday(d)
            ]

    # --- unreadable partitions ------------------------------------------- #
    # NOT computed here.  Counting them means reading every partition's data
    # pages, which costs 2.5s on the 13,179-file panel archive -- too much to
    # pay on every Streamlit rerun, which happens on every sidebar interaction.
    # It is a separate, explicitly-called check (:func:`archive_integrity`), so
    # the cost is paid when someone asks "is this archive intact?" rather than
    # on every page load.
    out["unreadable"] = 0
    out["unreadable_tickers"] = []

    # --- bar total -------------------------------------------------------- #
    # Bar total comes from the manifest when it agrees with disk, because summing
    # 10k+ parquet files on every rerun would be far too slow for a sidebar metric.
    # A missing or drifting manifest reports 0 bars rather than a wrong number.
    try:
        # One column of the Parquet manifest; the CSV fallback reads the same
        # column.  The sidebar recomputes this on every rerun, which is why
        # the manifest is Parquet at all.
        frame = read_manifest(root, columns=["bars"])
        if frame is not None and "bars" in frame.columns:
            out["bars"] = int(frame["bars"].sum())
    except Exception:  # noqa: BLE001 - a cosmetic metric must never break the page
        logger.debug("archive bar total unavailable: %s", root, exc_info=True)
        out["bars"] = 0
    return out


def latest_available_bar(*, timeframe: object = DEFAULT_TIMEFRAME,
                         now: Optional[datetime] = None):
    """The newest bar timestamp Yahoo could serve right now, per resolution.

    The freshness target for :func:`needs_sync`, and the reason it is a
    *timestamp* rather than a date: a session-date check calls an archive
    synced at 09:35 "current" all day, so a scan at 15:00 scores a tape
    five hours stale while reporting nothing wrong.  What "latest" means
    depends on the resolution:

    * **Intraday** -- the last completed minute of the current session, or
      the final bar (15:59 ET) once the session has closed.  Before the
      open it is the previous weekday's final bar.
    * **Daily** -- today's bar (stamped at the 09:30 open) once the session
      has opened, else the previous weekday's bar.  Yahoo publishes today's
      daily bar during the session, so an archive holding only yesterday
      is behind by one bar even mid-session.

    Weekdays stand in for trading days, as everywhere in this module: a
    holiday therefore reads as "behind" until the next weekday's bar
    exists, which costs one idempotent sync that finds nothing -- the safe
    direction, and the same trade the weekday counters already make.
    """
    import pandas as pd  # noqa: PLC0415 - sync otherwise stays pandas-free

    tf = resolve_timeframe(timeframe)
    moment = now or datetime.now(tz=EASTERN)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=EASTERN)
    day = moment.date()
    # Walk back to the most recent weekday whose session has opened (or
    # closed): today before the open still belongs to the previous weekday.
    open_dt, _close_dt = session_bounds(day)
    if day.weekday() >= 5 or moment < open_dt:
        day -= timedelta(days=1)
        while day.weekday() >= 5:
            day -= timedelta(days=1)
    if tf.bars_per_session == 1:
        open_dt, _close_dt = session_bounds(day)
        return pd.Timestamp(open_dt)
    settled = _session_settled_after(day)
    if moment >= settled:
        return settled
    # Mid-session: the last completed minute.  Floored to the minute so a
    # check at 10:00:30 targets the 10:00 bar, not a bar that cannot exist.
    return pd.Timestamp(moment).tz_convert("UTC").floor("min") - pd.Timedelta(minutes=1)


def needs_sync(root: str, *, timeframe: object = DEFAULT_TIMEFRAME,
               now: Optional[datetime] = None) -> bool:
    """True when the archive at ``root`` ends before the latest available bar.

    The cheap freshness gate for callers that update the archive as a side
    effect of reading it -- the Scan tab, which scores the whole cohort and
    would otherwise rank tickers against a tape that ended whenever the
    archive was last synced.  It compares **bar timestamps**, not session
    dates: the cohort frontier (the mode of per-ticker newest bars, ties
    towards the older bar -- the same definition ``archive_status`` uses,
    for the same reason: the union maximum is decided by the 24/7
    instruments) against :func:`latest_available_bar` for the resolution.
    An archive synced at 09:35 therefore reads as behind at 15:00 intraday,
    where the old date check called it current all day.  Computed from
    :meth:`PanelStore.newest_bars` alone -- one ``timestamp``-column scan
    of each ticker's newest partition, ~0.4s on either archive.

    A missing or empty archive needs syncing by definition -- there is
    nothing to score -- and an unreadable one is reported rather than
    guessed at, then treated as needing sync: the downloader's incremental
    run is the repair path either way, and scoring a corrupt archive
    silently is the worse failure.
    """
    import pandas as pd  # noqa: PLC0415 - sync otherwise stays pandas-free

    try:
        newest = PanelStore(root).newest_bars()
    except Exception:  # noqa: BLE001 - an unreadable archive must not read as current
        logger.warning("archive staleness check failed: %s", root, exc_info=True)
        return True
    if not newest:
        return True
    counts: dict = {}
    for ts in newest.values():
        counts[ts] = counts.get(ts, 0) + 1
    frontier = max(counts.items(), key=lambda kv: (kv[1], -kv[0].timestamp()))[0]
    target = latest_available_bar(timeframe=timeframe, now=now)
    return pd.Timestamp(frontier) < pd.Timestamp(target)


def _count_unreadable_partitions(root: str) -> tuple:
    """``(n_unreadable, [tickers])`` for the partitions under ``root``.

    A partition is "unreadable" when its *footer* parses but its data pages do
    not, or when it cannot be opened at all.  The footer is the cheap check and
    it is deliberately not enough on its own: a truncated or byte-shifted file
    still has a valid footer, so counting only files that fail to open would
    report zero for exactly the archives that are in the worst shape.

    The cost is one full read per partition -- 2.5s for the 13,179-file panel
    archive -- which is why :func:`archive_integrity` is a separate call rather
    than part of :func:`archive_status`.
    """
    n = 0
    tickers: set[str] = set()
    for sym, _day, path in _iter_partition_files(root):
        try:
            pq.ParquetFile(path).read()
        except Exception:  # noqa: BLE001 - any failure means "not readable"
            logger.warning("unreadable partition: %s", path, exc_info=True)
            n += 1
            tickers.add(sym)
    return n, sorted(tickers)


def archive_integrity(root: str) -> dict:
    """Check that every partition under ``root`` can actually be read.

    Separate from :func:`archive_status` because it is **expensive**: it reads
    every partition's data pages (2.5s for the 13,179-file panel archive, 0.1s
    for the 504-file daily one) and the sidebar recomputes on every rerun.

    Why it exists at all
    --------------------
    Because a Parquet file whose bytes have been altered still has a **valid
    footer**.  The footer records *where* the data pages are, not *what* they
    contain, so a file that has lost a byte anywhere in its data region parses
    cleanly and only fails when the pages are actually decoded.  Every reader
    in this project caught that failure and moved on -- which is the right thing
    for a reader to do and the wrong thing for a reader to do *silently*.

    The consequence was that 442 of 504 daily archives were unreadable, and the
    archive reported itself as holding 191,181 rows instead of 4,164,637, with
    no error anywhere.  An archive that has lost 94% of its data and reports
    success is worse than one that fails loudly, because nothing prompts anyone
    to look.

    The fix is not to make the readers noisier -- a reader that raises on one
    bad partition cannot serve the other 500 -- but to make the *check* a thing
    that exists and can be run, and to surface its result.

    Returns a dict with ``n_partitions``, ``n_unreadable``, ``unreadable``
    (the offending paths) and ``unreadable_tickers``.
    """
    total = 0
    bad: list[str] = []
    tickers: set[str] = set()
    for sym, _day, path in _iter_partition_files(root):
        total += 1
        try:
            pq.ParquetFile(path).read()
        except Exception:  # noqa: BLE001 - any failure means "not readable"
            logger.warning("unreadable partition: %s", path, exc_info=True)
            bad.append(path)
            tickers.add(sym)
    return {
        "n_partitions": total,
        "n_unreadable": len(bad),
        "unreadable": bad,
        "unreadable_tickers": sorted(tickers),
        "ok": not bad,
    }


def _iter_lines(proc: "subprocess.Popen") -> Iterator[str]:
    """Yield stdout lines from ``proc`` without blocking the caller."""
    stream = proc.stdout
    if stream is None:
        return
    for raw in iter(stream.readline, ""):
        yield raw.rstrip("\n")


def _daily_archive_is_empty(root: str) -> bool:
    """Does ``root`` hold no daily sessions yet?

    Decides the daily window width, so it is on the hot path for every sync -- and
    it must answer cheaply.  :meth:`PanelStore.sessions` walks every partition file
    on the archive, which on a full 503-ticker build is tens of thousands of
    stat() calls, paid on each of the button's reruns.

    The cheap and sufficient test is the partition directories: an archive with no
    ``ticker=`` directory has no sessions by definition, and an archive that has
    one has held at least one symbol.  A *partially* built archive -- one ticker
    written, 502 missing -- answers "not empty", which is the correct conservative
    answer here: the per-symbol loop in ``download_daily`` fetches every symbol in
    the universe regardless of what is held, so a wide window is needed to fill in
    the rest either way.

    Never raises.  A root that is absent, unreadable, or mid-rebuild answers
    "empty", which selects the wide window -- the safe direction, because that is
    the one that can only ever fetch more.
    """
    try:
        return not PanelStore(root).tickers()
    except Exception:  # noqa: BLE001 - an unreadable root must pick the safe window
        logger.debug("daily archive emptiness check failed: %s", root, exc_info=True)
        return True


def run_sync(
    root: str,
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    tickers: Optional[Sequence[str]] = None,
    on_progress=None,
    timeout_s: Optional[float] = None,
    python_exe: Optional[str] = None,
    timeframe: object = DEFAULT_TIMEFRAME,
    full_history: Optional[bool] = None,
) -> SyncResult:
    """Run the downloader for ``timeframe`` as a child process and collect its result.

    Parameters
    ----------
    root
        Archive root to write to; passed as ``--root``.
    lookback_days
        How far back to look for missing sessions.  ``--incremental`` skips every
        session already stored, so a wide window costs nothing when there is
        nothing to fetch.
    tickers
        Optional explicit symbol subset.  Omit for the whole index.
    on_progress
        Optional ``callback(batches_done, batches_total, line)`` invoked as output
        arrives, so a UI can render progress without polling.  It runs on the
        pump thread, so a Streamlit caller gets that thread attached to its
        script-run context first (see the attach at the pump's start);
        otherwise a fresh thread has no session context and element updates
        raise ``NoSessionContext``.
    timeout_s
        Optional wall-clock cap.  Exceeding it kills the child and returns a failed
        result -- a sync left running forever would hold a Streamlit session open.
    timeframe
        Which downloader to run, and therefore which archive is written.  Resolved
        here rather than left to the caller, because **passing the right root with
        the wrong script is a silent failure**: the minute downloader would happily
        write 390-bar sessions into the daily archive, or the daily one would write
        one-bar sessions into the minute one.  Both look fine on disk, and both are
        found only later -- by a search that compares one against the other.
    full_history
        Force the daily window wide or narrow regardless of what is on disk.  See
        the note on the window itself below; ``None`` (the default) reads the
        archive and decides, which is what every caller wants.

    Notes
    -----
    ``--incremental`` is always passed.  Without it the script would re-fetch and
    re-write every session the archive holds, which for a full index means
    re-downloading megabytes to discover nothing changed.

    The manifest is rebuilt after a successful run.  That is the documented repair
    for an interrupted download, and the button is exactly the situation where an
    interruption is likely -- so the button both causes and prevents the failure it
    repairs.
    """
    tf = resolve_timeframe(timeframe)
    script = stock_script_path() if tf.bars_per_session > 1 else daily_script_path()
    result = SyncResult()
    if not os.path.isfile(script):
        result.error = "downloader not found at {}".format(script)
        result.returncode = -1
        return result

    cmd = [
        python_exe or sys.executable,
        "-u",              # unbuffered: progress must reach the UI live
        script,
        "--root", str(root),
        "--incremental",
    ]
    # The daily downloader takes a *span*, not a start date, and the two need
    # different arguments for the same reason they need different scripts: the
    # minute archive is a rolling window that is extended a few days at a time,
    # while the daily archive is the full listing history.
    #
    # **The daily span now depends on whether there is anything to extend.**
    # It used to pass ``--days`` with ``lookback_days`` (29), which
    # ``download_daily.py`` resolves as ``start = end - 29 days`` -- so *every*
    # daily sync was hard-capped to a 29-day window.  On a populated archive that
    # is invisible, because ``--incremental`` drops the held sessions anyway and
    # a recent re-fetch is all a kept-up-to-date archive needs.  On an *empty* one
    # it is the entire run: pressing the button to build the archive the rest of
    # the app reads produced ~20 sessions per ticker instead of the full listing,
    # and nothing on the page said so -- the chart simply looked like a short
    # history.  The comment immediately above this block used to say the daily
    # archive "must not be handed a 29-day lookback -- that would clip it to 29
    # days, which is precisely the truncation §CG exists to avoid", and then
    # handed it exactly that.
    #
    # So: an archive with no sessions gets **no window argument at all**, and the
    # downloader resolves its own full-history default (17,000 days, past Yahoo's
    # daily floor).  A populated one keeps the narrow window, because that is the
    # cheap path and it is already correct -- this preserves the measured
    # "first run slow, later ones not" property in the README rather than making
    # every daily sync a full re-download.
    if tf.bars_per_session > 1:
        cmd += ["--start",
                (datetime.now(tz=EASTERN).date()
                 - timedelta(days=int(lookback_days))).isoformat()]
    else:
        # A first build is asked for in full -- no ``--days`` and no ``--start``,
        # so the downloader resolves its own 17,000-day default.
        first_build = (full_history if full_history is not None
                       else _daily_archive_is_empty(root))
        if not first_build:
            cmd += ["--days", str(int(lookback_days))]
    if tickers:
        cmd += ["--tickers", *[str(t) for t in tickers]]

    lines: list[str] = []
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=_repo_root(),
        )
    except Exception as exc:  # noqa: BLE001
        result.error = "could not start the downloader: {}".format(exc)
        result.returncode = -1
        return result

    started = datetime.now()

    def _pump() -> None:
        # The minute downloader numbers batches *per date chunk* (Yahoo caps a
        # 1m request at ~7 days, so a 29-day lookback is 4 chunks), restarting
        # at ``batch 1/22`` for each one.  Accumulate across chunks -- when the
        # numbering restarts under the same total, bank the finished chunk --
        # so ``batches_done``/``batches_total`` and every ``on_progress`` call
        # are monotonic (1..88) instead of sawtoothing 1..22 four times, which
        # read as the bar restarting (or the download looping) mid-run.  The
        # daily downloader emits a single chunk, so it is unaffected.
        chunk_offset = 0
        chunk_done = 0
        chunk_total = 0
        for line in _iter_lines(proc):
            lines.append(line)
            ev = parse_progress(line)
            if ev and ev[0] == "batch":
                done, total = ev[1], ev[2]
                if total != chunk_total or done < chunk_done:
                    # A new chunk (different total, or numbering restarted):
                    # bank the chunk that just finished, if any.
                    if chunk_total and chunk_done >= chunk_total:
                        chunk_offset += chunk_total
                    chunk_done, chunk_total = 0, total
                chunk_done = max(chunk_done, done)
                result.batches_done = chunk_offset + chunk_done
                result.batches_total = chunk_offset + chunk_total
            elif ev and ev[0] == "stat":
                setattr(result, ev[1], ev[2])
            elif ev and ev[0] == "stats":
                for _name, _value in ev[1].items():
                    setattr(result, _name, _value)
            elif ev and ev[0] == "elapsed":
                result.elapsed_s = ev[1]
            if on_progress is not None:
                try:
                    on_progress(result.batches_done, result.batches_total, line)
                except Exception:  # noqa: BLE001 - a bad callback must not kill the sync
                    logger.warning("sync progress callback failed", exc_info=True)

    pump = threading.Thread(target=_pump, daemon=True)
    if on_progress is not None:
        # The callback renders UI (the app's progress bar), and Streamlit
        # elements enqueue through the *calling* thread's script-run context.
        # A fresh thread has none, so every update raised ``NoSessionContext``
        # and the bar never moved.  Attach the caller's context before the
        # thread starts -- the same pattern Streamlit's own spinner uses for
        # its timer thread.  Best-effort: a core-only install (no Streamlit)
        # or a non-Streamlit caller simply has no context to attach, and the
        # callback then fails-and-logs exactly as it did before.
        try:
            from streamlit.runtime.scriptrunner import (  # noqa: PLC0415 - optional [app] extra, probed lazily
                add_script_run_ctx,
            )

            add_script_run_ctx(pump)
        except Exception:  # noqa: BLE001 - progress is cosmetic; never block a sync on it
            logger.debug("could not attach script-run context to sync pump", exc_info=True)
    pump.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            logger.warning("timed-out downloader did not exit after kill",
                           exc_info=True)
    finally:
        pump.join(timeout=10)

    result.returncode = proc.returncode
    # Keep the tail only: the full log of a 500-ticker run is thousands of lines and
    # none of it belongs in a browser.
    result.output = "\n".join(lines[-40:])
    if timed_out:
        result.error = "timed out after {:.0f}s".format(timeout_s or 0)
        result.ok = False
    elif result.returncode == 0:
        result.ok = True
        if not result.elapsed_s:
            result.elapsed_s = (datetime.now() - started).total_seconds()
    else:
        result.error = "downloader exited with code {}".format(result.returncode)

    if result.ok:
        # Repair the index in-process **only when it has actually drifted**.
        # The downloader flushes its batched manifest on exit (including on
        # error) and verifies it before returning, so a successful run leaves
        # a consistent index behind -- rebuilding it anyway re-reads every
        # partition on disk to recompute fingerprints the flush just wrote.
        # Measured on the daily archive: 134s of a 160s two-ticker sync, which
        # is why a Scan-triggered update appeared to do nothing -- the bars
        # landed in the first ~20s and the tab then sat silent through the
        # rebuild.  ``verify_manifest`` (one directory walk, ~7s) is the cheap
        # check that decides; a drifted index -- an interrupted earlier run --
        # still gets its rebuild, so a button-driven sync can never leave one
        # behind.
        try:
            if read_manifest(root, columns=["ticker"]) is not None:
                if not verify_manifest(root)["consistent"]:
                    logger.warning(
                        "manifest drifted after sync; rebuilding: %s", root)
                    PanelStore(root).rebuild_manifest()
        except Exception:  # noqa: BLE001 - the bars are safe even if the index is not
            logger.warning("manifest check/rebuild failed after sync: %s", root,
                           exc_info=True)
    return result