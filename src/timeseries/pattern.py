"""Repeated-pattern discovery: the most-repeated short shapes, and what followed them.

The Pattern tab's engine.  It answers a different question from the matcher
elsewhere in this package: not "what followed *this* window?", but "which
10-bar shapes recur most often in this archive, and what did the 40 bars after
each recurrence do?".

Two stages, each reusing an existing primitive rather than adding a scorer:

1. **Rank.**  A matrix profile at ``pattern_length`` (10 bars by default) gives
   every window its nearest-neighbour distance.  The smallest distances are the
   most-repeated shapes -- a window whose closest analogue is very close is, by
   definition, a shape the archive keeps producing.  Windows are taken
   best-first under non-max suppression (one pattern length of separation, §M),
   so the same moment cannot be reported as several "different" patterns, and
   each accepted window is then *verified* against the full multi-channel
   matcher (:func:`timeseries.matching.find_matches`) with the caller's
   amplitude weight.  A candidate whose verified match set is too small, or
   whose best verified distance is not genuinely close, is dropped rather than
   reported: on noise every window has *some* nearest neighbour, and a ranking
   that cannot say "nothing repeats here" would dress that up as a finding.

2. **Continue.**  For each surviving pattern, every verified occurrence
   contributes the ``horizon`` bars after it (40 by default), rebased to 0% at
   the occurrence's own final close -- the same anchor and rebasing
   :func:`timeseries.forecast.forecast_paths` uses (§Z1).  Occurrences whose
   continuation would cross a session closure, or run past the end of the
   archive, are censored rather than plotted: a 40-bar continuation that
   straddles an overnight gap measures the gap, not the pattern (§BX).

**Scale.**  STUMPY z-scores every window, so shape distance is blind to
size: a flat 10-bar wiggle and a violent one can be equally close.  Left alone
that makes the ranking return flat windows -- their tiny wiggles are the
easiest shapes in the archive to repeat -- and the amplitude term in the
verifier then locks each flat representative to other flat recurrences.  Two
controls address it.  ``scale_mode="shape"`` verifies with the amplitude term
off, so a recurrence counts at any size and its *scale factor* (its window
range over the representative's) is reported; ``scale_mode="amplitude"``
keeps the caller's amplitude weight, demanding recurrences that moved about
as far as the representative.  Either way ``min_move_share`` gates
admissibility on the window's own range -- a window whose high-low span is a
small share of the typical span is flat tape, not a pattern, and never enters
the ranking.  The gate is on *range*, not net move: a round-trip swing has
range without net move, and is a shape worth finding.

The result is deliberately descriptive, not predictive.  It reports what
*happened* after each repeated shape in this archive; it makes no out-of-sample
claim, and the tab says so.  Whether a shape predicts anything is the
*Backtest* tab's question.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import matching as M
from . import matrix_profile as MP
from .pipeline import Pipeline

__all__ = [
    "DEFAULT_PATTERN_LENGTH",
    "DEFAULT_PATTERN_HORIZON",
    "DEFAULT_PATTERN_COUNT",
    "DEFAULT_MIN_MOVE_SHARE",
    "PatternOccurrence",
    "RepeatedPattern",
    "find_repeated_patterns",
]

#: Bars in the shape being searched for.  Ten bars is short enough to recur
#: often in a few thousand bars of tape, and long enough that a recurrence is a
#: shape rather than a single bar's direction.
DEFAULT_PATTERN_LENGTH = 10

#: Bars plotted after each occurrence of a pattern.
DEFAULT_PATTERN_HORIZON = 40

#: How many distinct repeated patterns to report.  The Pattern tab shows
#: exactly one -- the single most-repeated shape -- so the default is 1; the
#: parameter remains for callers that want the ranked list.
DEFAULT_PATTERN_COUNT = 1

#: A verified occurrence must sit within this share of the median candidate
#: distance to count as a recurrence of the pattern.  Without a closeness gate
#: the "most repeated" ranking still returns ten rows on pure noise -- the
#: smallest of a few thousand noise distances -- and the tab would present
#: them as findings.  Half the median distance is the same order of gate the
#: placebo test in ``tests/test_matrix_profile.py`` uses (best match must not
#: sit below a quarter of the median on noise); a genuine motif clears it
#: comfortably, noise does not.
_MAX_DISTANCE_SHARE = 0.5

#: Minimum window range, as a share of the median window range, for a window
#: to be admissible as a pattern or a recurrence.  Below it the window is flat
#: tape: its z-scored shape is mostly noise amplified to unit variance, which
#: is exactly what the matrix-profile ranking otherwise returns.  The default
#: is deliberately well above the median: on the live 1-minute QQQ archive a
#: 0.5 share excludes only the flattest ~18% of windows, and the ranking still
#: returns near-median quiet shapes whose continuations are indistinguishable
#: from no move.  At 1.5x the median range only pronounced shapes compete;
#: lower it (the tab's *Min move* slider) to admit quieter tape knowingly.
DEFAULT_MIN_MOVE_SHARE = 1.5


@dataclass
class PatternOccurrence:
    """One occurrence of a repeated pattern, with its continuation.

    ``continuation`` holds ``horizon + 1`` rebased percentage moves: offset 0 is
    the pattern's final bar (exactly 0.0 by construction, the anchor the
    continuation is measured from) and offset ``horizon`` is the last bar
    plotted.  ``distance`` is the verified multi-channel distance from the
    pattern's representative window, so an occurrence can always be traced
    back to how close a recurrence it actually was.

    ``scale`` is this occurrence's window range over the representative's --
    1.0 for the representative itself, 3.0 for a recurrence that swung three
    times as far, 0.4 for one that swung less than half as far.  In
    ``scale_mode="shape"`` it is the whole point: the same shape at a different
    size.  In ``"amplitude"`` mode it clusters near 1 by construction, because
    the verifier penalised size differences.
    """

    start: int
    distance: float
    continuation: np.ndarray
    scale: float = 1.0


@dataclass
class RepeatedPattern:
    """One distinct repeated shape and every verified occurrence of it.

    ``representative`` is the window the pattern is named by -- the
    matrix-profile winner that seeded the search.  ``occurrences`` are the
    verified recurrences (best-first by distance), each carrying the bars that
    followed it.  ``median_continuation`` / ``q25`` / ``q75`` summarise those
    continuations per offset, in percentage points from each occurrence's own
    final close; they are ``None`` when no occurrence had a complete,
    uncensored continuation to contribute.

    ``move`` is the representative window's signed net log move and ``range``
    its high-low span (both in log units, from the close series), so the
    pattern's own size is on the record beside its shape: a pattern named by a
    flat window says so in numbers, not just in a flat-looking chart.

    ``shape`` is the representative window's own rebased percent path
    (``pattern_length`` points ending at 0.0 on its final bar), so the chart
    can draw the pattern itself left of the continuations.  Without it the
    chart showed only what followed each recurrence -- and when recurrences
    went different ways the median hugged zero and the whole chart read as
    "no move", even though the pattern itself had moved.
    """

    representative: int
    distance: float
    occurrences: list = field(default_factory=list)
    median_continuation: np.ndarray | None = None
    q25: np.ndarray | None = None
    q75: np.ndarray | None = None
    move: float = 0.0
    range: float = 0.0
    shape: np.ndarray | None = None


def _continuation(close: np.ndarray, start: int, length: int,
                  horizon: int) -> np.ndarray | None:
    """Rebased percent path over ``[anchor, anchor + horizon]``, or ``None``.

    The anchor is the pattern's last bar (``start + length - 1``, §Z1), so
    offset 0 is the bar history and continuation share.  ``None`` when the
    continuation runs past the archive, the anchor close is unusable, or any
    bar in the span is non-finite -- the same drops
    :func:`timeseries.forecast.forecast_paths` makes, for the same reason: a
    shortfall the caller can count beats a padded zero.
    """
    anchor = int(start) + int(length) - 1
    end = anchor + int(horizon) + 1
    if anchor < 0 or end > close.size:
        return None
    base = close[anchor]
    if not np.isfinite(base) or base <= 0:
        return None
    window = close[anchor:end]
    if not np.isfinite(window).all():
        return None
    return (window / base - 1.0) * 100.0


def _shape_path(close: np.ndarray, start: int, length: int) -> np.ndarray | None:
    """Rebased percent path over the pattern window itself, ending at 0.0.

    The mirror of :func:`_continuation`: where the continuation starts at the
    pattern's final bar, the shape ends there, so the two halves meet at
    offset 0 on the chart.  ``None`` when the window runs off the archive or
    contains an unusable close.
    """
    start = int(start)
    length = int(length)
    end = start + length
    if start < 0 or end > close.size or length <= 0:
        return None
    window = close[start:end]
    base = window[-1]
    if not np.isfinite(base) or base <= 0 or not np.isfinite(window).all():
        return None
    return (window / base - 1.0) * 100.0


def _window_ranges(log_close: np.ndarray, length: int) -> np.ndarray:
    """Per-start high-low span of the log-price path over ``length`` bars.

    Range, not net move: a window that swings up and back has no net move but
    is unmistakably a shape, and gating on net move would exclude exactly the
    round-trips a pattern search should find.  ``nan`` where the span contains
    a non-finite bar, so callers count valid windows rather than reading a
    zero span as flat tape.
    """
    x = np.asarray(log_close, dtype=float)
    m = int(length)
    if m <= 0 or m > x.size:
        raise ValueError(f"invalid window length {m} for series of length {x.size}")
    bad = ~np.isfinite(x)
    out = np.full(x.size - m + 1, np.nan, dtype=float)
    if bad.all():
        return out
    # Sliding max/min via stride tricks would materialise an (n, m) view --
    # fine at m=10, wasteful in general.  The direct loop over starts is
    # O(n*m) with a tiny constant and m here is a pattern length, not a
    # query length.
    for i in range(out.size):
        w = x[i:i + m]
        if np.isfinite(w).all():
            out[i] = float(w.max() - w.min())
    return out


def find_repeated_patterns(
    pipe: Pipeline,
    *,
    pattern_length: int = DEFAULT_PATTERN_LENGTH,
    horizon: int = DEFAULT_PATTERN_HORIZON,
    n_patterns: int = DEFAULT_PATTERN_COUNT,
    matches_per_pattern: int = 30,
    amplitude_weight: float = M.DEFAULT_AMPLITUDE_WEIGHT,
    min_occurrences: int = 3,
    max_distance_share: float = _MAX_DISTANCE_SHARE,
    scale_mode: str = "shape",
    min_move_share: float = DEFAULT_MIN_MOVE_SHARE,
) -> dict:
    """Find the most-repeated ``pattern_length``-bar shapes and what followed each.

    Parameters
    ----------
    pipe
        The pipeline whose archive is searched.  Its own ``length`` is *not*
        used: the pattern length is this function's parameter, because the
        question ("which short shapes recur?") is about a different window
        than the page's query length.
    pattern_length
        Bars in the shape being searched for (10 by default).
    horizon
        Bars after each occurrence to collect (40 by default).
    n_patterns
        How many distinct patterns to report, most-repeated first.  Defaults
        to 1: the tab's contract is the single most-repeated pattern.
    matches_per_pattern
        Verified occurrences sought per pattern.  The representative window
        itself is always included when it has a usable continuation, so a
        pattern can report ``matches_per_pattern + 1`` occurrences.
    amplitude_weight
        The caller's amplitude weight, handed to the verifier exactly as every
        other tab hands it to the matcher.  Omitting it would fall back to
        summing ``return_z`` inside ``find_matches`` and invert the penalty.
        Ignored when ``scale_mode="shape"``, which verifies with the amplitude
        term off.
    scale_mode
        ``"shape"`` (default): scale-invariant matching.  The verifier runs
        with ``amplitude_weight=0``, so a recurrence counts at any size; each
        occurrence's scale factor (its range over the representative's) is
        reported instead of penalised.  Use it to find the same shape scaled
        up or down -- a quiet drift and a violent swing with the same outline.
        ``"amplitude"``: recurrences must have moved about as far as the
        representative -- the verifier's amplitude term stays on at the
        caller's weight.
    min_move_share
        Minimum window range, as a share of the median window range, for a
        window to be admissible as a pattern or a recurrence.  ``0`` disables
        the gate (flat windows included, which is how the ranking ends up
        reporting no-move shapes).  See :data:`DEFAULT_MIN_MOVE_SHARE`.
    min_occurrences
        Floor on verified occurrences (including the representative) for a
        pattern to be reported at all.  Below it the "pattern" is a pair of
        similar windows, not a recurrence.
    max_distance_share
        A verified occurrence counts only within this share of the median
        candidate distance for its pattern.  See :data:`_MAX_DISTANCE_SHARE`.

    Returns
    -------
    dict
        ``patterns`` (list of :class:`RepeatedPattern`, most-repeated first),
        ``pattern_length``, ``horizon``, ``n_bars``, ``scale_mode``,
        ``min_move_share`` and ``note`` (empty when patterns were found;
        otherwise why not -- a verdict, not an empty result that reads as
        "no pattern exists" without saying so).

    Notes
    -----
    **Ranking is by nearest-neighbour distance, not by count.**  A matrix
    profile cannot count recurrences directly -- it records each window's
    *closest* analogue -- so "most repeated" is operationalised as "the
    windows whose closest analogue is closest", which is the standard motif
    definition and the only one a single profile pass supports.  The verified
    occurrence count is reported beside each pattern so the reader can see
    both halves of the claim.

    **The profile runs on channel 0 only.**  ``stumpy.stump`` is single-series;
    the multi-channel distance the rest of the app scores with is a sum of
    per-channel profiles this package deliberately does not compute (§U3
    defers ``mstump``).  Channel 0 is ``return_z``, the leg every other
    single-channel profile here uses, and the ranking it produces is only a
    *proposal*: each candidate is verified (or rejected) by the full
    multi-channel matcher before it is reported, so a shape that merely looks
    repeated on one leg does not reach the chart.

    **Session closures censor continuations, not patterns.**  The candidate
    mask is the §BX forward-horizon mask at this function's own horizon, so a
    window whose 40-bar continuation would cross an overnight closure never
    enters the verified set.  On daily bars the mask is ``None`` by
    construction (a daily horizon already measures whole sessions) and every
    continuation is admissible.
    """
    pattern_length = int(pattern_length)
    horizon = int(horizon)
    n_patterns = int(n_patterns)
    matches_per_pattern = int(matches_per_pattern)
    min_occurrences = int(min_occurrences)
    min_move_share = float(min_move_share)
    scale_mode = str(scale_mode).strip().lower()
    if scale_mode not in ("amplitude", "shape"):
        raise ValueError(
            f"scale_mode must be 'amplitude' or 'shape', got {scale_mode!r}")

    empty = {
        "patterns": [], "pattern_length": pattern_length, "horizon": horizon,
        "n_bars": 0, "scale_mode": scale_mode,
        "min_move_share": min_move_share, "note": "",
    }
    if pipe is None or not getattr(pipe, "ready", False):
        return {**empty, "note": "the pipeline is not ready, so no pattern could be searched for"}

    close = np.asarray(pipe.close, dtype=float)
    n = int(pipe.n_bars)
    empty["n_bars"] = n
    if pattern_length <= 0 or horizon < 0 or n_patterns <= 0:
        return {**empty, "note": "pattern length, horizon and pattern count must all be positive"}
    if n < pattern_length + horizon + 1:
        return {**empty, "note": (
            f"only {n:,} bars; a {pattern_length}-bar pattern plus a "
            f"{horizon}-bar continuation needs at least "
            f"{pattern_length + horizon + 1:,}"
        )}

    matrix = np.asarray(pipe.matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != n or matrix.shape[1] == 0:
        return {**empty, "note": "the pipeline's feature matrix does not line up with its bars"}

    # Stage 1 -- rank every window by its nearest-neighbour distance on the
    # price leg.  STUMP's own exclusion zone is m/4, which would let a window's
    # nearest neighbour be a near-duplicate shifted by a few bars; the strict
    # zone (one full pattern length, §M) is what makes "closest analogue" mean
    # a different moment.  STUMP has no exclusion-zone parameter, so the
    # profile's neighbour column is re-derived under the strict zone with one
    # distance-profile pass per surviving candidate below -- the profile here
    # only proposes the order.
    series = np.ascontiguousarray(matrix[:, 0], dtype=float)
    if not np.isfinite(series).all():
        return {**empty, "note": "the feature matrix contains non-finite values"}
    profile = MP.profile(series, pattern_length)
    distances = np.asarray(profile.distances, dtype=float)
    finite = np.isfinite(distances)
    if not finite.any():
        return {**empty, "note": "no window produced a finite nearest-neighbour distance"}

    # §BX censoring, at this function's horizon: a candidate whose continuation
    # crosses a session closure (or runs off the archive) is inadmissible as an
    # occurrence, so it is kept out of the ranking pool entirely -- exactly as
    # find_matches applies valid_mask before its percentile population.
    vm_full = pipe.forward_horizon_mask(pattern_length, horizon)
    if vm_full is None:
        admissible = finite.copy()
    else:
        vm = np.asarray(vm_full, dtype=bool)
        if vm.shape != distances.shape:
            return {**empty, "note": "the session-boundary mask does not line up with the window count"}
        admissible = finite & vm

    # Minimum-move gate.  Z-normalisation makes flat windows the easiest
    # shapes in the archive to repeat -- a near-constant window's wiggles,
    # amplified to unit variance, match other near-constant wiggles closely --
    # so an ungated ranking returns no-move patterns.  Range (high-low span)
    # is the gate: it excludes flat tape while keeping round-trip swings,
    # whose net move is ~0 but whose shape is unmistakable.  The threshold is
    # a share of the median range over admissible windows, so it tracks the
    # archive's own volatility instead of naming an absolute move.
    with np.errstate(divide="ignore", invalid="ignore"):
        log_close = np.log(np.where(close > 0, close, np.nan))
    ranges = _window_ranges(log_close, pattern_length)
    if ranges.shape != distances.shape:
        return {**empty, "note": "the window-range profile does not line up with the window count"}
    moves = MP.amplitude_profile(pipe.log_returns, pattern_length)
    if moves.shape != distances.shape:
        return {**empty, "note": "the window-move profile does not line up with the window count"}
    if min_move_share > 0:
        pool = ranges[admissible & np.isfinite(ranges)]
        if pool.size == 0:
            return {**empty, "note": "no window produced a finite range to gate on"}
        floor = min_move_share * float(np.median(pool))
        admissible &= np.isfinite(ranges) & (ranges >= floor)
        if not admissible.any():
            return {**empty, "note": (
                "no {}-bar window moved at least {:.0%} of the typical "
                "range in this archive".format(pattern_length, min_move_share)
            )}

    # Candidates in most-repeated-first order, one pattern length apart (§M):
    # without suppression the top of the ranking is one moment seen from every
    # nearby offset, not several distinct patterns.
    order = np.flatnonzero(admissible)
    order = order[np.argsort(distances[order], kind="stable")]
    candidates: list[int] = []
    for start in order:
        s = int(start)
        if all(abs(s - c) >= pattern_length for c in candidates):
            candidates.append(s)
        if len(candidates) >= n_patterns * 4:
            break

    amp_series = pipe.log_returns
    patterns: list[RepeatedPattern] = []
    # Starts already claimed by a reported pattern, representative included.
    # A window can be a recurrence of only one reported pattern -- the first
    # (most-repeated) one that claims it -- so the same moment is never plotted
    # as evidence for two different shapes.  Candidates are visited
    # most-repeated first, which is what makes "first" mean "best".
    claimed: set[int] = set()
    for rep in candidates:
        if len(patterns) >= n_patterns:
            break
        if rep in claimed:
            continue

        # Stage 2 -- verify with the full multi-channel matcher and the same
        # §BX mask.  In "shape" mode the amplitude term is off, so a recurrence
        # counts at any size and its scale factor is reported instead of
        # penalised; in "amplitude" mode the caller's weight stays on.  The
        # representative is the query; find_matches excludes its own
        # neighbourhood (§M), so the representative is added back explicitly
        # below.
        verify_weight = 0.0 if scale_mode == "shape" else float(amplitude_weight)
        query = M.Query.from_span(matrix, rep, rep + pattern_length)
        res = M.find_matches(
            matrix, query, k=matches_per_pattern,
            amplitude_weight=verify_weight,
            amplitude_series=amp_series,
            valid_mask=vm_full,
        )
        if res.n_candidates == 0:
            continue
        all_dists = MP.distance_profile(
            matrix[rep:rep + pattern_length], matrix, query_idx=rep,
        )
        finite_d = all_dists[np.isfinite(all_dists)]
        if finite_d.size == 0:
            continue
        gate = float(max_distance_share) * float(np.median(finite_d))

        occurrences: list[PatternOccurrence] = []
        seen: set[int] = set()

        rep_range = float(ranges[rep]) if np.isfinite(ranges[rep]) else 0.0

        def _add(start: int, distance: float) -> None:
            start = int(start)
            if start in seen or start in claimed:
                return
            # The same minimum-move gate as the ranking pool: a flat window
            # that happens to verify is not a recurrence of a moving pattern,
            # in either scale mode.  The representative itself passed the
            # gate to become a candidate, so this only filters matches.
            if min_move_share > 0:
                r = ranges[start] if start < ranges.size else np.nan
                if not np.isfinite(r) or r < floor:
                    return
            seen.add(start)
            cont = _continuation(close, start, pattern_length, horizon)
            if cont is None:
                return
            scale = (float(ranges[start]) / rep_range
                     if rep_range > 0 and np.isfinite(ranges[start]) else 1.0)
            occurrences.append(PatternOccurrence(
                start=start, distance=float(distance), continuation=cont,
                scale=scale,
            ))

        # The representative's own continuation: distance 0 by construction,
        # and the occurrence the pattern is named by.
        _add(rep, 0.0)
        for match in res.matches:
            if not np.isfinite(match.distance) or match.distance > gate:
                continue
            _add(match.start, match.distance)

        if len(occurrences) < min_occurrences:
            continue

        # A pattern whose representative has no usable continuation was already
        # dropped by _add; what remains is a genuine recurrence set.  Order
        # best-first so the chart and the table read in the same order.
        occurrences.sort(key=lambda o: o.distance)
        claimed.update(o.start for o in occurrences)
        paths = np.stack([o.continuation for o in occurrences])
        q25, median, q75 = np.percentile(paths, (25, 50, 75), axis=0)
        patterns.append(RepeatedPattern(
            representative=int(rep),
            distance=float(occurrences[0].distance),
            occurrences=occurrences,
            median_continuation=median, q25=q25, q75=q75,
            move=float(moves[rep]) if np.isfinite(moves[rep]) else 0.0,
            range=float(ranges[rep]) if np.isfinite(ranges[rep]) else 0.0,
            shape=_shape_path(close, rep, pattern_length),
        ))

    if not patterns:
        return {**empty, "note": (
            "no {}-bar shape recurred {} or more times within half the median "
            "distance in this archive".format(pattern_length, min_occurrences)
        )}

    return {
        "patterns": patterns,
        "pattern_length": pattern_length,
        "horizon": horizon,
        "n_bars": n,
        "scale_mode": scale_mode,
        "min_move_share": min_move_share,
        "note": "",
    }
