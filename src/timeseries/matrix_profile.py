"""Matrix-profile primitives backed by STUMPY.  Implements PLAN.md §C Stage 1, §S, §U.

Replaces the interpreted ``n x m`` scoring loop in :mod:`timeseries.matching` with
STUMPY's JIT-compiled, SIMD-accelerated primitives.  Three corrections to the plan's
prior assumptions are baked in here, because they are properties of the library rather
than of this project:

1.  **``stumpy.match`` is not the right Stage-1 primitive.**  PLAN.md §V lists it as
    query-vs-archive returning "k nearest matches".  The real signature is
    ``match(Q, T, max_distance, max_matches, ...)`` -- it returns every occurrence
    within a *distance threshold*, so how many come back depends on the data, not on a
    caller-chosen ``k``, and it cannot rank against a known candidate population either,
    which §E requires.  :func:`distance_profile` uses ``stumpy.mass`` instead, which
    returns the *full* distance profile -- giving both an exact ranking and a
    population to compute percentiles against.

2.  **The exclusion zone is ours, not STUMPY's.**  STUMP's default exclusion zone is
    ``m/4``, which suppresses only the trivial match and still returns the query's
    immediate neighbours -- windows sharing ``m-1`` bars with it, which are not
    independent evidence.  §M wants a full window length.  :func:`excl_zone_for`
    encodes that margin, and the actual filtering stays in :mod:`timeseries.matching`
    so one implementation of §M governs every method.

3.  **GPU is unavailable here.**  §W already rules out ``gpu_stump`` (needs CUDA; no
    Metal backend exists), so nothing in this module reaches for it.

STUMPY is a **required** dependency, not an optional accelerator.  The package has a
single scoring path, so there is no second implementation for this module to degrade
to; a missing stumpy is an installation failure that must surface at import rather
than become a slow, differently-ranked fallback discovered mid-query.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

# Imported for its side effect: it preloads the threadsafe OpenMP runtime so Numba
# selects the ``omp`` layer rather than the unsafe ``workqueue`` default.  The
# package ``__init__`` already does this, but importing it here as well makes the
# dependency explicit for anyone reading this module -- and matters if this module is
# ever loaded on its own.  See :mod:`timeseries._threading`.
from . import _threading

__all__ = [
    "STUMPY_AVAILABLE",
    "CANONICAL_LENGTHS",
    "ProfileResult",
    "warm_up",
    "excl_zone_for",
    "distance_profile",
    "profile",
    "top_matches",
    "discord_report",
    "motif_report",
    "motif_occurrences",
    "motif_max_distance",
    "panel_motif_report",
    "numba_guard",
    "threading_layer_status",
]

try:
    import stumpy
except Exception as _exc:  # pragma: no cover - an installation failure, not a branch
    raise ImportError(
        "STUMPY is required: it is the only scoring engine in this package "
        "(PLAN.md §C/§S). Install it with `pip install stumpy` -- it needs "
        "Python 3.10+.\n"
        f"Underlying import error: {_exc!r}"
    ) from _exc

# Kept as a module attribute so callers and tests can assert the dependency is present
# without re-implementing the check.
STUMPY_AVAILABLE = True


# --------------------------------------------------------------------------- #
# Numba thread-safety
# --------------------------------------------------------------------------- #
# STUMPY's kernels are ``@numba.njit(parallel=True)``.  Numba's default threading
# layer on macOS is ``workqueue``, which is explicitly *not* threadsafe: if two Python
# threads enter a parallel region at the same time, the layer detects it, prints
# "Concurrent access has been detected", and aborts the whole process with SIGABRT.
# There is no Python traceback and no ``st.exception`` -- the server simply vanishes,
# which is why this presents as "the app crashed".
#
# Streamlit runs each session on its own script thread, so two browser tabs, or a tab
# plus a ``st.cache_resource``/background warm-up, is enough to hit it.  Setting
# ``NUMBA_NUM_THREADS=1`` does *not* help (the parallel region still launches).
#
# Two independent defences, in order of preference:
#
# 1.  A genuinely threadsafe threading layer.  Importing :mod:`timeseries._threading`
#     (done above, before STUMPY is used) preloads a vendored OpenMP runtime, which
#     makes Numba select the ``omp`` layer instead of ``workqueue``.  OpenMP permits
#     concurrent parallel regions and nested launches, so the abort cannot happen at
#     all.  This is the real fix: it restores parallelism rather than removing it.
#
# 2.  :func:`numba_guard` below, which serialises access to the kernels.  This is
#     defence-in-depth for platforms where no threadsafe layer can be loaded, and it
#     costs only the wall-clock overlap between concurrent queries -- the kernels
#     themselves still use all cores -- so the single-user case is unaffected.
#
# The guard is module-level and re-entrant on purpose: :func:`warm_up` and the
# multi-channel loop in :func:`distance_profile` both call back into it, and RLock
# keeps a nested acquisition from self-deadlocking.
_NUMBA_LOCK = threading.RLock()


@contextmanager
def numba_guard() -> Iterator[None]:
    """Serialise access to STUMPY's Numba-parallel kernels across Python threads.

    Everything that reaches ``stumpy`` must go through this.  Holding the lock costs
    only the wall-clock overlap between concurrent queries -- the kernels themselves
    still use all cores -- so the single-user case is unaffected.
    """
    with _NUMBA_LOCK:
        yield


def threading_layer_status() -> dict:
    """Report the Numba threading layer in use, for diagnostics and tests.

    ``layer`` is ``None`` before Numba's first parallel launch, since it resolves the
    layer lazily.  Use this to confirm the app is not running on the unsafe
    ``workqueue`` layer; see :func:`timeseries._threading.threading_layer_status`.
    """
    return _threading.threading_layer_status()


# §T option 1: a small canonical grid, so a handful of cached profiles covers the UX.
# Lengths outside this grid fall back to the per-query ``mass`` path, which is why no
# single profile is required to serve every selection.
CANONICAL_LENGTHS = (30, 60, 120)


def warm_up() -> None:
    """Force STUMPY's Numba JIT so the first real query does not stall the UI.

    §X: numba compiles on first call, costing seconds.  Calling this at startup moves
    that cost to process start instead of the user's first match.  Failures are
    swallowed -- a warm-up problem must never stop the app from starting.
    """
    try:
        rng = np.random.default_rng(0)
        with numba_guard():
            stumpy.mass(rng.normal(size=16), rng.normal(size=256), normalize=True)
    except Exception:  # noqa: BLE001 - a warm-up failure must never stop startup  # pragma: no cover
        pass


def excl_zone_for(length: int, *, strict: bool = True) -> int:
    """Trivial-match exclusion radius, in bars, for a window of ``length``.

    §V flags that STUMP's default is ``m/4``.  §M wants a full window length so that
    *neighbouring* windows are suppressed, not just the query.  ``strict=True`` gives
    the plan's margin; ``strict=False`` reproduces the library default for comparison.
    """
    if length <= 0:
        return 0
    return int(length) if strict else max(1, int(np.ceil(length / 4)))


# --------------------------------------------------------------------------- #
# Stage 1 -- the online path
# --------------------------------------------------------------------------- #
def distance_profile(
    query: np.ndarray,
    series: np.ndarray,
    *,
    query_idx: Optional[int] = None,
) -> np.ndarray:
    """Distance from ``query`` to every length-``m`` window of ``series``.

    This is the Stage-1 coarse score of §C, and it is the *whole* candidate
    distribution -- not just the survivors -- so §E percentiles stay honest.

    Parameters
    ----------
    query
        ``(m,)`` or ``(m, d)``.  A 2-D query is treated as ``d`` independent per-channel
        windows and combined as ``sqrt(sum_c d_c**2)``, which is exactly the flattened
        Euclidean norm over the per-window-z-scored feature matrix.
    series
        ``(n,)`` or ``(n, d)``, matching ``query``'s dimensionality.
    query_idx
        Position of ``query`` inside ``series``, when it came from there.  Passed through
        so STUMPY sets the self-distance to exactly zero rather than recomputing it; the
        query and its neighbours are filtered by the caller regardless (§M).

    Returns
    -------
    ndarray
        ``(n - m + 1,)`` distances; index ``i`` corresponds to window start ``i``.

    Notes
    -----
    **Constant windows.**  A constant window has no standard deviation, so its
    z-normalised form is undefined.  STUMPY's normalised distance handles this by
    scoring such a window as all-zeros, and :func:`timeseries.matching.zscore` uses the
    same convention, so a flat window stays a valid, simply-uninteresting candidate on
    both sides and never leaks a NaN into the profile.

    **The distance is amplitude-blind, and that is now a documented consequence rather
    than an accident.**  STUMPY z-scores each window, so every window is forced to unit
    variance and a violent one is exactly as far from a flat one as it is from another
    window of its own size.  A shape-only question ("when did this wiggle happen?")
    wants that.  A price question ("when did price move like this?") does not, because
    a dead-calm window and a violent one are visually opposite.  :func:`amplitude_profile`
    measures that missing component; combining the two is the caller's decision, and
    :func:`timeseries.matching.find_matches` is where it is made.
    """
    q = np.asarray(query, dtype=float)
    t = np.asarray(series, dtype=float)
    if q.ndim not in (1, 2) or t.ndim not in (1, 2):
        raise ValueError(f"query/series must be 1-D or 2-D, got {q.ndim}/{t.ndim}")
    if q.shape[0] == 0:
        return np.empty(0, dtype=float)
    if not np.isfinite(q).all():
        raise ValueError("query contains non-finite values")
    if not np.isfinite(t).all():
        raise ValueError("series contains non-finite values")

    if q.ndim == 1 and t.ndim == 1:
        with numba_guard():
            d = stumpy.mass(q, t, normalize=True, query_idx=query_idx)
        return np.asarray(d, dtype=float)

    q2 = q if q.ndim == 2 else q[:, None]
    t2 = t if t.ndim == 2 else t[:, None]
    if q2.shape[1] != t2.shape[1]:
        raise ValueError(f"channel mismatch: query {q2.shape[1]} vs series {t2.shape[1]}")

    # Multi-channel: one MASS pass per channel, combined as a root-sum-of-squares.
    acc = None
    with numba_guard():
        for c in range(q2.shape[1]):
            d = np.asarray(
                stumpy.mass(
                    np.ascontiguousarray(q2[:, c]),
                    np.ascontiguousarray(t2[:, c]),
                    normalize=True,
                    query_idx=query_idx,
                ),
                dtype=float,
            )
            acc = d**2 if acc is None else acc + d**2
    return np.sqrt(acc)


# --------------------------------------------------------------------------- #
# Amplitude
# --------------------------------------------------------------------------- #
def amplitude_profile(series: np.ndarray, window_length: int) -> np.ndarray:
    """Per-window realised move, in log units, for every window of ``series``.

    The distance in :func:`distance_profile` cannot see this: STUMPY z-scores each
    window, so a window that moved 0.01% and one that moved 0.8% are both forced to unit
    variance and end up the same distance apart.  On a price chart those are visually
    opposite -- a flat line and a swing -- so a match chosen purely on the normalised
    distance can be a shape the reader would never have picked.

    This returns the signed net move over each window, which is the component the
    normalised distance discards.  It is a windowed **sum**, so the input must be a
    *difference* series whose units accumulate: pass **raw log returns**, not
    ``return_z``.  Summing a rolling-z rescales every bar by its local volatility, so a
    3-sigma move in a quiet hour and a 1-sigma move in a frantic one both sum to a
    similar total, and the resulting penalty *rewards* wild windows for having been
    wild.  The error is not small: measured on the live archive, summing ``return_z``
    rated a window that moved 3× further than the query as the better match.

    Parameters
    ----------
    series
        ``(n,)`` or ``(n, d)``.  Channel 0 is used.
    window_length
        ``m``; the window spans ``[i, i + m)``.

    Returns
    -------
    ndarray
        ``(n - m + 1,)`` of net log moves.  ``nan`` for any window that *contains* a
        non-finite bar, so callers can count valid windows instead of reading a zero as
        a real "no move" observation.
    """
    s = np.asarray(series, dtype=float)
    if s.ndim == 2:
        if s.shape[1] == 0:
            raise ValueError("series has no channels")
        s = s[:, 0]
    s = s.ravel()
    m = int(window_length)
    if m <= 0 or m > len(s):
        raise ValueError(f"invalid window length {m} for series of length {len(s)}")
    # NaNs are tolerated rather than rejected, because a leading one is unavoidable:
    # the first bar of any return series has no previous close, and dropping warm-up
    # bars upstream leaves it wherever it lands.  A NaN invalidates every window that
    # *contains* it and no others -- the running total is still exact for any window
    # starting after the last bad bar -- so one leading NaN costs at most one window
    # rather than the whole profile.  Rejecting the call instead would make the
    # amplitude term unusable on exactly the frames this package builds.
    bad = ~np.isfinite(s)
    if bad.all():
        raise ValueError("series contains no finite values")
    if bad.any():
        # A window [i, i+m) is unusable iff it contains a bad bar.  A prefix count of
        # bad bars makes this O(n) rather than O(n*m).
        prefix = np.concatenate(([0], np.cumsum(bad)))
        contains_bad = (prefix[m:] - prefix[:-m]) > 0
    else:
        contains_bad = np.zeros(len(s) - m + 1, dtype=bool)
    # Bad bars contribute 0 to the running total so the sum itself stays finite, and
    # are excluded from every window result by the mask above.
    csum = np.concatenate(([0.0], np.cumsum(np.where(bad, 0.0, s))))
    total = csum[m:] - csum[:-m]
    total[contains_bad] = np.nan
    return total



# --------------------------------------------------------------------------- #
# Batch profile (cacheable, §S)
# --------------------------------------------------------------------------- #
@dataclass
class ProfileResult:
    """A cached matrix profile plus the lookups the UI needs.

    Attributes
    ----------
    profile
        ``(n - m + 1, 4)`` exactly as :func:`stumpy.stump` returns it.  **Column 0 is
        the distance, column 1 the nearest-neighbour index**, columns 2-3 the left and
        right indices that §U1's chains consume.  PLAN.md §S states "column 1 is the
        nearest-neighbour distance"; that is wrong and was corrected against the
        installed library (see §BR).  Row ``i`` corresponds to window start ``i``, so a
        start index is simply ``arange(n_windows)``.
    length
        The ``m`` this profile was built at.  A profile is valid only for this length,
        which is the §T constraint made explicit rather than discovered at query time.
    discords
        Indices into ``profile`` ordered by *descending* distance -- the anomalies.
    """

    profile: np.ndarray
    length: int
    series_length: int
    discords: Optional[np.ndarray] = None

    @property
    def starts(self) -> np.ndarray:
        """Window start index of each profile row.

        A matrix profile row is positional: row ``i`` *is* the window starting at ``i``.
        (There is no start column to read -- see the class docstring.)
        """
        return np.arange(self.n_windows, dtype=np.int64)

    @property
    def distances(self) -> np.ndarray:
        """Nearest-neighbour distance for every window (profile column 0)."""
        return np.asarray(self.profile[:, 0], dtype=float)

    @property
    def indices(self) -> np.ndarray:
        """Nearest-neighbour index for every window (profile column 1)."""
        return np.asarray(self.profile[:, 1], dtype=np.int64)

    @property
    def n_windows(self) -> int:
        return int(len(self.profile))

    def as_dict(self) -> dict:
        return {
            "length": self.length,
            "n_windows": self.n_windows,
            "series_length": self.series_length,
        }


def profile(series: np.ndarray, length: int) -> ProfileResult:
    """Compute the full matrix profile of ``series`` at window ``length``.

    §S makes this a *batch* artefact, never an on-demand computation: at ~490k bars it
    costs minutes on a laptop, where the per-query :func:`distance_profile` costs
    milliseconds.  Caching one profile per canonical length is what makes it affordable.
    """
    series = np.asarray(series, dtype=float).ravel()
    if length <= 0 or length > len(series):
        raise ValueError(f"invalid window length {length} for series of length {len(series)}")
    if not np.isfinite(series).all():
        raise ValueError("series contains non-finite values")

    with numba_guard():
        mp = stumpy.stump(series, length)
    res = ProfileResult(
        profile=np.asarray(mp, dtype=float), length=length, series_length=len(series)
    )
    # Discords are ranked from the distance column directly.  STUMPY ships no
    # `discords()` helper in 1.14.x, and the ranking is a plain argsort -- there is no
    # reason to depend on a function that may not exist in the installed version.
    d = res.distances
    finite = np.where(np.isfinite(d))[0]
    if finite.size:
        res.discords = finite[np.argsort(-d[finite], kind="stable")].astype(np.int64)
    else:  # pragma: no cover - requires an entirely degenerate profile
        res.discords = None
    return res


def top_matches(
    res: ProfileResult,
    *,
    k: int = 10,
    nms_separation: Optional[int] = None,
) -> list:
    """Nearest-neighbour matches from a cached profile, after suppression.

    Reads column 1 rather than re-scoring, so re-ranking for the UI is cheap.  The
    percentile is taken against the full profile, keeping §E's "report a rank, not a
    bare distance" rule intact on the cached path too.  Any non-finite distance (a
    window shorter than the profile, or a degenerate input) is kept out of the
    percentile population, so one bad window cannot inflate every reported rank.
    """
    # Local import: matching imports this module at top level, so the reverse
    # edge would be circular.  This is the one direction that must stay lazy.
    from .matching import Match, non_max_suppression  # noqa: PLC0415

    if res.n_windows == 0:
        return []
    sep = res.length if nms_separation is None else nms_separation
    starts, dists = res.starts, res.distances
    finite = np.isfinite(dists)
    population = dists[finite]
    chosen = non_max_suppression(starts, np.where(finite, dists, np.inf), sep, k)

    out = []
    for i in chosen:
        d = float(dists[i])
        s = int(starts[i])
        pct = float((population <= d).mean()) if population.size and np.isfinite(d) else float("nan")
        out.append(Match(start=s, stop=s + res.length, distance=d, percentile=pct))
    return out


# --------------------------------------------------------------------------- #
# Discords
# --------------------------------------------------------------------------- #
def discord_report(series: np.ndarray, length: int, *, top: int = 20) -> dict:
    """Rank the most *unlike* windows in the archive.

    §S: the same pass that answers "what matched?" also answers "what did not?".  The
    largest distances are anomalous stretches, which doubles as the archive-quality
    signal §U4 asks for -- and costs nothing extra, since the profile already exists.
    """
    res = profile(series, length)
    starts, dists = res.starts, res.distances
    if res.discords is None or len(res.discords) == 0:
        return {
            "length": length,
            "starts": np.empty(0, dtype=np.int64),
            "distances": np.empty(0, dtype=float),
            "indices": np.empty(0, dtype=np.int64),
        }

    idx = res.discords[: min(top, len(res.discords))]
    idx = idx[(idx >= 0) & (idx < len(starts))]
    return {
        "length": length,
        "starts": starts[idx],
        "distances": dists[idx],
        "indices": idx,
    }


# --------------------------------------------------------------------------- #
# Motifs -- the most repeated pattern
# --------------------------------------------------------------------------- #
def _window_std(series: np.ndarray, length: int) -> np.ndarray:
    """Per-window standard deviation of every length-``length`` window.

    A window with (near-)zero variance has no shape: STUMPY scores two constant
    windows as distance 0, so a flat stretch would always win a closest-pair
    search while saying nothing.  Callers use this to keep such windows out of
    candidacy.  Computed from prefix sums, so it costs O(n) rather than O(n*m).
    """
    s = np.asarray(series, dtype=float).ravel()
    m = int(length)
    csum = np.concatenate(([0.0], np.cumsum(s)))
    csq = np.concatenate(([0.0], np.cumsum(s * s)))
    total = csum[m:] - csum[:-m]
    total_sq = csq[m:] - csq[:-m]
    var = total_sq / m - (total / m) ** 2
    return np.sqrt(np.maximum(var, 0.0))


def motif_max_distance(length: int) -> float:
    """Largest normalised distance that still counts as a repetition, at ``length``.

    STUMPY's distance is the Euclidean distance between two z-scored windows,
    so it grows with the square root of the window length: two unrelated
    windows sit near ``sqrt(2 * length)``, and a genuine repeat sits far
    below that.  A fixed cutoff would therefore be strict at short lengths
    and meaningless at long ones.  The gate is linear in length instead --
    ``0.013 * length`` -- which is 0.65 at 50 bars and 1.25 at ~100 bars, and
    keeps the same per-bar tolerance at every length: a match must agree to
    within roughly a tenth of a standard deviation per bar, on average.

    This is the line between "the archive repeated this shape" and "this is
    merely the closest pair that happens to exist".  Every length has a
    closest pair by construction; without a gate, the least-bad pair on
    noise would be reported as a motif.
    """
    return 0.013 * int(length)


def motif_report(
    series: np.ndarray,
    length: int,
    *,
    top: int = 5,
    min_separation: Optional[int] = None,
    max_distance: Optional[float] = None,
) -> dict:
    """Rank the most repeated patterns: the closest pairs of windows in ``series``.

    A matrix profile already answers this question.  Row ``i`` holds window ``i``'s
    nearest neighbour and the distance to it, so the smallest distance in the profile
    *is* the closest pair of windows anywhere in the series -- the most repeated
    pattern of this length, in the matrix-profile literature's sense of a motif.
    This function reads that ranking off one :func:`profile` pass rather than
    re-scoring anything.

    Three corrections keep the ranking honest:

    * **Pairs are unordered and counted once.**  A mutual nearest-neighbour pair
      appears twice in the profile (once from each end); the second sighting is the
      same evidence, not a second pattern.
    * **The two windows must not overlap.**  ``min_separation`` defaults to one full
      window length -- the same strict margin as :func:`excl_zone_for` -- so a pair
      is two distinct occurrences, never a window and its own shifted copy.
    * **Flat windows are not candidates.**  A constant window has no shape, and
      STUMPY scores any two of them as distance 0, so without this guard the
      "most repeated pattern" of a quiet archive would be two stretches of nothing.
      A window is flat when its standard deviation is zero (or non-finite); the
      *partner* must be non-flat too, since a flat window's nearest neighbour is
      meaningless however it was reached.

    Parameters
    ----------
    series
        The 1-D series to search.  Multi-channel input is not accepted: a motif is
        a statement about one series, and the caller picks the channel.
    length
        Window length ``m``, in bars.
    top
        How many distinct pairs to return, closest first.
    min_separation
        Minimum gap between the two starts of a pair.  Defaults to ``length``.
    max_distance
        Largest distance that still counts as a repetition.  Pairs farther
        apart than this are dropped, so the result can be empty even though a
        closest pair exists.  ``None`` (the default) applies
        :func:`motif_max_distance` for this length.

    Returns
    -------
    dict with ``length``, ``n_windows``, ``pairs``, ``percentile`` and
    ``max_distance``:

    ``pairs``
        List of ``(start_a, start_b, distance)`` tuples, ``start_a < start_b``,
        closest first.  Empty when no two non-flat, non-overlapping windows
        repeat within ``max_distance``.
    ``percentile``
        The motif distance's percentile against the full profile -- the share of
        all windows whose nearest neighbour is at least as close.  ``nan`` when
        there is no pair to rank.
    ``max_distance``
        The gate that was applied, echoed so a caller can report it without
        recomputing it.
    """
    s = np.asarray(series, dtype=float).ravel()
    m = int(length)
    if m <= 0:
        raise ValueError(f"invalid window length {m}")
    gate = motif_max_distance(m) if max_distance is None else float(max_distance)
    if len(s) < 2 * m:
        # Two non-overlapping windows cannot exist, so there is no pair to find.
        # Reported as an empty result rather than raised: "too short to repeat"
        # is a finding about the archive, not a programming error.
        return {
            "length": m,
            "n_windows": max(0, len(s) - m + 1),
            "pairs": [],
            "percentile": float("nan"),
            "max_distance": gate,
        }
    if not np.isfinite(s).all():
        raise ValueError("series contains non-finite values")

    sep = m if min_separation is None else int(min_separation)
    res = profile(s, m)
    dists = res.distances
    nn = res.indices
    stds = _window_std(s, m)
    shaped = np.isfinite(stds) & (stds > 0.0)

    finite = np.isfinite(dists)
    population = dists[finite]

    seen: set = set()
    pairs: list = []
    # Ascending distance is the ranking; a stable sort keeps ties in start order,
    # so equal-distance pairs report deterministically.
    for i in np.argsort(np.where(finite, dists, np.inf), kind="stable"):
        if len(pairs) >= int(top):
            break
        i = int(i)
        if not finite[i] or not shaped[i]:
            continue
        if float(dists[i]) > gate:
            # Ascending order: nothing further down the list can pass either.
            break
        j = int(nn[i])
        if j < 0 or j >= len(nn) or j == i:
            continue
        if not shaped[j]:
            continue
        a, b = (i, j) if i < j else (j, i)
        if b - a < sep:
            continue
        if (a, b) in seen:
            continue
        seen.add((a, b))
        pairs.append((a, b, float(dists[i])))

    percentile = float("nan")
    if pairs and population.size:
        percentile = float((population <= pairs[0][2]).mean())
    return {
        "length": m,
        "n_windows": res.n_windows,
        "pairs": pairs,
        "percentile": percentile,
        "max_distance": gate,
    }


def motif_occurrences(
    series: np.ndarray,
    length: int,
    start: int,
    *,
    top: int = 10,
    min_separation: Optional[int] = None,
    max_distance: Optional[float] = None,
) -> list:
    """Every occurrence of one window's shape elsewhere in ``series``, closest first.

    Scores the window at ``start`` against every window of ``series`` with
    :func:`distance_profile` -- the same per-query path the matcher uses -- then
    keeps the temporally separated survivors via
    :func:`timeseries.matching.non_max_suppression`.  The window itself and its
    overlapping neighbours are excluded by that separation, so the result is the
    *other* places this shape happened, never the occurrence it was read from.

    ``max_distance`` gates what counts as an occurrence, exactly as in
    :func:`motif_report`: windows farther than the gate from the query shape
    are not repetitions of it, however close they are relative to the rest of
    the archive.  ``None`` (the default) applies :func:`motif_max_distance`.

    Returns a list of ``(start, distance)`` tuples, closest first.  Empty when
    no other window of this length repeats the shape within the gate.
    """
    # Local import for the same reason as top_matches: matching imports this
    # module at top level, so the reverse edge would be circular.
    from .matching import non_max_suppression  # noqa: PLC0415

    s = np.asarray(series, dtype=float).ravel()
    m = int(length)
    start = int(start)
    if m <= 0 or not 0 <= start <= len(s) - m:
        raise ValueError(
            f"invalid window start {start} for length {m} in series of length {len(s)}"
        )
    if not np.isfinite(s).all():
        raise ValueError("series contains non-finite values")

    sep = m if min_separation is None else int(min_separation)
    gate = motif_max_distance(m) if max_distance is None else float(max_distance)
    query = s[start:start + m]
    dists = distance_profile(query, s, query_idx=start)
    starts = np.arange(len(dists), dtype=np.int64)
    # The query's own neighbourhood is not evidence: suppress everything within
    # one window of the query start before ranking what remains.  Windows past
    # the gate are not repetitions either, so they are suppressed the same way
    # -- the ranking below then only ever sees qualifying occurrences.
    scores = np.where(
        (np.abs(starts - start) >= sep) & (dists <= gate), dists, np.inf)
    chosen = non_max_suppression(starts, scores, sep, int(top))
    # NMS pads its result with inf-scored candidates when fewer than ``top``
    # qualify -- the query itself among them, at distance 0.  Only finite
    # scores are occurrences; everything else was suppressed on purpose.
    return [(int(starts[i]), float(dists[i])) for i in chosen
            if np.isfinite(scores[i])]


def _shaped_mask(series: np.ndarray, length: int) -> np.ndarray:
    """Which length-``length`` windows of ``series`` have a shape at all.

    A window is shaped when its standard deviation is finite and clears a
    floor relative to its own ticker's typical window: ``1e-3`` times the
    median window std.  The relative floor matters at panel scale.  On a
    single series ``std > 0`` suffices, but across 500 tickers a window whose
    price barely moved -- a few ticks of a thin name, repeated because the
    quote did not change -- has a tiny but non-zero std, and two such windows
    z-score to the *same* shape at distance ~0.  Measured on the live daily
    archive, the closest pair in the database at 10 bars is exactly that: two
    windows of AES with std 1.5e-4 against a median window std of 1.7e-2.
    """
    stds = _window_std(series, length)
    shaped = np.isfinite(stds) & (stds > 0.0)
    if shaped.any():
        floor = 1e-3 * float(np.median(stds[shaped]))
        shaped &= stds >= floor
    return shaped


def panel_motif_report(
    panel: dict,
    anchor_ticker: str,
    length: int,
    *,
    top: int = 50,
    max_distance: Optional[float] = None,
    channel: int = 1,
) -> dict:
    """Find the anchor ticker's most repeated pattern, then search it everywhere.

    The cross-sectional twin of :func:`motif_report`, anchored on one ticker.
    The question is not "what is the most repeated pattern among all tickers
    against all tickers" -- that is an all-pairs search over millions of
    windows, and it is not an interactive computation.  It is: *this* ticker's
    most repeated shape, and every place that shape occurs in the whole
    database.  Two stages:

    1. **Anchor.**  The anchor ticker's own matrix profile
       (:func:`profile`) gives its closest pair of non-overlapping, shaped
       windows -- the same ranking :func:`motif_report` reads, but taken
       *ungated*: the closest shaped pair is the anchor whether or not it
       clears the gate.  The gate is a statement about what counts as a
       repetition, and at short lengths real archives rarely clear it within
       one ticker (measured on the daily panel: AAPL's closest shaped pair is
       0.187 at 10 bars against a 0.13 gate, 0.975 at 50 against 0.65), yet
       the same shape can still occur within the gate in another ticker.
       Gating the anchor would report "no pattern" for a ticker whose shape
       the database plainly repeats.  The anchor pair's distance is reported
       separately, so the reader can see whether the anchor itself repeated
       within its own tape.
    2. **Database scan.**  The anchor window (at the pair's first start) is
       scored against every ticker with :func:`distance_profile` -- one query
       against the whole panel, O(panel) rather than O(candidates x panel).
       Hits must be shaped (see :func:`_shaped_mask`), within the gate
       (:func:`motif_max_distance` by default), and -- in the anchor ticker
       itself -- outside the anchor window's own neighbourhood, so the query
       never matches itself or its shifted copies.  Per ticker the hits are
       non-maximum suppressed at one window of separation, then pooled
       closest-first across the database.

    Windows never straddle a ticker boundary, because every scoring pass runs
    inside one contiguous series.  Tickers shorter than ``length`` are
    skipped: a query longer than the series has no windows to score.

    Parameters
    ----------
    panel
        ``{ticker: (matrix, frame)}`` as :func:`timeseries.panel.build_panel`
        returns.  Only the matrix is read; the frame rides along so callers
        can hand the mapping over unchanged.
    anchor_ticker
        The ticker whose most repeated pattern anchors the search.  Must be
        present in ``panel`` with at least ``2 * length`` bars.
    length
        Window length ``m``, in bars.
    top
        How many occurrences to return, closest first.
    max_distance
        Largest distance that still counts as a repetition in the database.
        ``None`` (the default) applies :func:`motif_max_distance` for this
        length.  The anchor pair is *not* gated by it (see above).
    channel
        Feature channel to score.  ``1`` is ``path_z``, the drawn price path.

    Returns
    -------
    dict with ``length``, ``n_windows``, ``n_tickers``, ``anchor``,
    ``occurrences`` and ``max_distance``:

    ``anchor``
        ``(start_a, start_b, distance)`` -- the anchor ticker's closest pair
        of shaped, non-overlapping windows, ungated.  ``None`` when the
        anchor ticker holds no such pair (too short, or every window flat).
    ``occurrences``
        List of ``(ticker, start, distance)`` tuples, closest first: every
        place the anchor shape occurs in the database within the gate,
        non-maximum suppressed per ticker.  The anchor's own pair partner
        appears here when it is within the gate, as does any other ticker's
        window.  Empty when the shape repeats nowhere within the gate.
    ``n_windows``
        Total windows scored across the database.
    ``n_tickers``
        Tickers long enough to score.
    """
    # Local import for the same reason as motif_occurrences: matching imports
    # this module at top level, so the reverse edge would be circular.
    from .matching import non_max_suppression  # noqa: PLC0415

    m = int(length)
    if m <= 0:
        raise ValueError(f"invalid window length {m}")
    gate = motif_max_distance(m) if max_distance is None else float(max_distance)

    def _series(ticker: str) -> Optional[np.ndarray]:
        entry = panel.get(ticker)
        if entry is None:
            return None
        matrix = np.asarray(entry[0], dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] <= channel:
            return None
        series = np.ascontiguousarray(matrix[:, channel], dtype=float)
        return series if np.isfinite(series).all() else None

    anchor_series = _series(anchor_ticker)
    if anchor_series is None or len(anchor_series) < 2 * m:
        return {
            "length": m,
            "n_windows": 0,
            "n_tickers": 0,
            "anchor": None,
            "occurrences": [],
            "max_distance": gate,
        }

    # ---- Stage 1: the anchor ticker's closest shaped pair (ungated) ------- #
    res = profile(anchor_series, m)
    dists = res.distances
    nn = res.indices
    shaped = _shaped_mask(anchor_series, m)
    finite = np.isfinite(dists)
    anchor = None
    for i in np.argsort(np.where(finite, dists, np.inf), kind="stable"):
        i = int(i)
        if not finite[i] or not shaped[i]:
            continue
        j = int(nn[i])
        if j < 0 or j >= len(nn) or j == i or not shaped[j]:
            continue
        a, b = (i, j) if i < j else (j, i)
        if b - a < m:
            continue
        anchor = (a, b, float(dists[i]))
        break
    if anchor is None:
        return {
            "length": m,
            "n_windows": int(res.n_windows),
            "n_tickers": 0,
            "anchor": None,
            "occurrences": [],
            "max_distance": gate,
        }

    # ---- Stage 2: score the anchor shape against the whole database ------- #
    query = np.ascontiguousarray(anchor_series[anchor[0]:anchor[0] + m],
                                 dtype=float)
    occurrences: list = []
    n_windows = 0
    n_tickers = 0
    for ticker in sorted(panel):
        series = _series(ticker)
        if series is None or len(series) < m:
            continue
        n_tickers += 1
        n_windows += len(series) - m + 1
        dp = distance_profile(query, series)
        if not dp.size:
            continue
        scores = np.where(
            _shaped_mask(series, m) & np.isfinite(dp) & (dp <= gate), dp, np.inf)
        if ticker == anchor_ticker:
            # The query's own neighbourhood is not evidence: suppress every
            # window within one window of the anchor start, so the anchor
            # never matches itself or a shifted copy of itself.  The pair
            # partner sits at least one window away and survives.
            starts = np.arange(len(dp))
            scores = np.where(np.abs(starts - anchor[0]) >= m, scores, np.inf)
        starts = np.arange(len(dp), dtype=np.int64)
        chosen = non_max_suppression(starts, scores, m, int(top))
        for idx in chosen:
            if np.isfinite(scores[idx]):
                occurrences.append(
                    (ticker, int(starts[idx]), float(dp[idx])))

    occurrences.sort(key=lambda hit: hit[2])
    return {
        "length": m,
        "n_windows": int(n_windows),
        "n_tickers": int(n_tickers),
        "anchor": anchor,
        "occurrences": occurrences[:int(top)],
        "max_distance": gate,
    }
