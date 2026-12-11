# QQQ 1-Minute Time Series Pattern Matching Plan

> **Superseded in part.** This plan was written for a 1-minute-only package, and the
> sections below still describe that. A second resolution (`1d`) was added later —
> see **Part VII / §BZ**, which records what had to be renamed, which calibrations
> turned out not to transfer, and why the resolution-dependent numbers now live in one
> table rather than as literals.

## 1. Data Acquisition (Yahoo Finance)
- **Ticker**: QQQ (Invesco QQQ Trust) — now *any* ticker
- **Interval**: 1 minute (`interval="1m"`) — now also daily (`interval="1d"`)
- **Source**: `yfinance` Python library
- **Storage**: SQLite / Parquet / CSV in `data/raw/qqq_1m/`
- **Schedule**: Daily download after market close (4:00 PM ET) or real-time stream

## 2. Data Pipeline
```
Yahoo Finance (1m) → Download → Clean (handle gaps, splits) → Store (Parquet) → Feature Extract
```

## 3. Pattern Matching Strategy (Refined)
Instead of vague "find a match," define concrete similarity metrics:

### A. Shape-Based Matching
- **Dynamic Time Warping (DTW)**: Compare current 30-min / 60-min window against historical windows
- **Normalized Cross-Correlation**: Find historical periods with similar price trajectory

### B. Feature-Based Matching
Extract features per window:
- Return % (mean, std)
- Volume profile
- Volatility (std of returns)
- Trend slope (linear regression)
- RSI / MACD snapshot

Then use **k-NN** or **cosine similarity** to find closest historical windows.

### C. Anomaly / Regime Detection
- Compare current 1-minute pattern to rolling 30-day baseline
- Flag when current trajectory deviates > 2σ from historical mean path

## 4. Implementation Steps
1. `src/download.py` — Fetch QQQ 1m data (last 60 days max from Yahoo)
2. `src/store.py` — Append to `data/qqq_1m.parquet`
3. `src/features.py` — Compute rolling features (5m, 15m, 30m windows)
4. `src/match.py` — DTW / cosine similarity against historical database
5. `src/visualize.py` — Plot current window + top-3 historical matches

## 5. Key Constraints
- Yahoo Finance 1m data: max 7 days history for free tier; plan for daily incremental storage
- Handle market hours only (9:30 AM – 4:00 PM ET)
- Account for splits/dividends (`auto_adjust=True`)

## 6. Interactive GUI (Streamlit + Plotly)
Full graphical interface for exploration and matching.

### Framework
- **Streamlit**: Fast web-based interactive dashboard
- **Plotly**: Interactive charts (zoom, pan, hover tooltips)

### Layout & Components
- **Sidebar**: Ticker input, window size slider (5m/15m/30m/60m), match method select (DTW / Cosine / Cross-Correlation), historical depth slider, Refresh / Match buttons
- **Tab A — Price Chart**: Interactive candlestick/line chart with rolling mean and Bollinger Bands; hover shows price, volume, timestamp
- **Tab B — Pattern Match Explorer**: Removed. Match results are shown only on the Price tab's compact match panel.
- **Tab C — Feature & Anomaly Monitor**: Real-time feature cards (return %, vol, RSI, slope); anomaly gauge (green/yellow/red) vs. 30-day baseline; histogram of current feature vs. historical distribution
- **Actions**: Download latest data, run similarity search, export matches as CSV/PNG

### New Files
- `app.py` — Streamlit entry point
- `src/ui/components.py` — Reusable widgets
- `src/ui/state.py` — Cached session state

### Updated Stack
```
streamlit
plotly
yfinance
pandas
numpy
scipy
scikit-learn
pyarrow
```

---

# PART II — REVIEW & REFINEMENTS (v2)

## A. Honest Critique of v1

The v1 plan is directionally right but has five structural weaknesses that would
produce a dashboard that *looks* informative and is statistically worthless.

| # | Problem | Why it matters | Fix |
|---|---------|----------------|-----|
| 1 | **"Find a match" has no defined purpose** | Showing 3 pretty historical charts satisfies curiosity but produces no decision. | Define the output as a **conditional forecast distribution** (see §D) |
| 2 | **7-day 1m history is a fatal data ceiling** | ~2,700 bars ≈ 7 sessions of patterns. You cannot find meaningful analogues in 7 days of history. | Persistent daily archival; treat the DB as the product (see §B) |
| 3 | **Top-K match search always finds a "perfect" match** | With ~20k candidate windows, the minimum distance is tiny *by construction*. This is the multiple-comparisons trap. | Report **empirical p-values / percentile rank**, not raw distance (see §E) |
| 4 | **Brute-force DTW is O(N·L²)** | 20k windows × 60×60 cost matrix = ~72M ops per query. Unusable interactively. | **Matrix profile** (STOMP) for the scan + DTW only on top-K (see §C) |
| 5 | **Matching on raw price levels / unnormalised shape** | QQQ at \$400 vs \$600 makes every match "different"; raw 1m is mostly microstructure noise. | **z-normalised log-returns**, and **resample to 5m/15m** for matching (§C) |

Two further risks not addressed in v1:
- **yfinance retro-adjusts history.** Bars fetched today may not equal bars fetched last month
  (dividend/split backfill). Mixing them silently corrupts the archive. → store a
  **content fingerprint** per session (§B).
- **Adjacent windows overlap.** A 60-bar window at stride 5 shares 55 bars with its
  neighbour, so the "top 3 matches" are often the same moment counted three times.
  → **non-maximum suppression** on match timestamps (§C).

## B. Refined Data Layer

**Volume reality check**
```
390 bars/session × 252 sessions ≈ 98,280 bars/year
5 years ≈ 490,000 bars ≈ 30–50 MB in Parquet
```
That is small. Store everything, in DuckDB, and the problem is tractable.

- **Layout**: partitioned Parquet `data/qqq_1m/date=YYYY-MM-DD/part.parquet` + a DuckDB
  catalog over it. Day partitions make re-fetch and integrity checks cheap.
- **Canonical form**: UTC-indexed, tz-aware; `open, high, low, close, volume`; sorted;
  deduplicated; **index is unique** (enforced).
- **Fingerprint**: `hash(date || ohlcv)` per session stored in `data/manifest.csv`.
  On re-fetch, if the hash changed, flag the day as *revised* rather than silently
  overwriting.
- **Quality gate** (per session, fail loudly):
  - bar count vs. expected 390 ± tolerance
  - no bars outside 09:30–16:00 ET
  - no 5+ minute gaps (halt detector)
  - no zero/negative prices; volume not all-zero
  - DST transition days handled explicitly
- **Corporate actions**: keep both `raw` and `adjusted` OHLC. Intraday adjusted bars are
  approximate — use adjusted for returns, raw for display.
- **Sources**: Yahoo for prototyping. If the archive must exceed ~1 year of 1m, plan a
  real feed (Polygon / Alpaca / IBKR) — Yahoo will not carry it.

## C. Refined Matching Engine (three-stage funnel)

```
Query window (z-normalised returns)
   │
   ├─ Stage 1: COARSE PRE-FILTER  (cheap feature vectors, matrix-profile on
   │           downsampled series) → top ~500 candidate windows
   ├─ Stage 2: FINE SCORE         (DTW / SBD on the 500 only) → top ~50
   └─ Stage 3: NMS + DIVERSIFY    (suppress overlapping timestamps) → top ~10
```

**Stage 1 — the workhorse: Matrix Profile**
- Tool: `stumpy` (`stump` / `matrix_profile`), near-linear via SIMD, optional GPU.
- Acts as an exact "best-match distance for every window" oracle — one pass gives
  distances for the *whole* archive, not just the current query.
- Use it for **two jobs**: (a) top-K retrieval, (b) **discord discovery** — the
  highest-distance windows *are* the anomalies, for free.

**Stage 2 — precise scoring on survivors**
- **DTW** with Sakoe–Chiba band (radius ≈ 10% of L) — banded DTW is O(L·band), not O(L²).
- **Shape-based similarity (SBD)** as a cheap, rotation/scale-robust alternative.
- **Correlation / cosine** on feature vectors (fast, coarse — good for triage only).

**Stage 3 — hygiene**
- **NMS**: reject any candidate whose start timestamp is within ±L bars of an
  already-accepted match.
- **Same-day exclusion**: never match a window against its own session or the previous
  5 sessions — adjacent regimes are not independent evidence.
- **Volatility-regime filter**: only compare windows whose realised vol is within
  ±30% of the query. A calm-window match against a crisis window is spurious.

**Normalisation (non-negotiable)**
- Match on **log returns**, not prices.
- **z-normalise** each window (subtract mean, divide by std) so shape is compared,
  independent of level and scale.
- Optionally match on a **multi-scale representation** — the same window at 1m/5m/15m —
  so a match must agree across horizons or be penalised.

## D. The Output That Actually Matters

Two tiers, clearly separated in the UI so the weaker one is never mistaken for the stronger:

**Tier 1 — Exemplars (exploratory, weak inference)**
Top-N historical analogues with their charts. Useful for *"has this happened before?"*
and for building intuition. Statistically, N=3 tells you almost nothing.

**Tier 2 — Conditional forecast distribution (the real product)**
Aggregate **all** matches above a similarity threshold, and report what happened *next*:

For each horizon $h \in \{5, 15, 30, 60\}$ minutes, over the matched set $M$:

$$\hat{r}_h = \frac{1}{|M|}\sum_{i \in M} r_{i,\,i+h}
\qquad
\text{std}_h = \sqrt{\frac{1}{|M|}\sum_{i \in M}\left(r_{i,i+h} - \hat{r}_h\right)^2}$$

$$\text{t-stat}_h = \frac{\hat{r}_h}{\text{std}_h / \sqrt{|M|}}$$

with a **permutation test** for significance (shuffle the match labels, recompute) and
a **bootstrap CI** on $\hat{r}_h$.

Then compare against the **unconditional baseline** — the same statistic over *random*
windows of the same length. The lift

$$
\text{Lift}_h = \frac{\hat{r}_h^{\text{matched}}}{\hat{r}_h^{\text{random}}}
$$

is the only number that answers *"did matching actually add information?"*

**Reporting requirement**: an unconditional baseline shown side-by-side with every
forecast. Without it, any pattern will appear predictive by construction.

## E. Statistical Rigor Additions

- **Empirical p-value, not raw distance.** Report the query's percentile rank among all
  candidate distances: $p = \frac{|\{d_i \le d_{\text{query}}\}|}{N}$. Display
  "top 0.4% of 19,644 windows", not "distance 0.83".
- **Multiple-comparison correction** on the number of windows searched (Bonferroni or
  FDR), reported alongside the p-value.
- **Forward returns must not overlap the query window** — the horizon $h$ must start at
  or after the query's last bar.
- **Placebo / negative-control test**: run the whole pipeline on synthetic random-walk
  data of the same volatility. If it "finds significant patterns" there, the pipeline
  is broken. This is the single highest-value test in the project.
- **Sample-size honesty**: suppress the forecast entirely when $|M| < 30$; label it
  *"insufficient evidence"* rather than printing a confident number.
- **Survivorship / regime bias**: the archive spans different macro regimes. Tag each
  match with its regime (VIX bucket, trend regime) so users can see whether a match is
  from a comparable world.

## F. UI Refinements

- **Tab D — Forecast**: the conditional distribution from §D. Fan chart of forward-return
  quantiles per horizon, lift-vs-baseline bars, permutation p-value, and a hard
  *"insufficient evidence"* state when $|M| < 30$.
- **Tab B upgrade**: Removed with the Matches tab. Match results are shown only on the Price tab's compact match panel.
- **Matrix profile strip** under the main chart — a heatmap of "how unusual is each
  moment in the archive", with the current bar highlighted. This is the anomaly view,
  and it comes almost free from Stage 1.
- **Session state**: `st.cache_data` keyed on `(ticker, last_date, window, method)`;
  cache the matrix profile itself, not just the raw frame — it is the expensive object.
- **Background refresh**: `st.fragment(run_every="60s")` to poll during market hours,
  guarded by a market-hours check.
- **Provenance badge**: every chart shows the fingerprint of the data it came from, so
  revised vendor data is visible rather than silent.

## G. Validation & Backtesting

Before trusting any output, the harness must answer:

1. **Does matching beat random?** (lift vs. baseline, per horizon)
2. **Is it stable out-of-sample?** Train on 2019–2023, test on 2024–2025.
3. **Does it survive costs?** Apply realistic spread + commission on 1m QQQ.
4. **Does it survive the placebo test?** (§E)
5. **Is it just volatility?** Regress the "signal" on realised vol — if it vanishes,
  there is no pattern, only a volatility proxy.

Report results in a persistent `results/` table so regressions are visible over time.

## H. Revised Roadmap

| Phase | Deliverable | Gate to pass next phase |
|-------|-------------|--------------------------|
| **0** | `requirements.txt`, project scaffold, config | `make setup` runs clean |
| **1** | Downloader + quality gate + fingerprints + DuckDB store | 30 sessions archived, 0 gate failures |
| **2** | Feature/normalisation library + unit tests | z-score and resample verified on known input |
| **3** | Matrix-profile scan + DTW top-K + NMS | Placebo test returns no false positives |
| **4** | Conditional forecast + permutation test + baseline | Lift measured and reported honestly |
| **5** | Streamlit dashboard (Tabs A–D) | Cached, responsive at 500k bars |
| **6** | Backtest harness + walk-forward validation | Out-of-sample results recorded |
| **7** | *(optional)* live feed migration, alerting | — |

Phases 0–2 are unglamorous and are where most of the correctness lives. Do not skip to 5.

## I. Stack (final)

```
# data
yfinance, pandas, numpy, pyarrow, duckdb
# matching
stumpy            # matrix profile (SIMD/GPU) — the core primitive
scipy             # FFT-based correlation, stats
scikit-learn      # k-NN on feature vectors, scaling
# stats
statsmodels       # regression, multiple-comparison correction
# ui
streamlit, plotly
# dev
pytest, ruff
```

## J. Residual Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Yahoo 1m history is genuinely limited | Cannot reach multi-year archive on free tier | Design storage layer feed-agnostic from day one; migrate to Polygon/Alpaca/IBKR later |
| yfinance silently revises history | Corrupt archive, irreproducible results | Per-session fingerprints + manifest (§B) |
| Pattern matches are largely spurious | Project produces confident nonsense | Mandatory placebo test (§E) + baseline comparison (§D) |
| Vendor rate limits / IP concerns | Intermittent failures | Exponential backoff, caching, on-disk resume |
| 1m microstructure noise dominates | Matches are noise | Match on resampled 5m/15m; require multi-horizon agreement |

## K. Immediate Next Step
Phase 0: `requirements.txt`, `pyproject.toml`, `config.yaml`, and the DuckDB schema —
with the storage layer written feed-agnostic so a future data source is a config change,
not a rewrite.

---

# PART III — Manual Window Selection (query-by-example)

**Yes — this is the right primary UX, and it should replace "current window" as the
default query mode.** It is also strictly harder than the v2 plan assumed, because the
query now lives *inside* the search space.

## L. Selection Mechanics

Three mechanisms, in order of preference:

1. **Box-select on the chart (primary).** Plotly box/lasso selection over the x-axis,
   captured in Streamlit via selection events (Streamlit ≥ 1.35):
   ```python
   st.plotly_chart(fig, on_select="rerun", selection_mode=("box", "lasso"), key="wsel")
   # event.selection.box[0].x -> (t_start, t_end) in bar timestamps
   ```
   Native feel, no extra widgets, works on any Plotly trace. Requires `key=` so
   Streamlit can distinguish selection events from reruns.
2. **Explicit range inputs (fallback).** Two `st.datetime_input` widgets (with
   `step=60`, market-hours bounded) plus an optional `st.slider` over bar indices for
   coarse scrubbing. Always keep these available — box-select is unusable on small
   screens and breaks under Streamlit re-render.
3. **Session-based picker.** "Use last session", "Use last 30 minutes", "Use today
   10:00–10:45". Cheap presets that make the feature testable without precise aiming.

**Snapping (mandatory):** selection endpoints are continuous timestamps; bars are
discrete. Snap to nearest bar index, require the snapped range to be ≥ minimum length
(e.g. 15 bars), and warn if the selection contains gaps — a window spanning a halt is
not a comparable pattern.

## M. The Self-Match Problem (the critical correction)

A manually selected window is embedded in the archive being searched. The naive pipeline
returns that exact window as the top match at distance ≈ 0, and its neighbours as #2 and
#3. Three defenses, all required:

1. **Exclusion zone.** Reject any candidate whose bar span *overlaps* the query span,
   with a margin of one full window length on each side. Query at $[t_0, t_0+L]$ →
   exclude $[t_0 - L,\ t_0 + 2L]$.
2. **Neighbour decay.** Even outside the zone, temporally adjacent windows share most of
   their bars. Re-weight distance by a temporal penalty
   $$d_{\text{adj}}(i) = d(i)\cdot\left(1 + \lambda\,\exp\left(-\frac{\Delta t_i}{L}\right)\right)$$
   or simply let NMS (§C, Stage 3) suppress them.
3. **Diagnostic, not silence.** When the top match is excluded, *tell the user* on the
   chart ("self-match at 09:42 suppressed") rather than silently dropping it. Silent
   suppression looks like a bug and erodes trust in the tool.

## N. Query Normalization Becomes the Whole Game

A hand-picked window has an arbitrary level, scale, and length. Every knob must be
explicit and user-visible, because it silently determines the results:

| Control | Options | Default |
|---|---|---|
| Target | log returns \| z-normalised returns \| raw price | z-normalised returns |
| Resample | 1m / 5m / 15m | 5m |
| Volatility scaling | absolute \| divide by window σ | absolute |
| Time-warp | none / banded DTW | none (strict) |
| Length | query length (locked) \| user-chosen | locked to selection |

**Offer a "same-length" toggle.** Matching a 45-bar selection against 60-bar windows
requires resampling or DTW — both change what counts as a match. Locking length by
default keeps the comparison honest and makes the distance interpretable.

## O. Pattern Library — the real payoff of manual selection

This is the feature that turns the tool from a toy into something reusable:

- **Save** any selected window as a named, fingerprinted template (`templates/`
  in DuckDB: `template_id, name, created_at, bar_start, bar_end, n_bars, sha256,
  notes, tags`).
- **Store the normalised series**, not just the timestamps — so a template survives
  vendor revisions and can be re-matched even after the source day is revised.
- **Annotate** the template with what actually happened next (`outcome_return_h`,
  `max_favorable`, `max_adverse`) so you can later check whether your library of
  "interesting" shapes was actually informative. This is a self-audit mechanism and it
  is cheap.
- **Re-scan**: a "watch" mode that continuously checks new bars against all saved
  templates and surfaces live analogues. This is the daily-use version — *"tell me the
  moment today looks like 2025-04-08."*
- **Consolidation**: when a new match is ≥ 0.98 similar to an existing template, offer to
  merge them. Without this the library silently degenerates into thousands of
  near-duplicate templates.

## P. UI Changes

- **Tab A gains a selection toolbar**: mode toggle (Live / Manual select), selected
  range display, bar count, "Use as query" and "Save as template" buttons.
- **Tab B shows both views side by side**: Removed with the Matches tab. Match results are shown only on the Price tab's compact match panel.
- **Tab E — Library**: grid of saved templates, each expandable to its chart + annotated
  outcome + "find similar" button; drag to reorder/tag; bulk export.
- **Tab D (forecast) accepts any query source** — live window or saved template —
  including a template from the past, which then makes out-of-sample evaluation trivial.

## Q. Edge Cases to Handle Explicitly

| Case | Handling |
|---|---|
| Selection overlaps a halt / missing bars | Warn; offer to shrink to contiguous bars only |
| Selection spans multiple sessions | Disallow by default (overnight gap breaks shape); allow with a visible gap marker |
| Selection longer than archive history | Error with the actual available range |
| Template from a revised vendor day | Hash mismatch → mark template `stale`, re-derive from raw archive if possible |
| Query is itself anomalous (high matrix-profile distance) | Still proceed, but label the forecast `low_confidence` |
| Selection is shorter than the minimum | Disable matching; show why |

## R. Revised Effort

Manual selection adds roughly **1.5 days** over the v2 roadmap, concentrated in §M
(exclusion zones) and §O (template store). It should be scheduled in **Phase 3**, not
Phase 5 — it changes how the matching engine is tested. Write the engine behind a
`Query` dataclass (bar span, normalized series, metadata) from the start so both the
live-window and manual-selection paths share one interface.
---

# PART IV — STUMPY Review (library capabilities & corrections)

Source: [stumpy-dev/stumpy](https://github.com/stumpy-dev/stumpy) (v1.14.1, BSD-3,
NumFOCUS). Deps are **NumPy + Numba + SciPy**; Python 3.10+.

## S. Confirmed: the matrix profile is the right primitive

STUMPY's core pitch matches §C Stage 1 exactly: *"for every subsequence, automatically
identify its nearest neighbor."* `stumpy.stump(T, m)` returns the full matrix profile,
whose **column 1 is already the nearest-neighbour distance for every window** — i.e. the
top-K retrieval *and* the discord/anomaly ranking come from the same single pass.
Plan stands.

**But the published benchmarks change the cost model.** With `m=50`:

| Series length | 2 CPUs | 16 CPUs |
|---|---|---|
| 131,072 (~4 mo QQQ 1m) | 1:29 | 0:10 |
| 262,144 (~8 mo) | 5:57 | 0:24 |
| 524,288 (~21 mo) | 25:35 | 3:44 |

A realistic 5-year archive is ~490k bars → **~25 min on 2 cores, ~4 min on 16 cores.**
Scaling is also worse than linear in *n* (4× data → 17× time, cache effects).

**Implication**: the full profile is a *batch/nightly* artefact, never an on-demand
computation. Confirms the §F caching requirement, and means the query path must use
`stumpy.match` (query-vs-archive, cheap) rather than re-deriving a profile.

## T. ARCHITECTURAL CORRECTION: fixed `m` vs. variable-length manual selection

This is the important find. **`stump(T, m)` requires `m` fixed upfront** — that is what
makes it a single O(n·m) pass. Part III's whole premise is a user selecting an *arbitrary*
span, so query length varies and **no single cached profile serves every query.**

Three resolutions, in order of preference:

1. **Canonical point-count grid.** Restrict selectable lengths to a small set
   (e.g. 30 / 60 / 120 bars) and cache one profile per length. 3 cached profiles covers
   the UX; arbitrary ad-hoc lengths fall back to `match()`.
2. **Resample any selection to a fixed point count** (say 60 points) regardless of real
   duration. One profile total. **But this silently converts duration-preserving matching
   into length-preserving matching** — already judged weak in the cross-timeframe
   discussion. Do not adopt silently; if used, surface "shape-only, duration ignored"
   in the UI.
3. **Profile-free**: skip caching entirely and use `stumpy.match` for every query.
   Simplest, but pays O(n) per interaction.

**Recommendation**: option 1, with the fixed-length restriction stated in the UI.
Note the cross-resolution question ("does it match at 5m/15m too?") is now constrained
by this — each resolution needs its own profile at its own *m*.

## U. Four primitives that materially improve the design

### U1. Time Series Chains (`atsc`, `allc`) — big addition
`stump` returns left/right matrix-profile indices in columns 2 and 3 **for free**;
`allc` extracts temporally-ordered chains. A chain is a *sequence* of matching motifs in
time order.

This is strictly richer than §D, which treated matches as an unordered bag $M$. A chain
answers *"this shape occurred 7 times — here is when, in order"* — showing how the
pattern played out across successive episodes. **Recommendation**: replace "use max
forward return" with "follow the chain." Chains also handle the §M adjacency problem
natively instead of relying on NMS alone.

### U2. `fluss` — real regime detection, replacing my hand-waved filter
FLUSS performs automatic semantic segmentation, returning `regime_locations` plus a
"correct arc curve" scoring segmentation quality. §C Stage 3 only proposed tagging matches
with a volatility bucket; FLUSS *derives* regimes from the profile itself.

**Recommendation**: use `regime_locations` to label matches by regime and to answer
*"did this only ever happen inside one volatility regime?"* — a strong honesty signal.
Also gives the UI automatic session/regime boundaries for free.

### U3. `mstump` / `mstumped` — principled cross-asset consensus
This is the correct implementation of the cross-asset idea. Feed QQQ/SPY/IWM as
dimensions (each z-normalized independently — volatility differs) and `mstump` returns a
**consensus distance across all dimensions**, not per-asset distances that would
otherwise need ranking and badging by hand.

**Recommendation**: replaces "rank separately, show badges" with a single consensus score.
**Caveat**: cost scales with dimensions *and* is markedly slower than 1-D STUMP — treat
as Phase 6+, not core. Also related: `pymelody` / `consensus` for cross-series motifs.

### U4. `mpdist` — a more robust distance
The standard profile relies on z-normalized Euclidean distance, which is fragile to
**outliers and sparsity**. `mpdist` (Matrix Profile XII) targets exactly those harder
cases. QQQ 1m bars contain genuine bad ticks.

**Recommendation**: add as a selectable distance in the UI, and consider it the default
when the archive quality gate flags outlier bars.

## V. Query primitives already built (Part III is ~80% done)

- **`stumpy.match(subquery, T, ...)`** — query-vs-archive, returns k nearest matches.
  This *is* the "select a window, find similar" feature.
- **`stumpy.subsequence(T, start, end)`** — clean window extraction.
- **`excl_zone` parameter** — STUMPY has a built-in trivial-match exclusion zone,
  covering §M defense #1. **Note**: its default is on the order of `m/4`, whereas §M
  recommends a full window length (`m`) of margin on each side. The stricter margin is
  deliberate — it suppresses *neighbouring* windows, not just the query itself.
  Verify the exact default before relying on it.
- **`match_subsequence`, `aamp`, `amp`, `sanitize`, `preprocess`** — supporting utilities;
  `aamp`/`amp` are the non-z-normalized variants for when *level* should matter.

## W. What will NOT work here

| Feature | Status on this machine |
|---|---|
| `gpu_stump` / multi-GPU | **Requires CUDA. Apple Silicon has none — unavailable.** No Metal backend exists. |
| `stumped` / `mstumped` (Dask distributed) | Pointless at 490k bars; multi-machine only. Skip. |
| Ray backend (PR #986) | Merged per repo history, but same scale objection. |

Scale reality: the entire archive fits on one laptop. **Distributed and GPU execution
are not on the critical path** — §C's assumption that a single-machine SIMD pass suffices
is correct.

## X. Practical gotchas

- **Numba is a hard dependency.** First call JIT-compiles (seconds of latency) — warm it
  at app startup, or Streamlit shows a multi-second hang on first match.
- **Numba/numpy version coupling** is a common install failure; pin both.
- The repo recently **removed `numba-cuda`** from `environment.yml` and added a custom
  `cuda.is_available()` shim — GPU support is in flux upstream. Do not depend on it.
- Scale variants if the archive ever outgrows one machine: `scrump`, `pyscamp` (dask),
  `scrimpplusplus` (SCRIMP++, interactive speeds), `gpu_stump`.

## Y. Revised stack & priorities

```python
# matching — replace the v2 guesswork with the real primitives
stumpy >= 1.14.1   # stump, match, atsc/allc, fluss, mstump, mpdist, subsequence
numba              # required by stumpy; pin compatible with numpy
```

**Revised Phase 3** (matching engine):
1. `stumpy.stump` on canonical lengths → cached profiles; publish the §S timing table
2. `stumpy.match` for ad-hoc query lengths; verify `excl_zone` semantics against §M
3. `allc` chain extraction → replace bag-of-matches in the forecast (§U1)
4. `fluss` regime labelling → annotate every match (§U2)
5. Placebo test on random-walk data must return no significant hits
6. *Deferred*: `mstump` cross-asset (§U3), `mpdist` distance option (§U4)

**Honest summary**: the Stage-1/2/3 funnel was directionally right and STUMPY implements
it better than planned. The one real error was assuming a cached profile would serve
arbitrary user-selected lengths (§T) — that needs a fixed-length grid, a UX constraint,
not just an implementation detail. The biggest upgrade is chains (§U1), which move the
forecast from "average of matches" to "how this pattern has unfolded historically, in
order."

---

# PART V — IMPLEMENTATION STATUS (reviewed against actual repo state)

**Repo as of 2026-09-30:** `scripts/` (download_data.py, preprocess.py,
match_patterns.py, backtest.py), `data/` (2 CSVs), `requirements.txt`, no UI, no
archive, no tests, no DuckDB.

## Z. What is complete

| Item | Status | Evidence |
|---|---|---|
| Phase 0 — scaffold | **Done** | 4 scripts + `requirements.txt` |
| Ingest via yfinance | **Done** | 8,069 rows, 21 sessions |
| 7-day chunked download | **Done** | handles Yahoo's per-request limit |
| Dedup + chronological sort | **Done** | `drop_duplicates(subset='timestamp')` |
| Log-return derivation | **Done** | `log_return` column |
| Rolling z-score | **Done** | 20-bar rolling, expanding fallback |
| Pattern library construction | **Done** | sliding 60-bar windows, stride 1 |
| k-NN retrieval (Euclidean) | **Done** | `euclidean_distances` |
| DTW metric | **Stubbed** | code path exists, never called (see §Z2) |
| Forward-return aggregation | **Done but wrong** | see §Z1 |
| Backtest loop | **Done but unsound** | see §Z3 |
| Archive persistence | **Not started** | CSV rewritten wholesale per run |
| Quality gate + fingerprints | **Not started** | |
| STUMPY / matrix profile | **Not started** | `tslearn` used instead |
| Manual selection UI | **Not started** | |
| Pattern library persistence | **Not started** | |
| Forecast vs. baseline | **Not started** | |
| Placebo test | **Not started** | |

**Data quality is genuinely good**: 21 sessions, 390 bars/day on 19 of them
(2026-09-03 = 389, 2026-09-30 = 270 partial). No 5+ minute gaps. This is the one part
of Phase 1 that has quietly succeeded. Timestamps are tz-aware (UTC-04:00).

## Z1. CRITICAL BUG — forward return measured from the wrong bar

`predict_future_returns()` anchors at `df.iloc[start_idx]`, but the matched window is
`[start_idx, start_idx + pattern_length]`. With `pattern_length=60` and `horizon=5`,
the "future" return it measures is **bars 0–5 of the pattern itself**.

Consequence: the code is not forecasting anything. It is measuring a slice of the shape
that already matched — a near-tautology that will produce a confident, meaningless
"prediction" no matter what the archive contains. §E's requirement that *"forward
returns must not overlap the query window"* is violated in the one function that
produces the forecast.

```
fix: end_idx  = start_idx + pattern_length + horizon   # not start_idx + horizon
      future  = log(close[end_idx - 1] / close[start_idx + pattern_length - 1])
```

## Z2. `volume_change` contains infinities

`pct_change()` on a zero-volume bar yields inf; 5 bars are non-finite. `preprocess.py`
fills these with `0` (silently inventing a "no volume change" reading), then
`match_patterns.py` — which has **no** `nan_to_num` — would crash or propagate them,
while `backtest.py` *does* apply `nan_to_num`. The two entry points disagree.

Worse, the surviving values are `pct_change` on raw volume: **not normalized**, while the
price leg is z-scored. So the two feature dimensions are on incomparable scales and the
Euclidean distance weights them arbitrarily. Fix: z-score the volume leg too, or
`log1p` then z-score.

## Z3. Backtest is unsound in three ways

1. **No exclusion zone.** Adjacent windows share up to 59 of 60 bars, so top-5 returns
   frequently the *same moment* five times. Inspected top-5: 4 distinct dates — better
   than feared, but stride 1 guarantees some collision.
2. **Overlapping predictions are treated as independent.** Loop steps `i` by 1 with a
   5-bar horizon, so consecutive predictions share 4 of 5 bars. The reported direction
   accuracy and Sharpe are **statistically invalid** — effective sample size is ~1/5 of
   nominal. Must either step by `horizon` or apply a Newey–West / block bootstrap.
2. **Sharpe annualization is a fiction.** `sqrt(252*60*5)` = 274 bars/period implies
   ~13,600 periods/yr. That is not QQQ's trading calendar. Sharpe on 1m signal with
   overlapping windows should not be reported at all until (1) and (2) are fixed.

## Z4. Scale reality

Current archive is **21 sessions ≈ 8k bars**. Plan §S says a full `stump` profile is
~25 min on 2 cores at 490k bars; at 8k bars it is seconds. So the matrix profile is
**not yet worth the dependency** — but it will be once the archive passes ~2–3 months.
Defer STUMPY to Phase 3 as planned; do not adopt it now.

## AA. Corrected Phase status & next actions

| Phase | Status | Gate |
|---|---|---|
| 0 — scaffold | ✅ Done | ran clean |
| 1 — archive | 🟡 Partially (CSV only, no gate/fingerprints) | 30 sessions, 0 failures |
| 2 — normalisation | 🟡 Partially (z-score done; volume leg unscaled) | z-score verified on known input |
| 3 — matching | 🔴 Prototype only (Euclidean brute force; Z1 bug) | placebo returns no false positives |
| 4 — forecast | 🔴 Wrong by construction (Z1) | lift measured vs. baseline |
| 5 — UI | ⚪ Not started | |
| 6 — backtest | 🟡 Loop exists but unsound (Z3) | out-of-sample recorded |
| 7 — feed migration | ⚪ Not started | |

**Immediate next actions, in order:**

1. **Fix Z1** (forward-return anchor). One-line change, unblocks every downstream number.
2. **Fix Z2** (volume inf + scaling). Make `match_patterns.py` and `backtest.py` share
   one extraction path so they cannot disagree.
3. **Add an exclusion zone + non-overlapping backtest steps** (Z3). Report direction
   accuracy with a block bootstrap CI, not a bare percentage.
4. **Add the mandatory baseline** (§E): same statistic over random windows. Without it
   the backtest cannot distinguish signal from the multiple-comparisons artefact.
5. Only then: manual-selection UI, STUMPY matrix profile, archive fingerprints.

**Verdict**: the data layer works. The *inference* layer — everything that turns matches
into a forecast — does not yet, because of Z1. Fixing a one-line indexing bug is the
highest-leverage change available.

---

# PART VI — IMPLEMENTATION STATUS (v3, after `src/` rewrite)

**Repo as of 2026-10-01:** `src/timeseries/` package (features, matching, forecast,
pipeline, backtest) = ~1,033 lines, `app.py` = 1,008 lines, `tests/` = 280 lines
(19 passing), `pyproject.toml`, plus the original `scripts/` prototypes.
**3,057 total lines.** This is a real implementation, not a scaffold.

## BB. Resolved since Part V

| Was | Now | Evidence |
|---|---|---|
| **Z1** forward-return anchored at window start | **FIXED** | `matching.forward_returns` anchors at `start + L - 1`; docstring documents the old bug. Verified live: h=5 mean `+0.000460` is now measured *after* the window. |
| **Z2** `volume_change` infinities + scale mismatch | **FIXED** | `features.py` uses `np.log1p(volume).diff()` then rolling z-score. Both legs now z-scored. 6 zero-volume bars no longer produce `inf`. |
| Z2: two entry points disagreed on NaN handling | **FIXED** | single `Pipeline` is now the only entry point; `run()` has no un-baselined path. |
| Z3: no exclusion zone | **FIXED** | `exclusion_mask` defaults to a full query-length margin (deliberately wider than the ~m/4 convention — comment explains why). Verified: 120 candidates excluded. |
| Z3: overlapping predictions treated as independent | **FIXED** | `block_bootstrap_ci` with moving blocks, block capped at n//2 so ≥2 positions remain resampleable. |
| Z3: fake Sharpe annualisation | **REMOVED** | no Sharpe anywhere in `forecast.py`. |
| No baseline | **FIXED** | `conditional_forecast` takes a mandatory baseline; permutation test vs. random windows. |
| Raw distance reported as significance | **FIXED** | `Match.percentile` — verified `pct=0.0003` in output. |
| Z4: premature STUMPY dependency | **SUPERSEDED** — see §BM | Correct at the time (Python 3.9, 8k bars). Reversed in Part VII; stumpy is now core and the floor is 3.10. |
| Z4: `gpu_stump` on Apple Silicon | **CORRECTLY EXCLUDED** | — |

The design held up. Every fix landed where §Z1/§Z2/§Z3 said it should, and the
honest-doubt machinery (`insufficient evidence`, baseline, percentile) is present by
construction rather than by discipline.

## BC. NEW ISSUE 1 — query is z-scored per-window, library is not (silent, and it biases ranking)

`Query.from_span` z-scores its slice (`mean=0.0000, std=1.0000`). `build_windows`
returns **raw slices** (`library[0]: mean=+0.0028, std=0.8938`). The query is therefore
compared against candidates on a different scale.

Measured across all 7,989 library windows:

```
window-mean : -0.142 .. +0.152   (spread 0.294)
window-std  :  0.788 ..  1.195   (spread 0.407)
```

A 0.407 spread in window-std means a globally-quiet window and a locally-volatile one
are *not* on equal footing, so "shape" is partly confounded with "how volatile was this
particular stretch." §C demanded per-window normalisation on both sides.

**Fix (one line, but must be consistent):** z-score each library window along its time
axis too, exactly as `Query.from_span` does. Then `zscore`/`build_windows` gain a
`per_window=True` flag shared by both paths.

## BD. NEW ISSUE 2 — DTW percentile is silently wrong

In `find_matches`, `pct = (all_dists <= d).mean()` where `all_dists` is the **Euclidean**
`coarse` array. When `method="dtw"`, `d` is a DTW distance being compared against a
Euclidean distribution. The percentile — the module's headline honesty feature per §E —
is meaningless under DTW. `_banded_dtw` even tries to scale to be "comparable with
Euclidean", which cannot be right in general.

**Fix:** either (a) compute `all_dists` with the *same* metric as `d` (costs a full DTW
pass — defeats the funnel), or (b) restrict the percentile to Euclidean and set
`percentile=nan` under DTW, so the UI cannot display a number it cannot justify.

**Recommendation: (b).** The funnel exists to avoid the full DTW pass; option (a) undoes
it. Mark it unknown and keep the DTW path for shape inspection only.

## BE. NEW ISSUE 3 — default `k=10` can never satisfy `MIN_MATCHES=30`

`Pipeline.run(k=10)` default vs. `MIN_MATCHES = 30` (§E). Every default run reports
`insufficient evidence` with `lift=nan, p_value=nan` — confirmed on live data across all
four horizons. The gate is correct; the defaults are simply mismatched, so the headline
forecast is *always* suppressed out of the box.

**Fix:** default `k` to ≥ `MIN_MATCHES` (e.g. 40 or 50). Note the tension with §M: a
large k is fine only because NMS enforces separation, and `nms_separation` defaults to
one query length, so 40 matches need 40 × 60 = 2,400 distinct bars — feasible on 8,049.

## BF. NEW ISSUE 4 — `gaps_over_180s: 20` is alarming and unexplained

`quality_report` flags 20 gaps >180s in a series the raw data looked clean. These are
almost certainly **overnight session boundaries** (16:00 → next-day 09:30 is a ~17.5 h
gap = 63,000s), not data holes. The report is technically correct and practically
useless as written — a future operator will read it as corruption.

**Fix:** diff within each session day, or compare against the expected
`pd.Timedelta` and treat inter-session gaps separately from intra-session holes.

## BG. Remaining pending (not yet started)

| Plan item | Status | Note |
|---|---|---|
| §B per-session **fingerprints + manifest** | ⚪ Pending | `quality_report` is diagnostic only; no hash, no revised-day detection |
| §B **partitioned Parquet / DuckDB** | ⚪ Pending | still CSV-in-`data/`; `load_bars` takes one path |
| §B **incremental daily append** | ⚪ Pending | CSVs still rewritten wholesale per run |
| §D **chains (`atsc`/`allc`)** | ⚪ Pending | biggest single upgrade from §U1, still absent |
| §U2 **`fluss` regime labelling** | ⚪ Pending | |
| §U3 `mstump` cross-asset | ⚪ Deferring | correct: archive is single-ticker |
| §O **pattern library persistence** | ⚪ Pending | templates table not built |
| §O **watch mode** | ⚪ Pending | |
| §Q gap-in-selection warning | ⚪ Pending | `span_diagnostics` exists — verify coverage |
| **Cross-timeframe (1m/5m/15m)** | ⚪ Pending | agreed valuable; not implemented |
| §G placebo test on random walk | ⚪ Pending | **highest-value remaining test** |
| §G out-of-sample split | ⚪ Pending | backtest exists but no train/test split |
| §B market-hours / halt filter | ⚪ Pending | |
| `scripts/*.py` prototypes | 🟡 Superseded | duplicated logic; should delegate to `src/` or be deleted |

## BH. Feature matrix (Tabs A–E from §F/§P)

| Tab | Status |
|---|---|
| A — chart + **box/lasso selection** | ✅ Done (`app.py:837`, `on_select="rerun"`, `selection_mode=("box","lasso")`) |
| B — matches (shape comparison, top 3) | ⚪ Removed |
| C/D — forecast with baseline | ✅ Done (`render_window_tab`, `render_forecast_tab`, `build_forecast_figure`) |
| Quality tab | ✅ Done (`render_quality_tab`) |
| Backtest tab | ✅ Done (`render_backtest_tab`) |
| **Matrix-profile strip** | ⚪ Pending |
| **Library tab** (§O) | ⚪ Pending |
| **Cross-timeframe matrix** | ⚪ Pending |

**Verdict: the core loop is built and the statistics are honest.** The three NEW issues
(BC, BD, BE) are all in the *ranking/scoring* layer rather than the inference layer, and
each has a small fix.

---

# PART VII — IMPLEMENTATION (Part VI issues resolved)

**Date:** 2026-10-01. **Tests:** 34 passing (was 19).

## BI. What was fixed

| Issue | Fix | Verified |
|---|---|---|
| **BC** query/library normalisation asymmetry | `build_windows(..., per_window=True)` z-scores every window along its time axis, matching `Query.from_span` | window-mean spread 0.294 → **0.000000**; window-std spread 0.407 → **0.000000** |
| **BD** DTW percentile silently wrong | `percentile=nan` under DTW (was ranking a DTW distance against the Euclidean distribution) | `euclidean → 0.0005`, `dtw → nan` |
| **BE** `k=10` vs `MIN_MATCHES=30` | `DEFAULT_K = 50` in `pipeline.py` | default run: 50 matches, real p-values and CI, no longer suppressed |
| **BF** overnight closure counted as holes | `quality_report` separates intra-session holes from session boundaries, and buckets sessions by **Eastern** date not UTC | `gaps 20 → 0`, `boundaries = 20`, `sessions = 21`; injected hole still detected |

New file: `src/timeseries/placebo.py` — the §E negative-control test.
New file: `tests/test_fixes_partvi.py` — 15 regression tests, one per behaviour.

**BC deserves emphasis because it is the kind of bug that never announces itself.**
Every downstream number stayed plausible — percentiles, distances, forecasts all looked
reasonable — while the *ranking* was subtly distorted, because windows were compared
across different scales.

## BJ. The placebo test failed first — and caught a bug in itself

The first run reported **2 of 8 seeds "failing"** at p<0.05 on pure random walks. That
looked like exactly the defect §E warned about, so I investigated before "fixing" anything.

The diagnosis inverted the conclusion. Collecting per-horizon p-values across **30
independent random walks**:

```
frac(p < 0.05) = 0.008   (expect 0.05)
frac(p < 0.10) = 0.033   (expect 0.10)
frac(p < 0.25) = 0.150   (expect 0.25)
mean p         = 0.587   (expect 0.50)
KS deviation from uniform: 0.150
```

The p-values are **uniform-to-conservative**, i.e. the pipeline does *not* manufacture
significance. The real problem was in my own test: it took `min(p)` across four horizons
and compared it against α=0.05 — **the multiple-comparisons trap, committed by the very
test written to catch it.** With 8 seeds × 4 horizons = 32 tests, ~1.6 failures at
α=0.05 is exactly what chance predicts; 2 observed.

Fix: **Bonferroni correction across horizons**, verdict judged on the adjusted p.
Re-run: **12/12 seeds pass**, raw min p = 0.0349 → adjusted 0.1397.

The lesson is worth keeping: *a placebo test can fail for a reason unrelated to the
system under test*, and "my test caught a bug" is not always the right conclusion.
Two of my four Part VI issues were real; the fifth apparent failure was mine.

## BK. Current real-data output (was: always "insufficient evidence")

```
n_matches=50
h= 5  mean=+0.000194  base=-0.000026  lift=+0.000220  p=0.102  not significant
h=15  mean=+0.000423  base=+0.000178  lift=+0.000245  p=0.366  not significant
h=30  mean=+0.000494  base=+0.000274  lift=+0.000221  p=0.615  not significant
h=60  mean=+0.000809  base=+0.000757  lift=+0.000051  p=0.943  not significant
```

**This is the correct result.** Lifts are positive but small, and every horizon fails
the significance test against the random baseline. The tool now produces a defensible
answer: *"this pattern has recurred, but historically it has not predicted anything
you could act on."* That is a genuinely more valuable output than the confident
tautology the Z1 bug was generating.

## BL. Still pending

Unchanged from §BG, minus the placebo test which is now done:

- **§U1 chains (`atsc`/`allc`)** — biggest single upgrade; turns an unordered match bag
  into a temporal narrative. Needs a ≥3.10 interpreter (current env is 3.9).
- §B fingerprints/manifest, Parquet/DuckDB, incremental append
- §U2 `fluss` regime labelling · §O pattern library + watch mode
- §G out-of-sample split (backtest exists but has no train/test boundary)
- Cross-timeframe (1m/5m/15m) comparison
- `scripts/*.py` — superseded by `src/`, still contains the old Z2 bug

**Note on environment:** Python is **3.9**. `stumpy` requires **3.10+**, so chains,
`fluss` and `mstump` are unavailable until the interpreter is upgraded — this is the
gating item for most of §B/§U1–U3.

---

# PART VII — STUMPY ADOPTED (v4)

§BL's gating item is cleared. The project moved to **Python 3.10+** and `stumpy` is now
a **core dependency** (`pyproject.toml`, `requirements.txt`). §Z4's "do not adopt it
now" is **overturned**: it was correct when the archive was 8k bars and the cost was a
dependency with no user-visible payoff, but the interpreter blocker is gone and the
Stage-1 funnel in §C is now the library's job instead of a Python loop.

## BM. What §Z4 got right, and why it is now reversed

§Z4 argued the profile was "not worth the dependency at the current archive size". That
was a statement about `stump` (the full profile), not about the matrix profile as a
*concept*. Two things changed:

1. **The environment blocker is gone.** Python is now 3.10+, so §U1 chains, §U2 `fluss`
   and §U3 `mstump` are all reachable. §BL called the 3.9 interpreter "the gating item
   for most of §B/§U1–U3", and that was accurate.
2. **The interactive path does not need a cached profile.** This is the real
   correction, and §S pointed at it without spelling it out. `stump` at ~490k bars is a
   batch artefact (§S), but the *query* path is not. So adoption targets the query, not
   the profile.

§Z4's other point still stands and is now encoded as a hard rule: **the full profile is
never computed on demand.** `Pipeline.matrix_profile()` returns only a profile the caller
already built; `Pipeline.match()` uses the per-query path.

## BN. THREE CORRECTIONS STUMPY forced on this plan

These are properties of the library, discovered on adoption. Each invalidates something
§V and §S asserted, and each is implemented as a deliberate deviation.

### BN1. `stumpy.match` is the wrong primitive — `mass` is correct

§V describes `stumpy.match` as "query-vs-archive, returns k nearest matches", and §S
concludes "the query path must use `stumpy.match`". **Both are wrong.** The actual
signature is:

```
stumpy.match(Q, T, M_T=None, Σ_T=None, max_distance=None, max_matches=None,
             atol=1e-8, query_idx=None, normalize=True, p=2.0, ...)
```

There is no `k` parameter and no `excl_zone` parameter. `match` returns *every*
occurrence whose distance is within `max_distance`, which defaults to
`nanmean(D) - 2·nanstd(D)`. That makes the number of results **a function of the data**,
not of a caller-chosen budget — a caller asking for 10 may get 1 or 4,000. It also
cannot rank against a known candidate population, because it never sees the full
distribution.

`stumpy.mass(Q, T, ...)` is the correct Stage-1 primitive: it returns the **full
distance profile**, `(n - m + 1,)`. That gives an exact ranking *and* the population §E
needs for an honest percentile. `matrix_profile.distance_profile` wraps it.

*Correction to §S's conclusion:* the query path uses `mass`, not `match`.

### BN2. The exclusion zone is ours, and it must stay ours

§V flags that STUMP's default is `~m/4` and warns "verify the exact default before
relying on it". Verified: STOMP's exclusion zone is `ceil(m / STUMPY_EXCL_ZONE_DENOM)`
with the denominator 4, so `m/4`. §M wants a full window length.

The resolution is **not** to configure STUMPY, but to keep §M in this codebase:
`matching.exclusion_mask` applies the full-length margin to the returned distances
*after* scoring. One implementation of §M therefore governs every scoring method, and
`TestExclusionZone.test_strict_margin_is_wider_than_library_default` fails if the strict
margin ever stops being stricter.

### BN3. GPU and distributed stay excluded — §W confirmed, not revisited

`gpu_stump` needs CUDA; Apple Silicon has none and no Metal backend exists. `stumped`
/`mstumped` (dask/ray) remain pointless at this scale. Nothing in
`src/timeseries/matrix_profile.py` references either.

## BO. Numerical equivalence is the load-bearing property

STUMPY's normalized distance *is* the Euclidean distance between z-normalised
subsequences. Since §BC already z-scores both the query and every library window, the
two scoring paths agree exactly, and a multi-channel feature matrix combines as a
root-sum-of-squares of per-channel MASS distances — which is precisely the flattened
Euclidean norm of §Z2:

```
|| flatten(zscore(a)) - flatten(zscore(b)) ||  ==  sqrt( d_return² + d_volume² )
```

This is why adoption is a **performance change and not a metric change**. It is also
why it is testable, which matters more than it sounds: if these ever diverge, every
percentile and every match list silently changes meaning. `TestEquivalenceWithNumpy`
asserts distance equality per window, the *same top-5 match windows*, and *the same
percentiles* across both paths.

A pleasant side effect: `query_idx` makes STUMPY set the self-distance to exactly zero,
removing the last floating-point wiggle in the self-match guard.

## BP. Constant windows: an assumption that testing disproved

This section originally claimed STUMPY reports `inf` for a constant window, on the
reasoning that a zero standard deviation makes the normalised distance undefined. **The
installed library does not do this.** Measured against `stumpy 1.14.1`:

| case | numpy `_euclid` | STUMPY `mass` |
|---|---|---|
| constant window vs varying series | `7.74596669` | `7.74596669` |
| constant window vs constant window | `0.0` | `0.0` |
| constant query vs varying series | `7.74596669` | `7.74596669` |

(`7.74596669 = sqrt(2 * 60)`, i.e. `sqrt(m)` per channel over `m=60`.)

STUMPY's normalised distance already implements §BC's convention — mapping a constant
window to all-zeros — so it reproduces the existing scorer's numbers **exactly**, flat
stretches included. That is a better outcome than the `inf` design would have been:
`inf` would have introduced a new output value the numpy path never produces, and it
would have forced an "unmatchable" special case through ranking and percentiles for no
gain.

The defensive `isfinite` filtering in `top_matches` and `find_series_matches` is kept,
but on the correct understanding that it is guarding against degenerate *inputs*
(non-finite series), not against constant windows.

The lesson worth keeping: this was asserted from first principles and was wrong. It was
only caught because `test_constant_window_matches_the_numpy_convention` compares the two
paths directly instead of checking each against an assumption.

## BR. A second wrong assumption: the profile's column layout

§S states that `stumpy.stump(T, m)` returns a profile "whose **column 1 is already the
nearest-neighbour distance**", and §S's timing argument leans on being able to "read
column 1". **That is also wrong.** Measured on `stumpy 1.14.1`:

| column | actual contents |
|---|---|
| 0 | nearest-neighbour **distance** (= `mp.P_`) |
| 1 | nearest-neighbour **index** (= `mp.I_`) |
| 2 | left index (`mp.left_I_`) |
| 3 | right index (`mp.right_I_`) |

There is no window-start column at all, because a matrix profile row is **positional**:
row `i` is by definition the window starting at `i`. Implemented first from the plan's
reading, which produced nonsense — `ProfileResult.starts` returned nearest-neighbour
*indices* instead of window positions, and `top_matches` returned garbage. Caught by
`test_profile_shape_and_columns`.

A third, smaller one: **there is no `stumpy.discords` function** in 1.14.x. The discord
ranking is a plain argsort over the distance column, so `ProfileResult.discords` now
computes it directly rather than depending on an API that is not there.

Both were caught the same way, and that is the transferable part: the two assertions in
§BP and §BR were both reasonable-sounding deductions from documentation that were never
checked against the installed library. Every claim about a third-party API in this
section is now either measured or covered by a test.

## BS. Measured effect of adoption

On the real archive (`qqq_1min_20260831_20260930.csv`, 8,049 bars, `m=60`, k=10), after
JIT warm-up:

| method | time | best percentile | top-3 starts |
|---|---|---|---|
| `stumpy` | **4.2 ms** | 5.08e-04 | 138, 919, 1087 |
| `euclidean` | 29.5 ms | 5.08e-04 | 138, 919, 1087 |

**7× faster, identical results** — same matches, same percentile, and end-to-end the
forecasts agree to the last digit at every horizon (§BO). The STUMPY path additionally
skips materialising the `(n, L, d)` window library, which is the larger saving on a real
archive; the 7× here understates it because the window build is amortised.

The §E placebo test was re-run across **both** methods (12 random walks × 2 horizons ×
2 methods = 48 comparisons): **2/48 significant = 4.2%**, comfortably under the 15%
threshold. The speed-up did not make the matcher any more willing to call noise
significant, which is the thing worth checking when adopting a matcher that finds *more*
matches, faster.

## BQ. Status after adoption

| Was | Now | Evidence |
|---|---|---|
| Z4: premature STUMPY dependency | **REVERSED** — now core, Python floor 3.10 | `pyproject.toml` `requires-python = ">=3.10"` |
| Python 3.9 blocked §U1–U3 | **CLEARED** | interpreter upgraded to 3.12 |
| §S: query path uses `stumpy.match` | **CORRECTED to `mass`** | §BN1 |
| §V: `match` returns k nearest | **CORRECTED** — returns all within a threshold | §BN1 |
| §M exclusion margin | **ENFORCED in-code**, not delegated | §BN2, `test_strict_margin_is_wider_than_library_default` |
| §W: GPU unavailable | **CONFIRMED** | no `gpu_stump` reference |
| §S: profile is a batch artefact | **ENFORCED** — `matrix_profile()` never computes | `Pipeline.matrix_profile` docstring |

**Still pending** (unchanged): §U1 chains, §U2 `fluss` labelling, §U3 `mstump`,
`mpdist` (§U4), §B fingerprints/Parquet/DuckDB, §G out-of-sample split.

The superseded prototype scripts (`backtest.py`, `match_patterns.py`, `preprocess.py`,
`download_data.py`) that carried the old §Z2 bug were **deleted** once `src/timeseries/`
superseded them, so that bug no longer exists anywhere in the tree; `scikit-learn` and
`tslearn` went with them and are no longer in `requirements.txt`. The §Z1-§Z3 findings
below are therefore a historical record of a codebase that no longer exists, kept
because the reasoning still constrains the current engine.

---

## BT. Match ordering was by position, not by score

Found while wiring the Price tab's single best-match chart, and it is a correctness
bug rather than a cosmetic one.

`MatchResult.matches` is documented "sorted best-first". It was not. `non_max_suppression`
greedily selects in ascending score order and then ended with `np.sort(chosen)`, which
re-sorts the survivors **by start position** and throws the score order away.

Three things depended on that order and were all wrong:

| Consumer | Assumed | Actually got |
|---|---|---|
| Price tab compact panel (`matches[0]`) | the closest window | an arbitrary early one |
| Anything varying `k` | stable best match | a *different* window per `k` |

Measured on the live QQQ query (bar 7989, L=60), top-10 distances:

```
returned order  138(12.818) 919(13.043) 1087(12.570) 3555(12.633) ... 7464(12.512)
true best                                             ^^^^^^^^ 12.512
```

So the chart labelled "the match found" was showing bar 138 — the *worst* of the five
above, and `k=3` returned a completely different first match (`1087`) than `k=5`
(`138`). Because NMS is greedy, a larger `k` can accept a window that then displaces
the best from index 0, so the headline chart moved when an unrelated slider moved.

**Fix:** return `chosen` in discovery order. Greedy selection already visits windows in
ascending score, so append order *is* best-first. After the fix the live query returns
`7464, 1087, 3555, 138, 919` for every `k ≥ 5`, `matches[0] == min(distance)` always,
and `euclidean` and `stumpy` still agree exactly.

**Guard:** the pre-existing `test_nms_respects_separation` could not catch this — its
expected output `[10, 500, 1000]` is identical under both orderings, so it passed
against the bug. Added `test_nms_returns_best_first_not_by_position` with position and
score order deliberately disagreeing, plus `TestMatchesAreOrderedBestFirst` on the real
archive. Reverting the fix fails 6 tests.

## BU. Price tab band alignment (geometry, and where it stops being possible)

The two charts were the same *width* but the bands sat at different x offsets, so the
eye compared different parts of two different charts. On the live query the query band
sat at offset 540 and the match at 138 — a ~400 px displacement.

Drawing band `[start, stop)` at offset `a` in a `width`-bar window needs `a` bars of
tape to its left and `width - span - a` to its right, so one shared offset exists iff

```
max(stop) + width - span - n  <=  min(start)
```

equivalently `width <= n - max(stop) + min(start) + span`. `shared_anchor` computes
that intersection and pulls the centred preference into it.

**The live query is the archive's *last* window**, so it has zero bars to its right and
is pinned to offset `width - span` = 540. A match can only sit there if it starts at
bar ≥ 540. Measured against the real top-10, matches at 919…7676 align; a match at
bar 138 cannot align at 600 bars at all, and the only aligned width for it is 198 —
narrower than the 100-bar framing already rejected as a slab.

That is a property of the archive, not a defect to code around, so it is documented
rather than hidden: `shared_anchor` returns the best achievable offset and each view
clamps, and `test_early_match_cannot_align_at_600_bars` pins the limit. Worth
remembering if the tape ever gets longer — a bigger archive raises the threshold.

## BV. Price tab charts share one height

`height=560` on the price chart and `420` on the match chart meant the same 60-bar
band was a taller feature on one than the other, which is precisely the illusion a
query-versus-match comparison exists to rule out. Both now take
`PRICE_CHART_HEIGHT`, with the constant defined next to it and a test
asserting neither chart can drift back to a literal.

### Test count: 98 → 124

---

## BU. The §E placebo test regressed from 4.2% to 42% — p-values are miscalibrated

> **SUPERSEDED by §BW, which diagnosed and fixed this.** §BU's *symptom* was real and
> reproduced exactly; its *diagnosis* was not. The lift was never biased — §BU itself
> says so — and the mechanism it names ("not exchangeable … regressed toward zero
> harder") is not what happens. What actually happens is that the matched mean is
> *noisier* than the null, not shifted. §BW also records that all three of the fixes
> proposed below were implemented, measured, and **rejected**. Read §BW instead; this
> section is kept for the symptom and the measurements, which §BW confirms.

**This is a live defect, not a stale test. It is recorded here rather than "fixed" by
loosening the threshold, because the threshold is the thing doing its job.**

`tests/test_matching.py::TestPlacebo` and `tests/test_fixes_partvi.py::TestPlacebo` both
fail. Measured on 12 random walks × 2 horizons, as §BO specifies:

| | §BO (recorded) | now |
|---|---|---|
| significant at p<0.05 | **4.2%** (2/48) | **42%** (10/24) |
| significant at p<0.01 | — | **20%** |
| median p-value | ~0.50 | **0.18** |
| KS vs U(0,1) | — | D=0.40, p=0.0005 |

The library's own harness agrees — `run_placebo(seeds=3)` returns `passed=False` on all
three seeds (`worst_p_adj=0.0199` against `alpha_adj=0.0125`).

**The lift itself is unbiased.** Mean lift across the 12 walks is −0.00015 (h=5) and
−0.00028 (h=15), i.e. zero to three decimals, and the significant cases split evenly
between positive and negative lift. The matcher is *not* finding profitable patterns in
noise — it is finding *nothing*, and labelling a third of the nothing as significant.

**`permutation_test` is not the culprit.** Called directly on two samples from the same
distribution it is well calibrated: `P(p<0.05)=0.05`, median p 0.53, and it stays
calibrated for `n_a=30` against `n_b ∈ {30, 100, 400, 4000}`. Nor is it the number of
matches, nor the amplitude term (`amplitude_weight=0` only moves the rate from 0.42 to
0.25), nor autocorrelation in the matched returns (lag-1 is −0.22…+0.42, i.e. noise).

**The mechanism is that the two samples are not exchangeable.** A permutation test's
null hypothesis *is* exchangeability. Here the matched set is the top-k by shape
similarity — a *selected* sample — while the baseline is drawn at random. Selection on
one variable leaves the outcome distribution shifted in the selected sample even when
the population correlation is exactly zero, because the selected set is a conditional
draw whose mean is regressed toward zero harder than a random draw of the same size.
Re-splitting the pooled sample and comparing means does not reproduce that selection,
so the observed `|mean_a − mean_b|` looks extreme far more often than 5% of the time.

### What this does and does not invalidate

Still sound: the matcher (no edge in noise), the `lift` statistic, the percentile, the
forward-return-from-last-bar fix (§Z1), the exclusion and NMS machinery.

Not sound: **every `p_value` the Forecast and Backtest tabs print is too small by an
unknown factor.** The *direction* of any finding is untrustworthy, so §E's central
promise — that a forecast is only ever shown beside a baseline it beats — is currently
being enforced against a baseline whose significance test is miscalibrated. The lift
bars are honest; the p-value beside them is not.

### Not fixed here

A correct fix is one of: a selection-aware null (resample *and* re-select within each
permutation, so the null reproduces the selection step), a parametric/bootstrapped null
built from the baseline's own distribution rather than a pooled permutation, or dropping
the p-value and reporting the lift's bootstrap CI alone. Each changes what the Forecast
tab is allowed to claim, so it is a design decision rather than a cleanup — and it wants
its own PLAN section and its own placebo run before anything is edited.

---

---

## BW. §BU diagnosed and fixed: the matched mean is *noisier*, not *biased*

This supersedes the two §BV drafts below/above it, both of which were wrong. §BU's
symptom was real and reproduced exactly (`placebo --seeds 8` → 3/8 failing, 37.5%,
consistent with §BU's 42% and far from §BO's 4.2%). The cause was not what §BU guessed,
and not what either §BV draft guessed.

### The finding

On a **pure random walk**, where there is provably nothing to find, the matched mean
forward return is:

* **unbiased** — `mean z = +0.08` against a null centred on the baseline;
* but **inflated in dispersion** — `sd(z) = 2.15` where an unselected draw gives 1.00,
  so `|z| > 1.96` fires on **38%** of noise seeds against a nominal 5%.

So the matched mean is *noisier* than the pooled-mean null allows. §BU read this as
"a third of the nothing is being labelled significant" and inferred a biased lift; the
lift was never biased. That is why every fix aimed at the *lift* failed.

### Everything that was ruled out, by measurement

| Hypothesis | Test | Result |
|---|---|---|
| Biased lift | seed-level t across 24 seeds | mean +1.44e-05, sd 1.22e-04, **t = +0.82** — zero |
| Permutation test is miscalibrated | iid samples at real sizes (n_a=47, n_b=400) | rejects **6.0%**, median p 0.473 — calibrated |
| Pool has internal structure | random k-subset vs rest of pool | **8%** — homogeneous |
| Temporal clustering | chronological lag-1, ESS | lag-1 **−0.05…−0.36**, ESS ≈ k (46.5 vs 47) |
| Excess kurtosis (tail weight) | Fisher kurtosis, matched vs pool | **t = −0.7**, identical |
| Spread differs | IQR ratio | **0.98** |
| Position in series | mean relative position | 0.485 vs 0.487 — identical |
| Local volatility | paired t | matched *lower* (t = −2.27), wrong direction |
| Amplitude fallback mis-wired | fixed it | **37.5% → 70%.** Made it worse |
| Amplitude term at all | `w=0.0` | **70%** — exonerated |
| Baseline population (§M bars leaking in) | drew from `~exclusion_mask` | no change (60%) |
| Baseline distance-rank band | drew from same rank band | no change |
| Subset-k null (§BU option a) | implemented | **75% — worse** than the test it replaced |
| Re-selection permutation null | implemented | 68% |
| Variance-matched parametric null | implemented | 62% |
| Bootstrap CI instead of p-value | measured | excludes zero on **85%** of noise seeds |
| NMS spacing | spaced-random baseline | 42% vs 42% — no change |

**Ground truth check.** Replacing the matched set with 50 *random* windows — no matching
at all — gives **0/20 significant**. The test and forecast plumbing are clean, so the
effect genuinely comes from matching.

**The decisive internal check.** Splitting the matched set in half and comparing the
halves, with *no baseline at all*, still fires on **20%**. The two halves of the matched
set are not exchangeable either. That is the selection itself, isolated from every
downstream statistic.

### The fix

`forecast.selection_aware_test` inflates the null's **variance** by a measured,
horizon-dependent factor (`SELECTION_HORIZON_INFLATION`):

| h | 5 | 15 | 30 | 60 |
|---|---|---|---|---|
| variance inflation | 9.71 | 8.14 | 5.39 | 1.79 |

The horizon dependence is mechanical: forward returns are anchored at each window's last
bar (§Z1) and adjacent matched windows are only `L` bars apart, so at short horizons their
forward periods overlap and inherit the selection's variance nearly in full; by h=60 they
barely overlap and the inflation is nearly gone.

Measured after the fix:

| check | before | after |
|---|---|---|
| `placebo --seeds 60` | 3/8 failing (37.5%) | **59/60 passing (98.3%)** |
| iid null rejection rate | — | **0–1%** (nominal 5%) |
| power, 1 sd effect @ h=15 | — | **90%** |
| power, 0.5 sd effect @ h=60 | — | **81%** |

**The price is power, and it is honest.** At k=50, h=15 the smallest detectable effect is
~2 sd of a single forward return; real archive lifts are ~0.5 sd. The Forecast tab (the
brushable one, which carries the evidence table) will therefore withhold a verdict on
most real queries, which is the correct behaviour — at k=50 a 0.5 sd effect is not
separable from selection noise, and a test claiming otherwise
would be the bug. Raising `k` buys power back, which is what the sidebar's control already
promises.

### Two real defects fixed on the way

Neither is the cause, and both were worth fixing regardless:

1. **`backtest.walk_forward` called `find_matches` without `amplitude_series`**, so it hit
   the same mis-wired fallback the placebo did — and the Backtest tab prints a p-value
   from it. `Pipeline.match` already passed the correct series, so the live forecast tabs
   were never affected.
2. **`placebo.run_placebo` had the same gap**, so the placebo was measuring a
   mis-wired harness rather than the matcher.

### The transferable lesson

This section records **three consecutive wrong diagnoses** — §BU's own, plus one in each
of two drafts of this section — and all three shared a cause: they were *reasoned* rather
than measured, and each named a mechanism ("not exchangeable", "biased lift", "amplitude
artifact", "baseline population") without testing it. Every one was killed by the same
cheap experiment: change one thing, run the placebo.

Two things made the search terminate rather than run indefinitely, and both are worth
keeping:

* **A ground-truth negative control** (random windows standing in for matches → 0/20)
  proved the harness itself was sound, so a failure had to be a real defect.
* **An internal control with no baseline at all** (split-half within the matched set →
  20%) localised the problem to the *selection* rather than to any comparison, which is
  what finally ruled out every distributional explanation in one step.

§BP and §BR warn about exactly this failure mode against a third-party API. It applies
more sharply to a project's own unexamined statistics, because there the documentation
being misread is one's own prose.

The experiments behind this were run as four throwaway scripts under `scripts/`
(`diagnose_bu.py`, `isolate_bu_source.py`, `check_permutation_calibration.py`,
`decisive_bu_test.py`). They have since been deleted: each reached into
`matching.py`/`forecast.py` internals through a `sys.path` shim, so keeping them would
have meant maintaining code that had to track every refactor of the engine it was
measuring. **§BU stands on the reasoning above**, which is what actually settled the
question — the scripts were the means, not the finding.

---

## BX. Session boundaries: it is the forward *horizon* that spans the closure, not the window

### The question, stated precisely

A 1-minute bar series has 20 overnight closures in it. There are two ways a closure can
touch a matched window, they are **not** the same question, and only one of them
corrupts a reported number:

1. the window **straddles** a closure — it *contains* one gap bar; or
2. the window **ends on a session's final bar** — so §Z1's forward return, anchored on
   that last bar, **leaves** the session and measures the overnight gap.

### Measured, on the live QQQ archive

`data/qqq_1min_20260831_20260930.csv`: 8 049 feature bars, 21 sessions, 20 closures.

**The gap bar is not small — it is large.** I expected otherwise and was wrong; the
first draft of this section claimed the opposite and was discarded.

| quantity | value |
|---|---|
| median \|log return\| across a closure | **3.6e-03** |
| median \|log return\| within a session | 1.6e-04 |
| 99th pct \|log return\| within a session | 1.1e-03 |
| **ratio: gap bar ÷ typical bar** | **22×** |
| **ratio: gap bar ÷ intra-session p99** | **3.2×** |

**Case 2 is a 20× forward-return inflation.** Over *all* candidates at L=60:

| h | ends at a closure | ends mid-session | ratio |
|---|---|---|---|
| 5 | +5.63e-04 (n=20) | +2.76e-05 (n=7 965) | **20.4×** |
| 15 | +8.79e-04 (n=20) | +8.52e-05 (n=7 955) | 10.3× |
| 30 | +1.66e-03 (n=20) | +1.71e-04 (n=7 940) | 9.7× |
| 60 | +1.27e-03 (n=20) | +3.43e-04 (n=7 910) | 3.7× |

The ratio falls with `h` because a longer horizon averages the gap against more
trading — the inflation is *concentrated at short horizons*, which is where a 1-minute
tool is used. It is also exactly the hazard the app's own help text already named
(`app.py`): a window "can manufacture a forward return out of the opening auction."

Note the sample size: **20 windows**. That is why this survived every prior test — too
few to register in an aggregate, too systematic to read as noise.

### Why case 1 is *not* excluded anyway

A straddling window is scored on its own 60 bars, one of which is a 22× outlier. That
*is* a distortion of the shape distance — but it is a distortion of the **ranking**,
and it is small in the only currency that matters here:

| mask | pool | masked | matched fwd mean (h=60) |
|---|---|---|---|
| none | 7 990 | 0% | +3.46e-04 |
| **horizon-only (shipped)** | 6 730 | **15.8%** | +2.25e-04 |
| horizon + straddle | 5 530 | 30.8% | +1.72e-04 |

Excluding straddlers costs **half the remaining pool** (L=60) — rising to **62%** at
L=240, where nearly every window crosses a boundary — and moves the matched forward
mean by less than the gap between two adjacent horizons. Only **2 of 50** matches
straddle at all: NMS's one-window separation already rejects most of them, because a
window that spans a closure is mostly *shape* noise and does not rank well.

So the straddle filter buys a cleaner ranking at a price the archive cannot afford.
It is **not shipped**. If a future archive shows straddlers winning an unusual share
of the top-`k`, that is the measurement that would reopen it — and it would be a
*ranking* measurement, not a forward-return one.

### The fix

`matching.find_matches` gained `valid_mask`: a boolean over *window starts*, applied to
the candidate pool **before** NMS and **before** the §E percentile population. Applied
after ranking, every percentile would describe a population the masked windows had
already left — one that does not exist.

* `pipeline.session_boundary_mask(timestamps)` — marks bars that **open** a session, in
  **US/Eastern** days. Bucketing in UTC splits an Eastern session at 20:00 ET and
  would mark every evening bar as a boundary.
* `matching.forward_horizon_valid_mask(boundary, L, h)` — per window start, is any
  boundary inside `(anchor, anchor + h]`? O(n) via a cumulative sum, because it runs
  on every interactive match. A boundary **at** the anchor is not counted: that bar
  opens the session the horizon starts in, so the horizon never leaves it.

Wired into `Pipeline.match` / `Pipeline.run` (default on, `session_mask=False` opts
out), `backtest.walk_forward` (on the **history** slice — building it from the full
series would leak later boundaries into a blind step), and
`panel.find_panel_matches` / `PanelSearch.run` / `PanelSearch._baseline`.

**The baseline is masked too.** A control drawn from a wider pool than the treatment
is not a control, it is a handicap, and the lift against it partly measures the
treatment's own censoring.

### Verified

| | uncensored | censored |
|---|---|---|
| QQQ, L=60, k=50 — matches whose horizon crosses a closure | **12 / 50** | **0 / 50** |
| Panel (8 SP500 names), k=40 — same | — | **0 / 24** |

`n_masked` is reported **separately from** `n_excluded`: §M's self-exclusion and the
mask overlap near the query, so the two must never be summed. `n_excluded` stays the
total, because that is what the §E denominator is built from.

### Rejected, by measurement

| hypothesis | measured | verdict |
|---|---|---|
| The gap bar is tiny, so straddlers are harmless | it is **22×** a typical bar | **rejected** |
| …so straddlers must be excluded | costs 30.8% of pool at L=60, 62% at L=240; only 2/50 matches straddle; matched mean moves less than one horizon | **rejected** |
| The inflation is a matching artefact | reproduces on all 20 boundary-ending windows, matched or not | real |
| UTC-day bucketing | splits Eastern sessions at 20:00 ET | **rejected** |
| Masking the baseline too distorts it | treatment and control must share a population | kept |
| The placebo should carry the mask | its data is a *continuous* minute series — no boundaries, so a mask is a no-op that looks like coverage | **rejected** |

### Known limitation

The cached-profile path (`matrix_profile.top_matches`, §S) reads a `ProfileResult`,
which carries **no timestamps**. It cannot apply this mask and does not. Any claim of
§BX coverage must exclude that path.

### Not extended to the *query* window — deliberately

The app used to confine the **query** to a single trading session, on the reasoning
above: a window across an overnight close scores a shape the market never produced, and
its forward return can be manufactured out of an opening auction. That was
`resolve_query_window(bounds=…)` fed by `session_for_index(sessions, brush_start)`, with
`latest_session_window` narrowing the unbrushed default to the newest session wide
enough.

**Both were removed.** The reasoning is sound about the risk and wrong about the remedy:

* Confining the query did not keep the gap-jump out, it just **moved the window without
  being asked** — an overhanging brush shifted inward, one wider than a session capped
  at 390 bars. A 600-bar drag silently became 390 bars of a day the reader never picked,
  and the band on the chart stopped sitting where it was drawn.
* What corrupts a *measurement* is the **forward** case, which is §BX and is a property
  of the horizon, not of the window. Censoring the candidate pool fixes the reported
  number without touching where the reader pointed.
* A session is not a fence anyway — on the 24/7 instrument it sliced a continuous tape
  at an arbitrary Eastern midnight.

So the two are asymmetric on purpose: **candidates are censored by §BX, the query is not
censored at all.** The cost is real: a query spanning a close carries one ~3% bar, so it
may match other gap-containing shapes, and its *own* forward return still measures the gap
as a move. The honest follow-up, if that matters, is a query-side **horizon** mask — not
a fence, which would restore the relocation problem for no measurement gain.

`tests/test_matching.py` pins the mask that remains; `tests/test_selection_parsing.py`
pins the fence's absence, so re-introducing it means editing a test that says it is wrong.

### The transferable lesson

§BW recorded three wrong diagnoses of one bug, all by reasoning rather than
measurement. This section adds a fourth kind of error, and it is the cheapest of all:
**an unmeasured premise, stated confidently enough to be built on.** My first draft
opened by asserting the gap bar was "~70× smaller than a normal bar" and used that to
justify a straddle filter. Re-measuring it gave **22× larger**. The whole design was
pointed the wrong way by a number I had never run — and I had run *plenty* of numbers,
just not that one.

The general form: when a fix is justified by a claim about the data, that claim is the
fix. Measure it before building, and re-measure it before writing it down.

---

## BY. The Price tab's top chart scrolled on every brush — §BU's alignment cure was worse than the disease

**Reported as:** the top chart in the Price tab should not scroll; on selecting a
window of data it scrolls.

### What was actually happening

`render_price_tab` sized its view with

```python
aligned_view(pipe.n_bars, start_idx, stop_idx, chart_width, anchor)
```

and the Price tab computed `anchor = shared_anchor(n, price_width, spans)` over the
query **and** the best match. So the visible range was a function of the query — the
one thing the reader is changing while dragging a box.

Worse, it was a function of the *match* too. Any rerun that found a different match
re-framed the tape for an unchanged brush, so an unrelated control could move the
chart under the reader.

Measured at `n=8069`, view width 1439, match at bar 3000 — four brushes inside the
visible window, four different views of the same trailing five sessions:

| brush at | view before | band at x offset |
|---|---|---|
| 6630 | (6031, 7470) | 599 |
| 7000 | (6401, 7840) | 599 |
| 7500 | (6630, 8069) | 870 |
| 7829 | (6630, 8069) | 1199 |

So the tape slid horizontally and the band jumped 599 → 870 → 1199 bars along x. The
first two rows are the pathological case: the chart was scrolled *off* the trailing
window entirely, so a reader brushing near the left edge was working against tape
that had just moved.

### The fix

Pin the view to the trailing window the app already computes, `(chart_from, view_stop)`,
which cannot depend on the query, and draw the band where it was brushed. After: one
distinct view across every brush in the archive. `anchor` was removed from
`render_price_tab`'s signature entirely rather than left accepted-and-ignored — an
unused argument is an invitation, and the next edit that reads it puts the scrolling
back.

### What §BU cost, and why that trade was right anyway

§BU fixed a real 400 px band misalignment, and this change gives up the *shared* offset
in the Price tab specifically. It is not a loss of anything still working: the
pannable match panel drops the anchor and centres its own band unconditionally
(`_render_best_match_pair`), so the two band offsets have not agreed since panning
existed. Equal **bar width** — a bar the same number of pixels on both panels — is the
property that actually keeps the two shapes comparable, and `price_width` still carries
it to both renderers.

`shared_anchor` and `aligned_view` stay: the Price tab's match panel still aligns its
query and match panels, and `TestAppAnchorWiring` still guards that. Only the Price
tab's anchor is gone.

### The general lesson

§BU optimised a *load-time* property — where the bands sit before you touch anything —
by giving a *load-time* input (the match position) control over the *entire axis*. A
pan-anchored view is not a framing choice, it is a viewport: everything downstream
inherits it, including gestures the reader is mid-way through. §BU's arithmetic is
correct and its tests all still pass; the defect was in what the anchor was wired to,
not in the intersection it computes — which is exactly the class of bug a geometry
test cannot see, since `aligned_view` and `shared_anchor` are both fine in isolation.

Two of the three guards that failed here also **passed for the wrong reason** while the
bug was live: `assert "shared_anchor(n, price_width, spans)" in body` and
`assert "pannable" not in body` are both satisfied by *comment text*. Rewriting them
against the parsed AST (`test_price_tab_no_longer_computes_an_anchor`,
`test_query_chart_is_not_made_pannable`) was necessary for the guard to mean anything.
Verified by mutation: reintroducing the old wiring fails both; the new
`TestPriceChartWindowIsBrushInvariant` evaluates `render_price_tab`'s real view
arithmetic lifted from the source, so a change to it breaks the test rather than
invalidating it.

### Second cause: the fetch cache never hit, so the live tape grew under the reader

Pinning the view was necessary but not sufficient. The browser check still saw the axis
creep by a bar on some brushes, so the number was instrumented rather than argued with —
`n`, `chart_from` and the store's `id()` printed once per render:

```
id=4908179200 n=41702 chart_from=35862
id=4422744960 n=41702 chart_from=35861
id=6425589056 n=41702 chart_from=35861
id=6411134912 n=41707 chart_from=35867
```

**A different `id()` every render.** `_FETCH_CACHE` was a module-level dict, and
Streamlit re-executes the script in a fresh namespace on every interaction — so the dict
was re-created empty every time. It was a cache that never hit: every brush re-downloaded
~29 days of 1-minute bars from Yahoo. Two consequences, and only the first is obvious:

* slow — a full Yahoo round trip per interaction;
* **wrong** — the archive is live and still filling, so `view_stop` grew between
  requests (`n` 41701 → 41702 → 41705), the trailing window's right edge moved, and the
  chart moved with it *even though its window was correctly pinned*.

So "it scrolls" was two independent bugs stacked: the view was derived from the query
(§BU's anchor), *and* the data under the view was being re-fetched per interaction. Fixing
only the first leaves a residual drift that looks like the same bug and is not.

The store is now `_fetch_store()`, a `@st.cache_resource` singleton — same process
lifetime, but reached through the one mechanism that survives a rerun. `refresh=True`
still bypasses it, so pressing **Fetch** still picks up the current session (verified in
a browser: the bar count advances and the archive stays populated).

`test_fetch_store_survives_a_rerun` asserts the *decorator*, not the docstring — the
note above the definition explains at length why a plain dict fails, so any substring
check would pass on the prose describing the old bug. The same trap bit this section
twice: three separate assertions here were satisfied by comment text rather than code.

### Verification

Driven in Chromium against the live app, not reasoned about. `xaxis.range` read from
Plotly before and after three brushes (far left, middle, right):

```
BEFORE             [35856.5, 41701.5]
after far left     [35856.5, 41701.5]   UNCHANGED
after middle       [35856.5, 41701.5]   UNCHANGED
after right        [35856.5, 41701.5]   UNCHANGED
tick labels        identical throughout
```

Bit-identical, where the pre-fix chart produced four different views for the same
trailing five sessions.

### The transferable lesson

The residual drift was invisible in Python and visible only in the browser, and it was
*invisible in Python because the window was genuinely correct* — the bug was one level
below the thing being fixed. Pinning the view was not wrong; it was incomplete, and the
only reason it looked finished was that the arithmetic it produced was right. A second,
independent cause was supplying the motion. When a fix lands and the symptom *almost*
disappears, the residue is evidence that the diagnosis named one cause where there were
two — measure the remaining motion instead of deciding it is cosmetic.
---

# PART VII — A SECOND RESOLUTION

## BZ. Daily bars: the calibration was never one constant

### What changed

The package supports `1m` and `1d`. Not "the fetch layer takes an interval" — a second
*resolution*, with every number that depends on it resolved from one table
(`src/timeseries/timeframes.py`).

This section records the reasoning, because the change looks like a feature and is
mostly an argument about where a number belongs.

### The problem: a calibration is not a constant

`fetch.py` used to carry a long module docstring arguing that it should have **no**
interval selector, because 1-minute was "baked in far deeper than one constant". That
argument was correct. What it missed is that the sentence it was making was
*incomplete* — and the missing half is the actual lesson.

The numbers that had to transfer were scattered across four modules, each individually
correct and locally well documented:

| Number | Lived in | Correct on daily? |
|---|---|---|
| Yahoo interval, 8-day request cap, 29-day retention | `fetch.py` | no — none of the three limits exist |
| 390 bars per session | `store.py` | no — one bar *is* a session |
| 180-second intra-session hole threshold | `features.py` | no — a daily bar has no interior |
| 20-bar rolling z-score | `features.py` | yes, but as 20 *minutes* against 20 *sessions* |
| ~29 days of history | `app.py`, help copy | no — daily goes back decades |
| 1–3 bps round trip | `app.py`, help copy | no — a different cost |

The last two are the ones that matter most, and neither is code. A help dialog that
says "every 1-minute bar Yahoo has (~29 days)" while charting two decades of daily
bars is not stale prose; it is a wrong number in the one document a reader consults to
check the numbers on screen.

### Why a literal fails silently, every time

The reason this could not be caught by testing for correctness is that the wrong
answers look like *corruption* rather than like errors:

- daily bars under the 180-second rule → every day flagged as a hole
- daily bars under the 390-bar rule → every day reported as a truncated session
- a daily fetch clamped to the retention window → a suspiciously short archive

Each of those sends an operator looking for a download that never failed. **A
calibration error does not announce itself; it manufactures a plausible story.** That
is the whole argument for naming every resolution-dependent number in one place, next
to the reasoning for it, rather than distributing them as literals that each read
correctly in isolation.

### The structure

One frozen `Timeframe` per resolution, holding the Yahoo interval, the filename slug,
the gap threshold, session arity, the rolling base, the window bounds, the view size,
the horizons, and the null's volatility. Every module reads it through
`get_timeframe()`. Adding a third resolution is a new row.

The gap threshold is typed `Optional` and is `None` on daily, deliberately. Returning
180 would not be a conservative default — it would make the *number* mean something
different from what it means on intraday, which is worse than having no threshold.

`validate_registry()` asserts the table is self-consistent in the test suite rather than
at import, so a bad edit is a failing test and not an uninstallable package.

### Three things that turned out differently than expected

**1. The intraday gap rule already reported 0 on daily data.** The obvious assumption —
that consecutive daily bars are 86,400 s apart and would therefore trip a 180-second
threshold — is wrong, because the §BF filter only counts a delta whose predecessor
shares the same Eastern date, and every daily bar is its own date. Measured, the
unfiltered count is 0 on both resolutions.

The daily branch was therefore *not* added to fix a wrong number. It was added because
a multi-bar-per-day frame would not be 0, and because "one bar is a day" is an
assumption the validator should not be resting on. The docstring records the
measurement rather than the assumption, since the assumption is what a future reader
would otherwise re-derive and get wrong.

**2. `validate_session`'s regular-hours check is the one that genuinely breaks.** Yahoo
stamps a daily bar at the session *open*, and the comparison against 09:30 ET is
exclusive — so one daily bar is reported as "1 bars before 09:30 ET". The daily branch
removes that, and the "short session: 1/390" alongside it.

**3. The placebo null needed two separate fixes, and one was easy to miss.** The daily
null has to be a *business-day* walk, or every Saturday and Sunday becomes a session
boundary the real archive does not have — which widens the null in a direction unrelated
to the statistic, and lets the placebo pass for the wrong reason.

The one that is easy to miss is the volatility. `sigma` is **per bar**, and the daily
null must carry a daily-scale figure (~1% vs the intraday ~0.01%). The rolling z-score
is scale-free, so a wrong `sigma` does not distort shape matching at all — but the
amplitude term is measured on raw returns, so a 1e-4 daily sigma leaves every window
equally dead and the amplitude penalty inert. The null would still produce a
plausible-looking p-value while testing a series that resembles nothing.

Verified on live-generated nulls: nothing significant across four daily seeds
(worst adjusted p from 0.08 to 2.7).

### Two defects found only by running against the live endpoint

Every unit test was green before either of these. Both are recorded because the
*reason* they were missed is the point.

**§BX's forward-horizon mask censored the entire daily candidate pool.** §BX corrects a
forward return that would otherwise measure an overnight closure: the horizon runs off
the end of a session, so "the next N bars" are really one overnight gap plus N-1 minutes
of trading, inflating the return ~20x.

On daily there is nothing to fix. A daily bar *is* a session, so
`session_boundary_mask` returns true for **every** bar — measured, 6264 boundaries in
6265 bars of live QQQ daily data — and the mask then admits **0 of 6206 candidates** at
every horizon. The search returns nothing at all.

The failure mode is the reason this is worth a paragraph. Zero matches is not an error;
it renders as "this shape has no historical analogue", which is a *confident claim about
the archive*. A reader who believed it would conclude something about QQQ's history
rather than about a mask, and the QQQ archive is the part most likely to be believed.

The fix is to skip the correction where its premise does not hold, rather than to
special-case the mask. Intraday is untouched: the same call on 1-minute still returns a
mask admitting 6,671 candidates.

**`Pipeline.run` never consulted its own resolution for horizons.** It defaulted to the
module-level `DEFAULT_HORIZONS = (5, 15, 30, 60)` — so a daily pipeline computed
horizons of 5 weeks through 3 months. The horizon-60 branch then produced *no*
candidates at all (a 60-bar horizon behind a 60-bar window needs 120 forward bars), so
the query came back with zero matches and a `sufficient=False` forecast.

`forward_returns` and `baseline_returns` had the same default, which is the worse half: a
control group built on different horizons than the treatment measures a different thing,
so the lift would not have been a lift. All three now resolve from `self.tf`.

**Why the tests missed both.** The suite exercises the daily path against synthetic
fixtures, and against a fixture the mask's premise is *not* violated — `daily_bars`
produces one bar per business day, so the boundary pattern it creates is exactly the
intraday one, and the mask's return value looks correct. Nothing in a synthetic fixture
reproduces the fact that a real daily archive has no bar interior. The tests that
*did* catch these were the ones asserting an end-to-end symptom (match count above
`MIN_MATCHES`) rather than a return value, and the live run.

### What is gated, and why

**The two tabs are independently resolved.** Price on 1-minute while Forecast is on
daily is a valid and occasionally interesting configuration; matching only ever
compares like with like.

**The fetch cache is keyed on `(symbol, timeframe)`.** Keyed on the symbol alone — as
it was — a reader switching QQQ from 1-minute to daily is served the *cached minute
frame* under a daily caption: a chart of five weeks of tape labelled as two decades of
daily bars, with no error anywhere and nothing on the page to tell them apart.

### The transferable lesson

§BY's lesson was that a correct-looking fix can be incomplete because the bug is one
level below the thing being fixed. This is the same shape one level up.

The package had already worked out that 1-minute was deeper than one constant. What it
had not worked out was that *"deeper than one constant"* is an argument for **naming
the calibration**, not for refusing a second value. The original docstring treated the
absence of a selector as the point; the correct conclusion was that the selector needed
a single source of truth behind it. With that in place, adding a resolution became a
row in a table — and the risk that remained was entirely in the *strings*, which is
where the remaining work went.

---

## PART VIII — §CA: the resolution gate, and three bugs that 709 green tests could not see

### §CB. The dropdown that moved and did nothing

The per-tab resolution dropdown reported by the user as "drop down daily isnt helping"
was **write-only**. Its widget key was passed as `key=` to `st.selectbox` and read
*nowhere*; `tf_key` was only ever written from itself plus a seed. Choosing *Daily*
moved the control, and the page went on charting 1-minute bars under a Daily caption —
a chart of five weeks of tape labelled as two decades of daily bars, with no error
anywhere to explain it.

My own comment claimed `resolve_ticker` read the widget key. It did not. That claim
was the defect: the code documented the intended wiring rather than the actual one, so
the comment and the source agreed with each other and both disagreed with the
program.

**The lesson is not "read the widget."** It is that a control whose value cannot be
observed is not a feature, and *documenting* a wiring that does not exist converts a
runtime bug into a reading-comprehension puzzle for the next person — including me.

### §CC. Why the fix is a startup gate rather than a repaired dropdown

Repairing the dropdown would leave one resolution per *tab*, which is the deeper
problem: a tab whose archive differs from the one the page title names. The gate
removes the class instead of fixing the instance.

```
                 before                         after
  resolution ─── per tab (2 dropdowns)    one per session, asked once
  chosen when ── any time, mid-session    before anything is built
  can disagree ── with the page caption    cannot: not independently changeable
  answering ───  a widget write (unsafe)   a non-widget key + on_change
```

**A radio cannot commit its own default.**  ``on_change`` fires only when the value
*changes*, so a reader who accepts the shown option -- 1-minute, the likeliest answer
to "which resolution?" -- produces no callback at all and would sit behind the gate
forever.  The gate therefore has an explicit **Continue** button that commits whatever
is selected.  Moving the radio off the default still commits on its own, so the button
is only load-bearing for the one case that would otherwise be unreachable.

This is the second time this gate has been broken in a way no text assertion could see,
and both defects were in the *same function*.

Three design points worth keeping:

**The gate returns `None` from `main()` until answered, rather than defaulting.** A
default would have to be *some* resolution, and the wrong one means downloading an
archive the reader did not ask for — 6,285 daily bars rather than ~7,800 minute bars,
a visible and wasteful thing to do on their behalf.

**A committed answer is parked in a non-widget key** (as a clicked Fetch button
already was, via `PENDING_SUFFIX`), because a registered widget's key cannot be
assigned to: Streamlit raises `StreamlitValueAssignmentNotAllowedError`. My first
gate version did exactly that, *and* compared the radio's return value against the
widget's own key — so the branch was unreachable and the gate never resolved at any
resolution. Both faults are invisible to a text-asserting test suite.

### §CD. Bar-indexed state is namespaced by resolution

`state_key(base)` appends `_@tf<key>` to every session key that holds a bar index:
the two brushes, the resolved forecast span, both run signatures and both applied
spans. Index 3,000 is 3,000 minute-bars into QQQ and 3,000 daily-bars into QQQ —
fifteen years apart.

The stale-key tuples still name the **base** keys, and `reset_query_state` applies
`state_key` at the point of popping. That split is deliberate: the tuple is the
documented contract for *which state a scope owns*, and that answer does not change
with the resolution. Only the spelling is qualified.

Popping the raw key is a **silent** failure — the brush is written to
`sel_price_view_@tf1d` and read back from the same place, so a raw pop evicts nothing
and the previous ticker's brush survives onto the new ticker's chart. Verified by
mutation.

### §CE. Three defects that only running the app could find

Every other test in this suite reads `app.py` as text or `exec`s single functions out
of it. Both are blind to a class of failure that only exists when the module runs end
to end. Three such defects shipped, and **709 tests were green through all of them**:

1. **`render_ticker_input` contained a duplicated `with col_in:` block** — a
   `replace_string_in_file` matched a partial block and appended rather than
   replacing. `st.text_input(key="ticker_input_price")` then ran twice per pass and
   raised `StreamlitDuplicateElementKey`.
2. **`main()` drew the Forecast input in the not-ready stub and then called
   `render_forecast_tab`, which drew it again.** The ready path crashed.
3. **The startup gate itself was broken** (§CC).

Defect 2 is the instructive one. Two tests guarded that invariant — "the not-ready
forecast tab must still draw its input" and "the input must come before the
availability gate" — and **both were true**. Each looked at one branch; neither
looked at the other. A guard that checks the fragments cannot check the pass.

*(The two tabs have since been renamed: the fixed reference is now **Projection** and the
brushable tab is **Forecast**. The widget keys and the `"forecast"` scope string were
deliberately left alone, so the test names in the assertion messages still refer to the
tab as it was called at the time of the defect.)*

So `TestTheRealAppRuns` now executes `app.py` through Streamlit's own `AppTest` at
both resolutions and asserts the page builds, that no widget key is registered twice,
and that the rendered resolution label matches the gate's answer. It is slow (it
builds two pipelines and charts them), which is why it is a deliberate handful of
tests rather than a fixture.

`WidgetAwareSessionState` in `apphelpers.py` exists for the same reason in miniature:
it refuses writes to a registered widget key, which is the Streamlit rule the first
gate version violated. A bare `dict` — what every other helper passes — accepts that
write silently, and that is precisely how the bug reached a green suite.

### §CF. The transferable lesson

§BY: a correct-looking fix can be incomplete because the bug is one level below the
thing being fixed.

§BX: a mask that was right for one resolution silently annihilated the other.

Here the pattern is: **a test suite that checks fragments cannot see a collision
between them.** Each assertion was locally true, each was reasonable, and the
combination was fatal. The only thing that caught it was executing the program.

The generalisable rule: *when two things can only fail together, one of them must be
tested together.* For a UI that means running it; for pure logic it means the same
test rather than two. Duplication is not a style question, and "this looks redundant"
is exactly the judgement that leaves the crash in.


---

## PART IX — The local daily archive

Daily mode was wired to the 1-minute panel archive, which is structurally wrong for
it. That archive is 1-minute bars partitioned by session, and it is bounded by the
provider's ~29-day retention window. Daily bars are one row per session, are
unbounded in lookback, and are exactly the case the existing per-session
partitioning was never designed for.

### §CG. The store hard-coded 1-minute answers — measured, not read

Two defects in `store.py` would have silently corrupted every daily write. Both were
found by **measuring** the code's behaviour, not by reading it, because the code
looks correct in the abstract.

`validate_session` is written entirely in terms of a 390-bar trading day. Point it
at a one-bar frame and it reports `short session: 1/390 bars` for every daily bar,
ever. A second of the same shape: `_session_settled` decided "is this session still
trading?" by comparing the last bar's time against the close-minus-one-minute
boundary. A daily bar's timestamp is 09:30 ET, which is always before that
boundary, so **every daily bar was classified as in-progress, forever**. The
visible symptom was that a settled day's revision merged as if it were growth and
`n_revisions` never moved.

The fix is to thread the resolution through, not to special-case daily. `write`,
`validate_session` and `_session_settled` all take `timeframe`, and the daily
branch of `_session_settled` is the honest one: a daily session has settled once
its calendar date is in the past.

### §CH. Two off-by-ones, and why the obvious fix made it worse

The first fetch of AAPL's daily history began on 1980-12-13. It should have begun
on 1980-12-12. One session missing, at the very front of the archive, where nothing
checks it.

The naive fix — push the fetch `stop` forward a day — **lost more history than
before**, because the request span is anchored to `stop`, so moving `stop` forward
moves the *start* of the window forward with it. Correcting the end of the window
naively moves the start of the data with it; you have to widen the *span* and leave
`stop` alone.

The bug appeared twice because the arithmetic is duplicated on both sides of the
fetch: once where the window is resolved and once where the frame is sliced back to
the requested range. A table in the script's docstring now records the measured
window for each side, so the two can be checked against each other rather than
against memory.

### §CI. A default that truncated 21 years of history, silently

`DEFAULT_DAILY_DAYS` was 25 years. yfinance's own daily default is the same. It
produces **no error** — it produces a shorter archive that looks complete, has a
manifest, passes every consistency check, and is missing AAPL's entire history
before 2001-10-11.

A truncating default is worse than a failing one, because nothing downstream can
tell the difference. The default is now 17,000 days (~46.5 years), which reaches
past the oldest listing in the index, and `download_daily.py` records the earliest
date it actually observed so that a future truncation is visible in the log rather
than only in the data.

### §CJ. Per-session storage is pathological for one bar per day

The 1-minute layout is one Parquet file per session. For daily that is one file,
and one directory, **per day of history**. Measured on AAPL alone: **90MB and
11,544 directories for a single ticker**. Projected across the panel: ~45GB and
5.8 million directories. The behaviour was correct and the cost was not.

So daily is stored the other way round: **one file per ticker**, holding that
ticker's entire history, with the session as a column. Measured: **546KB, one
file**. Projected across the panel: ~275MB, 503 files.

What this gives up is the per-session *file*, not the per-session *decision*.
Unchanged, revised, in-progress and rejected are still decided per session and
still reported per session; they just all live in one file. Both readers —
`_iter_partition_files` and the manifest builder — walk the two layouts through a
single shared generator, so the two code paths cannot drift apart as the archive
grows.

The invariant worth stating: **the manifest still has one row per session**,
because per-session fingerprints are still computed and recorded, even though the
file is whole-ticker. That is what makes `verify_manifest` mean the same thing on
both layouts.

### §CK. `constituents.csv` was overwritten, so a fetched symbol was deleted by the next run

`constituents.csv` was written unconditionally from the constituent scrape, and only
when the universe *was* the scrape — `--tickers BTC-USD` wrote no sidecar at all. So a
symbol fetched explicitly got its bars and its manifest rows (the archive genuinely
held it) and then no registry row. Running the full download afterwards, which every
operator eventually does, **rewrote the file with the scrape result and deleted every
non-constituent** — so the archive held bars the index did not know existed.

Two things were wrong, and only one of them was visible:

* **the write replaced rather than merged.** Fixed by
  `store.register_symbols`, which reads what is on disk, merges, and de-duplicates on
  the Yahoo spelling so `brk.b` and `BRK-B` stay one instrument.
* **a symbol with no label had nowhere to go,** and the tempting fix — a blank cell —
  is worse than the problem. `pd.read_csv` reads blank as `NaN` and `NaN` is
  *truthy*, so a blank sector would have passed every guard in `panel.find_panel_matches`
  and pooled every unlabelled symbol into one fabricated same-sector distribution.
  Hence the explicit `UNKNOWN_SECTOR` marker, filtered at the single read boundary,
  `store.read_sectors`, so `panel.py` needs no notion of it at all.

Both were found by *running* the merge, not reading it, and the second only after the
first was fixed — which is the usual order. The first version of the merge emitted a
placeholder row for *every* requested symbol, so `keep="last"` let a fresh `unknown`
overwrite a real GICS sector already on disk. Measured on that merge:

```
call 1 (no table)  -> AAPL = unknown
call 2 (table)     -> AAPL = Information Technology
call 3 (no table)  -> AAPL = unknown      <- every re-run stripped every sector
```

The rule that fixes it is asymmetric on purpose: a placeholder row is emitted **only
for symbols the registry does not already hold**, so a bare register can only fill
gaps, while a constituent table may still *upgrade* an `unknown` to a real sector.
Upgrades are the one overwrite the file allows, and they are the reason `--all` is
worth re-running.

A third thing worth recording, because the registry's contract is easy to state
wrongly: it records the symbols a run **actually fetched**, not the universe it asked
for. A typo, a delisted ticker or an index Yahoo does not serve returns zero bars, and
a registry listing it would be claiming to hold data that is not there. The archive's
own `store.tickers()` is the cross-check, and `tests/test_registry.py` asserts the two
agree.

### §CK. The vacuous test, and what finally killed it

A settled-day revision test was passing for the wrong reason, and three separate
attempts to make it fail were needed before the real defect surfaced.

The test asserted that a changed settled day is flagged, not merged. Mutation
testing — replacing the settled check with `return False`, so that no day is ever
settled — **did not fail the test**. It reported exactly what the correct code
reports.

The cause was a defect in the code under test, not in the test. `_write_daily`
computed the in-progress and settled sets, reported each of them, and then wrote
**regardless**. When nothing was settled, the write happened anyway and the
outcome coincided with the correct one. Two wrong paths converged on the same
answer, and a test that only inspects the final answer cannot tell them apart.

Two things fixed it, and the order matters.

First, the *behaviour*: a settled day must not be merged just because some other
day is unsettled. The revised rows are now dropped and only the in-progress ones
merged, so §B's warning cannot be silenced by an unrelated row.

Second, and this is the part worth keeping: **asserting either counter alone
cannot catch it.** A store that never settles reports `revised=3, extended=0` —
which is exactly what a correct store reports when every changed day is settled.
The two are indistinguishable from a single counter. What distinguishes them is
that **both** counters are non-zero and the stored file shows the settled day
untouched at the same time.

That is the same lesson as §CF, one layer down: *when two things can only fail
together, one of them must be tested together.* §CF was about two fragments of a
UI; here it is two counters of one call. A never-settled store and a
fully-settled store produce the same number.

### §CL. What was verified, and how

* 746 tests pass; the single failure is the live-archive size check, which fails
  only because the build is still running.
* The 1-minute archive is untouched: 503 tickers, 21 sessions, manifest
  consistent.
* AAPL's daily archive holds **11,544 sessions from 1980-12-12** with no missing
  days, measured from the built archive.
* Mutations B (remove the daily layout branch from `_partition_path`) and C (drop
  the settled rows unconditionally) are both caught by the suite.

The archive is verified against a rebuild, not against a checksum: the manifest is
rebuilt from the files and compared to the manifest, and a deliberately perturbed
day is used to confirm the revision check fires before the real build is trusted.

### §CM. The write was 36 seconds per ticker, and almost none of it was writing

The build crawled — about four tickers a minute — and the manifest was the
obvious suspect. It was not. Measured directly: `_write_manifest` cost **0.78s**
of an ~11s ticker, and the CSV it was rewriting would reach ~620MB. Real cost,
yes, but not the cost.

`cProfile` on a single full-history daily write found the answer, and it was not
where the effort was going:

```
   cumtime  ncalls  function
     36.05       1  _daily_manifest_rows
     32.89   23,089  fingerprint        <- 91% of the entire write
     10.29  277,078  pandas Series.__init__
```

Two defects, one of them free to fix:

* **`fingerprint(grp)` was called twice with identical arguments.** `fingerprint`
  is deterministic, so the second call could only ever reproduce the first. That is
  11,544 wasted calls on AAPL, and it is visible in the profile as 23,089 rather
  than 11,544. `fingerprint` and `observed_fingerprint` are now computed once, and
  they are equal here precisely because those rows describe what is on disk rather
  than a re-fetch.

* **The formatting was scalar.** `"%.17g" % x` applied through `Series.map` costs
  ~10 microseconds of pandas overhead per call for ~3 microseconds of actual work.
  `np.char.mod("%.17g", arr)` does the same formatting in one vectorised pass.

The second one needed verification before it could be trusted, because **a faster
fingerprint that hashes different bytes would turn every session in both archives
into a revision** — silently, and on the very first re-run. So the substitution was
checked to be byte-identical against the original scalar implementation, over the
archive's real prices and over NaN, infinities, `-0.0`, subnormals, unparseable
strings, integer columns, object columns, unsorted rows and Eastern-stamped
timestamps. Result: **identical in every case**, and **104,800 of 104,800** stored
daily sessions still match their manifest fingerprint afterwards, with **500 of
500** intraday partitions unchanged.

Two mutations confirm the new tests are not vacuous: rounding to `%.8g` — the
"cheaper" choice `fingerprint`'s own docstring rejects — is caught, and dropping
the Eastern→UTC normalisation is caught by the `eastern_tz` case.

The last one deserves spelling out, because it is the trap in this optimisation.
The obvious fast path for timestamps is to skip `utc=True` when the column is
already datetime. On daily that is **wrong**, because daily bars are stamped in
**Eastern** local time: a naive path would hash 09:30 where the original hashes
13:30, every session would fingerprint differently from what is stored, and the
whole archive would present as revised. The offset has to be computed, and
computing it honestly is why the timestamp branch still costs ~107 microseconds.

Net: **~33s of a 36s write → ~3.6s**, about 2×, from fixing a duplicate call and
vectorising the rest. The `%.17g` precision was not negotiable: rounding to 8
decimals would merge bars differing in the 9th decimal, which is inside a single
tick for most of the index, which is exactly the silent merge the fingerprint
exists to prevent.

### §CN. The lesson, again, at a third level

Three instances of the same shape, now:

| | Fragment tested | Failed together because |
|---|---|---|
| §BY | each branch of the availability gate | a session needed *both* to pass |
| §CF | each panel tab's widget keys | two tabs registered the same key |
| §CK | each counter of `store.write` | growth and revision were decided separately |

The pattern is stable enough to state as a rule for this codebase: **when two
decisions are made in sequence and then acted on together, test them in the same
call, and assert on the artefact rather than the counters.** Each time, the
counters agreed and the stored file did not — which is the whole reason §B
fingerprints files rather than trusting counters.

§CM is the fourth instance in a different costume: the scalar and vectorised
fingerprints produce *the same number* while hashing *different bytes*, so a test
that asserted "the fingerprint is stable" would have passed. It has to assert
"the fingerprint is the same bytes as the one that wrote the archive", which is
only checkable against the original implementation or against the stored manifest.

### §CO. The manifest was on the startup path, and nothing on that path read it

With the daily manifest at one row per *session*, the file is large: 132MB and
counting at 114 tickers, projecting to ~570MB across the index. Every
`PanelStore(...)` construction parsed it, eagerly, in the constructor.

Measured cost of that: **1.37s** at 132MB, so **~6s at full size** — before the
first widget rendered, on every app start, for a file that not one line of the
read path consults. `tickers()` lists directories, `sessions()` and `load()` read
Parquet, `coverage()` walks the tree with `_iter_partition_files`. The manifest is
consulted in exactly three places: `write`, `existing_fingerprint` and
`revision_count`.

The module already says the manifest is *derived* — `scan_partitions` reads the
tree directly, and `verify_manifest` exists precisely because the index can drift
from the disk. So deferring the read until something asks is not a shortcut, it is
the documented contract. Measured after: **construction 1.37s → 0.000s**, with
the cost landing on the first lookup instead.

The flag `_manifest_read` is set *before* the load, not after, so an archive with
no manifest is detected once rather than re-`stat`ed on every call.

### §CP. The bug this introduced, and why nothing caught it

My first version of the accessor recursed infinitely, because a blind
search-and-replace rewrote the accessor's **own** guard into a call to itself.
Caught immediately — 44 failures and a `RecursionError`.

The subtler problem was the one that did *not* fail. With the manifest never
loaded, a write merges against nothing and **replaces the index with only the rows
it just wrote**. Measured directly: after writing `AAA`, `BBB`, then `CCC` through
a fresh store, the manifest held 2 rows instead of 6. No exception, no warning,
and every subsequent operation on the archive still worked — `tickers()`,
`load()` and `coverage()` all read the tree and were entirely unaffected. The
archive would have quietly stopped indexing tickers that were already there,
surfacing only much later as `verify_manifest` reporting them as unindexed.

The 147 tests that existed at the time all passed. So the missing tests were
written to name the two halves specifically:

* a write through a **fresh** store must keep the rows of tickers it did not touch
  — this is the one that catches MUT F;
* the manifest must be loaded **once**, counted at `_load_manifest`, because
  "cached" and "re-read every call" return identical answers and only one of them
  is affordable at 570MB;
* the constructor must not read it, which catches the mutation in the other
  direction — the optimisation being undone.

Both directions are now caught: reverting the lazy read fails 2 of the 3, and
restoring the eager read fails the third. A test that only pinned one direction
would have let the other through, which is §CN's rule again — the cheap
implementation and the correct one are only distinguishable together.

There is also a meta-lesson in the fix for the test I wrote first. Its third
assertion asked the store to write a ticker while its manifest was deliberately
cleared and expected the earlier ticker to survive — which is not a property the
store has, or should have. It was asserting the absence of the bug instead of its
presence. Rewritten to count reads, which is the thing that actually distinguishes
caching from re-reading.

### §CQ. The daily archive was building perfectly and returning zero matches

The archive itself was correct. AAPL held 11,544 sessions from 1980; the manifest
verified; `load()` and `coverage()` were right; the app built at both resolutions.
And a daily search returned **no matches at all**:

```
1d  run: candidates=1284802  matches=0  masked=1284802  excluded=60
1m  run: candidates=3737766  matches=15 masked=633727   excluded=60
```

`ok=True`. 1,284,802 candidates scored. Zero results. No exception, at any `k`, for
every ticker. The whole feature was inert on daily and reported success while doing
it.

### §CR. §BX is vacuously unsatisfiable at daily resolution

§BX exists to stop a window's forward return from spanning two trading sessions: a
1-minute window crossing the close contains an overnight gap, so its forward return
is meaningless. It is implemented over **session boundaries** — and on daily there is
a boundary between *every pair of bars*, because one bar is one whole session.

Measured on AAPL:

| | bars | session boundaries | per bar |
|---|---|---|---|
| daily | 11,544 | 11,543 | **1.00** |
| 1-minute | 7,920 | 20 | **0.0025** |

So "does this window span two sessions?" is `True` for every window longer than one
bar, and applying §BX unchanged admitted **0 of 11,515 windows at every horizon**.
The intraday path masked 63,727 windows — the genuine overnight tail — and still
returned its 15 matches, which is why the bug was invisible from the resolution the
app opens on by default.

The fix is to recognise that the rule has **nothing to say** rather than to tune it.
`_censoring_can_bind` asks whether any run of `m` consecutive bars stays inside one
session; if none does, the censoring is vacuous and every window is admissible. That
is honest rather than permissive: on daily there is no in-session window to protect,
because every window *is* sessions.

After: daily returns its 15 matches, intraday is untouched at 633,727 masked.

The bound matters, and the third test exists because of it. `m == 1` is a **real**
daily case — a one-bar window's forward return does leave its session — so §BX still
censors it, and `test_one_bar_censoring_is_still_enforced_even_on_daily` pins that.
The skip is conditional on `m > 1` and on censoring being unable to bind, not a
blanket "turn §BX off for daily". Reverting the skip fails 1 new test; making it
unconditional fails 3 new tests **and 4 pre-existing intraday §BX tests** in
the store tests, which is the reassuring result: the correction is caught from both
sides by tests that existed before this bug was found.

### §CS. Why this survived a green suite

Nothing tested the *output* of a daily search, because before this there was no
daily search to test — the Panel tab was gated off on daily. Every existing test
covered `PanelStore`, the manifest, the archive layout, the app's rendering and the
intraday panel. The search path was exercised only at one resolution, and one
resolution cannot reveal a rule that is vacuous at the other.

That is §CN again, and the sharpest version yet: **the two resolutions are not two
copies of the same test.** A resolution-specific test would have passed here. Only a
test asserting that *both* resolutions return matches from the same query shape
finds it, which is why the tests here are written as agreement between archives
rather than as assertions about daily alone.

### §CT. The daily manifest is 567MB, and that is the price of one row per session

Projected from the build in progress: **4,133,857 rows, 567MB**, averaging 8,218
sessions per ticker — AAPL alone is 11,544.

This is the direct consequence of §CJ's decision to keep per-session manifest rows
on a layout that stores one file per ticker. It was a deliberate trade: the
per-session row is what makes `verify_manifest` mean the same thing on both
layouts, and what lets a revised day be reported *by date*. The cost is an index
larger than the data it indexes — ~567MB of CSV describing ~250MB of Parquet.

Three measured facts about that cost, because each one changed a decision:

| Operation | Cost | Decision it drove |
|---|---|---|
| `PanelStore(...)` | 1.37s @132MB, ~6s at full size | read the manifest **lazily** (§CO) |
| `_write_manifest` | 0.44s @112K rows, ~1.4s at full size | acceptable; **not** optimised |
| `_fetch` returning all frames | **1.3GB RSS** | keep, but understand it is the memory |

The manifest write looked like the obvious suspect at 3 tickers/min and was measured
at 0.44s — it was not the bottleneck. The real costs were the duplicated
`fingerprint` call (§CM, 33s/ticker) and the memory of holding every frame until the
write loop finishes. The second is inherent to the script's shape: it fetches all
503 symbols, then writes them, because `_verify_revision_check` needs a stored
ticker *and* its incoming frame. Streaming the writes would break that check, and
the check is worth more than 1.3GB on a machine with room for it.

The honest summary: **the archive is ~250MB of data and ~570MB of index, and the
index is the larger half.** That is acceptable because the index is derived,
verifiable, and now loaded only when something actually reads it — but it is not
free, and a future archive an order of magnitude larger would need the manifest
itself reconsidered rather than another cache in front of it.

---

## §CU. Daily charts printed a time of day that could not vary

### The report

*All charts in the daily frequency are showing time in the chart x axis; date should
be sufficient.*

Correct, and it was not one chart. `build_price_figure` and
`build_forecast_path_figure` both labelled their x axes with the same hand-written
expression:

```python
str(pipe.bars["timestamp"].iloc[i])[:16].replace("T", " ")
```

which is a UTC wall clock at every resolution. On daily it puts `09:30` under every
bar — a value that is *the same for every bar in the archive*, so the axis is not
merely over-precise, it asserts that the bars are spread across a day they are not.

### Why the same rule §BZ used applies here

§BZ removed a calibration that failed silently. This is the same failure in the
*strings*, which is where §BZ predicted the remaining risk would be — and it is the
same failure in one specific respect: **a number that cannot vary, printed where the
reader expects it to.** `bar_unit` already existed for the `+4 min` axis; the stamps
had no equivalent, so they kept their own literal at every call site. `fetch.py` had
a *third* copy of the same format string, in `FetchResult.summary`.

Three copies of one rule, each locally reasonable, is the arrangement §BZ's table
exists to dismantle — so the fix is not a fourth edit at the two axes but a single
definition every site reads.

### What was decided, and what it cost

| Question | Answer | Reason |
|---|---|---|
| Which date on daily? | the **Eastern** one, via `session_et` | so the chart's date is the date the match table's `session` column reports for the same bar |
| Which format? | ISO `2026-09-03` | drops the time from the existing format; no new vocabulary on the axis |
| Scope | charts **and** captions, metrics, tables, spinners | a fixed axis beside a caption still reading `09:30` is a half-fix the reader can see |
| `(UTC)` suffixes | conditional | a daily label is an Eastern date, so `(UTC)` becomes a false claim the moment the format changes |

**The zone claim is the part a change like this usually leaves behind**, because the
suffix is a separate literal from the format and sits in a different part of the
string. `start (UTC)` as a *column header* over a bare date is the same defect one
header smaller, so the header is now generated from the same registry as the cell
beneath it — asserted as a pair, since either half alone is satisfiable by accident.

### Where the definition lives

`timeseries.store.stamp_label`, beside `session_et`. `app.py` wraps it rather than
reimplementing it: the app's version resolves the resolution from `_tf()`, but the
*format* is not the app's to decide, and a second copy is how `fetch.py`'s summary
and a chart axis would come to print the same bar two ways — a discrepancy only a
reader comparing the two could ever notice.

### Two mistakes this change itself made

Recorded because both were caught by the tests written alongside them, which is the
only reason they are recorded at all rather than in a commit message.

**The `fetch.py` edit silently dropped the `→` between the two stamps.** Rewriting
`summary()` to format each endpoint separately lost the arrow that joined them. No
test asserted on `summary()`'s punctuation, because nothing had needed to — the test
I added asserted the *stamps* and discovered the missing separator. A rewrite of a
format string is a rewrite of the whole line, including the parts that were correct.

**A second `load_app_functions` namespace silently defeated the test.** The
resolution helpers read a module-level `ACTIVE_TIMEFRAME` **list**, and each
`load_app_functions` call builds its own namespace with its own copy of that list —
so a figure loaded through a second namespace kept reporting `1m` while the test
believed it had switched to `1d`. The forecast test duly reported `+0 min` on a
daily pipeline. The helper file now loads the stamp accessors through the same
mechanism as every other resolution-dependent name, and the test module loads
**once**: one namespace means one resolution for everything in it.

### The test that does the real work

`test_no_daily_tick_carries_a_time` asserts only that no daily label contains a colon.

That is deliberately weak on its face and load-bearing in practice. The obvious
stronger assertion — that the labels are distinct — would **not** catch this bug: every
daily bar in a real archive carries the same 09:30 stamp, so a correctly-formatted
daily axis has perfectly distinct dates while the broken one has perfectly indistinct
times. A uniqueness test passes on the defect. `test_every_daily_tick_is_a_real_date_in_the_archive`
is the complement: it looks the labels up in the archive's own `timestamp` column, so a
formatter that fell back to an index or to the frame's first date fails too.

### Status

Daily axes print dates; intraday keeps the clock. Verified on the live daily archive
(A, 6,758 bars, 1999-11-18 → 2026-10-02) at both resolutions, and `run_app` boots
clean at `1d` and `1m`. Intraday output is unchanged, including the `fetch.py` summary
line — asserted rather than assumed, per §BZ's argument that a daily feature can
always prove itself by breaking the old path quietly.

# PART VIII — DATA LAYER REVIEW (download / store / refresh)

A review of how bars are downloaded, stored and refreshed, measured against
the live archives rather than read off the code. Two defects were live in the
data itself, not merely latent in the code.

## CH1. CRITICAL — the partition walker hid whole tickers' histories

`_iter_partition_files` yielded a ticker's flat `bars.parquet` and then
`continue`d past its `date=` directories, on the assumption that a ticker
lives in exactly one layout. Measured on disk: `sp500_panel/ticker=AAPL`
holds a flat file (165 bars, 1 session) beside 58 `date=` partitions
(~21,000 bars), and 246 tickers in `sp500_daily` hold the reverse (a daily
flat file plus ~6 intraday partitions each, 1,472 files). Every reader —
`load`, `sessions`, `verify_manifest`, `rebuild_manifest` — agreed to ignore
the nested half, so AAPL loaded as 165 rows / 1 session and the manifest
check reported the archive consistent. The walker now yields both layouts;
`scan_partitions` de-duplicates on `(ticker, timestamp)` and normalises
`session` to one string dtype (the flat file carried Timestamps, the
partitions strings — concatenated, comparisons raised). `rebuild_manifest`
indexes the flat file's sessions and appends nested rows only for sessions
the flat file does not cover, so a daily rebuild still describes daily bars.

## CH2. CRITICAL — the sidebar Sync button never ran a sync

`render_archive_sync`'s fragment defined the progress callback and stopped:
the button set `archive_sync_result_running` and nothing called
`timeseries.sync.run_sync`, cleared the flag, or stored a result. The sidebar
sat on "Syncing…" forever. `run_sync` itself was well tested; the wiring was
not. The fragment now calls `run_sync(panel_root_for(), timeframe=...)`,
stores the result, clears the flag in a `finally`, and clears the cached
panel search on success.

## CH3. The manifest outgrew CSV

The daily manifest is one row per bar: 4,224,375 rows, 553 MB as CSV. Every
flush rewrote it whole (~5 s), and the sidebar's bar total re-parsed it on
every rerun. It is now `manifest.parquet` (zstd, typed timestamps): 168 MB
on disk, single-column reads in milliseconds. `read_manifest` prefers
Parquet and falls back to a legacy `manifest.csv`; the first flush after the
upgrade writes Parquet and removes the CSV, so existing archives migrate
without a rebuild. Both live archives were migrated and verify consistent.

## CH4. Daily downloads were 503 sequential requests

`download_daily._fetch_batch` looped `fetch_ticker` per symbol. It now makes
one `yf.download(..., threads=True)` call per batch — the same shape as
`download_sp500._download_batch` — with the existing per-symbol fallback when
a whole batch fails. `fetch_ticker` remains the single-symbol path the app
uses.

## CH5. Writes were not guarded against the wrong resolution

`PanelStore.write` chose the on-disk layout from `timeframe` alone, so a
caller forgetting it (default: 1-minute) filed minute bars into the daily
layout — the origin of CH1's stray partitions. `write` now rejects a frame
whose bars-per-session grossly contradicts the stated resolution (daily
expects exactly 1; a multi-session intraday frame is never 1 everywhere),
and `fetch_ticker_cached` passes the resolved `tf.key` — not the raw
argument — to `panel_root_for`.

## CH6. Parquet writes were unpinned; volume handling was inconsistent

Partition writes used pandas defaults, which drifted across versions: the
live panel archive held seven distinct schemas for one layout (`ms` vs `us`
timestamps, `session` as string vs timestamp, `volume` in 179 of 500 sampled
partitions). Writes now go through `_write_partition` (zstd level 3,
dictionary encoding, statistics, millisecond timestamps). `volume` is
preserved when present — the minute downloader fetches it, `fetch_ticker`
drops it — instead of being silently discarded by whichever writer ran last;
it remains unfingerprinted and unused by matching, per §B.

## CH7. Concurrent writers could lose each other's manifest rows

A flush is read-modify-write over the whole index. The sidebar sync
subprocess, an app fetch write, and a cron run racing it each merged against
a stale cached copy, and the last replace dropped the others' rows (bars
survived; the index drifted). Flushes now run under an advisory
`fcntl.flock` on `<root>/.manifest.lock` and re-read the manifest under the
lock; the wait is bounded at 30 s and degrades to unlocked with a warning
rather than wedging a sync.

## CH8. Refresh cadence was manual-only

The 1-minute archive is a one-way ratchet against Yahoo's ~30-day window;
the only triggers were the (broken, CH2) button and a cron line in the
README. `scripts/launchd/com.timeseries.sync.plist` now provides a
ready-to-install weekday 17:30 job running both downloaders
`--incremental`; the README documents the asymmetric cadence (daily sync is
a deadline for 1-minute, a convenience for daily). The unread legacy CSV
archives (`data/qqq_1min_*.csv`, `data/sp500/`) were removed; nothing read
them.

### Status

Full suite green (1,095 passed). Live archives verified after migration:
panel 29,881 partitions consistent, daily 4,224,375 rows consistent, AAPL
panel loads 21,206 rows / 58 sessions (was 165 / 1).
