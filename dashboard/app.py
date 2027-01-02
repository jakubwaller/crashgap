"""CrashGap dashboard.

Two parts. The top is for a first-time reader: plain words, and every FARS
number as "out of 100" (the odds ratio rescaled, see per_100). The
details at the bottom hold the odds ratios, intervals, specification checks,
caveats and method, in expanders, never in a tooltip.

Leads with the female effect at the same seat and the same age. The raw ratio
mixes in the seat (women are the passenger in about 73% of the pairs) and age
(she is the younger one in about 60% of them), so it only shows up next to
the corrected number.

Two windows, kept apart: the headline reads the modern decade (the newest
MODERN_WINDOW calendar years ingested), so it never quietly absorbs 1990s
vehicles as more history is ingested; the trend and same-sex sections read the
full ingested span, where the older model-year bands have power. Every number
says which window it comes from. Numbers in the prose are read from the results
table, so a refresh updates them; published numbers are the only ones typed in.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from crashgap.analysis import (AGE_COMPARABLE_GAP, MOD_YEAR_BANDS, POWER_FLOOR,
                               VEHICLE_AGE_MAX, modern_span)
from crashgap.severity_codebook import SEV_EVENT_FLOOR

DB_PATH = os.environ.get("CRASHGAP_DB", "data/crashgap.db")

# {} is the frontal cut: core, wide or headon
FEMALE = "fars_condlogit_sex_effect_frontal_{}_pooled"
FEMALE_CLOSE_AGE = "fars_condlogit_sex_effect_frontal_{}_pooled_agecomparable"
SEAT = "fars_condlogit_seat_effect_rightfront_frontal_{}"
FEMALE_NO_AGE = "fars_doublepair_sex_effect_frontal_{}"
RAW = "fars_doublepair_pooled_f_vs_m_seatconfounded_frontal_{}"
CONDLOGIT_SEX_BAND = "fars_condlogit_sex_effect_frontal_"
CONDLOGIT_TREND = "fars_condlogit_sex_trend_slope_frontal_"
SAMESEX_SEAT = "fars_samesex_seat_effect_"
SAMESEX_INTERACTION = "fars_samesex_seatsex_interaction_frontal_"

st.set_page_config(page_title="CrashGap", page_icon="🚗", layout="centered")


@st.cache_resource
def _cache_state() -> dict:
    return {"db_mtime": None}


# The numbers change only when the DB file does (a refresh), so the loaders below cache until
# then; an hourly TTL re-ran the bootstraps for the first visitor of every hour.
_db_mtime = os.path.getmtime(DB_PATH) if os.path.exists(DB_PATH) else None
if _cache_state()["db_mtime"] != _db_mtime:
    st.cache_data.clear()
    _cache_state()["db_mtime"] = _db_mtime


@st.cache_data
def db_span(db_path: str) -> tuple[int, int] | None:
    """Full ingested (min_year, max_year) span, or None on an empty DB."""
    if not Path(db_path).exists():
        return None
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT MIN(year), MAX(year) FROM person WHERE source='fars'").fetchone()
    finally:
        conn.close()
    if row is None or row[0] is None:
        return None
    return int(row[0]), int(row[1])


@st.cache_data
def load_results(db_path: str, fars_years: str) -> pd.DataFrame:
    """Latest run of each estimand family FOR THE GIVEN WINDOW. v0
    (`fars_doublepair_*`) and v1 (`fars_condlogit_*`/`fars_samesex_*`) rows
    are written by separate analyze()/analyze_v1() calls under their own
    run_ts, and each window (modern headline vs full trend span) is its own
    run of each - so the latest run is taken per (family, fars_years), never
    globally: a global MAX(run_ts) would surface whichever window happened to
    run last."""
    if not Path(db_path).exists():
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    try:
        v0 = pd.read_sql_query(
            "SELECT * FROM results WHERE estimand LIKE 'fars_doublepair%' "
            "AND fars_years = :w AND run_ts = (SELECT MAX(run_ts) FROM results "
            "WHERE estimand LIKE 'fars_doublepair%' AND fars_years = :w)",
            conn, params={"w": fars_years})
        v1 = pd.read_sql_query(
            "SELECT * FROM results WHERE estimand NOT LIKE 'fars_doublepair%' "
            "AND estimand NOT LIKE '%_svylogit_%' "
            "AND fars_years = :w AND run_ts = (SELECT MAX(run_ts) FROM results "
            "WHERE estimand NOT LIKE 'fars_doublepair%' "
            "AND estimand NOT LIKE '%_svylogit_%' AND fars_years = :w)",
            conn, params={"w": fars_years})
        return pd.concat([v0, v1], ignore_index=True)
    finally:
        conn.close()


@st.cache_data
def load_split(db_path: str, span: tuple[int, int]):
    """The seat-split counts and ratios. No bootstrap here: every interval on
    the page comes from the results table, so one estimate cannot show up with
    two different intervals."""
    from crashgap.analysis import decompose
    conn = sqlite3.connect(db_path)
    try:
        return decompose(conn, span, "core", reps=0)
    finally:
        conn.close()


@st.cache_data
def load_bands(db_path: str, span: tuple[int, int]) -> pd.DataFrame:
    from crashgap.analysis import by_model_year_band
    conn = sqlite3.connect(db_path)
    try:
        return by_model_year_band(conn, span, reps=500)
    finally:
        conn.close()


def _discordant_count(cohort_def: str) -> int | None:
    n = json.loads(cohort_def).get("n_discordant_pairs")
    return int(n) if n is not None else None


def _band_rows(results: pd.DataFrame, frontal: str, suffix: str) -> pd.DataFrame:
    """`fars_condlogit_sex_effect_frontal_{frontal}_band_{label}{suffix}` rows
    with a mod_year_band column, for exactly the given sensitivity suffix
    ('' = the default pooled-nuisance model)."""
    prefix = f"{CONDLOGIT_SEX_BAND}{frontal}_band_"
    rows = results[results.estimand.str.startswith(prefix)].copy()
    if rows.empty:
        return rows
    # bracket access throughout: "tail" would collide with DataFrame.tail()
    rows["band_tail"] = rows.estimand.str.slice(len(prefix))
    if suffix:
        rows = rows[rows["band_tail"].str.endswith(suffix)].copy()
        rows["mod_year_band"] = rows["band_tail"].str.removesuffix(suffix)
    else:
        rows = rows[~rows["band_tail"].str.contains("_")].copy()
        rows["mod_year_band"] = rows["band_tail"]
    rows["n_discordant_pairs"] = rows.cohort_def.apply(_discordant_count)
    return rows.drop(columns="band_tail")


@st.cache_data
def load_condlogit_bands(db_path: str, fars_years: str, span: tuple[int, int],
                         frontal: str = "core") -> pd.DataFrame:
    """Naive (unadjusted, seat-confounded) vs age-adjusted per-band female OR,
    side by side - the direct answer to the trend question (design doc
    section 5). Age-adjusted numbers come from the default pooled-nuisance
    band model; the sensitivity variants are rendered separately by
    load_band_specs below."""
    naive = load_bands(db_path, span)
    results = load_results(db_path, fars_years)
    adj = _band_rows(results, frontal, "")
    if adj.empty:
        naive["adj_point"] = None
        naive["adj_ci_lo"] = None
        naive["adj_ci_hi"] = None
        naive["n_discordant_pairs"] = None
        naive["headline_safe"] = True
        return naive
    adj = adj.rename(columns={"point": "adj_point", "ci_lo": "adj_ci_lo", "ci_hi": "adj_ci_hi"})
    merged = naive.merge(
        adj[["mod_year_band", "adj_point", "adj_ci_lo", "adj_ci_hi", "n_discordant_pairs"]],
        on="mod_year_band", how="left")
    merged["headline_safe"] = merged.n_discordant_pairs.isna() | (
        merged.n_discordant_pairs >= POWER_FLOOR)
    return merged


@st.cache_data
def load_band_specs(db_path: str, fars_years: str, frontal: str = "core") -> pd.DataFrame:
    """The specification-check table: the per-band female OR under the default
    pooled-nuisance model, the separate-nuisance refit, and the
    vehicle-age-capped refit, side by side. A band-level claim that does not
    hold across all three columns is a claim about a modelling assumption,
    not about the data."""
    results = load_results(db_path, fars_years)
    specs = {
        "shared seat and age effect (default)": "",
        "own seat and age effect": "_separatenuisance",
        f"cars up to {VEHICLE_AGE_MAX} years old": f"_vehage{VEHICLE_AGE_MAX}",
    }
    out = None
    for name, suffix in specs.items():
        rows = _band_rows(results, frontal, suffix)
        if rows.empty:
            continue
        rows = rows[["mod_year_band", "point", "ci_lo", "ci_hi", "n_discordant_pairs"]].copy()
        rows[name] = rows.apply(
            lambda r: f"{r.point:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"
            if pd.notna(r.point) else "—", axis=1)
        low = rows["n_discordant_pairs"].fillna(0) < POWER_FLOOR
        rows.loc[low & rows[name].ne("—"), name] += " (low power)"
        rows = rows[["mod_year_band", name]]
        out = rows if out is None else out.merge(rows, on="mod_year_band", how="outer")
    return out if out is not None else pd.DataFrame()


@st.cache_data
def load_condlogit_trend(db_path: str, fars_years: str,
                         frontal: str = "core") -> pd.Series | None:
    """Continuous model-year trend slope (log-odds per decade), the
    robustness cross-check against the discrete per-band pattern above."""
    results = load_results(db_path, fars_years)
    hits = results[results.estimand == f"{CONDLOGIT_TREND}{frontal}"]
    return hits.iloc[0] if not hits.empty else None


@st.cache_data
def load_samesex_interaction(db_path: str, fars_years: str,
                             frontal: str = "core") -> dict:
    """Same-sex passenger-vs-driver seat baselines (male, female), raw and
    age-adjusted, the two interaction log-ratios, and the age-comparable
    fragility refit - never shown without the baselines, per the repo's
    existing 'never show the confounded number alone' convention (design doc
    section 8). The age-adjusted rows are the headline versions; the
    age-comparable row is the check on how much of them the age model
    carries."""
    results = load_results(db_path, fars_years)
    row = results.set_index("estimand")
    out = {}
    for sex in ("male", "female"):
        name = f"{SAMESEX_SEAT}{sex}_frontal_{frontal}"
        out[sex] = row.loc[name] if name in row.index else None
        name = f"{SAMESEX_SEAT}{sex}_ageadj_frontal_{frontal}"
        out[f"{sex}_ageadj"] = row.loc[name] if name in row.index else None
    name = f"{SAMESEX_INTERACTION}{frontal}"
    out["interaction"] = row.loc[name] if name in row.index else None
    name = f"fars_samesex_seatsex_interaction_ageadj_frontal_{frontal}"
    out["interaction_ageadj"] = row.loc[name] if name in row.index else None
    name = f"fars_samesex_seatsex_interaction_ageadj_agecomparable_frontal_{frontal}"
    out["interaction_agecomparable"] = row.loc[name] if name in row.index else None
    return out


@st.cache_data
def load_severity(db_path: str) -> pd.DataFrame:
    """Latest analyze_v2 run: every {ciss,nass}_svylogit_* row, with the
    cohort_def JSON parsed into columns the section below reads. A v2 source
    year span in fars_years can equal a FARS window, so load_results excludes
    these rows by name."""
    if not Path(db_path).exists():
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    try:
        rows = pd.read_sql_query(
            "SELECT * FROM results WHERE estimand LIKE '%_svylogit_%' "
            "AND run_ts = (SELECT MAX(run_ts) FROM results "
            "WHERE estimand LIKE '%_svylogit_%')", conn)
    finally:
        conn.close()
    if rows.empty:
        return rows
    info = rows["cohort_def"].apply(json.loads)
    for key in ("n_events", "df", "kish_neff", "weight_max_over_median",
                "n_obs", "share_dv_known", "ais_revision"):
        rows[key] = info.apply(lambda d, k=key: d.get(k))
    return rows


def trend_reading(results: pd.DataFrame) -> dict | None:
    """What the three band specifications say together. `drop`: 2000s cars sit
    below older cars with intervals apart in every one of them. `further`: the
    same later band sits below the 2000s that way in every one of them."""
    old, mid, *later = [f"{lo}-{hi}" for lo, hi in MOD_YEAR_BANDS]
    specs = [_band_rows(results, "core", suffix) for suffix in
             ("", "_separatenuisance", f"_vehage{VEHICLE_AGE_MAX}")]
    if any(rows.empty for rows in specs):
        return None
    specs = [rows.set_index("mod_year_band") for rows in specs]
    if any(b not in rows.index or pd.isna(rows.point[b])
           for rows in specs for b in (old, mid, *later)):
        return None
    seat = results.set_index("estimand")
    prefix = SEAT.format("core") + "_band_{}_separatenuisance"
    return {
        "old": [r.point[old] for r in specs], "mid": [r.point[mid] for r in specs],
        "drop": all(r.ci_lo[old] > r.ci_hi[mid] for r in specs),
        "further": any(all(r.ci_hi[b] < r.ci_lo[mid] for r in specs) for b in later),
        "newest_shared": specs[0].loc[later[-1]], "newest_own": specs[1].loc[later[-1]],
        "seat_oldest": seat.loc[prefix.format(old)] if prefix.format(old) in seat.index else None,
        "seat_newest": (seat.loc[prefix.format(later[-1])]
                        if prefix.format(later[-1]) in seat.index else None),
    }


def _sev_row(sev: pd.DataFrame, estimand: str) -> pd.Series | None:
    hits = sev[sev.estimand == estimand]
    return hits.iloc[0] if not hits.empty else None


def _sev_ok(row: pd.Series | None) -> bool:
    """v2's power floor (severity_codebook.SEV_EVENT_FLOOR unweighted outcome
    events, plus at least one design df) - the same rule
    analysis.headline_safe_mask enforces on these rows; mirrors
    _row_headline_safe for the pair channels."""
    return (row is not None and pd.notna(row.point)
            and (row.n_events or 0) >= SEV_EVENT_FLOOR and (row.df or 0) >= 1)


def _sev_fmt(row: pd.Series | None) -> str:
    """Benchmark-table cell: every ledger row renders, but one below the
    power floor is labeled so it is never read at full weight."""
    if row is None or pd.isna(row.point):
        return "—"
    cell = f"{row.point:.2f} [{row.ci_lo:.2f}, {row.ci_hi:.2f}]"
    return cell if _sev_ok(row) else cell + " (low power)"


def piecewise_agreement_text(condlogit_bands: pd.DataFrame, fars_years: str) -> str:
    """Compares the quadratic default per-band female OR against the
    `_agepiecewise` sensitivity variant and states, in one sentence, whether
    they agree — the dynamic half of the age-functional-form caveat rather
    than a static claim that could go stale."""
    results = load_results(DB_PATH, fars_years)
    pw = _band_rows(results, "core", "_agepiecewise")
    if pw.empty or condlogit_bands.empty:
        return "the piecewise-linear check could not be compared in this run (no rows available)."
    merged = condlogit_bands.merge(pw[["mod_year_band", "point"]], on="mod_year_band", how="inner")
    merged = merged.dropna(subset=["adj_point", "point"])
    if merged.empty:
        return "the piecewise-linear check could not be compared in this run (no overlapping bands)."
    max_diff = float(((merged["point"] - merged["adj_point"]).abs() / merged["adj_point"]).max())
    if max_diff < 0.02:
        return (f"it agrees closely with the quadratic default (largest per-band point-estimate "
                f"difference: {max_diff * 100:.1f}%).")
    return (f"it disagrees materially with the quadratic default in at least one band (largest "
            f"per-band point-estimate difference: {max_diff * 100:.1f}%), so treat the trend "
            f"conclusion as an open risk rather than settled.")


def fmt(row: pd.Series | None) -> str:
    if row is None or pd.isna(row.point):
        return "—"
    return f"{row.point:.2f} [{row.ci_lo:.2f}, {row.ci_hi:.2f}]"


def show_table(df: pd.DataFrame, where=st, **kwargs) -> None:
    """Plain HTML table that scrolls sideways. st.dataframe is a canvas grid
    where the same swipe on a phone drags the columns into a new order."""
    where.table(df, hide_index=True, **kwargs)


def join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# Chart colors. Gray is the other half of a bar, and the reference lines and
# benchmarks. Every bar half is labeled, so nothing rides on color alone.
BLUE = "#257de0"
VIOLET = "#6a4ce2"  # passengers, so they are not read as the women above
GRAY = "#77756f"
LOW_POWER = "#4f4d49"


def per_100(odds: float) -> float:
    """Exactly one of the two died, so odds of a to 1 are a/(1+a) of the crashes."""
    return 100 * odds / (1 + odds)


def span_100(lo: float, hi: float) -> str:
    return f"{per_100(lo):.0f} to {per_100(hi):.0f}"


def split_chart(rows: list[tuple[str, float, float, float, bool]], one: str, other: str,
                color: str = BLUE) -> alt.Chart:
    """One bar per row, 100 crashes long, split by who died. Rows are (label,
    odds, CI low, CI high, enough data). The white line is the 95% interval of
    the split, the dashed one is 50 to 50. Rows without enough data are all grey."""
    halves, ranges = [], []
    for label, odds, lo, hi, ok in rows:
        n = round(per_100(odds))
        tip = {"row": label, "odds": odds, "range": span_100(lo, hi)}
        halves.append({**tip, "start": 0, "end": per_100(odds), "text": f"{n} {one}",
                       "fill": color if ok else LOW_POWER})
        halves.append({**tip, "start": per_100(odds), "end": 100, "text": f"{100 - n} {other}",
                       "fill": GRAY})
        ranges.append({**tip, "lo": per_100(lo), "hi": per_100(hi)})
    df = pd.DataFrame(halves)
    df["middle"] = (df.start + df.end) / 2
    y = alt.Y("row:N", title=None, sort=None,
              axis=alt.Axis(labelLimit=160, ticks=False, domain=False) if len(rows) > 1 else None)
    tooltip = [alt.Tooltip("text:N", title="died"),
               alt.Tooltip("range:N", title=f"{one}, 95% interval"),
               alt.Tooltip("odds:Q", format=".2f", title="odds ratio")]
    bars = alt.Chart(df).mark_bar(size=34).encode(
        x=alt.X("start:Q", title="out of 100 deaths", scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(values=[0, 50, 100], grid=False)),
        x2="end:Q", y=y, tooltip=tooltip, color=alt.Color("fill:N", scale=None))
    text = alt.Chart(df).mark_text(color="white", fontSize=15, fontWeight="bold").encode(
        x="middle:Q", y=y, text="text:N", tooltip=tooltip)
    interval = alt.Chart(pd.DataFrame(ranges)).mark_rule(color="white", strokeWidth=3).encode(
        x="lo:Q", x2="hi:Q", y=y)
    even = alt.Chart(pd.DataFrame({"x": [50]})).mark_rule(
        color="white", strokeWidth=2, strokeDash=[4, 3]).encode(x="x:Q")
    return (bars + interval + even + text).properties(height=75 + 40 * len(rows))


def band_label(band: str) -> str:
    """The first and last model-year band are open-ended, so say that."""
    lo, hi = band.split("-")
    if int(lo) == MOD_YEAR_BANDS[0][0]:
        return f"before {int(hi) + 1}"
    return f"{lo} or newer" if int(lo) == MOD_YEAR_BANDS[-1][0] else f"{lo} to {hi}"


# Published numbers, only where the data era matches.
BENCH = {("ciss", "mais2plus"): 1.75, ("nass", "mais3plus"): 1.47}
SEV_CELLS = {("ciss", "mais2plus"): "CISS MAIS 2+", ("ciss", "mais3plus"): "CISS MAIS 3+",
             ("nass", "mais2plus"): "NASS MAIS 2+", ("nass", "mais3plus"): "NASS MAIS 3+"}

# Stacked, because the two entries side by side are wider than a phone.
SEV_LEGEND = alt.Legend(orient="top", columns=1, labelLimit=300)


def severity_chart(sev: pd.DataFrame) -> alt.Chart | None:
    """The delta-V-adjusted severity ORs with CIs, against the published
    benchmarks as gray diamonds. A diamond appears only where the eras match
    (Craig 2024 measured MAIS 2+ in CISS, Bose 2011 measured MAIS 3+ in
    NASS-CDS); the other two cells have no like-for-like published number,
    per docs/v2-design.md. Below-floor cells fade and say so in the
    tooltip."""
    benchmarks = {("ciss", "mais2plus"): ("Craig 2024 (CISS era)", BENCH[("ciss", "mais2plus")]),
                  ("nass", "mais3plus"): ("Bose 2011 (NASS era)", BENCH[("nass", "mais3plus")])}
    est_rows, bench_rows = [], []
    for (source, outcome), label in SEV_CELLS.items():
        r = _sev_row(sev, f"{source}_svylogit_female_or_{outcome}_frontal_dv")
        if r is None or pd.isna(r.point):
            continue
        est_rows.append({"cell": label, "point": r.point, "ci_lo": r.ci_lo,
                         "ci_hi": r.ci_hi,
                         "power": "ok" if _sev_ok(r) else "low power"})
        if (source, outcome) in benchmarks:
            name, val = benchmarks[(source, outcome)]
            bench_rows.append({"cell": label, "point": val, "benchmark": name})
    if not est_rows:
        return None
    order = [label for label in SEV_CELLS.values()
             if label in {r["cell"] for r in est_rows}]
    series = alt.Scale(domain=["this analysis (ΔV-adjusted)", "published benchmark"],
                       range=[BLUE, GRAY])
    shapes = alt.Scale(domain=["this analysis (ΔV-adjusted)", "published benchmark"],
                       range=["circle", "diamond"])
    est = pd.DataFrame(est_rows)
    est["series"] = "this analysis (ΔV-adjusted)"
    # explicit columns so an empty benchmark layer still compiles
    bench = pd.DataFrame(bench_rows, columns=["cell", "point", "benchmark"])
    bench["series"] = "published benchmark"
    faded = alt.condition(alt.datum.power == "low power",
                          alt.value(0.45), alt.value(1.0))
    y = alt.Y("cell:N", title=None, sort=order)
    ci = alt.Chart(est).mark_rule(strokeWidth=2, color=BLUE).encode(
        x=alt.X("ci_lo:Q", title="female odds ratio", scale=alt.Scale(zero=False)),
        x2="ci_hi:Q", y=y, opacity=faded)
    pts = alt.Chart(est).mark_point(filled=True, size=90).encode(
        x="point:Q", y=y, opacity=faded,
        color=alt.Color("series:N", title=None, scale=series,
                        legend=SEV_LEGEND),
        shape=alt.Shape("series:N", title=None, scale=shapes),
        tooltip=[alt.Tooltip("cell:N"), alt.Tooltip("point:Q", format=".2f"),
                 alt.Tooltip("ci_lo:Q", format=".2f", title="CI low"),
                 alt.Tooltip("ci_hi:Q", format=".2f", title="CI high"),
                 alt.Tooltip("power:N")])
    marks = alt.Chart(bench).mark_point(filled=True, size=110).encode(
        x="point:Q", y=y,
        color=alt.Color("series:N", title=None, scale=series,
                        legend=SEV_LEGEND),
        shape=alt.Shape("series:N", title=None, scale=shapes),
        tooltip=[alt.Tooltip("cell:N"), alt.Tooltip("benchmark:N"),
                 alt.Tooltip("point:Q", format=".2f")])
    rule = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(
        color=GRAY, strokeWidth=2, strokeDash=[4, 3]).encode(x="x:Q")
    return (ci + pts + marks + rule).properties(height=230)


st.title("CrashGap")
st.caption("Do women die more often than men in the same car crash? I checked it with public US "
           "crash data (NHTSA).")
st.caption("The idea came from reading [*Invisible Women*](https://en.wikipedia.org/wiki/Invisible_Women:_Exposing_Data_Bias_in_a_World_Designed_for_Men) "
           "by Caroline Criado Perez.")

span = db_span(DB_PATH)
if span is None:
    st.warning("No data yet. Run `crashgap ingest` and `crashgap analyze` first.")
    st.stop()
mspan = modern_span(span)
FULL = f"{span[0]}-{span[1]}"
MODERN = f"{mspan[0]}-{mspan[1]}"

results = load_results(DB_PATH, MODERN)
if results.empty:
    st.warning("No results yet. Run `crashgap analyze` and `crashgap analyze-v1` first.")
    st.stop()

modern_rows = results.set_index("estimand")


def modern(name: str, cut: str = "core") -> pd.Series | None:
    """One modern-window row, or None if it is missing or has no estimate or interval."""
    key = name.format(cut)
    if (key not in modern_rows.index
            or modern_rows.loc[key, ["point", "ci_lo", "ci_hi"]].isna().any()):
        return None
    return modern_rows.loc[key]


female, seat = modern(FEMALE), modern(SEAT)
no_age, raw = modern(FEMALE_NO_AGE), modern(RAW)
if any(r is None for r in (female, seat, no_age, raw)):
    st.warning("No results yet. Run `crashgap analyze` and `crashgap analyze-v1` first.")
    st.stop()
close_age = modern(FEMALE_CLOSE_AGE)
split = load_split(DB_PATH, mspan)
sev = load_severity(DB_PATH)
trend_facts = trend_reading(load_results(DB_PATH, FULL))

CUTS = {"core": "frontal, 11 to 1 o'clock (the headline)",
        "wide": "frontal, 10 to 2 o'clock",
        "headon": "head-on only"}


def clear(row: pd.Series, null: float = 1.0) -> bool:
    """Whether a 95% interval excludes its null."""
    return row.ci_lo > null or row.ci_hi < null


# ---- The page itself. Plain words only, the technical part is in the details below. ----

women, women_range = per_100(female.point), span_100(female.ci_lo, female.ci_hi)
st.markdown(f"I took frontal crashes in the US from {mspan[0]} to {mspan[1]} where a man and a "
            f"woman sat in the front of the same car, both with a seat belt on, and exactly one "
            f"of them died. If both were the same age and the seat made no difference, the woman "
            f"would be the one who died in **{women:.0f} out of 100** of these crashes.")
st.altair_chart(split_chart([("", female.point, female.ci_lo, female.ci_hi, True)],
                            "women", "men"), width="stretch")
st.caption(f"The dashed line is 50 to 50. The short white line is the margin of error, "
           f"{women_range} women."
           + (" That includes 50, so there may be no difference."
              if round(per_100(female.ci_lo)) <= 50 <= round(per_100(female.ci_hi)) else "")
           + f" Based on {_discordant_count(female.cohort_def):,} deaths.")

_passenger = 100 * split.n_pairs_she_passenger / split.n_pairs
_younger = 100 * split.n_pairs_she_younger / split.n_pairs
_close = (f" If I only take people at most {AGE_COMPARABLE_GAP} years apart in age, I get "
          f"{per_100(close_age.point):.0f}." if close_age is not None else "")
st.subheader("Why correct for age and seat?")
st.markdown(f"If you just count who died, it is {per_100(raw.point):.0f} women and "
            f"{100 - round(per_100(raw.point))} men. But the woman was the younger one in "
            f"{_younger:.0f}% of these cars, and younger people survive crashes more often, so "
            f"the simple count hides a part of the difference. She was also the passenger in "
            f"{_passenger:.0f}% of them, so I corrected for the seat too.{_close}")

st.subheader("Is it better in newer cars?")
condlogit_bands = load_condlogit_bands(DB_PATH, FULL, span)
bands = condlogit_bands.dropna(subset=["adj_point"])
if trend_facts and trend_facts["drop"]:
    _trend = ("Partly. The gap between women and men was clearly bigger in cars built before 2000 "
              "than in cars from the 2000s. ")
    _mid, _later = bands.iloc[1], bands.iloc[2:]
    if trend_facts["further"]:
        _trend += "Some newer cars are better still."
    else:
        _trend += "After that I don't see any further improvement."
        # "Not clearly" is the same rule as the drop: the intervals are not apart.
        if (_later.adj_point > _mid.adj_point).all() and (_later.adj_ci_lo <= _mid.adj_ci_hi).all():
            _trend += " The later bars look higher again, but not clearly."
            _newest, _refit = (round(per_100(trend_facts[k].point))
                               for k in ("newest_shared", "newest_own"))
            if _refit < _newest:
                _trend += (f" The newest one goes from {_newest} down to {_refit} if I calculate "
                           f"it a bit differently.")
elif trend_facts:
    _trend = ("I don't see a clear improvement from cars built before 2000 to cars from the 2000s."
              + (" Some newer cars are better, though." if trend_facts["further"] else ""))
else:
    _trend = "There is not enough data to answer this."
st.markdown(_trend)
if not bands.empty:
    st.altair_chart(split_chart(
        [(band_label(r.mod_year_band), r.adj_point, r.adj_ci_lo, r.adj_ci_hi, r.headline_safe)
         for r in bands.itertuples()], "women", "men"), width="stretch")
    st.caption(f"The bars show when the car was built, again corrected for age and seat. I used "
               f"crashes from {span[0]} to {span[1]} here to have enough older cars."
               + ("" if bands.headline_safe.all()
                  else " All-grey bars have too little data to trust."))

st.subheader("Is the passenger seat worse for women?")
samesex = load_samesex_interaction(DB_PATH, FULL)
male_seat, female_seat = samesex["male"], samesex["female"]
male_adj, female_adj = samesex["male_ageadj"], samesex["female_ageadj"]
interaction = samesex["interaction"]
interaction_adj = samesex["interaction_ageadj"]
interaction_cmp = samesex["interaction_agecomparable"]


def _row_headline_safe(r: pd.Series | None) -> bool:
    """A results row counts as renderable only if it exists, its point isn't
    the NaN a NULL SQL REAL round-trips to (a plain `is not None` check does
    not catch this - `r` itself is a real Series, not None, even when
    every value in it is NaN), and it clears the same power floor the band
    table above enforces. This is the most power-starved section on the
    page (design doc section 6), so it is exactly where a missing/silent
    floor check would first bite."""
    if r is None or pd.isna(r.point):
        return False
    n = _discordant_count(r.cohort_def)
    return n is None or n >= POWER_FLOOR


male_ok, female_ok = _row_headline_safe(male_adj), _row_headline_safe(female_adj)
interaction_ok = _row_headline_safe(interaction_adj)
raw_ok = all(_row_headline_safe(r) for r in (male_seat, female_seat, interaction))

# The directional claim renders only when the estimate backing it exists,
# clears the power floor, and is itself significant; the design doc requires
# the null reading and the weaker-assumption note next to the number, not
# below the fold (docs/v1-design.md sections 3 and 6). The claim is about the
# difference between the two seat effects, so it stays true whichever way the
# individual baselines point.
samesex_ok = male_ok and female_ok and interaction_ok
if samesex_ok:
    def _who(r: pd.Series) -> str:
        """Who died more often, named only when the interval excludes 50 to 50."""
        passengers = round(per_100(r.point))
        if not clear(r):
            return "it was not clearly the driver or the passenger"
        if r.point > 1:
            return f"it was a bit more often the passenger ({passengers} out of 100)"
        return f"it was a bit more often the driver ({100 - passengers} out of 100)"

    _note = ""
    if interaction_adj.ci_lo > 0:
        # The comparison is with men, so name them when two women alone point the other way.
        _answer = ("Maybe a little." if female_adj.point > 1
                   else "Maybe a little worse than for men.")
    elif interaction_adj.ci_hi < 0:
        _answer = "It looks less bad than for men."
    else:
        _answer = "I can't tell."
        _note = (" The two are too close to tell them apart. With this little data that does not "
                 "mean there is no difference.")
    if (clear(interaction_adj, 0) and _row_headline_safe(interaction_cmp)
            and not clear(interaction_cmp, 0)):
        _smaller = ("gets smaller and " if abs(interaction_cmp.point) < abs(interaction_adj.point)
                    else "")
        _note = (f" But if I only compare people of a similar age, at most {AGE_COMPARABLE_GAP} "
                 f"years apart, the difference {_smaller}could be just chance.")
    st.markdown(f"{_answer} Here I looked at cars with two men or two women in the front, where "
                f"exactly one of them died. With two men {_who(male_adj)}. With two women "
                f"{_who(female_adj)}.{_note}")
    st.altair_chart(split_chart(
        [(label, r.point, r.ci_lo, r.ci_hi, True)
         for label, r in (("two men", male_adj), ("two women", female_adj))],
        "passengers", "drivers", VIOLET), width="stretch")
    st.caption(f"Crashes from {span[0]} to {span[1]}, corrected for age. This is the weakest result on this page, "
               f"because the men and the women here were in different crashes.")
else:
    st.info("There is not enough data to answer this.")

if not sev.empty:
    _dv = {cell: _sev_row(sev, "{}_svylogit_female_or_{}_frontal_dv".format(*cell))
           for cell in SEV_CELLS}
    _dv = {cell: r for cell, r in _dv.items() if r is not None and pd.notna(r.point)}

    def _serious(source: str) -> str:
        r = _dv.get((source, "mais3plus"))
        if not _sev_ok(r):
            return "there is too little data to say"
        _note = (", and 1 means no difference"
                 if round(r.ci_lo, 1) <= 1 <= round(r.ci_hi, 1) else "")
        return (f"it is {r.point:.1f} times a man's (margin of error {r.ci_lo:.1f} to "
                f"{r.ci_hi:.1f}{_note})")

    st.subheader("What about injuries?")
    st.markdown(f"Everything above is only about who died. Two other US datasets also say how "
                f"badly people were hurt and how hard the crash was. I used them to compare a "
                f"woman's odds of a serious injury with a man's in an equally hard crash. In the "
                f"older one {_serious('nass')}. In the newer one {_serious('ciss')}. Please don't "
                f"compare this with the numbers above, it is a different question.")

st.subheader("How this site is made")
st.markdown("I do use AI to help me with coding and drafting texts. Everything goes through "
            "my human eyes though.")

st.subheader("Details")
st.caption("If you want to check the numbers or quote them. It gets technical here.")

with st.expander("Counts, seat, age and crash type"):
    show_table(pd.DataFrame([
        {"corrected for": name, "woman vs man": fmt(r), "women out of 100": f"{per_100(r.point):.0f}"}
        for name, r in (("nothing", raw), ("seat", no_age), ("seat and age", female))
    ]))
    st.caption(f"Odds ratios with 95% intervals, FARS {MODERN}, {int(female.n_pairs):,} pairs in "
               f"{int(female.n_crashes):,} crashes, of which "
               f"{_discordant_count(female.cohort_def):,} have exactly one death. An odds ratio "
               f"of {female.point:.2f} is the same as {women:.0f} women to "
               f"{100 - round(women)} men.")
    show_table(pd.DataFrame([
        {"who sat where": "she is the passenger",
         "pairs": f"{split.n_pairs_she_passenger:,}",
         "she died : he died": f"{split.rr_she_passenger:.2f}"},
        {"who sat where": "she drives",
         "pairs": f"{split.n_pairs_she_drives:,}",
         "she died : he died": f"{split.rr_she_drives:.2f}"},
    ]))
    st.caption("Raw counts by who drove. If only sex mattered, the two ratios would agree. The "
               "square root of their product is the female effect with the seat taken out (the "
               "second row above). Age is still in there.")
    show_table(pd.DataFrame([
        {"crash type": label,
         "woman vs man": fmt(modern(FEMALE, cut)),
         "passenger vs driver": fmt(modern(SEAT, cut)),
         "woman vs man, age ignored": fmt(modern(FEMALE_NO_AGE, cut))}
        for cut, label in CUTS.items()
    ]))
    st.caption("With 95% intervals. The first number column holds seat and age equal, the "
               "second sex and age.")
    _headon = modern(SEAT, "headon")
    if _headon is not None and _headon.ci_hi < 1:
        st.markdown(f"In head-on crashes the driver's seat is the worse one, plausibly because "
                    f"head-on collisions mostly hit the driver's side. The passenger dies "
                    f"{_headon.point:.2f} times as often as the driver there.")
    if close_age is not None:
        st.markdown(f"Age moves the number a lot, so it matters how it is "
                    f"modelled. Counting only pairs within {AGE_COMPARABLE_GAP} years of age, and "
                    f"still adjusting for age, the headline number is {fmt(close_age)}.")

with st.expander("Newer cars"):
    st.markdown(f"The test is a within-car conditional logit over FARS {FULL} with seat and age "
                f"held constant and one female coefficient per model-year band, plus two refits: "
                f"seat and age fitted separately inside each band, and only cars at most "
                f"{VEHICLE_AGE_MAX} years old at the crash.")
    if trend_facts:
        _old, _mid = trend_facts["old"], trend_facts["mid"]
        st.markdown(
            f"Cars built before 2000 come out at {min(_old):.2f} to {max(_old):.2f} across the "
            f"three fits and 2000s cars at {min(_mid):.2f} to {max(_mid):.2f}. "
            + ("The intervals do not overlap in any of the three. " if trend_facts["drop"]
               else "The intervals overlap in at least one of them. ")
            + ("At least one later band sits clearly below the 2000s in all three."
               if trend_facts["further"]
               else "No later band sits clearly below the 2000s in all three."))
    st.markdown("NHTSA's own study of frontal crashes "
                "([Noh et al. 2022](https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813358.pdf), "
                "Table C) puts women's extra fatality risk at 16.2% in 1960–1999 cars, 8.3% in "
                "2000–2009 cars and 7.4% (± 8.2) in 2010–2020 cars. That is also a drop into the "
                "2000s with no clear change after it. Only the shape is comparable, because their "
                "percentages count pairs where both died and include people without a belt.")
    if trend_facts and trend_facts["seat_newest"] is not None \
            and trend_facts["seat_oldest"] is not None:
        st.markdown(
            f"The newest band is the least certain. It reads "
            f"{trend_facts['newest_shared'].point:.2f} when all bands share one seat effect and "
            f"{trend_facts['newest_own'].point:.2f} when each band gets its own, because the "
            f"passenger-seat effect is {fmt(trend_facts['seat_newest'])} in those cars and "
            f"{fmt(trend_facts['seat_oldest'])} in the oldest ones. A band number that moves "
            f"like that between fits is not counted as a finding.")

    def _grey_low_power(r: pd.Series) -> list[str]:
        if r["headline safe"] == "low power":
            return ["color: #888888; background-color: rgba(128,128,128,0.12)"] * len(r)
        return [""] * len(r)

    # The headline_safe column load_condlogit_bands computed from POWER_FLOOR is
    # reused here, so the rule lives in one place.
    def _cell(point: float, lo: float, hi: float) -> str:
        return f"{point:.2f} [{lo:.2f}, {hi:.2f}]" if pd.notna(point) else "—"

    band_display = pd.DataFrame([{
        "model years": r["mod_year_band"],
        "same seat and age": _cell(r["adj_point"], r["adj_ci_lo"], r["adj_ci_hi"]),
        "raw count": _cell(r["rr"], r["ci_lo"], r["ci_hi"]),
        "she died, he didn't": f"{r['f_only']:,}", "he died, she didn't": f"{r['m_only']:,}",
        "pairs": f"{r['n_pairs']:,}",
        "headline safe": "ok" if r["headline_safe"] else "low power",
    } for _, r in condlogit_bands.iterrows()])
    show_table(band_display.style.apply(_grey_low_power, axis=1))
    st.caption(f"Grey rows have fewer than {POWER_FLOOR} informative pairs and are directional "
               "only. The raw count ignores seat and age.")

    specs = load_band_specs(DB_PATH, FULL)
    if not specs.empty:
        st.markdown("The same per-band number under the three fits. A band claim that does not "
                    "hold in all three columns depends on a modelling choice.")
        show_table(specs.rename(columns={"mod_year_band": "model years"}))
        st.caption(f"*Own seat and age effect* fits both inside each band instead of sharing "
                   f"them. *Cars up to {VEHICLE_AGE_MAX} years old* keeps only "
                   f"the first {VEHICLE_AGE_MAX} years of each car's life, which makes band and "
                   f"calendar period nearly the same thing, as the published FARS trend "
                   f"estimates do.")

    trend = load_condlogit_trend(DB_PATH, FULL)
    if trend is not None and pd.notna(trend.point):
        st.caption(f"Continuous check, fitted separately from the bands: "
                   f"**{trend.point:+.4f}** log-odds per decade (95% CI {trend.ci_lo:+.4f} "
                   f"to {trend.ci_hi:+.4f}). It is not a third headline number.")

if samesex_ok:
    with st.expander("Passenger seat"):
        st.markdown(f"Passenger vs driver, adjusted for age: two men {male_adj.point:.3f}× "
                    f"[{male_adj.ci_lo:.3f}, {male_adj.ci_hi:.3f}], two women "
                    f"{female_adj.point:.3f}× [{female_adj.ci_lo:.3f}, {female_adj.ci_hi:.3f}]. "
                    f"Log-ratio between the two {interaction_adj.point:+.3f} "
                    f"[{interaction_adj.ci_lo:+.3f}, {interaction_adj.ci_hi:+.3f}]"
                    + (f", and {interaction_cmp.point:+.3f} [{interaction_cmp.ci_lo:+.3f}, "
                       f"{interaction_cmp.ci_hi:+.3f}] with only pairs within "
                       f"{AGE_COMPARABLE_GAP} years of age. Read the two together. The second "
                       f"one shows how much of the first rests on pairs with a large age gap, "
                       f"where the age model is least reliable."
                       if _row_headline_safe(interaction_cmp) else "."))
        st.markdown("""
In a mixed pair the sex contrast is the same every time, so a female × seat term is just the
seat effect again. The way around it is to compute passenger-vs-driver fatality odds
inside two-men cars and inside two-women cars and compare them.

The raw numbers are confounded by age. In a two-women car the passenger is much more often far
older than the driver, and age predicts who dies more strongly than seat or sex. The headline
numbers are therefore age-adjusted (a quadratic in the within-pair age difference, the same
machinery as the mixed-sex model).
""")
        if raw_ok:
            st.caption(f"Unadjusted: two men {male_seat.point:.3f}× "
                       f"[{male_seat.ci_lo:.3f}, {male_seat.ci_hi:.3f}], two women "
                       f"{female_seat.point:.3f}× [{female_seat.ci_lo:.3f}, "
                       f"{female_seat.ci_hi:.3f}], raw log-ratio {interaction.point:+.3f} "
                       f"[{interaction.ci_lo:+.3f}, {interaction.ci_hi:+.3f}]. The gap to the "
                       f"age-adjusted numbers is the age confound. Do not quote the raw "
                       f"asymmetry as a seat or sex effect.")
        if _row_headline_safe(interaction_cmp):
            _ends = sorted((math.exp(r.point) - 1) * 100
                           for r in (interaction_adj, interaction_cmp))
            st.caption(f"Together the two differences put the passenger-seat penalty for women, "
                       f"compared with men, at roughly {_ends[0]:+.0f}% to {_ends[1]:+.0f}%."
                       + ("" if clear(interaction_cmp, 0) else
                          " The close-age one could be zero, so most of the evidence comes from "
                          "pairs with a large age gap."))
        st.caption("The weaker assumption: two men or two women are not paired with the other "
                   "sex in the same crash, so who rides with whom could correlate with crash "
                   "severity or vehicle type. This is also the section with the least data, "
                   "because two-occupant fatal crashes are mostly mixed-sex.")

if not sev.empty:
    sev_expander = st.expander("Injuries")
    _schart = severity_chart(sev)
    if _schart is not None:
        _bench_note = (" Where a published number from the same era exists, it lies inside the "
                       "range found here." if all(c in _dv and _dv[c].ci_lo <= v <= _dv[c].ci_hi
                                                  for c, v in BENCH.items()) else "")
        sev_expander.altair_chart(_schart, width="stretch")
        sev_expander.caption("Female odds ratio for a moderate (MAIS 2+) or serious (MAIS 3+) "
                             "injury, belted front-seat adults in frontal crashes, adjusted for "
                             "delta-V, with a 95% interval. Faded marks rest on too few cases. "
                             "Diamonds are the published numbers, each in its own era's data."
                             + _bench_note)
    _dfs = [int(d) for d in sev["df"].dropna()]
    sev_expander.markdown(f"""
CISS and its predecessor NASS-CDS are weighted national samples of tow-away crashes with
hospital-grade injury coding (AIS) and reconstructed delta-V. The estimate is the female odds
ratio for **MAIS 2+** (Craig 2024's quantity, published about 1.75) and **MAIS 3+** (Bose 2011's,
published 1.47), from a design-weighted logistic regression with survey-style standard errors
and t-based intervals on the design's own degrees of freedom ({min(_dfs)} to {max(_dfs)} here, so the
intervals are wide). Three covariate tiers: **base** (age, seat, model-year band), **+ΔV** (adds delta-V
and its square, where reconstruction succeeded) and **+ΔV+anthro** (adds height and BMI, which
partly carry the sex effect, so that tier says what remains net of body size rather than whether
the gap is real).
""")
    bench = []
    for source, outcome, published in (
            ("ciss", "mais2plus", "Craig 2024: about 1.75 (CISS era)"),
            ("ciss", "mais3plus", "Bose 2011: 1.47 (NASS era)"),
            ("nass", "mais2plus", "Craig 2024: about 1.75 (CISS era)"),
            ("nass", "mais3plus", "Bose 2011: 1.47 (NASS era)")):
        prefix = f"{source}_svylogit_female_or_{outcome}_frontal_"
        base = _sev_row(sev, prefix + "base")
        bench.append({
            "source": f"{source.upper()} ({base.fars_years if base is not None else '—'})",
            "outcome": {"mais2plus": "MAIS 2+", "mais3plus": "MAIS 3+"}[outcome],
            "base OR [95% CI]": _sev_fmt(base),
            "+ΔV": _sev_fmt(_sev_row(sev, prefix + "dv")),
            "+ΔV +height/BMI": _sev_fmt(_sev_row(sev, prefix + "dvanthro")),
            "weights trimmed (p95)": _sev_fmt(_sev_row(sev, prefix + "base_wtrim95")),
            "published benchmark": published,
        })
    show_table(pd.DataFrame(bench), sev_expander)
    sev_expander.caption("The benchmark column repeats each published number in both data sets. "
                         "Only the era-matched cells are like for like: CISS MAIS 2+ against "
                         "Craig 2024 and NASS MAIS 3+ against Bose 2011. The other two cells "
                         "have no published number from their own era.")

    ciss_base = _sev_row(sev, "ciss_svylogit_female_or_mais2plus_frontal_base")
    nass_base = _sev_row(sev, "nass_svylogit_female_or_mais3plus_frontal_base")
    ais08 = _sev_row(sev, "nass_svylogit_female_or_mais3plus_frontal_base_ais08")
    ais90dual = _sev_row(sev, "nass_svylogit_female_or_mais3plus_frontal_base_ais90dual")
    diag_bits = []
    for label, r in (("CISS", ciss_base), ("NASS", nass_base)):
        if r is not None and pd.notna(r.point):
            diag_bits.append(
                f"{label}: n={int(r.n_obs):,}, events={int(r.n_events):,}, "
                f"design df={int(r.df)}, Kish effective n={r.kish_neff:,.0f}, "
                f"max/median weight={r.weight_max_over_median:.0f}×")
    if diag_bits:
        sev_expander.caption("Weights: " + "; ".join(diag_bits) + ". A max/median weight in the "
                             "hundreds means single cases can move an estimate (the Viano 2025 "
                             "critique), hence the trimmed column and the design-df intervals.")
    if ais08 is not None and pd.notna(ais08.point):
        pair = (f"the same {ais08.fars_years} dual-coded NASS cohort grades MAIS 3+ at "
                f"{_sev_fmt(ais90dual)} under AIS90 and {_sev_fmt(ais08)} under AIS2008"
                if ais90dual is not None and pd.notna(ais90dual.point)
                else f"the {ais08.fars_years} dual-coded NASS cohort grades MAIS 3+ at "
                     f"{_sev_fmt(ais08)} under AIS2008")
        sev_expander.caption(f"Injury coding: {pair}. Same cohort, so that difference is the "
                             f"coding itself, and part of any Bose-vs-Craig gap is coding rather "
                             f"than crash physics.")

    def _tier(tier: str) -> dict[str, pd.Series]:
        rows = {label: _sev_row(sev, f"{src}_svylogit_female_or_{out}_frontal_{tier}")
                for (src, out), label in SEV_CELLS.items()}
        return {label: r for label, r in rows.items() if r is not None and pd.notna(r.point)}

    _base, _force, _body, _trim = (_tier(t) for t in ("base", "dv", "dvanthro", "base_wtrim95"))
    _text = []
    _pairs = [(label, r) for label, r in _force.items() if label in _base]
    if _pairs:
        _up = [label for label, r in _pairs if r.point > _base[label].point]
        _text.append(f"With delta-V in the model the estimates run from "
                     f"{min(r.point for _, r in _pairs):.2f} to "
                     f"{max(r.point for _, r in _pairs):.2f}. "
                     + ("All of them are higher than without it."
                        if len(_up) == len(_pairs)
                        else f"{len(_up)} of {len(_pairs)} are higher than without it."))
    if _body:
        _above = [label for label, r in _body.items() if r.ci_lo > 1]
        _not = [label for label in _body if label not in _above]
        _text.append("With height and BMI added as well, "
                     + (f"the interval still lies above 1 for {join(_above)}." if _above
                        else "no interval lies above 1 any more.")
                     + (f" For {join(_not)} it includes 1." if _above and _not else ""))
    if _trim:
        _text.append("Trimming the largest weights moves the estimates"
                     + (", but all of them stay above 1." if all(r.point > 1 for r in _trim.values())
                        else ", and not all of them stay above 1."))
    sev_expander.markdown(" ".join(_text))
    sev_expander.markdown("""
Only occupants with a completed injury workup enter, as in every published analysis of these
files. Women's frontal crashes carry a slightly lower delta-V on average, which the base column
ignores. Delta-V is also missing more often in the worst crashes, so base vs +ΔV is partly a
change of cohort. This is not a reproduction of Bose or Craig: frontal definitions, cohorts, AIS revisions
and covariates differ (docs/v2-design.md). Nothing here is pooled with FARS.
""")

caveats = st.expander("Before you quote a number")
caveats.markdown("""
- Every FARS number here is an odds ratio from pairs where exactly one of the two died in a
  fatal frontal crash. None of it is a population rate or anyone's risk of dying.
- Pairs where both died are left out. Evans' original double-pair method and NHTSA's published
  percentages count them, which pulls a ratio towards 1{alldeaths}. So these numbers come out
  further from 1 than published percentages, and the two cannot be compared one to one.
- The shared car controls the crash but not age. The `fars_doublepair_*` rows ignore age; the
  `fars_condlogit_*` and `_ageadj` rows hold it constant. Quote the age-adjusted ones.
- The published severity-adjusted gap (Bose 2011, MAIS 3+ odds ~1.47) is a different, larger
  quantity, see *Injuries*. The FARS numbers do not refute it.
- Belt use and injury severity in FARS are police codes, nobody measured them.
- Two FARS recodes sit inside the full window (unknown-age code 2009, impact-point codes 2010).
  Both are harmless for the core cohort (`codebook.py`). The *wide* frontal variant selects a
  somewhat narrower crash set after 2010, so cross-era comparisons of that one variant carry an
  asterisk.
- The conditional logit is a standard matched-pairs model. It has not been checked against the
  exact equations of the published trend studies.
- The default trend model pools seat and age across model-year bands, which the data reject.
  Only band contrasts that also hold under the separate-nuisance and vehicle-age-capped refits
  count.
- Model year, vehicle age and calendar period cannot all be separated, and none varies within a
  car. Where the specifications disagree, the claim is not identified.
- Age enters as a quadratic, which will miss a sharp threshold past roughly 65 to 75. A
  piecewise-linear variant (knot at 65) is run alongside it, and {piecewise_agreement} Neither
  form is verified against the true fatality-age curve.
- The seat × sex question rests entirely on the two-men and two-women cars and their weaker
  assumption. A null result there is weak evidence. Quote only the `_ageadj` rows, together with
  `_agecomparable`.
- No covariate reaches crash severity directly. A shift in the mix of survivable fatal crashes
  across model-year bands would survive the age adjustment.
- A number backed by fewer than {floor} discordant pairs is written to the results table and
  never headlined; read it as directional only.
""".format(alldeaths=(f" (with age ignored, {no_age.point:.2f} becomes "
                      f"{split.sex_effect_alldeaths:.2f})" if split.sex_effect_alldeaths else ""),
           piecewise_agreement=piecewise_agreement_text(condlogit_bands, FULL),
           floor=POWER_FLOOR))

method = st.expander("How it is calculated")
method.markdown(f"""
Only cars carrying exactly one eligible man and one eligible woman enter (both belted, front
outboard, age 16 to 96, light vehicle), so the crash, the car and the impact are the same for
both. This is the pairing idea of Evans' double-pair method. The raw ratio is the number of pairs
where she died and he did not, divided by the number where he died and she did not.

The headline comes from a within-car conditional logit: a logistic regression of "the woman died"
on her covariates minus his (seat, and age as a quadratic) over the pairs where exactly one died,
with standard errors clustered on the crash. With age left out it gives almost exactly Evans'
seat split, the square root of the product of the two ratios under *Counts, seat, age and crash type*. The seat
number comes from the same kind of model with one female effect per model-year band.

Frontal means IMPACT1 in {{11, 12, 1}} (Forman 2019); the wider fan and the head-on cut are
under *Counts, seat, age and crash type*. Intervals for the rows without age are percentile bootstraps over whole
crashes.

The headline uses FARS {MODERN}, the most recent decade. The trend and same-sex sections use
the full span, FARS {FULL}, where the older model-year bands have enough pairs. Every FARS code the cohort depends
on was re-checked across the 2000-vintage files (`codebook.py`).

That women fare worse is not a new finding (Evans 1988; Bose 2011; Forman 2019; Atwood, Noh &
Craig 2023). This site recalculates it when new data comes out.
""")

with st.expander("Who is counted, as stored in the database"):
    st.json(json.loads(female.cohort_def))

with st.expander("All results as a table"):
    table = pd.concat([load_results(DB_PATH, MODERN), load_results(DB_PATH, FULL)],
                      ignore_index=True).drop_duplicates(subset=["estimand", "fars_years"])
    table["n_discordant_pairs"] = table.cohort_def.apply(_discordant_count).astype("Int64")
    table = table[["estimand", "fars_years", "point", "ci_lo", "ci_hi", "n_pairs",
                   "n_discordant_pairs", "n_crashes"]]
    st.download_button("Download as CSV", table.to_csv(index=False), "crashgap-estimands.csv",
                       "text/csv")
    show_table(table.astype(object).where(table.notna(), "").astype(str), height=400)
    st.caption("`n_pairs` is the eligible cohort including concordant pairs. "
               "`n_discordant_pairs` is what the fit used (blank for the double-pair rows) and "
               "is the one that says how much power a row has.")

st.caption(f"Headline: FARS {MODERN} · trend/same-sex: FARS {FULL} · run {female.run_ts} · "
           f"commit {female.git_commit} · Data: NHTSA FARS (US public domain).")
st.caption("[Impressum](/Impressum) · [Datenschutz](/Datenschutz)")
