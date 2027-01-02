"""Command line interface.

  crashgap ingest --years 2000-2024     download + load FARS into SQLite
  crashgap analyze --years 2000-2024    double-pair estimates -> results table
  crashgap analyze-v1 --years 2000-2024 conditional-logit estimates -> results table
  crashgap ingest-severity              download + load CISS 2017+ and NASS-CDS 2000-2015
  crashgap analyze-v2                   design-weighted severity estimates -> results table
  crashgap dashboard                    start the Streamlit dashboard

The dashboard reads two windows - the modern decade for the headline and the
full ingested span for the trend/same-sex sections - so the canonical refresh
runs analyze and analyze-v1 once per window (see deploy/refresh.sh).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_DB = "data/crashgap.db"
DEFAULT_RAW = "data/raw"


def parse_years(spec: str) -> list[int]:
    if "-" in spec:
        lo, hi = spec.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(spec)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="crashgap",
        description="Female-vs-male road-crash fatality gap from NHTSA FARS.",
    )
    parser.add_argument("--db", default=DEFAULT_DB, help=f"SQLite path (default {DEFAULT_DB})")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="download + load FARS years")
    p_ingest.add_argument("--years", default="2000-2024", help="e.g. 2000-2024 or 2022")
    p_ingest.add_argument("--data-dir", default=DEFAULT_RAW,
                          help=f"where zips are cached (default {DEFAULT_RAW})")
    p_ingest.add_argument("--force", action="store_true",
                          help="download again even if the zip is cached (NHTSA revises old years)")

    p_analyze = sub.add_parser("analyze", help="run the double-pair estimates")
    p_analyze.add_argument("--years", default="2000-2024")
    p_analyze.add_argument("--reps", type=int, default=2000,
                           help="bootstrap replicates (default 2000)")

    p_analyze_v1 = sub.add_parser("analyze-v1",
                                  help="run the within-vehicle conditional-logit estimates")
    p_analyze_v1.add_argument("--years", default="2000-2024")
    p_analyze_v1.add_argument("--reps", type=int, default=2000,
                              help="same-sex channel bootstrap replicates (default 2000)")

    p_sev = sub.add_parser("ingest-severity",
                           help="download + load CISS and NASS-CDS into sev_occupant")
    p_sev.add_argument("--ciss-years", default="2017-2025",
                       help="e.g. 2017-2025, or 'none'")
    p_sev.add_argument("--nass-years", default="2000-2015",
                       help="e.g. 2000-2015, or 'none'")
    p_sev.add_argument("--data-dir", default=DEFAULT_RAW,
                       help=f"where raw files are cached (default {DEFAULT_RAW})")
    p_sev.add_argument("--force", action="store_true",
                       help="download the CISS zips again even if cached (NASS-CDS is final)")

    sub.add_parser("analyze-v2",
                   help="run the design-weighted severity estimates (CISS + NASS-CDS)")

    sub.add_parser("dashboard", help="start the Streamlit dashboard")

    args = parser.parse_args(argv)

    from .db import connect

    if args.command == "ingest":
        from .ingest import ingest_years
        years = parse_years(args.years)
        conn = connect(args.db)
        ingest_years(conn, years, args.data_dir, force=args.force)
    elif args.command == "analyze":
        from .analysis import analyze, by_model_year_band
        years = parse_years(args.years)
        span = (years[0], years[-1])
        conn = connect(args.db)

        def pct(x: float | None) -> str:
            return f"{(x - 1) * 100:+.1f}%" if x else "n/a"

        for dp, dec in analyze(conn, span, reps=args.reps):
            print(f"\n--- frontal={dp.frontal} "
                  f"({dp.n_pairs:,} pairs, {dp.n_crashes:,} crashes) ---")
            print(f"  pooled (SEAT-CONFOUNDED, do not report alone): RR={dp.rr} "
                  f"[{dp.ci_lo}, {dp.ci_hi}]")
            print(f"    she is passenger: RR={dec.rr_she_passenger} "
                  f"({dec.n_pairs_she_passenger:,} pairs)")
            print(f"    she drives:       RR={dec.rr_she_drives} "
                  f"({dec.n_pairs_she_drives:,} pairs)")
            sig = "significant" if dec.sex_is_significant else "NOT significant"
            print(f"  sex effect  (seat-balanced): {dec.sex_effect} = {pct(dec.sex_effect)} "
                  f"{dec.sex_ci} -> {sig}")
            sig = "significant" if dec.seat_is_significant else "NOT significant"
            print(f"  seat effect (right front):   {dec.seat_effect} = {pct(dec.seat_effect)} "
                  f"{dec.seat_ci} -> {sig}")
        print("\nmodel-year bands (frontal=core, pooled ratio, no trend claim):")
        print(by_model_year_band(conn, span).to_string(index=False))
    elif args.command == "analyze-v1":
        from .analysis import analyze_v1
        years = parse_years(args.years)
        span = (years[0], years[-1])
        conn = connect(args.db)
        run_ts = analyze_v1(conn, span, reps=args.reps)
        n = conn.execute("SELECT COUNT(*) FROM results WHERE run_ts = ?", (run_ts,)).fetchone()[0]
        print(f"wrote {n} fars_condlogit_*/fars_samesex_* rows under run_ts={run_ts}")
    elif args.command == "ingest-severity":
        from .ingest_severity import ingest_ciss, ingest_nass
        conn = connect(args.db)
        if args.ciss_years != "none":
            ingest_ciss(conn, parse_years(args.ciss_years), args.data_dir, force=args.force)
        if args.nass_years != "none":
            ingest_nass(conn, parse_years(args.nass_years), args.data_dir)
    elif args.command == "analyze-v2":
        from .severity import analyze_v2
        conn = connect(args.db)
        run_ts = analyze_v2(conn)
        n = conn.execute("SELECT COUNT(*) FROM results WHERE run_ts = ?", (run_ts,)).fetchone()[0]
        print(f"wrote {n} ciss_svylogit_*/nass_svylogit_* rows under run_ts={run_ts}")
    elif args.command == "dashboard":
        app = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
        os.environ["CRASHGAP_DB"] = args.db
        os.execvp(sys.executable, [sys.executable, "-m", "streamlit", "run", str(app),
                                   "--client.showSidebarNavigation=false"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
