from __future__ import annotations

from pathlib import Path

import pandas as pd
from conftest import add_crash, add_pairs, add_samesex_pairs
from streamlit.testing.v1 import AppTest

from crashgap.analysis import MOD_YEAR_BANDS, analyze, analyze_v1
from crashgap.db import connect

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def test_loaders_rerun_when_the_db_file_changes(tmp_path, monkeypatch):
    db = tmp_path / "crashgap.db"
    monkeypatch.setenv("CRASHGAP_DB", str(db))

    at = AppTest.from_file(APP).run()
    assert "No data yet" in at.warning[0].value

    # The cached "no data" answer must not outlive the DB changing under it.
    add_crash(connect(db), 1, [{"sex": 2}, {"sex": 1}])
    at = AppTest.from_file(APP).run()
    assert "No results yet" in at.warning[0].value


def test_page_leads_with_the_age_adjusted_ratio(tmp_path, monkeypatch):
    """She dies 1.5 times as often at equal age, but she is also the younger
    one in most pairs, so the count that ignores age reads lower."""
    db = tmp_path / "crashgap.db"
    monkeypatch.setenv("CRASHGAP_DB", str(db))
    conn = connect(db)
    case = 1
    for lo, _hi in MOD_YEAR_BANDS:
        for seat in (11, 13):
            for her, him, f_only, m_only in ((40, 40, 30, 20), (30, 60, 10, 40),
                                             (50, 20, 12, 3), (70, 60, 12, 5)):
                for n, f_died in ((f_only, 1), (m_only, 0)):
                    case = add_pairs(conn, case, n, female_seat=seat, female_died=f_died,
                                     male_died=1 - f_died, female_age=her, male_age=him,
                                     mod_year=lo)
    for sex in ("male", "female"):
        for driver_died in (0, 1):
            case = add_samesex_pairs(conn, case, 40, sex=sex, driver_died=driver_died,
                                     passenger_died=1 - driver_died)
    analyze(conn, (2022, 2022), reps=50)
    analyze_v1(conn, (2022, 2022), reps=50)
    points = pd.read_sql_query("SELECT estimand, point FROM results", conn).set_index(
        "estimand").point
    adjusted = points["fars_condlogit_sex_effect_frontal_core_pooled"]
    ignored = points["fars_doublepair_sex_effect_frontal_core"]
    assert adjusted > ignored + 0.2

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and not at.warning
    assert at.metric[0].value == f"{adjusted:.2f}×"
    assert f"**{adjusted:.2f} times**" in " ".join(m.value for m in at.markdown)
    # st.dataframe is a canvas grid: on a phone a sideways swipe reorders its columns.
    assert not at.dataframe and len(at.table) >= 4
