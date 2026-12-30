import zipfile

import pytest
import requests

from crashgap import ingest
from crashgap.ingest import fetch, find_member, ingest_years, load_year


def make_zip(path, nested: bool, case_mix: bool):
    """A minimal FARS-shaped zip; column case and member layout deliberately vary."""
    accident = "ST_CASE,STATE,MAN_COLL,HARM_EV,VE_TOTAL,PERSONS,FATALS\n10001,1,2,12,1,2,1\n"
    vehicle = ("st_case,veh_no,body_typ,mod_year,impact1,deformed,numoccs\n"
               "10001,1,4,2015,12,6,2\n")   # ROLLOVER column intentionally absent
    person = ("ST_CASE,VEH_NO,PER_NO,PER_TYP,SEX,AGE,SEAT_POS,REST_USE,AIR_BAG,INJ_SEV\n"
              "10001,1,1,1,1,44,11,3,1,0\n"
              "10001,1,2,2,2,41,13,3,1,4\n")
    prefix = "FARS9999NationalCSV/" if nested else ""
    names = ["accident.CSV", "Vehicle.csv", "person.csv"] if case_mix else \
            ["accident.csv", "vehicle.csv", "person.csv"]
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in zip(names, (accident, vehicle, person)):
            zf.writestr(prefix + name, content)


def test_find_member_is_case_and_path_insensitive(tmp_path):
    zp = tmp_path / "fars.zip"
    make_zip(zp, nested=True, case_mix=True)
    with zipfile.ZipFile(zp) as zf:
        assert find_member(zf, "accident").endswith("accident.CSV")
        assert find_member(zf, "vehicle").endswith("Vehicle.csv")


def test_load_year_and_missing_columns(conn, tmp_path):
    zp = tmp_path / "fars.zip"
    make_zip(zp, nested=False, case_mix=False)
    counts = load_year(conn, 2099, zp)
    assert counts == {"accident": 1, "vehicle": 1, "person": 2}
    # absent ROLLOVER column lands as NULL, not a crash
    rollover = conn.execute(
        "SELECT rollover FROM vehicle WHERE year=2099").fetchone()[0]
    assert rollover is None
    # re-ingest is idempotent on the natural key
    load_year(conn, 2099, zp)
    n = conn.execute("SELECT COUNT(*) FROM person WHERE year=2099").fetchone()[0]
    assert n == 2
    # the loaded pair flows through the whole pipeline
    row = conn.execute(
        "SELECT is_female, died FROM v_occupant WHERE year=2099 AND per_no=2").fetchone()
    assert row == (1, 1)


def _rezip(path, person_rows: str) -> None:
    """make_zip's file with the person table swapped out."""
    make_zip(path, nested=False, case_mix=False)
    with zipfile.ZipFile(path) as zf:
        members = {n: zf.read(n).decode() for n in zf.namelist()}
    header = members["person.csv"].splitlines()[0]
    members["person.csv"] = header + "\n" + person_rows
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in members.items():
            zf.writestr(name, content)


def _persons(conn, year: int) -> list:
    return conn.execute("SELECT per_no FROM person WHERE year = ? ORDER BY per_no",
                        (year,)).fetchall()


def test_a_revised_release_drops_the_rows_it_no_longer_has(conn, tmp_path):
    zp = tmp_path / "fars.zip"
    make_zip(zp, nested=False, case_mix=False)
    load_year(conn, 2098, zp)
    load_year(conn, 2099, zp)
    _rezip(zp, "10001,1,1,1,1,44,11,3,1,0\n")
    load_year(conn, 2099, zp)
    assert _persons(conn, 2099) == [(1,)]
    assert _persons(conn, 2098) == [(1,), (2,)]   # other years stay


def test_an_empty_release_keeps_the_old_rows(conn, tmp_path):
    zp = tmp_path / "fars.zip"
    make_zip(zp, nested=False, case_mix=False)
    load_year(conn, 2099, zp)
    _rezip(zp, "")
    with pytest.raises(ValueError, match="no rows for person"):
        load_year(conn, 2099, zp)
    assert _persons(conn, 2099) == [(1,), (2,)]


class _Response:
    def __init__(self, status: int, chunks=()):
        self.status_code, self.chunks = status, chunks

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, chunk_size):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


def test_fetch_keeps_the_old_file_until_the_new_one_is_complete(tmp_path, monkeypatch):
    dest = tmp_path / "a.zip"
    dest.write_bytes(b"old")
    reply = {}
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: reply["next"])

    reply["next"] = _Response(200, [b"new"])
    assert fetch("u", dest) and dest.read_bytes() == b"old"   # cached, no download
    reply["next"] = _Response(200, [b"ne", requests.ConnectionError("cut off")])
    with pytest.raises(requests.ConnectionError):
        fetch("u", dest, force=True)
    assert dest.read_bytes() == b"old"
    reply["next"] = _Response(503)
    with pytest.raises(requests.HTTPError):
        fetch("u", dest, force=True)
    reply["next"] = _Response(404)
    assert fetch("u", dest, force=True) is False and dest.read_bytes() == b"old"
    reply["next"] = _Response(200, [b"new"])
    assert fetch("u", dest, force=True) and dest.read_bytes() == b"new"


def test_a_year_that_is_not_published_is_skipped(conn, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: _Response(404))
    ingest_years(conn, [2099], tmp_path)
    assert "2099: not published (404), skipped" in capsys.readouterr().out
    assert _persons(conn, 2099) == []
