from __future__ import annotations

import runpy
import shutil
from pathlib import Path

import pytest
import streamlit

SCRIPT = Path(__file__).resolve().parent.parent / "deploy" / "link_preview.py"


def test_the_installed_streamlit_page_gets_the_preview(tmp_path):
    patch = runpy.run_path(str(SCRIPT))["patch"]
    shutil.copy(Path(streamlit.__file__).parent / "static" / "index.html", tmp_path)
    patch(tmp_path)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<title>CrashGap</title>" in html and "/preview.png?v=" in html
    assert (tmp_path / "preview.png").exists()
    with pytest.raises(SystemExit):
        patch(tmp_path)
