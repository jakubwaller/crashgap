"""Write title, description and picture into Streamlit's own index.html.

Runs in the Docker build. Sites that show a preview of a shared link don't run
JavaScript, so they never see st.set_page_config and would show "Streamlit".
"""

import hashlib
import shutil
import sys
from pathlib import Path

import streamlit

URL = "https://crashgap.jakubwaller.eu"
TITLE = "CrashGap"
TEXT = ("Do women die more often than men in the same car crash? "
        "I checked it with public US crash data.")
PICTURE = Path(__file__).with_name("preview.png")
# Streamlit lets caches keep the picture for a year, so a new picture needs a new URL.
VERSION = hashlib.sha256(PICTURE.read_bytes()).hexdigest()[:8]
OLD = "<title>Streamlit</title>"
NEW = f"""<title>{TITLE}</title>
    <meta name="description" content="{TEXT}" />
    <meta property="og:type" content="website" />
    <meta property="og:url" content="{URL}" />
    <meta property="og:title" content="{TITLE}" />
    <meta property="og:description" content="{TEXT}" />
    <meta property="og:image" content="{URL}/preview.png?v={VERSION}" />
    <meta property="og:image:width" content="1200" />
    <meta property="og:image:height" content="630" />
    <meta property="og:image:alt" content="Bar chart: how many of 100 deaths were women and how many were men" />
    <meta name="twitter:card" content="summary_large_image" />"""


def patch(static: Path) -> None:
    index = static / "index.html"
    html = index.read_text(encoding="utf-8")
    if html.count(OLD) != 1:
        sys.exit(f"{index} has no single {OLD}, Streamlit changed its page")
    index.write_text(html.replace(OLD, NEW), encoding="utf-8")
    shutil.copy(PICTURE, static / "preview.png")


if __name__ == "__main__":
    patch(Path(streamlit.__file__).parent / "static")
