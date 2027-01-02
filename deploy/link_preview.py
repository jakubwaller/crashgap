"""Write title, description and picture into Streamlit's own index.html.

Runs in the Docker build. Sites that show a preview of a shared link don't run
JavaScript, so they never see st.set_page_config and would show "Streamlit".
"""

import shutil
import sys
from pathlib import Path

import streamlit

URL = "https://crashgap.jakubwaller.eu"
TITLE = "CrashGap"
TEXT = ("Do women die more often than men in the same car crash? "
        "I checked it with public US crash data.")
OLD = "<title>Streamlit</title>"
NEW = f"""<title>{TITLE}</title>
    <meta name="description" content="{TEXT}" />
    <meta property="og:type" content="website" />
    <meta property="og:url" content="{URL}" />
    <meta property="og:title" content="{TITLE}" />
    <meta property="og:description" content="{TEXT}" />
    <meta property="og:image" content="{URL}/preview.png" />
    <meta property="og:image:width" content="1200" />
    <meta property="og:image:height" content="630" />
    <meta property="og:image:alt" content="A bar with 54 women and 46 men out of 100 deaths" />
    <meta name="twitter:card" content="summary_large_image" />"""


def patch(static: Path) -> None:
    index = static / "index.html"
    html = index.read_text(encoding="utf-8")
    if html.count(OLD) != 1:
        sys.exit(f"{index} has no single {OLD}, Streamlit changed its page")
    index.write_text(html.replace(OLD, NEW), encoding="utf-8")
    shutil.copy(Path(__file__).with_name("preview.png"), static / "preview.png")


if __name__ == "__main__":
    patch(Path(streamlit.__file__).parent / "static")
