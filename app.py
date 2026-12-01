"""
AgriVision AI: Smarter Crop Health. Better Agricultural Decisions.

Run from the project root:
    streamlit run app.py

This file only sets up the page, the sidebar navigation and routing.
Each page lives in views/<page>.py and exposes a `render()` function.
(The folder is called `views`, not `pages`, because Streamlit treats a
`pages/` folder as automatic multipage navigation, which  we replace with
our own sidebar.)
"""

from __future__ import annotations

import streamlit as st

import config

st.set_page_config(
    page_title="AgriVision AI",
    page_icon=str(config.LOGO_FILE) if config.LOGO_FILE.exists() else "🌿",
    layout="wide",
    initial_sidebar_state="auto",   # collapsed on phones
)

from views import about, detection, history, library, overview, performance  # noqa: E402
from views.components import esc, go_to, html_block, load_css, logo_data_uri  # noqa: E402
from views.data import best_model_info, model_ready  # noqa: E402

PAGES = {
    "overview": ("Overview", ":material/dashboard:", overview.render),
    "detection": ("Disease Detection", ":material/center_focus_strong:", detection.render),
    "library": ("Disease Library", ":material/menu_book:", library.render),
    "history": ("Prediction History", ":material/history:", history.render),
    "performance": ("Model Performance", ":material/monitoring:", performance.render),
    "about": ("About", ":material/info:", about.render),
}
DEFAULT_PAGE = "overview"


def current_page() -> str:
    page = st.query_params.get("page", DEFAULT_PAGE)
    return page if page in PAGES else DEFAULT_PAGE


def sidebar(active: str) -> None:
    with st.sidebar:
        html_block(f'<div class="av-brand"><img src="{logo_data_uri()}" alt="">'
                   '<div><div class="av-brand-name">AgriVision AI</div>'
                   '<div class="av-brand-tag">Crop health lab</div></div></div>')
        html_block('<div class="av-side-label">Menu</div>')
        for key, (label, icon, _) in PAGES.items():
            st.button(label, icon=icon, key=f"nav_{key}", on_click=go_to, args=(key,),
                      type="primary" if key == active else "secondary", width="stretch")

        if model_ready():
            info = best_model_info() or {}
            name = info.get("display_name", "Model")
            acc = info.get("test_accuracy")
            acc_text = f" · {acc * 100:.2f}% test accuracy" if acc else ""
            status = (f'<span class="av-dot" style="background:#7BC59A"></span>'
                      f"<b>{esc(name)}</b> ready{esc(acc_text)}")
        else:
            status = ('<span class="av-dot" style="background:#E0A458"></span>'
                      "No trained model found. Run training first.")
        html_block('<div class="av-side-status"><span class="av-mono">Model status</span>'
                   f"{status}<br>Supports tomato, potato and bell pepper leaves.</div>")


def main() -> None:
    load_css()
    page = current_page()
    sidebar(page)
    PAGES[page][2]()


main()
