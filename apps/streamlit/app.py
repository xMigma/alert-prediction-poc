from pathlib import Path
import sys

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.streamlit import cooccurrence, scoring


st.set_page_config(page_title="Alertas TFG", layout="wide")

page = st.navigation(
    [
        st.Page(scoring.main, title="Scoring de alertas", url_path="scoring", default=True),
        st.Page(cooccurrence.render_app, title="Co-ocurrencia", url_path="coocurrencia"),
    ]
)
page.run()
