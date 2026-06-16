from pathlib import Path


def test_unified_app_registers_both_pages_with_stable_paths() -> None:
    source = Path("apps/streamlit/app.py").read_text(encoding="utf-8")

    assert "st.set_page_config" in source
    assert "st.navigation" in source
    assert "st.Page(scoring.main" in source
    assert 'url_path="scoring"' in source
    assert "default=True" in source
    assert "st.Page(cooccurrence.render_app" in source
    assert 'url_path="coocurrencia"' in source
