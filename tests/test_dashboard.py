import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["overview", "explorer", "cv_analysis", "model_page", "chatbot"]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    def open_page(name):
        # AppTest cannot follow st.navigation to function pages, so call the page itself
        source = open("dashboard.py", encoding="utf-8").read()
        source = source.replace("Path(__file__).parent", "Path('.')").replace("page.run()", f"{name}()")
        return AppTest.from_string(source, default_timeout=60).run()
    return open_page


@pytest.mark.parametrize("name", PAGES)
def test_page_renders(app, name):
    assert not app(name).exception


@pytest.mark.parametrize("query", ["c++", "(", ".", "[a", "ingenieur"])
def test_search_never_crashes(app, query):
    page = app("explorer")
    page.text_input[0].set_value(query).run()
    assert not page.exception


def test_empty_search_explains_itself(app):
    page = app("explorer")
    page.text_input[0].set_value("zzzzzz").run()
    assert "Aucune offre" in page.info[0].value
