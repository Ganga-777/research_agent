"""Tests that need no API keys and no internet: Gemini and Tavily are replaced with fakes."""

import sys
import threading
import time
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from streamlit.testing.v1 import AppTest
from tavily import errors as tavily_errors

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import agent, database, main, search  # noqa: E402

SECRET = "secret-key-value"
MODEL = "model-that-answered"


def result(url, title="Title", content="Some text"):
    return {"url": url, "title": title, "content": content, "raw_content": None}


PLAN = agent.ResearchPlan(objective="Goal", sub_questions=["A?"], search_queries=["query one", "query two"])
ANALYSIS = agent.Analysis(
    findings=[
        agent.Finding(statement="Supported", source_ids=[1, 2], confidence="high"),
        agent.Finding(statement="Invented", source_ids=[42], confidence="high"),
    ],
    disagreements=["Prices differ [1][2]"],
    gaps=["No data after 2024"],
)
DRAFT = agent.ReportDraft(
    title="Test Report: $5 & more",
    executive_summary="It works [1, 99]. See https://made-up.example/page and [this](https://fake.example).",
    key_findings=[
        agent.CitedPoint(text="Real point", source_ids=[2]),
        agent.CitedPoint(text="Unsupported point", source_ids=[77]),
    ],
    important_facts=[agent.CitedPoint(text="Costs $5 to $10", source_ids=[1])],
    detailed_explanation="# Background\nText [1][2].\n\n![x](https://tracker.example/p.png)",
    conclusion="Fairly certain [1].",
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    monkeypatch.setenv("TAVILY_API_KEY", SECRET)
    replies = {agent.ResearchPlan: PLAN, agent.Analysis: ANALYSIS, agent.ReportDraft: DRAFT}
    monkeypatch.setattr(agent, "ask_gemini", lambda prompt, schema: (replies[schema].model_copy(deep=True), MODEL))
    monkeypatch.setattr(
        search.TavilyClient,
        "search",
        lambda self, query, **kwargs: {
            "results": [result("https://a.example/1", "First [page]"), result("https://b.example/x_(y)")]
        },
    )
    with TestClient(main.app) as test_client:
        yield test_client


def test_long_title_gives_a_clean_file_name(client, monkeypatch):
    draft = DRAFT.model_copy(update={"title": "Performance and running costs of cold climate heat pumps vs. gas"})
    replies = {agent.ResearchPlan: PLAN, agent.Analysis: ANALYSIS, agent.ReportDraft: draft}
    monkeypatch.setattr(agent, "ask_gemini", lambda prompt, schema: (replies[schema].model_copy(deep=True), MODEL))
    report_id = start(client)
    finish(client, report_id)
    header = client.get(f"/api/research/{report_id}/download").headers["content-disposition"]
    assert "-.md" not in header


def finish(client, report_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        report = client.get(f"/api/research/{report_id}").json()
        if report["status"] != "running":
            return report
        time.sleep(0.02)
    raise AssertionError("The research did not finish")


def start(client, question="How do tides work?"):
    response = client.post("/api/research", json={"question": question})
    assert response.status_code == 202, response.text
    return response.json()["id"]


# --- Full workflow ----------------------------------------------------------------------------


def test_full_run_is_saved_listed_and_downloadable(client):
    report_id = start(client)
    report = finish(client, report_id)
    assert report["status"] == "completed", report["error"]
    for heading in ("Executive summary", "Key findings", "Important facts", "Detailed explanation", "Conclusion"):
        assert f"## {heading}" in report["body"]
    assert [item["id"] for item in client.get("/api/research").json()] == [report_id]

    download = client.get(f"/api/research/{report_id}/download")
    assert 'filename="test-report-5-more.md"' in download.headers["content-disposition"]
    assert "## Sources" in download.text and f"**Written by:** {MODEL}" in download.text
    assert "- **[2]** [Title](https://b.example/x_%28y%29) (b.example)" in download.text


def test_invented_sources_never_reach_the_report(client):
    body = finish(client, start(client))["body"]
    assert "made-up.example" not in body and "fake.example" not in body and "tracker.example" not in body
    assert "99" not in body and "Unsupported point" not in body
    assert "Real point [[2]](https://b.example/x_%28y%29)" in body
    assert "No data after 2024" in body and "**Conflict:** Prices differ" in body


def test_findings_without_a_real_source_are_not_passed_on():
    state = {"question": "Q", "plan": PLAN, "sources": [{"id": 1, "domain": "a", "title": "t", "text": "x"}]}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(agent, "ask_gemini", lambda prompt, schema: (ANALYSIS.model_copy(deep=True), MODEL))
        findings = agent.analyze_sources(state)["analysis"].findings
    assert [(f.statement, f.source_ids) for f in findings] == [("Supported", [1])]


def test_sources_are_merged_without_duplicates():
    sources = search.collect_sources(
        [
            [result("https://a.example/1"), result("https://a.example/2")],
            [result("https://b.example/"), result("https://a.example/1/#part"), result("javascript:alert(1)")],
        ]
    )
    assert [s["url"] for s in sources] == ["https://a.example/1", "https://b.example/", "https://a.example/2"]
    assert [s["id"] for s in sources] == [1, 2, 3]


# --- Input, secrets and failures --------------------------------------------------------------


@pytest.mark.parametrize("question", ["", "  \n ", "a", "???", "x" * 501])
def test_bad_questions_are_rejected(client, question):
    assert client.post("/api/research", json={"question": question}).status_code == 422


def test_health_never_shows_keys(client):
    response = client.get("/health")
    assert response.status_code == 200 and response.json()["gemini_key_set"] is True
    assert SECRET not in response.text


def test_missing_gemini_key_is_explained(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    response = client.post("/api/research", json={"question": "How do tides work?"})
    assert response.status_code == 503 and "GEMINI_API_KEY" in response.json()["detail"]


def test_unknown_report_ids(client):
    assert client.get(f"/api/research/{'0' * 32}").status_code == 404
    assert client.get("/api/research/not-an-id").status_code == 422


def test_one_failed_search_is_noted_in_the_report(client, monkeypatch):
    def flaky(self, query, **kwargs):
        if query == "query two":
            raise tavily_errors.BadRequestError("bad")
        return {"results": [result("https://a.example/1"), result("https://b.example/2")]}

    monkeypatch.setattr(search.TavilyClient, "search", flaky)
    report = finish(client, start(client))
    assert report["status"] == "completed"
    assert 'One planned search failed and is not covered: "query two"' in report["body"]


def test_search_failure_reaches_the_user_without_secrets(client, monkeypatch):
    def reject(self, query, **kwargs):
        raise tavily_errors.InvalidAPIKeyError(f"bad key {SECRET}")

    monkeypatch.setattr(search.TavilyClient, "search", reject)
    report = finish(client, start(client))
    assert report["status"] == "failed" and "TAVILY_API_KEY" in report["error"]
    assert SECRET not in str(report)
    assert client.get("/api/research").json() == []


def test_unexpected_crash_is_reported_not_stuck(client, monkeypatch):
    monkeypatch.setattr(agent, "ask_gemini", lambda prompt, schema: 1 / 0)
    report = finish(client, start(client))
    assert report["status"] == "failed" and "division" not in report["error"]


def test_search_retries_then_recovers(monkeypatch):
    calls, waits = [], []

    def limited(self, query, **kwargs):
        calls.append(query)
        if len(calls) < 3:
            raise tavily_errors.UsageLimitExceededError("slow down")
        return {"results": [result("https://a.example/1")]}

    monkeypatch.setattr(search.TavilyClient, "search", limited)
    monkeypatch.setattr(search.time, "sleep", waits.append)
    results, failed = search.search_web(["q"])
    assert len(calls) == 3 and waits == [2, 4] and failed == [] and len(results[0]) == 1


def test_too_many_runs_at_once(client, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(agent, "run_research", lambda *args: release.wait(10))
    for _ in range(main.MAX_ACTIVE_RUNS):
        start(client)
    assert client.post("/api/research", json={"question": "One more topic"}).status_code == 429
    release.set()


def test_restart_closes_interrupted_runs(client):
    report_id = database.create_report("Interrupted topic", "plan")
    database.init_db()
    assert database.get_report(report_id)["status"] == "failed"


@pytest.mark.parametrize(
    ("code", "message", "expected"),
    [
        (400, "API key not valid", "GEMINI_API_KEY"),
        (403, "denied", "GEMINI_API_KEY"),
        (404, "no such model", "GEMINI_MODEL"),
        (429, "quota", "rate limit"),
        (503, "busy", "overloaded"),
    ],
)
def test_gemini_errors_are_explained(code, message, expected):
    error = genai_errors.APIError(code, {"error": {"message": message, "status": "X"}})
    assert expected in agent._explain_gemini_error(error, "some-model")


def gemini_error(code):
    return genai_errors.APIError(code, {"error": {"message": "stub", "status": "X"}})


@pytest.mark.parametrize("failure", [gemini_error(503), gemini_error(429), httpx2.ReadTimeout("slow")])
def test_fallback_model_takes_over(monkeypatch, failure):
    monkeypatch.setenv("GEMINI_MODEL", "main")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "backup")

    def ask(model, prompt, schema):
        if model == "main":
            raise failure
        return PLAN

    monkeypatch.setattr(agent, "_ask_model", ask)
    assert agent.ask_gemini("x", agent.ResearchPlan) == (PLAN, "backup")


def test_bad_key_does_not_try_the_fallback_model(monkeypatch):
    asked = []

    def ask(model, prompt, schema):
        asked.append(model)
        raise gemini_error(403)

    monkeypatch.setattr(agent, "_ask_model", ask)
    with pytest.raises(search.ResearchError, match="GEMINI_API_KEY"):
        agent.ask_gemini("x", agent.ResearchPlan)
    assert len(asked) == 1


# --- Dashboard --------------------------------------------------------------------------------


def dashboard(monkeypatch, client=None, password=""):
    """Run the Streamlit page against the in-process backend."""

    def request(method, url, timeout=None, **kwargs):
        if client is None:
            import httpx

            raise httpx.ConnectError("offline")
        return client.request(method, httpx2.URL(url).raw_path.decode(), **kwargs)

    monkeypatch.setattr("httpx.request", request)
    monkeypatch.setattr("streamlit.runtime.context.ContextProxy.timezone", "Asia/Kolkata")  # as browsers send it
    monkeypatch.setenv("APP_PASSWORD", password)
    return AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=30)


def test_dashboard_shows_report_sources_and_history(client, monkeypatch):
    report_id = start(client)
    finish(client, report_id)
    page = dashboard(monkeypatch, client)
    page.query_params["report"] = report_id
    page.run()
    assert not page.exception
    text = " ".join(element.value for element in page.markdown)
    assert "Executive summary" in text and r"Costs \$5 to \$10" in text
    assert "https://b.example/x_%28y%29" in text
    assert any("Test Report" in button.label for button in page.sidebar.button)


def test_dashboard_shows_times_in_the_visitors_timezone(client, monkeypatch):
    report_id = start(client)
    finish(client, report_id)
    with database._connect() as db:
        db.execute("UPDATE reports SET created_at = '2026-01-01T20:00:00+00:00'")
    page = dashboard(monkeypatch, client)
    page.query_params["report"] = report_id
    page.run()
    assert not page.exception
    assert any("02 Jan 2026, 01:30" in element.value for element in page.caption)


def test_dashboard_explains_an_offline_backend(monkeypatch):
    page = dashboard(monkeypatch).run()
    assert not page.exception and "python run.py" in page.error[0].value


def test_dashboard_password(client, monkeypatch):
    page = dashboard(monkeypatch, client, password="open sesame").run()
    assert len(page.text_area) == 0
    page.text_input[0].input("wrong")
    page.button[0].click().run()
    assert "not correct" in page.error[0].value and len(page.text_area) == 0
    page.text_input[0].input("open sesame")
    page.button[0].click().run()
    assert len(page.text_area) == 1
