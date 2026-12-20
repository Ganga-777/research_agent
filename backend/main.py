"""FastAPI backend: starts research runs and serves saved reports."""

import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path as FilePath
from typing import Annotated

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Path, Response
from pydantic import BaseModel, Field, field_validator

# Real environment variables win over .env, so cloud settings are never overridden by a file.
load_dotenv(FilePath(__file__).resolve().parent.parent / ".env")

from backend import agent, database  # noqa: E402  (must come after load_dotenv)
from backend.search import ResearchError  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx2").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

MAX_ACTIVE_RUNS = 2
start_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    database.init_db()
    yield


app = FastAPI(title="AI Research Assistant API", version="1.0.0", lifespan=lifespan)

ReportId = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]


class ResearchRequest(BaseModel):
    question: str = Field(max_length=500)

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        value = " ".join(re.sub(r"[\x00-\x1f\x7f]", " ", value).split())
        if len(value) < 3 or not any(character.isalnum() for character in value):
            raise ValueError("Enter a topic or question of at least 3 characters.")
        return value


@app.get("/health")
def health(response: Response) -> dict:
    """Health check. Says whether keys are configured, never what they are."""
    database_ok = database.is_healthy()
    if not database_ok:
        response.status_code = 503
    return {
        "status": "ok" if database_ok else "error",
        "database": database_ok,
        "gemini_key_set": bool(os.getenv("GEMINI_API_KEY")),
        "tavily_key_set": bool(os.getenv("TAVILY_API_KEY")),
        "model": agent.model_name(),
    }


@app.post("/api/research", status_code=202)
def start_research(request: ResearchRequest) -> dict:
    """Start a run in the background and return its id. Poll GET /api/research/{id} for progress."""
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(503, "GEMINI_API_KEY is not set. Add it to the .env file and restart.")
    with start_lock:
        if database.count_running() >= MAX_ACTIVE_RUNS:
            raise HTTPException(429, "Other research is still running. Wait for it to finish, then try again.")
        report_id = database.create_report(request.question, agent.STAGES[0])
    threading.Thread(target=_run, args=(report_id, request.question), daemon=True).start()
    return {"id": report_id, "status": "running"}


@app.get("/api/research")
def history() -> list[dict]:
    return database.list_reports()


@app.get("/api/research/{report_id}")
def read_report(report_id: ReportId) -> dict:
    return _get_or_404(report_id)


@app.get("/api/research/{report_id}/download")
def download_report(report_id: ReportId) -> Response:
    report = _get_or_404(report_id)
    if report["status"] != "completed":
        raise HTTPException(409, "This report is not finished.")
    name = re.sub(r"[^a-z0-9]+", "-", report["title"].lower())[:60].strip("-") or "research-report"
    return Response(
        agent.to_markdown(report),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}.md"'},
    )


def _get_or_404(report_id: str) -> dict:
    report = database.get_report(report_id)
    if report is None:
        raise HTTPException(404, "Report not found.")
    return report


def _run(report_id: str, question: str) -> None:
    try:
        agent.run_research(
            report_id, question, lambda stage, steps: database.update_progress(report_id, stage, steps)
        )
        logger.info("Research %s completed", report_id)
    except ResearchError as error:
        database.fail_report(report_id, str(error))
        logger.warning("Research %s failed: %s", report_id, error)
    except Exception:
        database.fail_report(report_id, "Something went wrong during the research. Try again.")
        logger.exception("Research %s crashed", report_id)
