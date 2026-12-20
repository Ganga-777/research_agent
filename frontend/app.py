"""Streamlit dashboard. Talks only to the backend and never loads the API keys."""

import hmac
import os
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import streamlit as st
from dotenv import dotenv_values

ENV_FILE = dotenv_values(Path(__file__).resolve().parent.parent / ".env")


def setting(name: str, default: str = "") -> str:
    return os.getenv(name) or ENV_FILE.get(name) or default


BACKEND_URL = setting("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
APP_PASSWORD = setting("APP_PASSWORD")

STAGES = [
    ("plan", "Plan the research"),
    ("search", "Search the web"),
    ("collect", "Collect information"),
    ("analyze", "Analyze the sources"),
    ("write", "Write the report"),
    ("save", "Save the report"),
]

STYLE = """
<style>
.block-container { max-width: 1120px; padding-top: 3rem; }
.st-key-report p, .st-key-report li { line-height: 1.65; max-width: 70ch; overflow-wrap: anywhere; }
.st-key-report a[href^="http"] {
    background: #FFE873; color: #1C2733; text-decoration: none;
    font-size: .78em; font-weight: 600; padding: .1em .25em; border-radius: 3px;
}
.st-key-report a[href^="http"]:hover, .st-key-report a[href^="http"]:focus-visible { background: #1F4B99; color: #FFFFFF; }
.st-key-sources p { overflow-wrap: anywhere; margin-bottom: .1rem; }
.st-key-history button { justify-content: flex-start; text-align: left; }
.st-key-history button p { text-align: left; }
</style>
"""


class BackendError(Exception):
    """A backend failure with a message that can be shown as is."""


def call_backend(method: str, path: str, **kwargs) -> httpx.Response:
    try:
        response = httpx.request(method, BACKEND_URL + path, timeout=20, **kwargs)
    except httpx.HTTPError as error:
        raise BackendError(
            "The research service is not running. Start the project with `python run.py`, then reload this page."
        ) from error
    if response.is_success:
        return response
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = None
    if isinstance(detail, list):  # validation errors
        detail = " ".join(item["msg"].removeprefix("Value error, ") for item in detail)
    raise BackendError(detail or f"The research service returned an error ({response.status_code}).")


def display_markdown(text: str) -> str:
    """Stop Streamlit from reading prices as math, '~5' as strikethrough or ':word[' as a directive."""
    text = re.sub(r"(?<!\\)([$~])", r"\\\1", text)
    return re.sub(r":(?=[a-z-]+\[)", r"\\:", text)


def label(text: str) -> str:
    """Escape Markdown characters in text that is shown as a widget label or a link."""
    return display_markdown(re.sub(r"([\\\[\]*_`<>#])", r"\\\1", text))


def format_date(timestamp: str) -> str:
    """Show a stored UTC time in the visitor's own timezone."""
    moment = datetime.fromisoformat(timestamp)
    try:
        moment = moment.astimezone(ZoneInfo(st.context.timezone or "UTC"))
    except (KeyError, ValueError, OSError):  # a timezone name this computer does not know
        pass
    return f"{moment:%d %b %Y, %H:%M}"


def open_report(report_id: str | None) -> None:
    if report_id:
        st.query_params["report"] = report_id
    else:
        st.query_params.clear()


# --- Page sections ----------------------------------------------------------------------------


def require_password() -> None:
    if not APP_PASSWORD or st.session_state.get("signed_in"):
        return
    st.title("AI Research Assistant")
    with st.form("sign_in", width=380):
        entered = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            if hmac.compare_digest(entered.encode(), APP_PASSWORD.encode()):
                st.session_state.signed_in = True
                st.rerun()
            st.error("That password is not correct.")
    st.stop()


def show_history(current_id: str | None) -> None:
    with st.sidebar:
        st.button("New research", icon=":material/add:", width="stretch", on_click=open_report, args=(None,))
        st.subheader("Research history")
        try:
            reports = call_backend("GET", "/api/research").json()
        except BackendError as error:
            st.error(str(error))
            return
        if not reports:
            st.caption("Finished reports are saved here.")
        with st.container(key="history", gap="xsmall"):
            for report in reports:
                running = report["status"] == "running"
                st.button(
                    label(report["title"] or report["question"]),
                    key=f"open_{report['id']}",
                    help="Still running" if running else format_date(report["created_at"]),
                    icon=":material/progress_activity:" if running else None,
                    type="secondary" if report["id"] == current_id else "tertiary",
                    width="stretch",
                    on_click=open_report,
                    args=(report["id"],),
                )


def show_input() -> None:
    with st.form("research", border=False):
        question = st.text_area(
            "Research topic",
            placeholder="For example: How do sodium-ion batteries compare with lithium-ion for home storage?",
            max_chars=500,
            height=90,
        )
        submitted = st.form_submit_button("Start Research", type="primary", icon=":material/search:")
    if submitted:
        try:
            started = call_backend("POST", "/api/research", json={"question": question}).json()
        except BackendError as error:
            st.error(str(error))
            return
        open_report(started["id"])
        st.rerun()


@st.fragment(run_every=1.5)
def show_progress(report_id: str) -> None:
    """Redraws itself while the research runs, then reloads the page to show the result."""
    try:
        report = call_backend("GET", f"/api/research/{report_id}").json()
    except BackendError as error:
        st.error(str(error))
        return
    if report["status"] != "running":
        st.rerun()
    current = [stage for stage, _ in STAGES].index(report["stage"])
    st.subheader(label(report["question"]))
    st.progress(current / len(STAGES), text=f"Step {current + 1} of {len(STAGES)}. This usually takes one to two minutes.")
    for position, (stage, name) in enumerate(STAGES):
        if position < current:
            st.markdown(f":material/check: {name}")
            if note := report["steps"].get(stage):
                st.caption(label(note))
        elif position == current:
            st.markdown(f":material/edit: :yellow-background[{name}]")
        else:
            st.markdown(f":gray[:material/radio_button_unchecked: {name}]")


def show_report(report: dict) -> None:
    cited = [source for source in report["sources"] if source["cited"]]
    others = [source for source in report["sources"] if not source["cited"]]

    heading, action = st.columns([3, 1], vertical_alignment="center")
    heading.header(label(report["title"]))
    heading.caption(label(f"{report['question']}  \n{format_date(report['created_at'])}, written by {report['model']}"))
    try:
        download = call_backend("GET", f"/api/research/{report['id']}/download")
        action.download_button(
            "Download report",
            download.text,
            file_name=download.headers["content-disposition"].split('"')[1],
            mime="text/markdown",
            icon=":material/download:",
            on_click="ignore",
            width="stretch",
        )
    except BackendError as error:
        action.error(str(error))

    text, side = st.columns([2.4, 1], gap="large")
    with text.container(key="report"):
        st.markdown(display_markdown(report["body"]))
    with side.container(key="sources"):
        st.subheader("Sources")
        show_sources(cited)
        if others:
            with st.expander(f"Also reviewed, not cited ({len(others)})"):
                show_sources(others)


def show_sources(sources: list[dict]) -> None:
    for source in sources:
        url = source["url"].replace("(", "%28").replace(")", "%29").replace(" ", "%20")
        st.markdown(f"**{source['id']}** [{label(source['title'])}]({url})")
        st.caption(label(source["domain"]))


def main() -> None:
    st.set_page_config(page_title="AI Research Assistant", page_icon=":material/search:", layout="wide")
    st.html(STYLE)
    require_password()

    report_id = st.query_params.get("report")
    show_history(report_id)
    st.title("AI Research Assistant")
    st.markdown("Enter a topic or question. You get a structured report with a link to every source it uses.")
    show_input()
    if not report_id:
        return

    st.divider()
    try:
        report = call_backend("GET", f"/api/research/{report_id}").json()
    except BackendError as error:
        st.error(str(error))
        return
    if report["status"] == "running":
        show_progress(report_id)
    elif report["status"] == "failed":
        st.subheader(label(report["question"]))
        st.error(report["error"])
    else:
        show_report(report)


main()
