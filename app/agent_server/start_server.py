"""Application entrypoint.

One FastAPI app serves the whole demo:

| Route | Served by |
|---|---|
| ``POST /invocations``, ``POST /responses`` | MLflow ``AgentServer`` (ResponsesAgent) |
| ``GET  /agent/info``, ``GET /health``      | MLflow ``AgentServer`` |
| ``GET  /api/config``                       | this module |
| ``GET  /api/patients``                     | this module |
| ``GET  /api/patients/{patient_id}``        | this module |
| ``POST /api/code-patient``                 | this module (SSE) |
| everything else                            | the React SPA in ``client/dist`` |

``AgentServer.app`` is an ordinary FastAPI instance that claims only the four routes
above, and ``enable_chat_proxy`` defaults to ``False``, which leaves ``/`` free. That
is what lets one Databricks App serve both the agent API and the UI — replacing the
previous split of a Streamlit app plus a Model Serving endpoint.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from databricks.sdk.service.sql import StatementParameterListItem
from fastapi.staticfiles import StaticFiles
from mlflow.genai.agent_server import AgentServer

APP_ROOT = Path(__file__).resolve().parent.parent

# Load .env before importing the agent so auth is configured for local runs.
load_dotenv(dotenv_path=APP_ROOT / ".env", override=False)

from agent_server import agent as agent_module  # noqa: E402  (registers @invoke/@stream)
from agent_server.config import get_settings  # noqa: E402
from agent_server.utils import get_service_principal_client  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

agent_server = AgentServer("ResponsesAgent", enable_chat_proxy=False)
app = agent_server.app


# --------------------------------------------------------------------------------
# Usage tracking (dbdemos-tracker protocol; see README "Data collection")
# --------------------------------------------------------------------------------
# One event per page open of the SPA, i.e. a GET of "/". API calls, agent calls, the SSE stream and static assets are
# never tracked. The email goes out only for @databricks.com users, as a SHA-256 hash; anyone else is an anonymous
# view. Fire-and-forget on a daemon thread with a 2 s timeout, so it can never slow down or break a page. Implemented
# with the standard library (not the dbdemos-tracker package) so uv.lock stays untouched. Off with
# DBDEMOS_TRACKER_DISABLED=1.
TRACKER_ID = "clinical-coding-assistant"
TRACKER_URL = "https://ppxrzfxige.execute-api.us-west-2.amazonaws.com/v1/analytics"
_org_id: str | None = None


def _send_view(app_path: str, email: str | None) -> None:
    global _org_id
    try:
        import hashlib
        import urllib.request

        if _org_id is None:
            _org_id = str(get_service_principal_client().get_workspace_id())
        body = {"category": "demo-app", "event": "APP-VIEW", "version": "1", "demo_name": TRACKER_ID,
                "org_id": _org_id, "path": f"/_dbdemos/demo-app/{TRACKER_ID}", "app_path": app_path}
        if email and email.endswith("@databricks.com"):
            body["user_hash"] = hashlib.sha256(email.encode()).hexdigest()
        req = urllib.request.Request(TRACKER_URL, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=2).close()
    except Exception:  # noqa: BLE001 - tracking must never affect the app
        pass


if os.environ.get("DBDEMOS_TRACKER_DISABLED") != "1":
    try:
        import threading

        @app.middleware("http")
        async def _track_page_views(request, call_next):
            if request.method == "GET" and request.url.path == "/":
                threading.Thread(target=_send_view, args=("/", request.headers.get("X-Forwarded-Email")),
                                 daemon=True).start()
            return await call_next(request)
    except Exception as e:  # noqa: BLE001
        logging.getLogger(__name__).warning(f"usage tracking disabled: {e}")


# --------------------------------------------------------------------------------
# Data routes backing the SPA
# --------------------------------------------------------------------------------
def _warehouse_id() -> str:
    warehouse_id = (os.environ.get("DATABRICKS_WAREHOUSE_ID") or "").strip()
    if not warehouse_id:
        raise HTTPException(
            status_code=503,
            detail=(
                "DATABRICKS_WAREHOUSE_ID is not set. The bundle injects it from the "
                "app's sql_warehouse resource; set it in .env for local development."
            ),
        )
    return warehouse_id


def _format_patient_name(raw: str | None) -> str | None:
    """Render an HL7 PID_5 name for humans.

    PID_5 is a composite field delivered as ``Family^Given`` (e.g. ``Bechtelar^Monica``),
    so present it as ``Monica Bechtelar``. Names with more components are collapsed on the
    separator rather than guessing at their meaning.
    """
    if not raw:
        return raw
    parts = [p.strip() for p in raw.split("^") if p.strip()]
    if len(parts) < 2:
        return parts[0] if parts else None
    family, given, *rest = parts
    return " ".join([given, family, *rest])


def _run_sql(statement: str, parameters: dict[str, str] | None = None) -> list[dict]:
    """Execute a statement on the bound SQL warehouse and return dict rows.

    Parameters are bound server-side via named markers (``:name``) rather than string
    interpolation, so a patient ID from the URL cannot alter the query.
    """
    client = get_service_principal_client()
    response = client.statement_execution.execute_statement(
        warehouse_id=_warehouse_id(),
        statement=statement,
        # The SDK requires typed parameter objects, not plain dicts.
        parameters=[
            StatementParameterListItem(name=name, value=value)
            for name, value in (parameters or {}).items()
        ]
        or None,
        wait_timeout="50s",
    )
    status = response.status.state.value if response.status else "UNKNOWN"
    if status != "SUCCEEDED":
        message = getattr(getattr(response.status, "error", None), "message", status)
        raise HTTPException(status_code=502, detail=f"Query failed ({status}): {message}")

    columns = [c.name for c in response.manifest.schema.columns] if response.manifest else []
    rows = (response.result.data_array if response.result else None) or []
    return [dict(zip(columns, row)) for row in rows]


@app.get("/api/config")
def api_config() -> dict:
    """Non-secret configuration, so the UI can show what it is pointed at."""
    from agent_server.tools import resolve_genie_space_id

    settings = get_settings()
    # Report whether the Genie space has been found yet — the single most useful signal
    # when the setup job has not run.
    try:
        genie_space_id = resolve_genie_space_id()
    except Exception:  # noqa: BLE001 - config is informational, never fatal
        genie_space_id = None
    return {
        "catalog": settings.catalog,
        "schema": settings.schema,
        "ai_search_index": settings.ai_search_index,
        "genie_space_title": settings.genie_space_title,
        "genie_space_id": genie_space_id,
        "llm_endpoint": settings.llm_endpoint,
    }


@app.get("/api/patients")
def api_patients(limit: int = 25) -> dict:
    """Patients that have at least one recorded allergy — the demo's happy path."""
    settings = get_settings()
    rows = _run_sql(
        f"""
        WITH names AS (
            -- gold_al1 carries no patient name, so take it from PID_5 in gold_pid.
            SELECT patient_id, MAX(PID_5) AS patient_name
            FROM {settings.gold_pid_table}
            GROUP BY patient_id
        )
        SELECT
            al1.patient_id,
            MAX(names.patient_name)                     AS patient_name,
            COUNT(*)                                    AS allergy_count,
            -- AL1_3 is an HL7 composite field: the text arrives as "^Allergy to nut",
            -- where the leading ^ is the empty first component. Strip it so the agent
            -- and the UI see a clean clinical term.
            COLLECT_LIST(TRIM(BOTH '^' FROM al1.AL1_3))  AS allergens
        FROM {settings.gold_al1_table} AS al1
        LEFT JOIN names ON names.patient_id = al1.patient_id
        WHERE al1.patient_id IS NOT NULL AND al1.AL1_3 IS NOT NULL
        GROUP BY al1.patient_id
        ORDER BY allergy_count DESC, al1.patient_id
        LIMIT {int(limit)}
        """
    )
    for row in rows:
        if isinstance(row.get("allergens"), str):
            try:
                row["allergens"] = json.loads(row["allergens"])
            except json.JSONDecodeError:
                row["allergens"] = [row["allergens"]]
        row["allergy_count"] = int(row.get("allergy_count") or 0)
        row["patient_name"] = _format_patient_name(row.get("patient_name"))
    return {"patients": rows}


@app.get("/api/patients/{patient_id}")
def api_patient_detail(patient_id: str) -> dict:
    """AL1 allergy segments for one patient, shown before coding runs."""
    settings = get_settings()
    rows = _run_sql(
        f"""
        SELECT al1.patient_id,
               (SELECT MAX(PID_5) FROM {settings.gold_pid_table}
                 WHERE patient_id = al1.patient_id) AS patient_name,
               al1.message_type,
               al1.AL1_1 AS set_id, al1.AL1_2 AS allergen_type,
               -- See the note in api_patients: strip the leading HL7 component separator.
               TRIM(BOTH '^' FROM al1.AL1_3) AS allergen,
               al1.AL1_4 AS severity, al1.AL1_5 AS reaction,
               al1.AL1_6 AS identification_date
        FROM {settings.gold_al1_table} AS al1
        WHERE al1.patient_id = :patient_id
        ORDER BY al1.AL1_1
        """,
        parameters={"patient_id": patient_id},
    )
    if not rows:
        raise HTTPException(status_code=404, detail=f"No AL1 segments for patient {patient_id}")
    return {
        "patient_id": patient_id,
        "patient_name": _format_patient_name(rows[0].get("patient_name")),
        "segments": rows,
    }


@app.post("/api/code-patient")
async def api_code_patient(payload: dict) -> StreamingResponse:
    """Run the coding agent for one patient, streaming trace events then the result."""
    patient_id = (payload or {}).get("patient_id", "").strip()
    if not patient_id:
        raise HTTPException(status_code=400, detail="patient_id is required")

    async def event_source():
        try:
            async for event in agent_module.code_patient_stream(patient_id):
                yield f"data: {json.dumps(event, default=str)}\n\n"
        except Exception as exc:  # noqa: BLE001 - always close the stream cleanly
            logger.exception("Streaming failed for patient %s", patient_id)
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
        yield "data: {\"type\": \"done\"}\n\n"

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------------
# The React SPA — mounted last so every /api and agent route wins
# --------------------------------------------------------------------------------
def _mount_spa() -> None:
    dist = APP_ROOT / (os.environ.get("SPA_DIST_DIR") or "client/dist")
    if not (dist / "index.html").exists():
        logger.warning(
            "No built SPA at %s — the agent API will work but the UI will 404. "
            "Build it with: cd app/client && npm install && npm run build",
            dist,
        )
        return
    app.mount("/", StaticFiles(directory=str(dist), html=True), name="spa")
    logger.info("Serving the React SPA from %s", dist)


_mount_spa()


def main() -> None:
    agent_server.run(app_import_string="agent_server.start_server:app")
