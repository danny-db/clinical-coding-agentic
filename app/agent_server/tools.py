"""Agent tools.

Two very different integration styles, chosen deliberately:

* **Genie → managed MCP server.** ``{host}/api/2.0/mcp/genie/{space_id}`` needs no
  tool code and, critically, no personal access token. The previous version built a
  ``databricks_langchain.genie.GenieAgent`` with a ``WorkspaceClient`` reading
  ``DATABRICKS_GENIE_PAT`` from a secret scope; the app service principal's own
  credentials now cover it.

* **AI Search → a native tool.** A managed MCP server exists for vector search too
  (``{host}/api/2.0/mcp/vector-search/{catalog}/{schema}/{index}``), but it does not
  expose the ``query_type="hybrid"`` or ``reranker`` knobs, and it does not return the
  ``doc_name``/``chunk_index`` metadata the UI cites. So retrieval is a first-class
  tool here.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import mlflow
from databricks_langchain import DatabricksMCPServer, DatabricksMultiServerMCPClient
from langchain_core.tools import tool

from agent_server.config import get_settings
from agent_server.utils import get_databricks_host, get_service_principal_client

logger = logging.getLogger(__name__)

# Genie can take a while to plan and run SQL; the default MCP timeout is too tight.
GENIE_TOOL_TIMEOUT_SECONDS = 120.0

# Resolved Genie space ID. Only successful lookups are cached, so an app that started
# before the setup job created the space picks it up on a later request without a restart.
_genie_space_id: str | None = None


class GenieSpaceNotFound(RuntimeError):
    """The configured Genie space title does not match any space the app can see."""


def resolve_genie_space_id() -> str:
    """Find the Genie space ID, by explicit config or by title.

    The space cannot be a bundle resource (the Genie API validates that its source
    tables exist at creation time, and those tables are produced after deploy), so the
    app looks it up instead. That also means no redeploy is needed after setup runs.
    """
    global _genie_space_id
    settings = get_settings()

    if settings.genie_space_id:
        return settings.genie_space_id
    if _genie_space_id:
        return _genie_space_id

    title = settings.genie_space_title.strip()
    client = get_service_principal_client()

    # MUST paginate. `list_spaces()` returns one page (~20 spaces); a workspace with many
    # spaces will not include the target on page 1, which looked exactly like "the space
    # does not exist" and left the app with Genie disabled.
    checked = 0
    page_token: str | None = None
    while True:
        page = client.genie.list_spaces(page_token=page_token) if page_token else client.genie.list_spaces()
        for space in page.spaces or []:
            checked += 1
            if (space.title or "").strip() == title:
                _genie_space_id = space.space_id
                logger.info(
                    "Resolved Genie space %r to %s (after %d space(s))",
                    title, _genie_space_id, checked,
                )
                return _genie_space_id
        page_token = getattr(page, "next_page_token", None)
        if not page_token:
            break

    raise GenieSpaceNotFound(
        f"No Genie space titled {title!r} is visible to this app "
        f"({checked} space(s) checked across all pages). Either the title does not match, "
        f"or the app service principal lacks CAN_RUN on it. Run: "
        f"databricks bundle run setup_job"
    )


def _build_ai_search_client():
    """Construct an AISearchClient with credentials that work outside a notebook.

    ``AISearchClient()`` with no arguments only auto-detects credentials inside a
    Databricks notebook; in an Apps container or locally it raises
    ``InvalidInputException: Please specify either personal access token or service
    principal client ID and secret``. So pass credentials explicitly.

    The OAuth service-principal path is preferred because the client refreshes those
    itself. A minted bearer token is the fallback for local development — it would
    expire in a long-running process, which is exactly the failure mode to avoid in the
    deployed app.
    """
    from databricks.ai_search.client import AISearchClient

    config = get_service_principal_client().config
    host = (config.host or "").rstrip("/")

    client_id = os.environ.get("DATABRICKS_CLIENT_ID")
    client_secret = os.environ.get("DATABRICKS_CLIENT_SECRET")
    if client_id and client_secret:
        return AISearchClient(
            workspace_url=host,
            service_principal_client_id=client_id,
            service_principal_client_secret=client_secret,
            disable_notice=True,
        ), True

    # Mint a bearer token from whatever auth the SDK already has (CLI profile, PAT, ...).
    token = (config.authenticate() or {}).get("Authorization", "")
    token = token.removeprefix("Bearer ").strip()
    if token:
        return AISearchClient(
            workspace_url=host, personal_access_token=token, disable_notice=True
        ), False

    # Last resort: notebook auto-detection.
    return AISearchClient(disable_notice=True), False


_cached_index = None


def _get_index():
    """AI Search index handle.

    Cached only when backed by self-refreshing service-principal credentials; otherwise
    rebuilt per call so a short-lived bearer token cannot go stale mid-session.
    """
    global _cached_index
    if _cached_index is not None:
        return _cached_index

    settings = get_settings()
    client, refreshable = _build_ai_search_client()
    index = client.get_index(index_name=settings.ai_search_index)
    if refreshable:
        _cached_index = index
    return index


def _rows_to_dicts(response: dict[str, Any]) -> list[dict[str, Any]]:
    """Map AI Search's columnar response onto dicts using its own manifest.

    Positional indexing breaks silently whenever the requested column order changes,
    so the column names are read from the response manifest instead.
    """
    manifest_columns = [
        c.get("name") for c in response.get("manifest", {}).get("columns", []) or []
    ]
    rows = response.get("result", {}).get("data_array", []) or []
    out: list[dict[str, Any]] = []
    for row in rows:
        record = dict(zip(manifest_columns, row))
        # AI Search appends the relevance score as a trailing unnamed value.
        if len(row) > len(manifest_columns):
            record["score"] = row[-1]
        out.append(record)
    return out


_resolved_columns: list[str] | None = None


def _retrieval_columns() -> list[str]:
    """Columns to request, intersected with what the index actually holds.

    The corpus schema differs per environment: the table this repo builds carries
    chunk_index/doc_name, while the one already in the demo workspace carries
    parser_status/last_modified. Asking for a column the index lacks fails the whole query
    with `BadRequest: Requested columns to fetch are not present in index: …`.

    Resolution reads the index's SOURCE TABLE via Unity Catalog, which is authoritative.
    (`delta_sync_index_spec.columns_to_sync` is not: it comes back empty on an index created
    with an explicit column list, which is what made an earlier attempt fall back to the
    configured names and fail.)
    """
    global _resolved_columns
    if _resolved_columns is not None:
        return _resolved_columns

    settings = get_settings()
    preferred = list(settings.retrieval_columns)
    minimal = [settings.primary_key, settings.embed_column]

    try:
        spec = _get_index().describe().get("delta_sync_index_spec") or {}
        source_table = spec.get("source_table")
        if source_table:
            table = get_service_principal_client().tables.get(source_table)
            available = {c.name for c in table.columns or []}
            resolved = [c for c in preferred if c in available] or minimal
            for required in reversed(minimal):
                if required not in resolved:
                    resolved.insert(0, required)
            _resolved_columns = resolved
            logger.info(
                "Retrieval columns resolved from %s: %s", source_table, _resolved_columns
            )
            return _resolved_columns
    except Exception:  # noqa: BLE001 - fall back to the safe minimum
        logger.warning("Could not read the index source table schema.", exc_info=True)

    _resolved_columns = minimal
    logger.info("Falling back to minimal retrieval columns: %s", _resolved_columns)
    return _resolved_columns


@mlflow.trace(span_type="RETRIEVER")
def search_icd10(query: str, num_results: int | None = None) -> list[dict[str, Any]]:
    """Hybrid + reranked retrieval over the ICD-10 reference corpus."""
    from databricks.ai_search.reranker import DatabricksReranker

    global _resolved_columns
    settings = get_settings()
    index = _get_index()

    def run(columns: list[str]):
        return index.similarity_search(
            query_text=query,
            columns=columns,
            num_results=num_results or settings.max_retrieval_results,
            # Hybrid matters for ICD-10: a coder's phrasing is partly semantic
            # ("reaction to nuts") and partly exact terminology ("anaphylaxis", "Z88.0").
            query_type="hybrid",
            reranker=DatabricksReranker(columns_to_rerank=[settings.embed_column]),
        )

    try:
        response = run(_retrieval_columns())
    except Exception as exc:  # noqa: BLE001
        # One retry on the safe minimum. A column mismatch here would otherwise fail every
        # retrieval for the life of the process.
        if "not present in index" not in str(exc):
            raise
        minimal = [settings.primary_key, settings.embed_column]
        logger.warning("Index rejected %s; retrying with %s", _resolved_columns, minimal)
        _resolved_columns = minimal
        response = run(minimal)

    results = _rows_to_dicts(response)
    logger.info("AI Search returned %d chunk(s) for %r", len(results), query)
    return results


@tool(parse_docstring=True)
def search_icd10_reference(query: str) -> str:
    """Search the ICD-10-AM reference documentation for codes and coding guidance.

    Use this to find the ICD-10 code that matches a clinical term, and to quote the
    official description or coding rule that justifies it.

    Args:
        query: The clinical term or question to look up, for example
            "allergy status to penicillin" or "anaphylactic reaction to peanuts".
    """
    results = search_icd10(query)
    if not results:
        return "No matching ICD-10 reference text found."

    settings = get_settings()
    blocks = []
    for i, row in enumerate(results, 1):
        # doc_name only exists in corpora this repo built; fall back to the volume path's
        # basename so citations still name a real document.
        source = row.get("doc_name") or str(row.get("doc_uri") or "unknown").split("/")[-1]
        text = " ".join(str(row.get(settings.embed_column, "")).split())
        locator = f" chunk={row['chunk_index']}" if row.get("chunk_index") is not None else ""
        blocks.append(f"[{i}] source={source}{locator}\n{text}")
    return "\n\n".join(blocks)


def _mcp_result_to_text(result: Any) -> str:
    """Flatten an MCP tool result into plain text.

    MCP tools return structured content — a list of blocks like
    ``{"type": "text", "text": ..., "id": ...}``. Handing those straight back to the model
    fails on Databricks-served Claude with:

        400 messages.2.content.0.tool_result.content.0.text.id: Extra inputs are not permitted

    so collapse them to a string before they re-enter the conversation.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return result.get("text") or json.dumps(result, default=str)
    if isinstance(result, (list, tuple)):
        parts = []
        for block in result:
            if isinstance(block, dict):
                parts.append(block.get("text") or json.dumps(block, default=str))
            else:
                parts.append(str(block))
        return "\n".join(p for p in parts if p)
    return str(result)


def _as_text_tool(mcp_tool):
    """Wrap an MCP tool so it yields plain text, preserving its name and schema."""
    from langchain_core.tools import StructuredTool

    async def _acall(**kwargs) -> str:
        return _mcp_result_to_text(await mcp_tool.ainvoke(kwargs))

    return StructuredTool(
        name=mcp_tool.name,
        description=mcp_tool.description,
        args_schema=mcp_tool.args_schema,
        coroutine=_acall,
    )


async def get_genie_tools(workspace_client=None) -> list:
    """Fetch Genie tools from the managed MCP server.

    Returns an empty list on failure so the agent degrades to reference-only lookup
    rather than failing the whole request.
    """
    host = get_databricks_host()
    space_id = resolve_genie_space_id()
    server = DatabricksMCPServer(
        name="genie-hl7",
        url=f"{host}/api/2.0/mcp/genie/{space_id}",
        workspace_client=workspace_client,
        handle_tool_error=True,
        timeout=GENIE_TOOL_TIMEOUT_SECONDS,
    )
    try:
        tools = await DatabricksMultiServerMCPClient([server]).get_tools()
        logger.info("Loaded %d Genie MCP tool(s).", len(tools))
        return [_as_text_tool(t) for t in tools]
    except Exception:  # noqa: BLE001 - degrade rather than fail the request
        logger.warning(
            "Could not load Genie MCP tools for space %s. The agent will continue "
            "with ICD-10 reference search only.",
            space_id,
            exc_info=True,
        )
        return []
