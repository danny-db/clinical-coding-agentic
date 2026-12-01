"""Shared helpers: auth, Databricks host resolution, and stream-event adaptation."""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator, AsyncIterator

from databricks.sdk import WorkspaceClient
from langchain.messages import AIMessageChunk, ToolMessage
from mlflow.genai.agent_server import get_request_headers
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentStreamEvent,
    create_text_delta,
    output_to_responses_items_stream,
)

logger = logging.getLogger(__name__)

# The app service principal's client. Created once — it is thread-safe and the
# credentials are refreshed by the SDK.
_sp_client: WorkspaceClient | None = None


def get_service_principal_client() -> WorkspaceClient:
    """WorkspaceClient authenticated as the app's service principal."""
    global _sp_client
    if _sp_client is None:
        _sp_client = WorkspaceClient()
    return _sp_client


def get_user_workspace_client() -> WorkspaceClient:
    """WorkspaceClient authenticated as the calling user (on-behalf-of-user).

    Requires the app to declare the matching `user_api_scopes` and the user to have
    consented. Falls back to the service principal when no forwarded token is present
    (for example during local development or an unauthenticated health check).
    """
    token = get_request_headers().get("x-forwarded-access-token")
    if not token:
        logger.debug("No x-forwarded-access-token header; using service principal.")
        return get_service_principal_client()
    return WorkspaceClient(token=token, auth_type="pat")


def get_databricks_host() -> str:
    """Workspace URL, used to build managed MCP server URLs."""
    return get_service_principal_client().config.host.rstrip("/")


def get_session_id(request: ResponsesAgentRequest) -> str | None:
    """Conversation ID for trace grouping, from context or custom_inputs."""
    if request.context and request.context.conversation_id:
        return request.context.conversation_id
    if isinstance(request.custom_inputs, dict):
        return request.custom_inputs.get("session_id")
    return None


async def process_agent_astream_events(
    async_stream: AsyncIterator[Any],
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Adapt a LangGraph ``astream(stream_mode=["updates", "messages"])`` to
    ResponsesAgent stream events.

    ``updates`` carry completed messages (including tool calls and their results, which
    is what drives the SPA's trace rail); ``messages`` carry token deltas for the
    typing effect.
    """
    async for mode, payload in async_stream:
        if mode == "updates":
            for node_output in payload.values():
                for message in (node_output or {}).get("messages", []) or []:
                    # Tool results can be structured; the Responses schema needs a string.
                    if isinstance(message, ToolMessage) and not isinstance(message.content, str):
                        message.content = json.dumps(message.content, default=str)
                for item in output_to_responses_items_stream(
                    (node_output or {}).get("messages", []) or []
                ):
                    yield item
        elif mode == "messages":
            try:
                chunk = payload[0]
                if isinstance(chunk, AIMessageChunk) and (content := chunk.content):
                    if not isinstance(content, str):
                        content = "".join(
                            part.get("text", "")
                            for part in content
                            if isinstance(part, dict)
                        )
                    if content:
                        yield ResponsesAgentStreamEvent(
                            **create_text_delta(delta=content, item_id=chunk.id)
                        )
            except Exception:  # noqa: BLE001 - a malformed chunk must not kill the stream
                logger.exception("Failed to process a streamed message chunk.")
