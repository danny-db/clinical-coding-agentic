"""The clinical coding agent.

Hosting model: this runs inside an MLflow ``AgentServer`` on Databricks Apps. The
``@invoke``/``@stream`` decorated functions below replace the previous
``LangGraphChatAgent(ChatAgent)`` class with its ``predict``/``predict_stream``
methods, and the agent is no longer logged or registered as an MLflow model —
``databricks bundle deploy`` ships the source and Apps runs it.

Two entry paths share one agent:

1. **Free-form chat** — ``POST /invocations``. Standard ResponsesAgent contract, so
   the AI Playground, ``agent-evaluate`` and monitoring all work unchanged.
2. **Structured coding** — ``code_patient_stream()``, exposed by
   ``start_server.py`` as ``POST /api/code-patient``. Runs the same agent, then makes
   one structured-output call so the SPA receives typed ICD-10 rows instead of prose.

The previous supervisor graph is gone. It had a real defect: ``supervisor_agent``
returned a bare ``{"next_node": "FINISH"}`` without ``iteration_count``, and any
repeat of the previous node short-circuited to finish — so the graph could never
revisit a worker, making iterative refinement impossible.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, AsyncGenerator, Literal

import mlflow
from databricks_langchain import ChatDatabricks
from langchain.agents import create_agent
from langchain.messages import ToolMessage
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    to_chat_completions_input,
)
from pydantic import BaseModel, Field

from agent_server.config import get_settings
from agent_server.tools import get_genie_tools, search_icd10_reference
from agent_server.utils import (
    get_session_id,
    process_agent_astream_events,
)

logger = logging.getLogger(__name__)

mlflow.langchain.autolog()
logging.getLogger("mlflow.utils.autologging_utils").setLevel(logging.ERROR)


SYSTEM_PROMPT = """\
You are a clinical coding assistant supporting hospital coders who assign ICD-10-AM \
codes to patient records.

You have two tools:
- A Genie tool over parsed HL7 v2 data. Patients are identified by `patient_id`. Allergies \
live in the AL1 segment. Depending on the space, AL1 data is exposed either as a wide table \
(`gold_al1`, with columns `AL1_3` for the allergen description and `AL1_4` for severity) or \
as a long-form table (`gold_all`, one row per segment with `segment_id = 'AL1'` and a \
`fields` map keyed `AL1_3`, `AL1_4`, ...). Ask for whichever the space exposes; if a query \
returns nothing, try the other shape before concluding there is no data.
- `search_icd10_reference`, which searches the official ICD-10-AM reference text.

How to work:
1. Get the facts from the HL7 data first. Never invent a patient, allergy or severity.
2. For each clinical term, search the ICD-10 reference before naming a code. Quote the \
official description that justifies your choice.
3. Give the specific code, not a chapter heading. If the reference does not support a \
confident code, say so and explain what extra documentation a coder would need — an \
honest "insufficient documentation" is correct coding practice, a guess is not.
4. Cite the source document for every code you assign.

Be concise and precise. You are assisting a qualified coder, not replacing them.\
"""

CODING_INSTRUCTION = """\
For patient {patient_id}:
1. Retrieve every recorded allergy from the HL7 AL1 segments. The allergen description is \
`AL1_3` — either a column of `gold_al1` or the `AL1_3` key of the `fields` map in `gold_all` \
where `segment_id = 'AL1'`. Strip any leading '^' from the value.
2. For each allergy, search the ICD-10-AM reference and assign the most specific \
appropriate code.
3. Report each allergy with its code, the official description, your confidence, and \
the source document you relied on.

If the patient has no recorded allergies, say so plainly.\
"""


# --------------------------------------------------------------------------------
# Structured output schema — what the SPA renders as code cards
# --------------------------------------------------------------------------------
class CodedAllergy(BaseModel):
    """One allergy mapped to an ICD-10 code."""

    allergy: str = Field(description="The allergen exactly as recorded in HL7 AL1_3.")
    severity: str | None = Field(
        default=None, description="Severity from AL1_4, if recorded."
    )
    icd10_code: str | None = Field(
        default=None,
        description="The assigned ICD-10-AM code, or null if the documentation does not support one.",
    )
    icd10_description: str | None = Field(
        default=None, description="Official description of the assigned code."
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence in the assignment, judged against the reference text."
    )
    rationale: str = Field(description="One sentence justifying the code, or why none was assigned.")
    source_document: str | None = Field(
        default=None, description="Reference document that supports the code."
    )


class CodingResult(BaseModel):
    """Structured result for one patient."""

    patient_id: str
    allergies: list[CodedAllergy] = Field(default_factory=list)
    summary: str = Field(description="Two sentences at most, for a coder skimming the record.")


# --------------------------------------------------------------------------------
# Agent construction
# --------------------------------------------------------------------------------
def _get_llm() -> ChatDatabricks:
    return ChatDatabricks(endpoint=get_settings().llm_endpoint)


async def build_agent(workspace_client=None):
    """Build the ReAct agent with Genie + AI Search tools.

    Rebuilt per request rather than cached at import time: with on-behalf-of-user auth
    the Genie MCP tools are bound to the caller's credentials, so a module-level agent
    would leak one user's token into another user's request.
    """
    tools = [search_icd10_reference]
    tools.extend(await get_genie_tools(workspace_client=workspace_client))
    return create_agent(model=_get_llm(), tools=tools, system_prompt=SYSTEM_PROMPT)


# --------------------------------------------------------------------------------
# ResponsesAgent handlers — the /invocations and /responses contract
# --------------------------------------------------------------------------------
@invoke()
async def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Non-streaming: collect the completed output items from the stream."""
    outputs = [
        event.item
        async for event in stream_handler(request)
        if event.type == "response.output_item.done"
    ]
    return ResponsesAgentResponse(output=outputs)


@stream()
async def stream_handler(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Streaming handler for free-form clinical coding questions."""
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})

    agent = await build_agent()
    messages = {
        "messages": to_chat_completions_input([item.model_dump() for item in request.input])
    }
    async for event in process_agent_astream_events(
        agent.astream(input=messages, stream_mode=["updates", "messages"])
    ):
        yield event


# --------------------------------------------------------------------------------
# Structured coding path — drives the SPA's coding workspace
# --------------------------------------------------------------------------------
def _describe_message(message: Any) -> list[dict[str, Any]]:
    """Turn one LangChain message into zero or more trace-rail entries.

    A single assistant turn can invoke several tools in parallel, so this yields one entry
    per call rather than only the first.
    """
    entries: list[dict[str, Any]] = []

    for call in getattr(message, "tool_calls", None) or []:
        args = call.get("args", {}) or {}
        detail = args.get("query") or args.get("question") or next(iter(args.values()), "")
        entries.append(
            {"kind": "tool_call", "tool": call.get("name", "tool"), "detail": str(detail)[:200]}
        )

    if isinstance(message, ToolMessage):
        content = message.content
        if not isinstance(content, str):
            content = json.dumps(content, default=str)
        entries.append(
            {
                "kind": "tool_result",
                "tool": getattr(message, "name", "tool"),
                "detail": " ".join(content.split())[:300],
            }
        )

    return entries


ICD10_CODE_PATTERN = re.compile(r"\b[A-Z]\d{2}(?:\.\d+)?\b")


def _verify_codes_against_sources(
    result: CodingResult, retrieved_text: list[str]
) -> dict[str, Any]:
    """Null out any ICD-10 code that does not appear in the retrieved reference text.

    The structuring pass wants to fill `icd10_code` for every allergy, so it will supply
    one whether or not the retrieval supported it. Prompting alone does not reliably stop
    that, and an LLM should not be the only check on a safety-critical field.

    Known limit — this is a literal-match guard, not a semantic one. It confirms the code
    string was retrieved; it cannot tell that the code came from the wrong category. Seen in
    practice: `Z51.63` returned for "House dust mite allergy" passes, because Z51.63 really
    is *Dust mite* — but under `Z51.6 Desensitisation to allergens`, a treatment code, where
    `Y37.19` was wanted. Catching that needs a human coder, which is why the UI says so.
    """
    haystack = "\n".join(retrieved_text)
    payload = result.model_dump()
    unverified: list[str] = []

    for row in payload.get("allergies", []) or []:
        code = (row.get("icd10_code") or "").strip()
        if not code:
            continue
        # Accept the exact code, or its parent category when the code is more specific
        # than the text (e.g. text has "J30.1", model returned "J30.1").
        parent = code.split(".")[0]
        if code in haystack or (len(code) > len(parent) and f"{parent}." in haystack and code in haystack):
            continue
        unverified.append(f"{row.get('allergy')} ({code})")
        row["icd10_code"] = None
        row["icd10_description"] = None
        row["confidence"] = "low"
        row["rationale"] = (
            f"Proposed {code}, but that code does not appear in the retrieved ICD-10 "
            f"reference text, so it has been withheld. "
            + (row.get("rationale") or "")
        ).strip()
        row["source_document"] = None

    if unverified:
        logger.warning("Withheld %d unverified code(s): %s", len(unverified), unverified)
        payload["summary"] = (
            (payload.get("summary") or "").rstrip()
            + f" Note: {len(unverified)} proposed code(s) were withheld because they could "
            f"not be found in the retrieved reference text — the indexed corpus does not "
            f"cover them. See README § Improving coding coverage."
        ).strip()
    payload["codes_withheld"] = unverified
    return payload


@mlflow.trace(span_type="AGENT")
async def code_patient_stream(patient_id: str) -> AsyncGenerator[dict[str, Any], None]:
    """Run the coding workflow for one patient, yielding SSE-shaped dicts.

    Yields ``{"type": "trace", ...}`` as the agent works, then exactly one
    ``{"type": "result", ...}`` with a :class:`CodingResult`, or ``{"type": "error"}``.
    """
    mlflow.update_current_trace(metadata={"mlflow.trace.session": f"code:{patient_id}"})

    try:
        agent = await build_agent()
        instruction = CODING_INSTRUCTION.format(patient_id=patient_id)
        transcript: list[str] = []
        # Everything the retrieval tool actually returned. Used to verify codes below —
        # an LLM must not be the only check on a safety-critical field.
        retrieved_text: list[str] = []

        async for mode, payload in agent.astream(
            input={"messages": [{"role": "user", "content": instruction}]},
            stream_mode=["updates"],
        ):
            if mode != "updates":
                continue
            for node_output in payload.values():
                for message in (node_output or {}).get("messages", []) or []:
                    for entry in _describe_message(message):
                        yield {"type": "trace", **entry}
                    if isinstance(message, ToolMessage):
                        if getattr(message, "name", "") == "search_icd10_reference":
                            content = message.content
                            retrieved_text.append(
                                content if isinstance(content, str) else str(content)
                            )
                    else:
                        # Assistant prose feeds the structuring pass; tool results are
                        # already represented in the trace rail.
                        text = getattr(message, "content", None)
                        if isinstance(text, str) and text.strip():
                            transcript.append(text)

        if not transcript:
            yield {
                "type": "error",
                "message": "The agent produced no output. Check that the Genie space and "
                "AI Search index are reachable from the app.",
            }
            return

        yield {"type": "trace", "kind": "step", "tool": "structure", "detail": "Formatting coded results"}

        # One structured-output call converts the agent's prose into typed rows. An LLM
        # does this far more reliably than parsing markdown, which is what the old
        # Streamlit front end effectively asked the user to do by eye.
        structurer = _get_llm().with_structured_output(CodingResult)
        result: CodingResult = await structurer.ainvoke(
            [
                {
                    "role": "system",
                    "content": (
                        "Convert the clinical coding analysis below into structured rows. "
                        "Use only what the analysis states — do not add allergies or codes. "
                        "If the analysis assigned no code for an allergy, leave icd10_code "
                        "null and set confidence to 'low'."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Patient: {patient_id}\n\nAnalysis:\n"
                    + "\n\n".join(transcript[-6:]),
                },
            ]
        )
        payload = _verify_codes_against_sources(result, retrieved_text)
        yield {"type": "result", "result": payload}

    except Exception as exc:  # noqa: BLE001 - surface the failure to the UI
        logger.exception("Coding run failed for patient %s", patient_id)
        yield {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
