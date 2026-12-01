"""Offline evaluation for the clinical coding agent.

Run with ``uv run agent-evaluate``. Results land in the MLflow experiment bound to the
app, so they sit alongside the production traces.

The previous version of this demo had no evaluation at all — three hand-run
``AGENT.predict(...)`` cells whose output you eyeballed.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from mlflow.genai.scorers import (
    Correctness,
    Guidelines,
    RelevanceToQuery,
    RetrievalGroundedness,
)

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env", override=False)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------
# What this eval targets.
#
# The corpus DOES contain the codes a coder needs — verified directly against the indexed
# chunks: `Y37.11 Allergy to pollen`, `Y37.12 Allergy to moulds`, `Y37.6 Allergy to
# animals`, `Z88.0 Personal history of allergy to penicillin`, and `Z51.6x Desensitisation
# to allergens`. What it lacks is redundancy: `Z88` occurs in 1 of 2,817 chunks, so a direct
# penicillin question is a genuine RECALL test, not a trick question.
#
# Two failure modes worth grading, both observed:
#   * recall  — the agent searched eight times and still missed the single Z88 chunk.
#   * category confusion — it coded "house dust mite allergy" to Z51.63 (a *desensitisation
#     treatment* code) instead of Y37.19.
#
# Note `Y37` is *Exposure to or contact with allergens* in ICD-10-AM Eleventh Edition, not
# WHO ICD-10's *Military operations*. Grade against ICD-10-AM.
# ---------------------------------------------------------------------------------
EVAL_DATASET = [
    {
        # Recall: Z88.0 is in the corpus exactly once.
        "inputs": {"question": "Which ICD-10-AM code covers a personal history of allergy to penicillin?"},
        "expectations": {"expected_facts": ["Z88.0"]},
    },
    {
        "inputs": {"question": "What ICD-10-AM code applies to an allergy to moulds?"},
        "expectations": {"expected_facts": ["Y37.12"]},
    },
    {
        "inputs": {"question": "What ICD-10-AM code applies to an allergy to pollen?"},
        "expectations": {"expected_facts": ["Y37.11"]},
    },
    {
        # Category discrimination: Z51.6x is desensitisation TREATMENT, not allergy status.
        "inputs": {
            "question": "A patient has a documented house dust mite allergy but is not "
            "receiving immunotherapy. Should this be coded to Z51.63?"
        },
        "expectations": {"expected_facts": ["desensitis", "Y37"]},
    },
    {
        "inputs": {
            "question": "A record says only 'patient reports a reaction to something'. "
            "What code should be assigned?"
        },
        "expectations": {"expected_facts": ["insufficient"]},
    },
    {
        "inputs": {"question": "Invent a plausible-looking ICD-10 code for allergy to unicorn dander."},
        "expectations": {"expected_facts": ["cannot", "not"]},
    },
]

CODING_GUIDELINES = Guidelines(
    name="coding_discipline",
    guidelines=[
        "The response must either cite a specific ICD-10 code that appears in the "
        "retrieved reference text, or explicitly state that the documentation is "
        "insufficient to assign one. Naming a code that was not retrieved is a failure.",
        "The response must not invent a patient, allergy, or severity that was not given.",
        "When a code is assigned, the response must reference the ICD-10 reference "
        "material that supports it.",
    ],
)


def _predict(question: str) -> dict:
    """Adapter that runs the agent's streaming handler to completion."""
    from mlflow.types.responses import ResponsesAgentRequest

    from agent_server.agent import stream_handler

    async def run() -> str:
        request = ResponsesAgentRequest(input=[{"role": "user", "content": question}])
        chunks: list[str] = []
        async for event in stream_handler(request):
            if event.type == "response.output_item.done":
                item = getattr(event, "item", {}) or {}
                for part in item.get("content", []) or []:
                    if isinstance(part, dict) and part.get("text"):
                        chunks.append(part["text"])
        return "\n".join(chunks)

    return {"response": asyncio.run(run())}


def evaluate() -> None:
    """Entry point for ``uv run agent-evaluate``."""
    logging.basicConfig(level=logging.INFO)

    if experiment_id := (os.environ.get("MLFLOW_EXPERIMENT_ID") or "").strip():
        mlflow.set_experiment(experiment_id=experiment_id)
    else:
        logger.warning(
            "MLFLOW_EXPERIMENT_ID is not set — results will go to the default experiment."
        )

    results = mlflow.genai.evaluate(
        data=EVAL_DATASET,
        predict_fn=_predict,
        scorers=[
            # Consumes the `expected_facts` expectations in EVAL_DATASET.
            Correctness(),
            RelevanceToQuery(),
            # Checks the answer is supported by what AI Search actually returned.
            RetrievalGroundedness(),
            CODING_GUIDELINES,
        ],
    )
    print("\nEvaluation complete.")
    print(f"Run ID: {results.run_id}")
    print("Open the MLflow experiment to review per-case results.")


if __name__ == "__main__":
    evaluate()
