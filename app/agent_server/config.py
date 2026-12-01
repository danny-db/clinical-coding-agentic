"""Runtime configuration, resolved entirely from the environment.

Every value is injected by the bundle (``resources/app.yml``) in a deployed app, or
by ``.env`` for local development. Nothing here has a workspace-specific default —
the previous version of this demo hardcoded the catalog, schema, Genie space ID and
model endpoint across five files, which is why it could not be redeployed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache


class ConfigError(RuntimeError):
    """Raised when required configuration is missing, with actionable guidance."""


def _require(name: str, hint: str) -> str:
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise ConfigError(f"{name} is not set. {hint}")
    return value


def _optional(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


@dataclass(frozen=True)
class Settings:
    """Resolved application settings."""

    catalog: str
    schema: str
    ai_search_index: str
    genie_space_title: str
    llm_endpoint: str
    spa_dist_dir: str
    experiment_id: str = ""
    # Set only for local development, or to pin a specific space. When empty the space
    # is resolved by title at runtime — see tools.resolve_genie_space_id.
    genie_space_id: str = ""
    # Raised from 8: the codes a coder needs are present but not redundant — Z88 appears
    # in 1 of 2,817 chunks — so a small k missed it entirely on a direct penicillin query.
    max_retrieval_results: int = 12
    embed_column: str = "content_chunked"
    primary_key: str = "chunk_id"
    retrieval_columns: tuple[str, ...] = field(
        default=("chunk_id", "content_chunked", "chunk_index", "doc_uri", "doc_name")
    )

    @property
    def gold_al1_table(self) -> str:
        return f"{self.catalog}.{self.schema}.gold_al1"

    @property
    def gold_pid_table(self) -> str:
        return f"{self.catalog}.{self.schema}.gold_pid"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache settings, failing fast with a useful message."""
    return Settings(
        catalog=_require("CLINICAL_CATALOG", "Set it to the UC catalog holding the demo."),
        schema=_require("CLINICAL_SCHEMA", "Set it to the UC schema holding the demo."),
        ai_search_index=_require(
            "AI_SEARCH_INDEX",
            "Set it to the 3-part UC name of the AI Search index, e.g. "
            "my_catalog.clinical_coding.icd10_docs_chunked_index. "
            "Run notebooks/03_ai_search_index.py to create it.",
        ),
        genie_space_title=_require(
            "GENIE_SPACE_TITLE",
            "Set it to the title of the Genie space over the HL7 gold tables. The setup "
            "job creates that space (notebooks/04_genie_space.py) and the app resolves "
            "its ID by title at runtime.",
        ),
        genie_space_id=_optional("GENIE_SPACE_ID"),
        llm_endpoint=_optional("LLM_ENDPOINT", "databricks-claude-sonnet-4-5"),
        spa_dist_dir=_optional("SPA_DIST_DIR", "client/dist"),
        experiment_id=_optional("MLFLOW_EXPERIMENT_ID"),
    )
