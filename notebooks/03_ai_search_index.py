# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Build the AI Search index
# MAGIC
# MAGIC ## Vector Search is now AI Search
# MAGIC This is a rename **plus** real API changes:
# MAGIC
# MAGIC | | Before | Now |
# MAGIC |---|---|---|
# MAGIC | Package | `databricks-vectorsearch` (0.75) | `databricks-ai-search` (0.78+) |
# MAGIC | Client | `databricks.vector_search.client.VectorSearchClient` | `databricks.ai_search.client.AISearchClient` |
# MAGIC | Reranking | not available | `databricks.ai_search.reranker.DatabricksReranker` |
# MAGIC | Query modes | vector similarity | `query_type="hybrid"` (keyword + semantic) |
# MAGIC | Async | not available | `client.get_async_index(...)` |
# MAGIC
# MAGIC `VectorSearchClient` is preserved as a **true alias** —
# MAGIC `VectorSearchClient is AISearchClient` evaluates `True` — so existing code keeps
# MAGIC working. The same holds for `AISearchIndex`/`VectorSearchIndex` and
# MAGIC `AISearchException`/`VectorSearchException`. The CLI keeps its
# MAGIC `vector-search-*` command names but now reports "AI Search endpoint" in errors.
# MAGIC
# MAGIC The **endpoint** is created declaratively by the bundle
# MAGIC (`resources/ai_search.yml`). The **index** is created here because a delta-sync
# MAGIC index needs its source table to exist first, and that table is written by
# MAGIC notebook 02 in this same job run.

# COMMAND ----------

# MAGIC %pip install -q -U "databricks-ai-search>=0.78"
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "danny_catalog", "1. Catalog")
dbutils.widgets.text("schema", "clinical_coding", "2. Schema")
dbutils.widgets.text("ai_search_endpoint", "clinical-coding-ai-search", "3. AI Search endpoint")
dbutils.widgets.text("ai_search_index", "icd10_docs_chunked_index", "4. Index name")
dbutils.widgets.text("embedding_endpoint", "databricks-gte-large-en", "5. Embedding endpoint")

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
ENDPOINT = dbutils.widgets.get("ai_search_endpoint").strip()
EMBEDDING_ENDPOINT = dbutils.widgets.get("embedding_endpoint").strip()

SOURCE_TABLE = f"{CATALOG}.{SCHEMA}.icd10_docs_chunked"
INDEX_NAME = f"{CATALOG}.{SCHEMA}.{dbutils.widgets.get('ai_search_index').strip()}"
PRIMARY_KEY = "chunk_id"
EMBED_COLUMN = "content_chunked"

print(f"endpoint : {ENDPOINT}")
print(f"source   : {SOURCE_TABLE}")
print(f"index    : {INDEX_NAME}")

# COMMAND ----------

from databricks.ai_search.client import AISearchClient, VectorSearchClient

# Proof of the backward-compatibility contract, not decoration: any existing
# notebook that imports VectorSearchClient keeps working unchanged.
assert VectorSearchClient is AISearchClient
print("✓ VectorSearchClient is AISearchClient (backward-compatible alias)")

client = AISearchClient(disable_notice=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ensure the endpoint is online
# MAGIC Normally already created by `databricks bundle deploy`. Created here if absent
# MAGIC so the notebook also works standalone — which is also what recovers the demo after
# MAGIC the janitor reaps the endpoint (endpoints cannot be tagged, so that recurs).

# COMMAND ----------

if client.endpoint_exists(ENDPOINT):
    print(f"✓ endpoint `{ENDPOINT}` exists")
    client.wait_for_endpoint(ENDPOINT, verbose=True)
else:
    print(f"creating endpoint `{ENDPOINT}` (this takes a few minutes)…")
    client.create_endpoint_and_wait(name=ENDPOINT, endpoint_type="STANDARD", verbose=True)
print(f"✓ endpoint `{ENDPOINT}` is online")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create or sync the delta-sync index

# COMMAND ----------

source_count = spark.table(SOURCE_TABLE).count()
assert source_count > 0, f"{SOURCE_TABLE} is empty — run notebook 02 first"
print(f"{source_count:,} chunks to index")

# Sync only columns the source table actually has. The corpus differs between environments:
# the table this repo builds carries chunk_index/doc_name, while the one already in
# e2-demo-west carries parser_status/last_modified instead. Naming an absent column fails
# index creation, so intersect with the real schema.
available = {f.name for f in spark.table(SOURCE_TABLE).schema.fields}
missing_required = {PRIMARY_KEY, EMBED_COLUMN} - available
assert not missing_required, f"{SOURCE_TABLE} is missing required column(s): {missing_required}"

PREFERRED = [PRIMARY_KEY, EMBED_COLUMN, "chunk_index", "doc_uri", "doc_name", "parser_status"]
SYNC_COLUMNS = [c for c in PREFERRED if c in available]
print(f"columns to sync: {SYNC_COLUMNS}")
print(f"  (skipped, not in this table: {[c for c in PREFERRED if c not in available] or 'none'})")

# An index occupies a Unity Catalog name, and that name must be free before creation.
# Two independent facts matter, and they can disagree:
#   * whether UC still holds the entity  -> decides whether CREATE will be rejected
#   * which endpoint AI Search thinks serves it -> decides whether a sync is enough
# This demo was found in exactly the awkward state where UC still held
# `icd10_docs_chunked_index` but its endpoint had been deleted, so the AI Search API could
# not describe it at all. Detect via UC, then reconcile.
import time


def exists_in_uc() -> bool:
    """Whether Unity Catalog still holds the index entity."""
    rows = spark.sql(
        f"SHOW TABLES IN {CATALOG}.{SCHEMA} LIKE '{INDEX_NAME.split('.')[-1]}'"
    ).collect()
    return len(rows) > 0


def serving_endpoint() -> str | None:
    """Endpoint AI Search reports for the index, or None if it cannot describe it."""
    try:
        return client.get_index(index_name=INDEX_NAME).describe().get("endpoint_name")
    except Exception:  # noqa: BLE001 - an orphaned index cannot be described
        return None


def drop_index() -> None:
    """Remove the index, falling back to a UC drop when the API cannot reach it."""
    try:
        client.delete_index(index_name=INDEX_NAME)
        print("  deleted via the AI Search API")
    except Exception as exc:  # noqa: BLE001
        print(f"  AI Search delete failed ({type(exc).__name__}); dropping the UC entity")
        spark.sql(f"DROP TABLE IF EXISTS {INDEX_NAME}")
    for _ in range(40):
        if not exists_in_uc():
            return
        print("  waiting for the name to be released…")
        time.sleep(15)
    raise SystemExit(
        f"`{INDEX_NAME}` still exists after 10 minutes. Remove it by hand, then re-run: "
        f"databricks vector-search-indexes delete-index {INDEX_NAME}"
    )


in_uc = exists_in_uc()
current_endpoint = serving_endpoint() if in_uc else None

if in_uc and current_endpoint == ENDPOINT:
    print(f"index `{INDEX_NAME}` already on `{ENDPOINT}` — triggering a sync")
    index = client.get_index(endpoint_name=ENDPOINT, index_name=INDEX_NAME)
    index.sync()
elif in_uc:
    where = f"`{current_endpoint}`" if current_endpoint else "an endpoint that no longer exists"
    print(
        f"! `{INDEX_NAME}` exists in Unity Catalog but is served by {where}, not "
        f"`{ENDPOINT}`. Recreating it — an index cannot be moved between endpoints, and "
        f"the embeddings are rebuilt from {SOURCE_TABLE} anyway."
    )
    drop_index()
    in_uc = False

if not in_uc:

    print(f"creating index `{INDEX_NAME}`…")
    index = client.create_delta_sync_index_and_wait(
        endpoint_name=ENDPOINT,
        index_name=INDEX_NAME,
        source_table_name=SOURCE_TABLE,
        pipeline_type="TRIGGERED",
        primary_key=PRIMARY_KEY,
        embedding_source_column=EMBED_COLUMN,
        embedding_model_endpoint_name=EMBEDDING_ENDPOINT,
        # `model_endpoint_name_for_query` (new in AI Search) can point queries at a
        # low-latency embedding endpoint. Left unset: databricks-gte-large-en serves
        # both indexing and querying, and naming a non-existent endpoint fails hard.
        columns_to_sync=SYNC_COLUMNS,
        verbose=True,
    )
print(f"✓ index `{INDEX_NAME}` ready")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify with a hybrid + reranked query
# MAGIC This is exactly the retrieval path the agent's `search_icd10_reference` tool
# MAGIC uses, so a sensible result here means the agent will retrieve sensibly too.

# COMMAND ----------

from databricks.ai_search.reranker import DatabricksReranker

results = index.similarity_search(
    query_text="allergy to penicillin",
    columns=SYNC_COLUMNS,
    num_results=5,
    query_type="hybrid",
    reranker=DatabricksReranker(columns_to_rerank=[EMBED_COLUMN]),
)

rows = results.get("result", {}).get("data_array", []) or []
manifest = [c.get("name") for c in results.get("manifest", {}).get("columns", []) or []]
print(f"{len(rows)} result(s) for 'allergy to penicillin':\n")
for row in rows:
    record = dict(zip(manifest, row))
    snippet = " ".join(str(record.get(EMBED_COLUMN, "")).split())[:170]
    source = record.get("doc_name") or record.get("doc_uri") or "?"
    print(f"  [{str(source).split('/')[-1]}] score={row[-1]:.4f}")
    print(f"    {snippet}…\n")

assert rows, "Hybrid search returned nothing — check that the index finished syncing"
print("✓ hybrid search with reranking is working")

# COMMAND ----------

dbutils.notebook.exit(f"index={INDEX_NAME};chunks={source_count};results={len(rows)}")
