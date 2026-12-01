# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Build the ICD-10 retrieval corpus
# MAGIC
# MAGIC PDFs → markdown → token-aware chunks → two Delta tables:
# MAGIC
# MAGIC | Table | Contents |
# MAGIC |---|---|
# MAGIC | `icd10_docs` | one row per source PDF, parsed to markdown |
# MAGIC | `icd10_docs_chunked` | one row per chunk, with Change Data Feed on — the AI Search index source |
# MAGIC
# MAGIC ### What changed from the previous version
# MAGIC * **Chunk IDs no longer collide.** It used `md5(content_chunked)`, so identical
# MAGIC   text in two PDFs produced one ID — a broken primary key for the index.
# MAGIC   Now `md5(doc_uri | chunk_index | content)`.
# MAGIC * **Change Data Feed is set at CREATE**, not by a later `ALTER TABLE` that
# MAGIC   could silently fail and leave delta-sync doing full re-embeds.
# MAGIC * **Parsing and chunking run on the driver.** The corpus is a handful of PDFs;
# MAGIC   the old code shipped a Hugging Face tokenizer to 50 Spark partitions and
# MAGIC   reloaded it per partition.
# MAGIC * **~15 cells of YAML/`SerializableConfig` machinery removed** — its
# MAGIC   `__main__.<Class>` class paths made the emitted config unusable anywhere else.

# COMMAND ----------

# MAGIC %pip install -q -U "pymupdf4llm==1.28.2" "langchain-text-splitters>=1.0.0" "tiktoken>=0.9.0"
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "danny_catalog", "1. Catalog")
dbutils.widgets.text("schema", "clinical_coding", "2. Schema")
dbutils.widgets.text("icd10_volume", "icd10", "3. ICD-10 PDF volume")
dbutils.widgets.text("embedding_endpoint", "databricks-gte-large-en", "4. Embedding endpoint")
dbutils.widgets.text("chunk_size_tokens", "1024", "5. Chunk size (tokens)")
dbutils.widgets.text("chunk_overlap_tokens", "256", "6. Chunk overlap (tokens)")
dbutils.widgets.dropdown("force_rebuild", "false", ["false", "true"], "7. Rebuild even if chunks exist")

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
ICD10_VOLUME = dbutils.widgets.get("icd10_volume").strip()
EMBEDDING_ENDPOINT = dbutils.widgets.get("embedding_endpoint").strip()
CHUNK_SIZE = int(dbutils.widgets.get("chunk_size_tokens"))
CHUNK_OVERLAP = int(dbutils.widgets.get("chunk_overlap_tokens"))
FORCE_REBUILD = dbutils.widgets.get("force_rebuild") == "true"

VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{ICD10_VOLUME}"
DOCS_TABLE = f"{CATALOG}.{SCHEMA}.icd10_docs"
CHUNKS_TABLE = f"{CATALOG}.{SCHEMA}.icd10_docs_chunked"

print(f"source : {VOLUME_PATH}")
print(f"docs   : {DOCS_TABLE}")
print(f"chunks : {CHUNKS_TABLE}   ({CHUNK_SIZE} tokens / {CHUNK_OVERLAP} overlap)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reuse an existing corpus if one is already there
# MAGIC `e2-demo-west` already holds a populated `icd10_docs_chunked` (3,246 chunks, Change
# MAGIC Data Feed on) built by the original demo. Re-parsing 16 MB of PDFs to recreate an
# MAGIC equivalent table would cost ~20 minutes and drop a table the live demo reads, so by
# MAGIC default this notebook stands down when a usable corpus exists.
# MAGIC
# MAGIC Set **force_rebuild = true** to rebuild anyway (needed if you add or replace PDFs).

# COMMAND ----------

def existing_chunk_count() -> int:
    try:
        return spark.table(CHUNKS_TABLE).count()
    except Exception:  # noqa: BLE001 - table absent
        return 0


existing_chunks = existing_chunk_count()
if existing_chunks > 0 and not FORCE_REBUILD:
    cdf = [
        r["value"]
        for r in spark.sql(f"SHOW TBLPROPERTIES {CHUNKS_TABLE}").collect()
        if r["key"] == "delta.enableChangeDataFeed"
    ]
    print(
        f"✓ {CHUNKS_TABLE} already has {existing_chunks:,} chunks "
        f"(Change Data Feed = {cdf[0] if cdf else 'NOT SET'}) — reusing it."
    )
    if not cdf or cdf[0] != "true":
        print("  enabling Change Data Feed, which AI Search delta-sync requires…")
        spark.sql(
            f"ALTER TABLE {CHUNKS_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)"
        )
    dbutils.notebook.exit(f"reused={existing_chunks}")

print(
    f"{CHUNKS_TABLE} has {existing_chunks} chunk(s)"
    + (" and force_rebuild is set" if FORCE_REBUILD else "")
    + " — building the corpus."
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Parse PDFs to markdown
# MAGIC `pymupdf4llm` preserves headings and table structure, which matters because
# MAGIC ICD-10 codes and their descriptions live in tables.
# MAGIC
# MAGIC > **Expect ~10–20 minutes.** The corpus is ~16 MB and the ICD-10-AM Chronicle alone
# MAGIC > is 13.6 MB, parsed one document at a time on the driver. That is deliberate: the
# MAGIC > previous version shipped a Hugging Face tokenizer to 50 Spark partitions to
# MAGIC > process six files, which was far more machinery than the work warrants. This is a
# MAGIC > one-off setup step — re-runs of the setup job skip it only if you clear the
# MAGIC > tables, so budget the time on a first deploy.

# COMMAND ----------

import glob
import os
from datetime import datetime, timezone

import pymupdf4llm

pdf_paths = sorted(glob.glob(os.path.join(VOLUME_PATH, "*.pdf")))
if not pdf_paths:
    raise SystemExit(f"No PDFs found in {VOLUME_PATH}. Run notebook 01 first.")

parsed_docs = []
for path in pdf_paths:
    try:
        markdown = pymupdf4llm.to_markdown(path, show_progress=False)
        status = "SUCCESS"
    except Exception as exc:  # noqa: BLE001 - record the failure rather than aborting the batch
        markdown, status = "", f"ERROR: {type(exc).__name__}: {exc}"
    parsed_docs.append(
        {
            "doc_uri": path,
            "doc_name": os.path.basename(path),
            "content": markdown,
            "parser_status": status,
            "char_count": len(markdown),
            "parsed_at": datetime.now(timezone.utc),
        }
    )
    print(f"  {'✓' if status == 'SUCCESS' else '✗'} {os.path.basename(path)}  {len(markdown):>9,} chars")

failed = [d for d in parsed_docs if d["parser_status"] != "SUCCESS"]
if failed:
    print(f"\n⚠ {len(failed)} document(s) failed to parse:")
    for d in failed:
        print(f"    {d['doc_name']}: {d['parser_status']}")
if not any(d["parser_status"] == "SUCCESS" for d in parsed_docs):
    raise SystemExit("Every PDF failed to parse — cannot build a corpus.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Chunk
# MAGIC Token-aware recursive splitting. `tiktoken` is used purely to *measure* chunk
# MAGIC length — `databricks-gte-large-en` accepts 8192 tokens, so a 1024-token target
# MAGIC leaves ample headroom for the small difference between tokenizers.

# COMMAND ----------

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)

chunk_rows = []
for doc in parsed_docs:
    if doc["parser_status"] != "SUCCESS":
        continue
    for idx, chunk in enumerate(splitter.split_text(doc["content"])):
        chunk = chunk.strip()
        if not chunk:
            continue
        # Unique per (document, position, content). The previous md5(content) alone
        # collided across documents and violated the index primary-key contract.
        chunk_id = hashlib.md5(
            f"{doc['doc_uri']}|{idx}|{chunk}".encode("utf-8")
        ).hexdigest()
        chunk_rows.append(
            {
                "chunk_id": chunk_id,
                "content_chunked": chunk,
                "chunk_index": idx,
                "doc_uri": doc["doc_uri"],
                "doc_name": doc["doc_name"],
                "parsed_at": doc["parsed_at"],
            }
        )

distinct_ids = len({r["chunk_id"] for r in chunk_rows})
print(f"{len(chunk_rows):,} chunks from {len(parsed_docs)} document(s)")
print(f"{distinct_ids:,} distinct chunk_id(s)")
assert distinct_ids == len(chunk_rows), "chunk_id must be unique — it is the index primary key"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write the Delta tables
# MAGIC Change Data Feed is enabled in the `CREATE TABLE`, so AI Search delta-sync can
# MAGIC do incremental embedding from the first sync onward.

# COMMAND ----------

from pyspark.sql.types import (
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

docs_schema = StructType(
    [
        StructField("doc_uri", StringType(), False),
        StructField("doc_name", StringType(), False),
        StructField("content", StringType(), True),
        StructField("parser_status", StringType(), False),
        StructField("char_count", LongType(), True),
        StructField("parsed_at", TimestampType(), False),
    ]
)
chunks_schema = StructType(
    [
        StructField("chunk_id", StringType(), False),
        StructField("content_chunked", StringType(), False),
        StructField("chunk_index", IntegerType(), False),
        StructField("doc_uri", StringType(), False),
        StructField("doc_name", StringType(), False),
        StructField("parsed_at", TimestampType(), False),
    ]
)

spark.createDataFrame(parsed_docs, schema=docs_schema).write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable(DOCS_TABLE)
print(f"✓ wrote {DOCS_TABLE}")

# Create the chunk table with CDF already on, then load it.
spark.sql(f"DROP TABLE IF EXISTS {CHUNKS_TABLE}")
spark.sql(
    f"""
    CREATE TABLE {CHUNKS_TABLE} (
        chunk_id        STRING  NOT NULL COMMENT 'Primary key for the AI Search index',
        content_chunked STRING  NOT NULL COMMENT 'Chunk text; the embedded column',
        chunk_index     INT     NOT NULL COMMENT 'Position of the chunk within its source document',
        doc_uri         STRING  NOT NULL COMMENT 'Volume path of the source PDF — used for citations',
        doc_name        STRING  NOT NULL COMMENT 'Source PDF filename',
        parsed_at       TIMESTAMP NOT NULL
    )
    USING DELTA
    COMMENT 'Chunked ICD-10-AM reference text. Source table for the AI Search delta-sync index.'
    TBLPROPERTIES (delta.enableChangeDataFeed = true)
    """
)
spark.createDataFrame(chunk_rows, schema=chunks_schema).write.mode("append").saveAsTable(CHUNKS_TABLE)

cdf_on = (
    spark.sql(f"SHOW TBLPROPERTIES {CHUNKS_TABLE}")
    .filter("key = 'delta.enableChangeDataFeed'")
    .collect()
)
assert cdf_on and cdf_on[0]["value"] == "true", "Change Data Feed must be enabled for delta-sync"
print(f"✓ wrote {CHUNKS_TABLE} with Change Data Feed enabled")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sample the corpus

# COMMAND ----------

display(
    spark.table(CHUNKS_TABLE)
    .select("chunk_id", "doc_name", "chunk_index", "content_chunked")
    .limit(5)
)

# COMMAND ----------

row_count = spark.table(CHUNKS_TABLE).count()
print(f"{row_count:,} chunks ready. Next: notebook 03 builds the AI Search index.")
dbutils.notebook.exit(f"chunks={row_count}")
