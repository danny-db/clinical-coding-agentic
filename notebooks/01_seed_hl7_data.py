# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Seed demo data
# MAGIC
# MAGIC Lands the two raw inputs this demo needs into Unity Catalog volumes:
# MAGIC
# MAGIC | Input | Source | Destination volume |
# MAGIC |---|---|---|
# MAGIC | HL7 v2 messages | `/databricks-datasets/rwe/ehr/hl7/` (Databricks sample data) | `raw_layer` |
# MAGIC | ICD-10-AM reference PDFs | `icd10-pdf/` in this repo, synced by the bundle | `icd10` |
# MAGIC
# MAGIC Idempotent — safe to re-run. The schema and volumes are normally created by
# MAGIC the bundle (`resources/uc.yml`); this notebook creates them if absent so it
# MAGIC also works when run standalone.
# MAGIC
# MAGIC > The previous version of this demo assumed the catalog, schema and volume
# MAGIC > already existed and downloaded the PDFs from GitHub at runtime. Both made
# MAGIC > the demo unreproducible in a clean workspace.

# COMMAND ----------

dbutils.widgets.text("catalog", "danny_catalog", "1. Catalog (must already exist)")
dbutils.widgets.text("schema", "clinical_coding", "2. Schema")
dbutils.widgets.text("raw_volume", "raw_layer", "3. Raw HL7 volume")
dbutils.widgets.text("icd10_volume", "icd10", "4. ICD-10 PDF volume")
dbutils.widgets.text("hl7_file_limit", "1000", "5. HL7 files to seed")
dbutils.widgets.text("bundle_root", "", "6. Bundle workspace root (auto)")

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
RAW_VOLUME = dbutils.widgets.get("raw_volume").strip()
ICD10_VOLUME = dbutils.widgets.get("icd10_volume").strip()
HL7_FILE_LIMIT = int(dbutils.widgets.get("hl7_file_limit").strip() or "1000")
BUNDLE_ROOT = dbutils.widgets.get("bundle_root").strip()

assert CATALOG and SCHEMA, "catalog and schema are required"
print(f"Target: {CATALOG}.{SCHEMA}   HL7 file limit: {HL7_FILE_LIMIT}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fail fast if the catalog is missing
# MAGIC Creating a catalog needs metastore privileges and a storage root, so it is a
# MAGIC documented prerequisite rather than something the bundle does for you.

# COMMAND ----------

from pyspark.sql.utils import AnalysisException

try:
    spark.sql(f"DESCRIBE CATALOG `{CATALOG}`")
    print(f"✓ catalog `{CATALOG}` exists")
except AnalysisException as exc:
    raise SystemExit(
        f"Catalog `{CATALOG}` does not exist or you lack USE CATALOG on it.\n"
        f"Create it first, or point the `catalog` bundle variable at an existing "
        f"catalog. Underlying error: {exc}"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Schema and volumes (idempotent)

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{CATALOG}`.`{SCHEMA}`")
for vol in (RAW_VOLUME, ICD10_VOLUME):
    spark.sql(f"CREATE VOLUME IF NOT EXISTS `{CATALOG}`.`{SCHEMA}`.`{vol}`")
    print(f"✓ volume /Volumes/{CATALOG}/{SCHEMA}/{vol}")

RAW_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{RAW_VOLUME}"
ICD10_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{ICD10_VOLUME}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Seed HL7 messages
# MAGIC The source directory holds ~72,000 files. Copying all of them takes hours and
# MAGIC adds nothing to the demo, so the count is capped and parameterised.

# COMMAND ----------

import os
import shutil

HL7_SOURCE = "/dbfs/databricks-datasets/rwe/ehr/hl7"

existing = [f for f in os.listdir(RAW_PATH) if f.startswith("part-")] if os.path.isdir(RAW_PATH) else []
print(f"{len(existing)} HL7 file(s) already present in {RAW_PATH}")

if len(existing) >= HL7_FILE_LIMIT:
    print(f"✓ already at or above the {HL7_FILE_LIMIT}-file target — skipping copy")
else:
    # Classic compute mounts the sample data at /dbfs; serverless (e.g. FEVM) does not, but dbutils.fs can still read it.
    fuse = os.path.isdir(HL7_SOURCE)
    dbfs_source = "dbfs:" + HL7_SOURCE.removeprefix("/dbfs")
    try:
        candidates = sorted(f for f in os.listdir(HL7_SOURCE) if f.startswith("part-")) if fuse else \
            sorted(f.name for f in dbutils.fs.ls(dbfs_source) if f.name.startswith("part-"))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"{HL7_SOURCE} is not available in this workspace ({e}). The `rwe` sample "
            f"dataset ships with Databricks; if it is absent, point this notebook "
            f"at your own HL7 v2 files instead."
        )
    to_copy = [f for f in candidates if f not in set(existing)][: HL7_FILE_LIMIT - len(existing)]
    print(f"copying {len(to_copy)} of {len(candidates)} available HL7 files ({'FUSE' if fuse else 'dbutils.fs'})…")
    for i, fname in enumerate(to_copy, 1):
        if fuse:
            shutil.copyfile(os.path.join(HL7_SOURCE, fname), os.path.join(RAW_PATH, fname))
        else:
            dbutils.fs.cp(f"{dbfs_source}/{fname}", f"{RAW_PATH}/{fname}")
        if i % 200 == 0:
            print(f"  {i}/{len(to_copy)}")
    print(f"✓ {len(os.listdir(RAW_PATH))} file(s) now in {RAW_PATH}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Seed ICD-10 reference PDFs
# MAGIC Copied from the bundle's synced workspace files, so the demo has no runtime
# MAGIC dependency on a public GitHub repo.

# COMMAND ----------

import glob


def resolve_pdf_source() -> str:
    """Locate icd10-pdf/ — from the bundle root when given, else relative to this notebook."""
    candidates = []
    if BUNDLE_ROOT:
        candidates.append(os.path.join("/Workspace" + BUNDLE_ROOT.replace("/Workspace", ""), "icd10-pdf"))
    try:
        nb = (
            dbutils.notebook.entry_point.getDbutils()
            .notebook()
            .getContext()
            .notebookPath()
            .get()
        )
        candidates.append(os.path.join("/Workspace", os.path.dirname(os.path.dirname(nb)).lstrip("/"), "icd10-pdf"))
    except Exception:  # noqa: BLE001 - best-effort fallback when context is unavailable
        pass
    for c in candidates:
        if os.path.isdir(c):
            return c
    raise SystemExit(
        "Could not locate the icd10-pdf/ folder. Tried:\n  "
        + "\n  ".join(candidates)
        + "\nRun this notebook through the bundle's setup job, or upload the PDFs "
        f"to {ICD10_PATH} manually."
    )


already = glob.glob(os.path.join(ICD10_PATH, "*.pdf"))
if already:
    print(f"✓ {len(already)} PDF(s) already in {ICD10_PATH} — skipping copy")
else:
    src = resolve_pdf_source()
    pdfs = sorted(glob.glob(os.path.join(src, "*.pdf")))
    print(f"copying {len(pdfs)} PDF(s) from {src}")
    for p in pdfs:
        shutil.copyfile(p, os.path.join(ICD10_PATH, os.path.basename(p)))
        print(f"  + {os.path.basename(p)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

hl7_count = len([f for f in os.listdir(RAW_PATH) if f.startswith("part-")])
pdf_count = len(glob.glob(os.path.join(ICD10_PATH, "*.pdf")))

print(f"""
Seeded:
  HL7 messages : {hl7_count:>5} file(s)  ->  {RAW_PATH}
  ICD-10 PDFs  : {pdf_count:>5} file(s)  ->  {ICD10_PATH}

Next: the Lakeflow pipeline (clinical-coding-hl7-ingest) turns the HL7 files into
bronze/silver/gold tables, and notebook 02 builds the ICD-10 retrieval corpus.
""")

dbutils.notebook.exit(f"hl7={hl7_count};pdfs={pdf_count}")
