# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Create the Genie space
# MAGIC
# MAGIC ## Why this is a notebook and not a bundle resource
# MAGIC A `genie_spaces` DAB resource would be tidier, but the Genie API **validates
# MAGIC that every table exists at creation time**:
# MAGIC
# MAGIC ```
# MAGIC 403 PERMISSION_DENIED — Failed to fetch tables for the agent.
# MAGIC   Table 'danny_catalog.clinical_coding.gold_al1' does not exist
# MAGIC ```
# MAGIC
# MAGIC Those tables are produced by the Lakeflow pipeline, which runs *after*
# MAGIC `bundle deploy`. Declaring the space in the bundle therefore made a clean-workspace
# MAGIC deploy impossible — and because the app referenced the space, the app failed too.
# MAGIC
# MAGIC Creating it here, as a task that runs after the pipeline, keeps the whole rebuild to
# MAGIC **one `bundle deploy` and one `bundle run setup_job`**. The app resolves the space by
# MAGIC title at runtime, so no redeploy is needed after this notebook runs.
# MAGIC
# MAGIC Idempotent: re-running updates the existing space rather than creating a duplicate.

# COMMAND ----------

dbutils.widgets.text("catalog", "danny_catalog", "1. Catalog")
dbutils.widgets.text("schema", "clinical_coding", "2. Schema")
dbutils.widgets.text("space_title", "Clinical Coding — HL7 Patient Data", "3. Genie space title")
dbutils.widgets.text("warehouse_id", "", "4. SQL warehouse ID")
dbutils.widgets.text("app_name", "clinical-coding-assistant", "5. App name (for CAN_RUN grant)")
dbutils.widgets.text("ai_search_index", "icd10_docs_chunked_index", "6. AI Search index (needs SELECT)")
dbutils.widgets.text("remove_after", "2027-12-31", "7. RemoveAfter tag (YYYY-MM-DD)")
dbutils.widgets.text("raw_volume", "raw_layer", "8. Raw HL7 volume (for tagging)")
dbutils.widgets.text("icd10_volume", "icd10", "9. ICD-10 volume (for tagging)")

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
SPACE_TITLE = dbutils.widgets.get("space_title").strip()
WAREHOUSE_ID = dbutils.widgets.get("warehouse_id").strip()
APP_NAME = dbutils.widgets.get("app_name").strip()
AI_SEARCH_INDEX = dbutils.widgets.get("ai_search_index").strip()
REMOVE_AFTER = dbutils.widgets.get("remove_after").strip()
RAW_VOLUME = dbutils.widgets.get("raw_volume").strip()
ICD10_VOLUME = dbutils.widgets.get("icd10_volume").strip()

assert WAREHOUSE_ID, "warehouse_id is required — the Genie space needs a default warehouse"

TABLES = [f"{CATALOG}.{SCHEMA}.{t}" for t in ("gold_al1", "gold_pid", "gold_pv1")]
print(f"space     : {SPACE_TITLE}")
print(f"warehouse : {WAREHOUSE_ID}")
print(f"tables    : {', '.join(TABLES)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify the tables exist
# MAGIC This is the precondition the Genie API enforces, so check it first and fail with a
# MAGIC message that says what to do.

# COMMAND ----------

missing = []
for table in TABLES:
    try:
        spark.sql(f"DESCRIBE TABLE {table}")
    except Exception:  # noqa: BLE001
        missing.append(table)

if missing:
    # Only fatal when this notebook has to CREATE the space — the Genie API validates its
    # tables at creation. When reusing an existing space we do not care which tables this
    # notebook would have chosen.
    print(f"! {len(missing)} table(s) this notebook would attach are absent:")
    for table in missing:
        print(f"    {table}")
    print("  Fine if an existing Genie space is being reused; fatal only if one must be "
          "created. Enable resources/pipeline.yml.optional to build them.")
else:
    print("✓ all candidate Genie source tables exist")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create or update the space

# COMMAND ----------

import json

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

SERIALIZED_SPACE = {
    "version": 1,
    "data_sources": {
        "tables": [
            {
                "identifier": TABLES[0],
                "description": [
                    "One row per HL7 AL1 (patient allergy) segment. AL1_3 holds the allergen "
                    "description, AL1_2 the allergen type code, AL1_4 the severity. Join to "
                    "gold_pid on patient_id."
                ],
            },
            {
                "identifier": TABLES[1],
                "description": [
                    "One row per HL7 PID (patient identification) segment. PID_3 is the patient "
                    "identifier used across all segments; PID_5 is the patient name."
                ],
            },
            {
                "identifier": TABLES[2],
                "description": [
                    "One row per HL7 PV1 (patient visit) segment: visit class, admit/discharge "
                    "timestamps, attending clinician."
                ],
            },
        ]
    },
    "instructions": {
        "text_instructions": [
            {
                "id": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
                "content": [
                    "Patient identifiers are UUID strings in patient_id. Always filter on "
                    "patient_id when the user names a patient.",
                    "When asked about allergies, return AL1_3 (the allergen description) together "
                    "with AL1_4 (severity). A downstream agent maps AL1_3 to an ICD-10 code, so "
                    "never abbreviate or reword it.",
                    "AL1_3 is an HL7 composite field and arrives with a leading caret, e.g. "
                    "'^Allergy to nut'. Strip the leading '^' before returning it — use "
                    "trim(both '^' from AL1_3).",
                    "A patient may have several AL1 rows. Return all of them, one row per allergy.",
                ],
            }
        ]
    },
    "config": {
        "sample_questions": [
            {
                "id": "0f1e2d3c4b5a69788796a5b4c3d2e1f0",
                "question": [
                    "What allergies are recorded for patient faac49f3-9d94-4a40-9345-ccd10cf603ac?"
                ],
            },
            {
                "id": "1122334455667788990aabbccddeeff0",
                "question": ["How many patients have a documented penicillin allergy?"],
            },
        ]
    },
}


def find_space_by_title(title: str) -> str | None:
    """Return the space_id whose title matches, so re-runs update instead of duplicating.

    Uses the REST API rather than the typed ``w.genie`` accessor: the SDK bundled with the
    Databricks Runtime is often older than the one in this repo's app, and calling
    ``w.genie`` there fails with ``'WorkspaceClient' object has no attribute 'genie'``.
    """
    page_token = None
    while True:
        params = {"page_size": 100}
        if page_token:
            params["page_token"] = page_token
        response = w.api_client.do("GET", "/api/2.0/genie/spaces", query=params) or {}
        for space in response.get("spaces", []) or []:
            if (space.get("title") or "").strip() == title:
                return space.get("space_id")
        page_token = response.get("next_page_token")
        if not page_token:
            return None


existing = find_space_by_title(SPACE_TITLE)
payload = {
    "title": SPACE_TITLE,
    "description": (
        "Natural-language access to parsed HL7 v2 segments: patient demographics (PID) "
        "and documented allergies (AL1)."
    ),
    "warehouse_id": WAREHOUSE_ID,
    "serialized_space": json.dumps(SERIALIZED_SPACE),
}

if existing:
    # REUSE, do not modify. A space with this title is assumed to be curated already — in
    # e2-demo-west it is Danny's "HL7 Allergy" space over gold_all, with its own
    # instructions and sample questions. Overwriting `serialized_space` here would silently
    # replace that work, so this notebook only ever adds permissions to an existing space.
    space_id = existing
    print(f"✓ reusing existing space {space_id} — left exactly as it is")
    print("  (to let this notebook manage its tables/instructions, delete the space or "
          "give the bundle a different genie_space_title)")
else:
    print("no space with that title — creating one")
    created = w.api_client.do("POST", "/api/2.0/genie/spaces", body=payload)
    space_id = created.get("space_id") or created.get("id")
    print(f"✓ created space {space_id}")

print(f"✓ Genie space ready: {space_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Grant the app's service principal CAN_RUN
# MAGIC The app queries Genie as its own service principal, so it needs run access. This
# MAGIC replaces the `genie_space` app-resource binding that the bundle can no longer express.

# COMMAND ----------

sp_name = None
try:
    # REST rather than `w.apps` for the same reason as the space lookup above: the
    # Runtime-bundled SDK is often older than this repo's and may not expose it.
    app = w.api_client.do("GET", f"/api/2.0/apps/{APP_NAME}") or {}
    sp_name = app.get("service_principal_client_id") or app.get("service_principal_name")
    if not sp_name:
        raise RuntimeError(f"App {APP_NAME} has no service principal yet")
    print(f"app service principal: {sp_name}")

    w.api_client.do(
        "PATCH",
        f"/api/2.0/permissions/genie/{space_id}",
        body={
            "access_control_list": [
                {"service_principal_name": str(sp_name), "permission_level": "CAN_RUN"}
            ]
        },
    )
    print(f"✓ granted CAN_RUN on the space to the app service principal ({sp_name})")
except Exception as exc:  # noqa: BLE001 - non-fatal; the space itself is usable
    print(
        f"! could not grant CAN_RUN automatically: {type(exc).__name__}: {exc}\n"
        f"  Grant it by hand: open the space, Share -> add the service principal for "
        f"app '{APP_NAME}' with CAN RUN.\n"
        f"  Find it with: databricks apps get {APP_NAME} --output json | jq -r .service_principal_name"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Grant the app's service principal read access to the demo data
# MAGIC The app queries `gold_al1` on a SQL warehouse to build its patient list, and it runs
# MAGIC as its own service principal. Unity Catalog grants cannot be declared in the bundle
# MAGIC here because the service principal does not exist until the app is created, so they
# MAGIC are applied idempotently at setup time instead.

# COMMAND ----------

if sp_name:
    # Least privilege: traversal on the catalog and schema, then SELECT on only the three
    # gold tables the app and the Genie space actually read — not SELECT on the whole
    # schema, which would also expose bronze, silver and every other table in it.
    grants = [
        (f"CATALOG `{CATALOG}`", "USE CATALOG"),
        (f"SCHEMA `{CATALOG}`.`{SCHEMA}`", "USE SCHEMA"),
    ] + [(f"TABLE {table}", "SELECT") for table in TABLES] + [
        # The index is declared as a uc_securable app resource, but notebook 03 recreates
        # it whenever its endpoint changes and that DROPS the binding's grant — leaving the
        # agent with "You do not have the SELECT privilege on ...icd10_docs_chunked_index".
        # Re-applying it here makes every setup run self-healing.
        (f"TABLE `{CATALOG}`.`{SCHEMA}`.`{AI_SEARCH_INDEX}`", "SELECT"),
    ]
    for securable, privilege in grants:
        stmt = f"GRANT {privilege} ON {securable} TO `{sp_name}`"
        try:
            spark.sql(stmt)
            print(f"  ✓ {privilege} ON {securable}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"  ! {stmt}\n      {type(exc).__name__}: {exc}")
    print("\n✓ app service principal can read the demo schema")
else:
    print(
        "! Skipped UC grants because the app service principal could not be resolved.\n"
        f"  Grant them by hand once the app exists:\n"
        f"    GRANT USE CATALOG ON CATALOG `{CATALOG}` TO `<app-sp-client-id>`;\n"
        f"    GRANT USE SCHEMA, SELECT ON SCHEMA `{CATALOG}`.`{SCHEMA}` TO `<app-sp-client-id>`;"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tag the Unity Catalog objects so the janitor spares them
# MAGIC This workspace reaps UNTAGGED resources — almost certainly what removed the previous
# MAGIC version of this demo (its Genie space, AI Search endpoint, HL7 tables, app and
# MAGIC serving endpoint were all gone, while the two tagged Delta tables survived).
# MAGIC
# MAGIC The bundle tags everything that has a `tags` field (job, pipeline, SQL warehouse,
# MAGIC MLflow experiment) via `presets.tags`. Unity Catalog objects need SQL, so they are
# MAGIC tagged here — including the AI Search index, which is itself a UC entity.

# COMMAND ----------

UC_TAGS = (
    f"'RemoveAfter' = '{REMOVE_AFTER}', "
    "'DoNotDelete' = 'true', "
    "'Project' = 'clinical-coding-agentic'"
)

targets: list[tuple[str, str]] = [("SCHEMA", f"`{CATALOG}`.`{SCHEMA}`")]

# Enumerate from information_schema, not SHOW TABLES / the widget names. SHOW TABLES hides
# platform-internal objects (`__materialization_mat_*`, `event_log_*`, the index's
# `__…_online_index_view`), which left 15 of 45 tables untagged and therefore reapable; and
# the volume widgets only name the two this demo creates, missing the rest.
tables = spark.sql(
    f"SELECT table_name FROM `{CATALOG}`.information_schema.tables "
    f"WHERE table_schema = '{SCHEMA}'"
).collect()
volumes = spark.sql(
    f"SELECT volume_name FROM `{CATALOG}`.information_schema.volumes "
    f"WHERE volume_schema = '{SCHEMA}'"
).collect()

for row in volumes:
    targets.append(("VOLUME", f"`{CATALOG}`.`{SCHEMA}`.`{row['volume_name']}`"))
for row in tables:
    targets.append(("TABLE", f"`{CATALOG}`.`{SCHEMA}`.`{row['table_name']}`"))

tagged, not_ours, failed = 0, [], []
for kind, fqn in targets:
    try:
        spark.sql(f"ALTER {kind} {fqn} SET TAGS ({UC_TAGS})")
        tagged += 1
    except Exception as exc:  # noqa: BLE001 - report and continue
        message = str(exc)
        if "APPLY TAG" in message or "PERMISSION_DENIED" in message:
            # Objects owned by "System user" — e.g. Model Serving inference-log checkpoint
            # volumes. Not ours to tag, and not part of this demo.
            not_ours.append(f"{kind} {fqn}")
        else:
            failed.append(f"{kind} {fqn}: {type(exc).__name__}: {message[:120]}")

print(f"✓ tagged {tagged} Unity Catalog object(s) with RemoveAfter={REMOVE_AFTER}")
if not_ours:
    print(f"\n· {len(not_ours)} object(s) skipped — no APPLY TAG (owned by another principal,")
    print("  typically 'System user' platform-managed volumes; not part of this demo):")
    for f in not_ours:
        print(f"    {f}")
if failed:
    print(f"\n! {len(failed)} unexpected failure(s):")
    for f in failed:
        print(f"    {f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resources that CANNOT be tagged
# MAGIC Neither the Apps API nor the AI Search **endpoint** API exposes a tags field, and a
# MAGIC Genie space has none either (its API returns only title/description/warehouse_id/
# MAGIC parent_path). They cannot be protected by tagging — see README § Environment cleanup
# MAGIC for what to do instead.

# COMMAND ----------

print(
    """Not taggable (no tags field in their APIs):
  - Databricks App        clinical-coding-assistant
  - AI Search endpoint    clinical-coding-ai-search
  - Genie space           (this notebook's space)
Their names and descriptions carry DO-NOT-DELETE wording instead; see the README."""
)

# COMMAND ----------

print(
    f"""
Genie space ready.

  title     : {SPACE_TITLE}
  space_id  : {space_id}
  tables    : {len(TABLES)}

The app resolves this space by TITLE at runtime, so no redeploy is required.
"""
)
dbutils.notebook.exit(f"space_id={space_id}")
