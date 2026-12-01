# Clinical Coding Agentic System

An agentic ICD-10 clinical coding demo on Databricks. HL7 v2 messages are ingested by a
Lakeflow declarative pipeline; the ICD-10-AM reference manuals are chunked into an
**AI Search** index; and an agent hosted on **Databricks Apps** reads a patient's
recorded allergies through **Genie**, grounds each one in the reference text, and
returns ICD-10 codes with citations to a purpose-built React UI.

<p align="center">
  <img src="docs/architecture.png" alt="Five-column architecture: HL7 and ICD-10 volumes in Unity Catalog, through a Lakeflow pipeline and a setup job, into Delta gold tables and a chunked ICD-10 corpus, exposed as a Genie space and an AI Search index, both feeding one Databricks App that serves the React SPA, the coding API and the MLflow AgentServer." width="900">
</p>

<sub>Generated with <a href="https://github.com/databricks-field-eng/bricksmith">Bricksmith</a>.
Regenerate with <code>docs/architecture-prompt.txt</code>:
<code>bricksmith generate-raw --prompt-file docs/architecture-prompt.txt --logo &lt;databricks&gt; --logo &lt;unity-catalog&gt; --logo &lt;delta&gt; --logo &lt;mlflow&gt; --aspect-ratio 16:9 --count 4</code></sub>

## Watch the walkthrough

<p align="center">
  <a href="docs/walkthrough.mp4"><img src="docs/walkthrough-thumbnail.jpg" alt="Clinical Coding Assistant walkthrough video (1:31): the architecture on one page, then one patient coded end to end, with the live agent trace and each ICD-10-AM code with its confidence, reasoning and source citation." width="900"></a>
</p>

A 1.5-minute narrated tour: the architecture on one page, then one patient coded end to end in the app, with the live
agent trace, each ICD-10-AM code with its confidence, reasoning and source citation, and the coder-review step.
[Play the video](docs/walkthrough.mp4) · [captions](docs/walkthrough.srt) · Databricks staff can also watch it on
[Google Drive](https://drive.google.com/file/d/1pvzIWMvDdIF8mnwxByl_DNoNIAroDpO7/view).

---

## What this demo shows

| Capability | How |
|---|---|
| Healthcare data engineering | Lakeflow declarative pipeline parses HL7 v2 into typed per-segment gold tables |
| Structured retrieval | Genie space over the HL7 gold tables, reached through a **managed MCP server** |
| Unstructured retrieval | AI Search index over ICD-10-AM PDFs with **hybrid search + reranking** |
| Agent hosting | MLflow `AgentServer` (`ResponsesAgent`) on Databricks Apps — no Model Serving endpoint |
| One-app UX | The same app serves the React SPA at `/` and the agent at `/invocations` |
| Governance | Unity Catalog throughout; no personal access tokens anywhere; least-privilege SP grants |
| Safety | Every returned ICD-10 code is checked against the retrieved text before it reaches the UI |
| Quality | MLflow 3 tracing on every request, plus an offline eval suite |

---

## Architecture

```
 /Volumes/<catalog>/<schema>/raw_layer          /Volumes/<catalog>/<schema>/icd10
   HL7 v2 message files                           ICD-10-AM reference PDFs
            │                                              │
            ▼  Auto Loader (wholetext)                      ▼  notebook 02
  ┌───────────────────────────┐                   ┌────────────────────────┐
  │ Lakeflow pipeline         │                   │ icd10_docs             │
  │  bronze_hl7               │                   │ icd10_docs_chunked     │
  │  silver_hl7  (+ expects)  │                   │   (Change Data Feed on)│
  │  gold_all_segments        │                   └───────────┬────────────┘
  │  gold_msh / pid / pv1 /   │                               │ notebook 03
  │  al1 / evn / obr / obx /  │                               ▼
  │  cti                      │                   ┌────────────────────────┐
  └────────────┬──────────────┘                   │ AI Search index        │
               │                                  │  delta-sync, TRIGGERED │
               ▼                                  └───────────┬────────────┘
        ┌──────────────┐                                      │
        │ Genie space  │  (setup job, after the pipeline)      │
        └──────┬───────┘                                      │
               │ managed MCP                                  │ AISearchClient
               │ /api/2.0/mcp/genie/{id}                      │ hybrid + reranker
               └──────────────┬───────────────────────────────┘
                              ▼
              ┌─────────────────────────────────────┐
              │        ONE Databricks App           │
              │  /            React SPA (client/dist)│
              │  /api/*       patients, coding (SSE) │
              │  /invocations MLflow AgentServer     │
              │  /responses   OpenAI-compatible      │
              └─────────────────────────────────────┘
```

**Why the agent and the UI share one app.** `AgentServer.app` is an ordinary FastAPI
instance that claims only `/invocations`, `/responses`, `/agent/info` and `/health`, and
`enable_chat_proxy` defaults to `False` — so `/` is free for `StaticFiles`. One app means
one URL, one deploy, one service principal, and no Node runtime in the container.

---

## ⚠ Which workspace is this?

**`e2-demo-west` and `e2-demo-field-eng` are two different workspaces, and DNS cannot tell
them apart** — both hostnames resolve to the same IPs, because Databricks fronts many
workspaces from the same addresses. Only the workspace (org) ID distinguishes them:

| Host | Org ID | This demo |
|---|---|---|
| `e2-demo-west.cloud.databricks.com` | `2556758628403379` | ✅ **yes** |
| `e2-demo-field-eng.cloud.databricks.com` | `1444828305810485` | no (portability copy only) |

**The CLI profile named `e2-demo-west` points at e2-demo-field-eng.** Use the `e2demowest`
profile for the real demo — or create it with:

```bash
databricks auth login --host https://e2-demo-west.cloud.databricks.com --profile e2demowest
```

Always confirm before deploying — the org ID is the only reliable check:

```bash
TOKEN=$(databricks auth token -p <profile> | jq -r .access_token)
curl -sS -D - -o /dev/null -H "Authorization: Bearer $TOKEN" \
  https://<host>/api/2.0/preview/scim/v2/Me | grep -i x-databricks-org-id
```

## Prerequisites

| Requirement | Notes |
|---|---|
| Databricks workspace | Unity Catalog and serverless compute enabled |
| Databricks CLI **v1.15.0+** | v1.14.x has a regression that breaks every app update (`Invalid update mask … forward_user_access_token`) and aborts the deploy with it |
| An existing UC catalog **and SQL warehouse** | The bundle creates neither. Creating a warehouse needs an entitlement this user lacks in e2-demo-west (403 `not authorized to create SQL Endpoint`), so point `warehouse_id` at one that exists. The catalog needs metastore privileges and a storage root. |
| Model serving endpoints | `databricks-claude-sonnet-4-5` and `databricks-gte-large-en` must exist in the workspace |
| `uv` | Python dependency management for the app |
| Node.js 20+ and npm | Only to build the React SPA |
| The `rwe` sample dataset | `/databricks-datasets/rwe/ehr/hl7/` — ships with Databricks |

---

## Configuration

**`databricks.yml` is the only file you edit to move this demo.** Every value below
flows into the notebooks, the pipeline, the Genie space and the app by reference.

| Variable | Default | What it controls |
|---|---|---|
| `catalog` | `healthcare_lifesciences` | Existing UC catalog to build into |
| `schema` | `clinical_coding_assistant` | Schema holding the demo objects |
| `raw_volume` | `raw_layer` | Volume for raw HL7 files |
| `icd10_volume` | `icd10` | Volume for the ICD-10 PDFs |
| `ai_search_endpoint` | `clinical-coding-ai-search` | Dedicated AI Search endpoint |
| `ai_search_index` | `icd10_docs_chunked_index` | Delta-sync index name |
| `embedding_endpoint` | `databricks-gte-large-en` | Embedding model for indexing |
| `llm_endpoint` | `databricks-claude-sonnet-4-5` | Agent reasoning model |
| `genie_space_title` | `HL7 Allergy` | Genie space the agent uses; resolved by title, reused if it already exists |
| `app_name` | `clinical-coding-assistant` | Databricks App name |
| `app_compute_size` | `MEDIUM` | Agent apps require MEDIUM or LARGE |
| `warehouse_id` | `75fd8278393d07eb` | **Existing** serverless warehouse (e2-demo-west "Shared Endpoint") |
| `hl7_file_limit` | `1000` | HL7 files to seed (the source holds ~72,000) — see the note below |

To target another workspace, change the `host` under `targets.<target>.workspace` and any
variables above. Nothing else needs touching.

**Sizing the demo.** AL1 (allergy) segments are sparse in the `rwe` sample data: 1,000
messages yield 4,007 segments but only **7 AL1 rows across 2 patients** — including
`faac49f3-9d94-4a40-9345-ccd10cf603ac`, which has five recorded allergies and makes the best
walkthrough. Every message carries MSH/EVN/PID/PV1, so the other gold tables are well
populated.

**Two deliberate bundle choices, both learned the hard way:****Two deliberate bundle choices, both learned the hard way:**

* **`mode: development` is not used.** It rewrites the pipeline's target schema to
  `dev_<user>_<schema>`, which silently split the demo in two — the pipeline wrote
  `danny_catalog.dev_danny_wong_clinical_coding` while the app, the Genie space and the
  notebooks all read `danny_catalog.clinical_coding`, so the UI showed no patients while
  the pipeline reported success. The `dev` target sets `presets.pipelines_development:
  true` instead, keeping fast pipeline iteration without the renaming. Isolate by
  pointing the `catalog`/`schema` variables somewhere else.
* **The schema and volumes are not bundle resources.** `notebooks/01_seed_hl7_data.py`
  creates them with `CREATE ... IF NOT EXISTS`. The target schema usually pre-dates the
  bundle and holds tables it does not own, so the bundle must never be able to drop it.

---

## What this bundle creates, and what it reuses

The demo in `e2-demo-west` already had healthy data and a curated Genie space; what had gone
was the AI Search endpoint (so the index was orphaned) and the agent serving endpoint (so the
Streamlit app was running with no backend). The bundle therefore **adds the missing pieces and
leaves the working ones alone**:

| | |
|---|---|
| **Reused, untouched** | `gold_al1` / `gold_pid` / `gold_all` and the rest of the HL7 tables, owned by the existing **"HL7 ingestion"** pipeline · the **"HL7 Allergy"** Genie space · `icd10_docs_chunked` (3,246 chunks, CDF already on) · the `icd10` and `raw_layer` volumes |
| **Created** | a **dedicated** AI Search endpoint + a rebuilt index · a serverless SQL warehouse · an MLflow experiment · the setup job · the React SPA + agent on the existing app |
| **Opt-in, off by default** | the modernised Lakeflow pipeline (`resources/pipeline.yml.optional`) |

**Why the pipeline is off.** The existing "HL7 ingestion" pipeline *owns* `gold_al1`,
`gold_pid`, `gold_msh`, `gold_evn`, `gold_pv1`, `gold_obr`, `gold_obx` and `gold_cti`. A second
pipeline cannot claim tables another pipeline manages, so deploying it into that schema would
fail. The agent reuses those tables instead. In a greenfield workspace, enable it — the file
documents the three steps, and it is verified working (11 tables from 1,000 messages, zero
dropped rows).

### Targets

| Target | Workspace | Catalog.schema |
|---|---|---|
| `west` (default) | `e2-demo-west` — org `2556758628403379` | `healthcare_lifesciences.clinical_coding_assistant` |
| `fieldeng` | `e2-demo-field-eng` — org `1444828305810485` | `danny_catalog.clinical_coding` |

`fieldeng` exists to prove the bundle deploys unchanged into a different workspace and catalog.

## Deploy

```bash
# 0. Build the React SPA (shipped as static files; the container never runs npm),
#    then normalise the lockfiles. Any local `uv run` / `npm install` re-bakes a private
#    package index into them, which the Apps container cannot reach.
cd app/client && npm install && npm run build && cd ../..
python scripts/publicise-locks.py
python scripts/render-app-yaml.py --target west --profile e2demowest

# 1. Create the schema, volumes, warehouse, AI Search endpoint, MLflow experiment,
#    Lakeflow pipeline, setup job and the app
databricks bundle validate -t west -p e2demowest
databricks bundle deploy   -t west -p e2demowest

# 2. Build the demo end to end: seed data -> run the HL7 pipeline -> parse and chunk
#    the ICD-10 PDFs -> create and sync the AI Search index -> create the Genie space
#    Allow ~30-40 min on a first run: parsing the 13.6 MB ICD-10-AM Chronicle takes
#    10-20 min, and the initial AI Search index sync adds a few more.
databricks bundle run setup_job -t west -p e2demowest

# 3. Start the app
databricks bundle run clinical_coding_app -t west -p e2demowest
```

> **`bundle deploy` alone is not enough.** It uploads files and configures resources;
> `bundle run` is what starts or restarts the app with the new code. Skip step 3 and the
> app keeps serving whatever it was serving before.

> **Why the Genie space is created by the setup job, not the bundle.** The Genie API
> validates that every source table exists at creation time, and those tables come from
> the Lakeflow pipeline — which can only run after `bundle deploy`. Declaring the space as
> a `genie_spaces` resource therefore made a clean-workspace deploy impossible, and took
> the app down with it because the app referenced the space. The setup job creates the
> space after the pipeline (`notebooks/04_genie_space.py`), and the app resolves it **by
> title** at runtime — so no second deploy is needed.

Get the URL:

```bash
databricks apps get clinical-coding-assistant -p <profile> --output json | jq -r .url
```

### Local development

```bash
cd app
cp .env.example .env          # then fill in the values it documents
uv sync
uv run preflight              # checks config, UC, AI Search, Genie and the LLM
uv run start-app              # http://localhost:8000 — serves the built SPA too

# UI hot-reload against that server, on http://localhost:5173
cd client && npm run dev
```

**After changing dependencies**, normalise the lockfiles before committing:

```bash
python scripts/publicise-locks.py
```

A corporate laptop often has a private package index configured, and `uv lock` /
`npm install` bake that hostname into the lockfiles. The Apps container cannot reach it, so
the build fails with `operation timed out`. The script rewrites any non-public host to
`pypi.org` / `files.pythonhosted.org` / `registry.npmjs.org`; all hashes are preserved, so
the same artifacts are fetched and verified.

---

## Verify

```bash
# The agent, non-streaming and streaming. Use an OAuth token — a PAT returns 302.
TOKEN=$(databricks auth token -p <profile> | jq -r .access_token)
APP_URL=$(databricks apps get clinical-coding-assistant -p <profile> --output json | jq -r .url)

curl -sS -X POST "$APP_URL/invocations" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"input":[{"role":"user","content":"Which ICD-10 code covers a documented penicillin allergy?"}]}' | jq .

# The SPA's own API
curl -sS "$APP_URL/api/patients" -H "Authorization: Bearer $TOKEN" | jq '.patients[0]'
```

Then open the app URL, pick a patient, and click **Assign ICD-10 codes**. You should see
the trace rail fill with Genie and AI Search calls, then code cards with citations.

Offline evaluation:

```bash
cd app && uv run agent-evaluate    # results land in the bundled MLflow experiment
```

---

## Repo layout

```
databricks.yml                     # bundle root — THE config surface
resources/
  uc.yml                           # schema, volumes, serverless SQL warehouse
  ai_search.yml                    # AI Search endpoint
  experiment.yml                   # MLflow experiment (tracing + eval)
  pipeline.yml                     # Lakeflow pipeline
  job_setup.yml                    # setup job (5 tasks, incl. the pipeline run)
  app.yml                          # the Databricks App + resource grants + OBO scopes
notebooks/
  01_seed_hl7_data.py              # UC objects, HL7 sample data, ICD-10 PDFs
  02_icd10_parse_chunk.py          # PDF -> markdown -> chunks (+ Change Data Feed)
  03_ai_search_index.py            # AISearchClient: endpoint, index, hybrid probe
  04_genie_space.py                # Genie space (after the pipeline) + CAN_RUN grant
src/pipelines/hl7_pipeline.py      # Lakeflow declarative pipeline (notebook source, no magics)
scripts/publicise-locks.py         # normalise lockfile URLs to public registries
scripts/render-app-yaml.py         # generate app/app.yaml from the bundle variables
app/
  app.yaml  pyproject.toml         # Apps entrypoint + Python dependencies
  agent_server/
    config.py                      # env -> typed settings, no literals
    tools.py                       # AI Search tool (hybrid + rerank); Genie via MCP
    agent.py                       # LangGraph agent, @invoke/@stream, structured coding
    start_server.py                # AgentServer + /api routes + SPA mount
    evaluate_agent.py  preflight.py
  client/                          # Vite + React 19 + TypeScript + Tailwind 4
icd10-pdf/                         # ICD-10-AM reference PDFs (demo corpus)
```

---

## What changed from the previous version

### Agent hosting: Model Serving → Databricks Apps

| Before | Now |
|---|---|
| `LangGraphChatAgent(ChatAgent)` with `predict()` / `predict_stream()` | `@invoke()` / `@stream()` on a `ResponsesAgent` |
| `mlflow.pyfunc.log_model(...)` + `mlflow.register_model(...)` + `agents.deploy(...)` | `databricks bundle deploy` + `bundle run` — the agent is **not** logged or registered |
| `resources=[DatabricksServingEndpoint(...), DatabricksGenieSpace(...)]` in `log_model` | app `resources:` in `resources/app.yml` |
| Streamlit front end + a separate Model Serving endpoint | one app serving the React SPA and the agent |
| Genie via `GenieAgent` + `DATABRICKS_GENIE_PAT` from a secret scope | Genie via the managed MCP server as the app service principal — **no PAT** |
| `langgraph.prebuilt.create_react_agent` | `langchain.agents.create_agent` (LangChain 1.x) |
| `databricks-claude-3-7-sonnet` | `databricks-claude-sonnet-4-5` (3.7 is no longer available) |

### Vector Search → AI Search

More than a rename:

| | Before | Now |
|---|---|---|
| Package | `databricks-vectorsearch` | `databricks-ai-search` |
| Client | `VectorSearchClient` | `AISearchClient` |
| Query | vector similarity | `query_type="hybrid"` (keyword + semantic) |
| Reranking | not available | `DatabricksReranker(columns_to_rerank=[...])` |
| Async | not available | `client.get_async_index(...)` |
| Index creation | — | `create_delta_sync_index(..., model_endpoint_name_for_query=...)` |

`VectorSearchClient` is preserved as a **true alias** (`VectorSearchClient is
AISearchClient` is `True`), as are `AISearchIndex`/`VectorSearchIndex` and
`AISearchException`/`VectorSearchException` — so existing notebooks keep working. The CLI
keeps its `vector-search-*` command names but now reports "AI Search endpoint" in errors.

Retrieval deliberately uses a **native tool** rather than the vector-search managed MCP
server, because MCP does not expose the hybrid or reranker options and does not return
the `doc_name`/`chunk_index` metadata the UI cites.

### Bugs fixed

* **Supervisor could never revisit a worker.** `supervisor_agent` returned a bare
  `{"next_node": "FINISH"}` without `iteration_count`, and any repeat of the previous node
  short-circuited to finish. Replaced with a single ReAct agent plus a structured-output
  pass.
* **Colliding chunk IDs.** `chunk_id` was `md5(content_chunked)`, so identical text in two
  PDFs produced one ID — an invalid index primary key. Now `md5(doc_uri|chunk_index|content)`,
  asserted unique before the table is written.
* **Change Data Feed set after the fact.** A post-hoc `ALTER TABLE` could fail silently and
  leave delta-sync doing full re-embeds. Now set in `CREATE TABLE`, then asserted.
* **`PV1_41`–`PV1_50` were silently dropped.** The old pipeline hand-enumerated PV1_1–40
  and PV1_51–54. Field columns are now generated from a segment map.
* **Swallowed HL7 parse errors.** Bare `except:` blocks masked failures as a synthetic
  `"ERROR"` message type. Failures now land in `parse_error` with a Lakeflow expectation.
* **Unreproducible setup.** The old setup notebook assumed the catalog, schema and volume
  existed, never copied the PDFs, and downloaded them from GitHub at runtime instead.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `bundle validate` fails: *host in the profile doesn't match the bundle* | The CLI matches hosts exactly. `e2-demo-west.cloud.databricks.com` is a vanity **alias** for `e2-demo-field-eng.cloud.databricks.com` (identical IPs); use whichever your profile has. |
| App serves the API but every page is a 404 | The SPA was not built or not synced. Run `npm run build` in `app/client`, and keep the `sync.include` entry for `app/client/dist/**` — bundle sync honours `.gitignore`, which excludes `dist/`. |
| `302` when querying the agent | Use an OAuth token (`databricks auth token`), not a PAT. |
| `200 OK` then an error inside the stream | Expected: the `200` confirms stream setup only. Read the error in the SSE body. |
| App runs old code after deploy | Run `databricks bundle run clinical_coding_app`. |
| `deploy` fails `Invalid update mask … forward_user_access_token` | A **CLI regression in v1.14.x**, fixed in **v1.15.0** ("Remove forward_user_access_token from update_mask for Apps"). Upgrade the CLI — do not work around it. It aborts the whole deploy, so nothing after the app resource gets created either. |
| App env vars are missing on an app that pre-dates the bundle | A Databricks App's stored `config` (command + `env`) is applied at **create** time only; the update API rejects it. For an app DAB created, `config:` works. For one that already existed (as `clinical-coding-assistant` did in e2-demo-west, created as Streamlit with an empty config), the env must come from `app/app.yaml` in the synced source. Generate it from the bundle so there is still one source of truth: `python scripts/render-app-yaml.py --target west --profile e2demowest`. |
| `Invalid scope, required scopes: ...` | `user_api_scopes` changed. Users must reopen the app to re-consent; their existing OBO token was minted with the old scopes. |
| `401 Invalid Token` in app logs, empty traces | The container can inject both a PAT config and OAuth env, and the SDK refuses two auth methods. Add `DATABRICKS_AUTH_TYPE: oauth-m2m` to `app.yaml`'s `env:`. |
| Genie tool missing; only reference lookup happens | The app service principal needs `CAN_RUN` on the space. Find it with `databricks apps get <app> --output json \| jq -r .service_principal_name`. |
| No patients listed | The Lakeflow pipeline has not run. `databricks bundle run setup_job`. |
| Header shows **genie: not found** | The setup job has not created the space, or the app cannot see it. Run `databricks bundle run setup_job`; the app picks the space up on the next request without a redeploy. |
| Hybrid search returns nothing | The index is still syncing. Check `status.ready` with `databricks vector-search-indexes get-index <name>`. |
| App build fails `Failed to download ... operation timed out` on a PyPI URL | `uv.lock` baked in a private pip index (from `~/.pip/pip.conf`) that the Apps container cannot reach. Run `python scripts/publicise-locks.py`, then redeploy. |
| `npm install` fails on `scheduler` (or any transitive dep) | A private npm mirror can serve a stale index that lacks stable releases of a transitive dependency. Install from the public registry — `npm install --registry=https://registry.npmjs.org` — then run `python scripts/publicise-locks.py`. |
| Pipeline fails `[NOTEBOOK_PIP_INSTALL_ERROR] Failed to run ' %md'` | The pipeline source is parsed as a notebook, and `# MAGIC %md` gets stripped to `' %md'` — an invalid magic. Keep `src/pipelines/hl7_pipeline.py` in **notebook-source format with plain `#` comments and no `# MAGIC` cells at all**, referenced as `notebook:` in `resources/pipeline.yml`. |
| Pipeline fails `SyntaxError: incomplete input` at cell 1 line 1 | Same cause from the other direction: a module docstring as the first statement becomes cell 1 and does not parse. Use `#` comments for the file header, not `"""`. |
| Pipeline succeeds but the app shows no patients | Check the pipeline's target schema: `databricks pipelines get <id> --output json \| jq .spec.schema`. If it reads `dev_<user>_<schema>`, the target is using `mode: development` — see the note in **Configuration**. |
| `deploy` wants destructive actions on a schema or volume | Do **not** reach for `--auto-approve`. Release the object from bundle state instead: keep its key in `resources/`, run `databricks bundle deployment unbind <key>`, then remove it from the config and deploy. The workspace object survives untouched. |

---

## Environment cleanup — keeping this demo alive

`e2-demo-field-eng` reaps **untagged** resources. That is almost certainly what destroyed the
previous version of this demo: its Genie space, AI Search endpoint, HL7 tables, app and
serving endpoint had all vanished, while the two Delta tables that carried tags survived.

The convention in this workspace is **`RemoveAfter`** (PascalCase, `YYYY-MM-DD`) — 16 clusters
and 30 jobs carry it. Set the date with the `remove_after` bundle variable (default
`2027-12-31`) and **push it out before it lapses**.

### What gets tagged, and how

| Resource | Tagged by | Mechanism |
|---|---|---|
| Job, Lakeflow pipeline, SQL warehouse | `databricks bundle deploy` | `presets.tags` in `databricks.yml` |
| MLflow experiment | `bundle deploy` | `presets.tags` (verify — see caveat below) |
| Schema, both volumes, all 13 tables, **the AI Search index** | `bundle run setup_job` | `ALTER … SET TAGS` in `notebooks/04_genie_space.py` |

The AI Search index is a Unity Catalog entity, so `ALTER TABLE … SET TAGS` works on it even
though the *endpoint* cannot be tagged.

### What cannot be tagged at all

Three resources have **no tags field in their APIs** — verified against the live API responses:

| Resource | API tag support | Mitigation |
|---|---|---|
| Databricks App | none | `DO-NOT-DELETE (RemoveAfter …)` in the app **description**, which *is* updatable. Renaming would change the app URL, so it is left alone. |
| AI Search **endpoint** | none | Cannot be protected. Recovery is cheap: `bundle deploy` recreates the endpoint and `bundle run setup_job` rebuilds the index. |
| Genie space | none (API returns only title/description/warehouse_id/parent_path) | Recreated idempotently by `notebooks/04_genie_space.py`; the app resolves it by title, so no redeploy is needed. |

So if the janitor does come through, the demo is rebuildable in two commands rather than lost —
which is the real protection.

### Caveat: the app-update bug can abort tagging

`bundle deploy` fails on the `forward_user_access_token` update mask (see Troubleshooting).
Tags still reach the job, pipeline and warehouse because DAB applies them before it reaches
the app — but **check the experiment**, which can be missed:

```bash
databricks experiments get-experiment <id> --output json | jq '.experiment.tags'
```

If `RemoveAfter` is absent, set it directly:

```bash
databricks api post /api/2.0/mlflow/experiments/set-experiment-tag \
  --json '{"experiment_id":"<id>","key":"RemoveAfter","value":"2027-12-31"}'
```

## Cost

Everything is serverless and scales to zero except the AI Search endpoint. The main
line items are the AI Search endpoint (billed while it exists), the app compute
(MEDIUM, billed while running — `databricks apps stop` when idle), plus per-use
Lakeflow, SQL warehouse and foundation-model tokens.

`databricks bundle destroy -t west` removes the app, warehouse, pipeline, job, Genie space
and AI Search endpoint. The **schema and volumes are marked `prevent_destroy`** because
they hold data and may pre-date this bundle — drop them by hand if you really want them
gone.

---

## Disclaimer

A demonstration of Databricks capability, not a certified clinical coding system. Every
code it produces requires review by a qualified clinical coder. The HL7 records are
Databricks' synthetic `rwe` sample dataset — no real patient data is involved.

## Data collection

To improve users' experience and this asset's quality, the app reports a usage event when a page is opened. This
information is captured for product improvement only, not for marketing purposes, and doesn't contain PII: the email of
Databricks users is hashed, and nobody else's is sent. By using this asset, you consent to this data collection. If you
wish to disable it, set the environment variable `DBDEMOS_TRACKER_DISABLED=1` (e.g. in `app.yaml`).
