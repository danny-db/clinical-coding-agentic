"""Pre-deployment check: verifies the agent's dependencies are reachable.

Run with ``uv run preflight`` before ``databricks bundle deploy``. Checks configuration,
Unity Catalog objects, the AI Search index, the Genie space and the LLM endpoint, and
prints exactly which one failed — rather than leaving you to read app logs after a
deploy that was never going to work.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env", override=False)

PASS, FAIL, WARN = "✓", "✗", "!"


def _check(label: str, fn) -> bool:
    try:
        detail = fn()
    except Exception as exc:  # noqa: BLE001 - reporting is the whole point
        print(f"  {FAIL} {label}\n      {type(exc).__name__}: {exc}")
        return False
    print(f"  {PASS} {label}" + (f" — {detail}" if detail else ""))
    return True


def main() -> None:
    from agent_server.config import get_settings
    from agent_server.tools import search_icd10
    from agent_server.utils import get_service_principal_client

    print("\nClinical coding agent — preflight\n" + "=" * 40)

    ok = True

    print("\nConfiguration")
    try:
        settings = get_settings()
        print(f"  {PASS} settings resolved — {settings.catalog}.{settings.schema}")
    except Exception as exc:  # noqa: BLE001
        print(f"  {FAIL} settings\n      {exc}")
        sys.exit(1)

    client = get_service_principal_client()

    print("\nWorkspace")
    ok &= _check("authentication", lambda: client.current_user.me().user_name)

    print("\nUnity Catalog")
    ok &= _check(
        f"table {settings.gold_al1_table}",
        lambda: f"{client.tables.get(settings.gold_al1_table).table_type.value}",
    )

    print("\nAI Search")
    ok &= _check(
        f"index {settings.ai_search_index}",
        lambda: f"{len(search_icd10('penicillin allergy', num_results=3))} result(s) for a hybrid probe",
    )

    print("\nModel serving")
    ok &= _check(
        f"endpoint {settings.llm_endpoint}",
        lambda: client.serving_endpoints.get(settings.llm_endpoint).state.ready.value,
    )

    print("\nGenie (managed MCP)")

    def genie_probe():
        from agent_server.tools import get_genie_tools, resolve_genie_space_id

        space_id = resolve_genie_space_id()
        tools = asyncio.run(get_genie_tools())
        if not tools:
            raise RuntimeError(
                f"Space {space_id} resolved but returned no tools. Check that the app "
                "service principal has CAN_RUN on it."
            )
        return f"{space_id} — {len(tools)} tool(s)"

    ok &= _check(f"space titled {settings.genie_space_title!r}", genie_probe)

    print("\nReact SPA")
    dist = Path(__file__).resolve().parent.parent / (os.environ.get("SPA_DIST_DIR") or "client/dist")
    if (dist / "index.html").exists():
        print(f"  {PASS} built bundle present at {dist.name}/")
    else:
        print(f"  {WARN} no built SPA at {dist} — run: cd app/client && npm install && npm run build")

    print("\n" + "=" * 40)
    if ok:
        print("All required checks passed.\n")
    else:
        print("One or more checks FAILED — fix them before deploying.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
