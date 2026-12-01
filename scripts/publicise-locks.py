#!/usr/bin/env python3
"""Rewrite lockfile URLs from any private package mirror to the public registries.

Why this exists: a corporate laptop often has an internal package index configured
(`~/.pip/pip.conf`, `~/.npmrc`). `uv lock` and `npm install` bake that hostname into
`uv.lock` / `package-lock.json`. The Databricks Apps container cannot reach it, so the
deploy dies with:

    Failed to download `openai==3.8.0` ... operation timed out

Note that **any local `uv run` can silently re-bake it**, so run this as the last step
before deploying, not just after changing dependencies.

Internal mirrors replicate the public registries' URL layout exactly, and every hash in the
lockfiles is preserved, so rewriting the host is safe: the same artifacts are fetched and
verified. Rather than naming any particular mirror, this rewrites *any* host that is not
already a public registry.

    python scripts/publicise-locks.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

PYPI_INDEX = "https://pypi.org/simple"
PYPI_FILES = "https://files.pythonhosted.org/packages"
NPM_REGISTRY = "https://registry.npmjs.org"

PUBLIC_HOSTS = {"pypi.org", "files.pythonhosted.org", "registry.npmjs.org"}

# A URL host, captured so it can be checked against PUBLIC_HOSTS before rewriting.
HOST = r"https://([A-Za-z0-9._-]+)"


def _rewrite(text: str, pattern: str, replacement: str) -> tuple[str, int]:
    """Rewrite matches whose host is not already public. Returns (text, count)."""
    count = 0

    def sub(match: re.Match[str]) -> str:
        nonlocal count
        if match.group(1) in PUBLIC_HOSTS:
            return match.group(0)
        count += 1
        return replacement + match.group(2) if match.lastindex and match.lastindex >= 2 else replacement

    return re.sub(pattern, sub, text), count


def publicise(path: Path) -> int:
    original = path.read_text()
    text, total = original, 0

    if path.name == "uv.lock":
        text, n = _rewrite(text, HOST + r"/simple", PYPI_INDEX)
        total += n
        text, n = _rewrite(text, HOST + r"(/packages/)", PYPI_FILES + "/")
        total += n
        # collapse the doubled separator introduced above
        text = text.replace(PYPI_FILES + "//", PYPI_FILES + "/")
    else:
        text, n = _rewrite(text, HOST + r"(/[^\"]*\.tgz)", NPM_REGISTRY)
        total += n

    if text != original:
        path.write_text(text)
        print(f"  ✓ {path.relative_to(REPO)}: rewrote {total} private-mirror URL(s)")
    else:
        print(f"  ✓ {path.relative_to(REPO)}: already public")
    return total


def main() -> int:
    targets = [REPO / "app" / "uv.lock", REPO / "app" / "client" / "package-lock.json"]
    for path in targets:
        if not path.exists():
            print(f"  - {path.relative_to(REPO)} (absent, skipped)")
            continue
        publicise(path)

    # Anything still pointing somewhere non-public is a failure worth surfacing.
    stragglers = []
    for path in targets:
        if not path.exists():
            continue
        for host in set(re.findall(r"https://([A-Za-z0-9._-]+)/(?:simple|packages)", path.read_text())):
            if host not in PUBLIC_HOSTS:
                stragglers.append(f"{path.relative_to(REPO)} -> {host}")
    if stragglers:
        print("\n✗ non-public hosts remain:")
        for s in stragglers:
            print(f"    {s}")
        return 1

    print("\nAll lockfiles point at public registries.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
