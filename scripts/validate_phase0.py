"""Phase 0 validation script.

Prints GREEN ✓ / RED ✗ per check and exits with code 1 if any check fails.
Run from the project root:
    python scripts/validate_phase0.py
"""

from __future__ import annotations

import importlib
import socket
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"

passed: list[str] = []
failed: list[str] = []


def ok(label: str) -> None:
    print(f"{GREEN}✓{RESET} {label}")
    passed.append(label)


def fail(label: str, reason: str = "") -> None:
    suffix = f" — {reason}" if reason else ""
    print(f"{RED}✗{RESET} {label}{suffix}")
    failed.append(label)


# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# 1. Required directories
# ---------------------------------------------------------------------------
REQUIRED_DIRS: list[str] = [
    "api",
    "api/routes",
    "config",
    "data",
    "data/processed",
    "data/raw",
    "data/raw/clinicaltrials",
    "data/raw/pubmed",
    "docker",
    "docker/prometheus",
    "logs",
    "observability",
    "pipeline",
    "pipeline/ingestion",
    "pipeline/retrieval",
    "scripts",
    "tests",
    "tests/integration",
    "tests/unit",
    "utils",
]

for d in REQUIRED_DIRS:
    p = ROOT / d
    if p.is_dir():
        ok(f"dir exists: {d}")
    else:
        fail(f"dir exists: {d}", "not found")

# ---------------------------------------------------------------------------
# 2. Required files
# ---------------------------------------------------------------------------
REQUIRED_FILES: list[str] = [
    ".env",
    ".env.example",
    "docker-compose.yml",
    "config/constants.py",
    "config/settings.py",
    "observability/logger.py",
]

for f in REQUIRED_FILES:
    p = ROOT / f
    if p.is_file():
        ok(f"file exists: {f}")
    else:
        fail(f"file exists: {f}", "not found")

# ---------------------------------------------------------------------------
# 3. Python 3.11
# ---------------------------------------------------------------------------
major, minor = sys.version_info.major, sys.version_info.minor
if major == 3 and minor == 11:
    ok(f"Python 3.11 ({sys.version.split()[0]})")
else:
    fail("Python 3.11", f"found {major}.{minor}")

# ---------------------------------------------------------------------------
# 4. Poetry installed
# ---------------------------------------------------------------------------
result = subprocess.run(["poetry", "--version"], capture_output=True, text=True)
if result.returncode == 0:
    ok(f"poetry installed ({result.stdout.strip()})")
else:
    fail("poetry installed", "not found in PATH")

# ---------------------------------------------------------------------------
# 5. Key packages importable
# ---------------------------------------------------------------------------
REQUIRED_PACKAGES: list[str] = [
    "fastapi",
    "langchain",
    "langgraph",
    "qdrant_client",
    "neo4j",
    "redis",
    "langfuse",
    "tenacity",
    "pydantic_settings",
]

for pkg in REQUIRED_PACKAGES:
    try:
        importlib.import_module(pkg)
        ok(f"import {pkg}")
    except ImportError as exc:
        fail(f"import {pkg}", str(exc))

# ---------------------------------------------------------------------------
# 6. Docker running + docker-compose available
# ---------------------------------------------------------------------------
docker_ok = subprocess.run(["docker", "info"], capture_output=True).returncode == 0
if docker_ok:
    ok("Docker daemon running")
else:
    fail("Docker daemon running", "docker info returned non-zero")

compose_ok = subprocess.run(["docker", "compose", "version"], capture_output=True).returncode == 0
if compose_ok:
    ok("docker compose available")
else:
    fail("docker compose available", "docker compose version returned non-zero")

# ---------------------------------------------------------------------------
# 7. All 5 containers running
# ---------------------------------------------------------------------------
EXPECTED_CONTAINERS: list[str] = [
    "rag_qdrant",
    "rag_neo4j",
    "rag_redis",
    "rag_prometheus",
    "rag_grafana",
]

if docker_ok:
    ps_result = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
    )
    running = ps_result.stdout.strip().splitlines()
    for name in EXPECTED_CONTAINERS:
        if name in running:
            ok(f"container running: {name}")
        else:
            fail(f"container running: {name}", "not in docker ps output")
else:
    for name in EXPECTED_CONTAINERS:
        fail(f"container running: {name}", "Docker not running")

# ---------------------------------------------------------------------------
# 8. Ports reachable
# ---------------------------------------------------------------------------
REQUIRED_PORTS: list[tuple[str, int]] = [
    ("Qdrant HTTP", 6333),
    ("Neo4j bolt", 7687),
    ("Neo4j HTTP", 7474),
    ("Redis", 6379),
    ("Prometheus", 9090),
    ("Grafana", 3000),
]

for label, port in REQUIRED_PORTS:
    try:
        with socket.create_connection(("localhost", port), timeout=2):
            ok(f"port reachable: {port} ({label})")
    except (ConnectionRefusedError, TimeoutError, OSError) as exc:
        fail(f"port reachable: {port} ({label})", str(exc))

# ---------------------------------------------------------------------------
# 9. Ollama running + models present
# ---------------------------------------------------------------------------
ollama_result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
if ollama_result.returncode == 0:
    ok("Ollama running (ollama list exit 0)")
    ollama_output = ollama_result.stdout.lower()
    if "llama3.1:8b" in ollama_output:
        ok("Ollama model: llama3.1:8b")
    else:
        fail("Ollama model: llama3.1:8b", "not found in ollama list")
    if "nomic-embed-text" in ollama_output:
        ok("Ollama model: nomic-embed-text")
    else:
        fail("Ollama model: nomic-embed-text", "not found in ollama list")
else:
    fail("Ollama running", f"exit code {ollama_result.returncode}")
    fail("Ollama model: llama3.1:8b", "Ollama not running")
    fail("Ollama model: nomic-embed-text", "Ollama not running")

# ---------------------------------------------------------------------------
# 10. Logger: imports + get_correlation_id() returns 36-char string
# ---------------------------------------------------------------------------
try:
    from observability.logger import get_correlation_id, get_logger  # noqa: F401

    cid = get_correlation_id()
    if len(cid) == 36:
        ok(f"logger: get_correlation_id() returns 36-char string (got '{cid}')")
    else:
        fail("logger: get_correlation_id() returns 36-char string", f"got len={len(cid)}")
    ok("logger: imports OK")
except Exception as exc:
    fail("logger: imports OK", str(exc))
    fail("logger: get_correlation_id() returns 36-char string", "import failed")

# ---------------------------------------------------------------------------
# 11. get_settings() loads without error
# ---------------------------------------------------------------------------
try:
    from config.settings import get_settings

    settings = get_settings()
    ok(f"get_settings() loads OK (app_name={settings.app_name!r})")
except Exception as exc:
    fail("get_settings() loads OK", str(exc))

# ---------------------------------------------------------------------------
# 12. Git init with at least one commit
# ---------------------------------------------------------------------------
git_log = subprocess.run(
    ["git", "-C", str(ROOT), "log", "--oneline", "-1"],
    capture_output=True,
    text=True,
)
if git_log.returncode == 0 and git_log.stdout.strip():
    ok(f"git: repo with ≥1 commit ({git_log.stdout.strip()})")
else:
    fail("git: repo with ≥1 commit", "no commits found")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print()
print(f"{'='*60}")
print(f"Results: {GREEN}{len(passed)} passed{RESET}, {RED}{len(failed)} failed{RESET}")
print(f"{'='*60}")

if failed:
    print(f"\n{RED}Failed checks:{RESET}")
    for f_item in failed:
        print(f"  {RED}✗{RESET} {f_item}")
    sys.exit(1)
else:
    print(f"\n{GREEN}All checks passed!{RESET}")
