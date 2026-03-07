#!/bin/bash
# setup_rag.sh
# Run once from medresearch-rag project root BEFORE starting Claude Code.
# Usage: bash setup_rag.sh

set -e

echo "================================================"
echo "  medresearch-rag — Project Setup"
echo "================================================"
echo ""

# Step 1 — Git init
if [ ! -d ".git" ]; then
  git init
  echo "✓ Git initialised"
else
  echo "✓ Git already initialised"
fi

# Step 2 — Directory structure
mkdir -p \
  api/routes \
  pipeline/ingestion \
  pipeline/retrieval \
  observability \
  config \
  tests/unit \
  tests/integration \
  docker/prometheus \
  scripts \
  data/raw/pubmed \
  data/raw/clinicaltrials \
  data/processed \
  logs \
  utils \
  claude_instructions/rag

echo "✓ Directories created"

# Step 3 — __init__.py in all Python packages
find . -type d \
  ! -path './.git/*' \
  ! -path './data/*' \
  ! -path './logs/*' \
  ! -path './docker/*' \
  ! -path './scripts/*' \
  ! -path './claude_instructions/*' \
  | xargs -I {} touch {}/__init__.py

echo "✓ __init__.py files created"

# Step 4 — .gitignore
cat > .gitignore << 'EOF'
__pycache__/
*.py[cod]
.venv/
venv/
.env
!.env.example
data/raw/
data/processed/
logs/
*.log
.cache/
.vscode/settings.json
.idea/
.DS_Store
.pytest_cache/
htmlcov/
.coverage
EOF

echo "✓ .gitignore created"

# Step 5 — Prometheus config
cat > docker/prometheus/prometheus.yml << 'EOF'
global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: 'medresearch_rag'
    static_configs:
      - targets: ['host.docker.internal:8001']
EOF

echo "✓ Prometheus config created"

# Step 6 — Check prerequisites
echo ""
echo "Checking prerequisites..."

PYTHON_VERSION=$(python --version 2>&1)
if echo "$PYTHON_VERSION" | grep -q "3.11"; then
  echo "✓ $PYTHON_VERSION"
else
  echo "✗ Python 3.11 required. Found: $PYTHON_VERSION"
  echo "  Fix: pyenv install 3.11.9 && pyenv global 3.11.9"
fi

if command -v poetry &> /dev/null; then
  echo "✓ $(poetry --version)"
else
  echo "✗ Poetry not found"
  echo "  Fix: curl -sSL https://install.python-poetry.org | python3 -"
fi

if command -v docker &> /dev/null; then
  echo "✓ $(docker --version)"
else
  echo "✗ Docker not found — install Docker Desktop"
fi

if command -v ollama &> /dev/null; then
  echo "✓ Ollama found"
  ollama list 2>/dev/null | grep -q "llama3.1:8b" && echo "✓ llama3.1:8b available" || echo "⚠ Run: ollama pull llama3.1:8b"
  ollama list 2>/dev/null | grep -q "nomic-embed-text" && echo "✓ nomic-embed-text available" || echo "⚠ Run: ollama pull nomic-embed-text"
else
  echo "✗ Ollama not found — install from ollama.ai"
fi

# Step 7 — Initial git commit
git add -A
git commit -m "chore: initial project structure" 2>/dev/null || true
echo "✓ Initial git commit done"

echo ""
echo "================================================"
echo "  Setup complete. Next steps in order:"
echo "================================================"
echo ""
echo "  1. Copy CLAUDE_RAG_Root.md  → CLAUDE.md (project root)"
echo "  2. Copy phase files         → claude_instructions/rag/"
echo "  3. Copy pyproject.toml      → project root"
echo "  4. Copy utils/retry.py      → utils/"
echo "  5. docker-compose.yml already in project root"
echo "  6. Run: poetry install"
echo "  7. Run: poetry shell"
echo "  8. Run: bash install_scispacy.sh"
echo "  9. Run: docker-compose up -d"
echo " 10. Wait 30s: docker-compose ps (all healthy)"
echo " 11. Open Claude Code in this directory"
echo " 12. Tell Claude Code: Implement phase0_setup using claude_instructions/rag/phase0_setup.md"
echo ""
