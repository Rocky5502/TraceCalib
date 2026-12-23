#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python3 -m venv .venv-agents-wsl
source .venv-agents-wsl/bin/activate
python -m pip install --upgrade pip
shared_site="$("$repo_root/.venv-wsl/bin/python" -c \
  'import site; print(site.getsitepackages()[0])')"
agent_site="$(python -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n' "$shared_site" > "$agent_site/tracecalib-shared-runtime.pth"

python -m pip install --editable external/mini-swe-agent
python -m pip install anthropic tiktoken libcst jsonlines

mkdir -p artifacts/private
python -m pip freeze > artifacts/private/agents-wsl-requirements.txt
git -C external/mini-swe-agent rev-parse HEAD \
  > artifacts/private/mini-swe-agent-runtime-revision.txt
git -C external/Agentless rev-parse HEAD \
  > artifacts/private/agentless-runtime-revision.txt

PYTHONPATH=src python - <<'PY'
import sys

from minisweagent.agents import get_agent

sys.path.insert(0, "external/Agentless")
from agentless.fl.localize import localize_instance
from agentless.repair.repair import process_loc

assert get_agent and localize_instance and process_loc
PY

echo "Agent runtime is ready at .venv-agents-wsl/bin/python"
