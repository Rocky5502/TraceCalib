#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python3 -m venv .venv-harness-wsl
source .venv-harness-wsl/bin/activate
python -m pip install --upgrade pip
shared_site="$("$repo_root/.venv-wsl/bin/python" -c \
  'import site; print(site.getsitepackages()[0])')"
harness_site="$(python -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n' "$shared_site" > "$harness_site/tracecalib-shared-runtime.pth"
if compgen -G 'data/cache/harness_wheels/*.whl' >/dev/null; then
  python -m pip install --no-deps data/cache/harness_wheels/*.whl
fi
python -m pip install --editable external/SWE-bench-compat

mkdir -p artifacts/private
python -m pip freeze > artifacts/private/harness-wsl-requirements.txt
git -C external/SWE-bench-compat rev-parse HEAD \
  > artifacts/private/harness-wsl-revision.txt
python -m swebench.harness.run_evaluation --help >/dev/null

echo "SWE-bench harness runtime is ready at .venv-harness-wsl/bin/python"
