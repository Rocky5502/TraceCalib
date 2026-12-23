#!/usr/bin/env bash
set -euo pipefail

if [[ ! -f pyproject.toml ]]; then
  echo "Run this script from the TraceCalib repository root." >&2
  exit 1
fi

venv_path=${TRACECALIB_WSL_VENV:-${HOME}/.venvs/tracecalib-se}
mkdir -p "$(dirname "${venv_path}")"
python3 -m venv "${venv_path}"
source "${venv_path}/bin/activate"
export PIP_DEFAULT_TIMEOUT=300
export PIP_RETRIES=10
python -m pip install --upgrade pip setuptools wheel

# Install the CUDA build first. Accelerate then treats this pinned wheel as its
# already-satisfied torch dependency instead of downloading a default CPU wheel.
python -m pip install --upgrade \
  torch==2.12.1 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e '.[dev,ml,local]'

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA smoke test failed: torch.cuda.is_available() is false")
x = torch.arange(8, device="cuda").square().cpu().tolist()
print(
    {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "smoke_result": x,
    }
)
PY

mkdir -p artifacts reports data/raw data/manifests/downloaded results

python scripts/validate_config.py
python scripts/preflight.py --write artifacts/machine_manifest.json
python scripts/check_local_models.py | tee artifacts/local_models.json

echo
printf '%s\n' "Bootstrap complete." "Next:" "  1. inspect artifacts/machine_manifest.json" "  2. inspect artifacts/local_models.json" "  3. configure .env without committing it" "  4. run the pilot readiness gate"
