from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from huggingface_hub import scan_cache_dir
from huggingface_hub.errors import CacheNotFound

from tracecalib.config import load_yaml


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    ok: bool
    required: bool
    detail: str


@dataclass(frozen=True, slots=True)
class ReadinessReport:
    decision: str
    checks: tuple[Check, ...]

    @property
    def ready(self) -> bool:
        return all(check.ok for check in self.checks if check.required)

    def as_dict(self) -> dict[str, object]:
        return {
            "decision": self.decision,
            "ready": self.ready,
            "checks": [asdict(check) for check in self.checks],
        }


def _command_ok(command: list[str]) -> bool:
    try:
        result = subprocess.run(command, capture_output=True, timeout=20, check=False)
    except (FileNotFoundError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, object] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def assess_readiness(root: str | Path = ".") -> ReadinessReport:
    project = Path(root)
    models = load_yaml(project / "configs/models.yaml")["local_models"]
    agents = load_yaml(project / "configs/agents.yaml")["agents"]
    datasets = load_yaml(project / "configs/datasets.yaml")["datasets"]
    checks: list[Check] = []

    docker_ok = bool(shutil.which("docker")) and _command_ok(["docker", "info"])
    checks.append(Check("docker_server", docker_ok, True, "required by SWE-bench harness"))

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
    except Exception:
        cuda_ok = False
    checks.append(Check("torch_cuda", cuda_ok, True, "local model inference requires CUDA"))

    try:
        cache = scan_cache_dir()
        cached = {repo.repo_id: repo for repo in cache.repos if repo.repo_type == "model"}
    except CacheNotFound:
        cached = {}
    for key in ("qwen3_8b", "mistral_7b_instruct_v03"):
        spec = models[key]
        repo = cached.get(spec["model_id"])
        revisions = {rev.commit_hash for rev in repo.revisions} if repo else set()
        ok = spec["revision"] in revisions
        checks.append(Check(f"model_{key}", ok, True, f"expected revision {spec['revision']}"))

        smoke_path = project / "artifacts" / "smoke" / f"{key}.json"
        smoke = _load_json(smoke_path)
        smoke_ok = bool(
            smoke
            and smoke.get("status") == "PASS"
            and smoke.get("model_id") == spec["model_id"]
            and smoke.get("revision") == spec["revision"]
            and smoke.get("local_files_only") is True
            and smoke.get("response") == "TRACE_SMOKE_OK"
        )
        checks.append(
            Check(
                f"smoke_{key}",
                smoke_ok,
                True,
                f"offline strict-sentinel inference record at {smoke_path}",
            )
        )

    gemma = models["gemma_3_12b_it"]
    checks.append(
        Check(
            "model_gemma_3_12b_it",
            gemma["model_id"] in cached,
            False,
            "optional in pilot only when stable; required before three-family RQ5",
        )
    )

    dataset_spec = datasets["swebench_verified"]
    dataset_file = project / "data/raw/swebench_verified/data/test-00000-of-00001.parquet"
    expected_hash = dataset_spec["known_file_sha256"]["data/test-00000-of-00001.parquet"]
    dataset_ok = dataset_file.is_file() and _sha256(dataset_file) == expected_hash
    checks.append(Check("swebench_verified_dataset", dataset_ok, True, "pinned parquet + SHA256"))

    for name, spec in agents.items():
        checks.append(
            Check(f"{name}_revision", bool(spec.get("revision")), True, "exact SHA required")
        )

    harness = load_yaml(project / "configs/agents.yaml").get("benchmark_harness", {})
    roots = {
        "mini_swe_agent_checkout": os.getenv("MINI_SWE_AGENT_ROOT")
        or str(project / agents["mini_swe_agent"]["local_path"]),
        "agentless_checkout": os.getenv("AGENTLESS_ROOT")
        or str(project / agents["agentless"]["local_path"]),
        "swebench_checkout": os.getenv("SWEBENCH_ROOT")
        or str(project / harness.get("local_path", "external/SWE-bench")),
    }
    for name, value in roots.items():
        checks.append(
            Check(name, bool(value and Path(value).is_dir()), True, "set path to pinned checkout")
        )

    gold_path = project / "artifacts" / "gold_validation.json"
    gold = _load_json(gold_path)
    gold_ok = bool(
        gold
        and gold.get("status") == "PASS"
        and gold.get("instance_id") == "astropy__astropy-13236"
        and gold.get("resolved") is True
        and gold.get("error_instances") == 0
        and gold.get("harness_revision") == harness.get("revision")
        and gold.get("image_manifest_digest")
        == "sha256:98ecd819c7c599075f8b267aea8b9a4a2df9a558e73e4fb42fd60eb742fe3a7c"
    )
    checks.append(
        Check(
            "swebench_gold_patch_validation",
            gold_ok,
            True,
            f"one frozen-dataset gold patch must resolve under the pinned harness: {gold_path}",
        )
    )

    required_ok = all(check.ok for check in checks if check.required)
    return ReadinessReport(decision="GO" if required_ok else "NO-GO", checks=tuple(checks))
