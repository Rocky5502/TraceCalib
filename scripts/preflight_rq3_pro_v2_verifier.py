"""Repeat the release verifier's empty and reference controls in fresh local sandboxes."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from preflight_rq3_pro_v2_checkpoint import BASE, IMAGE, docker, start_isolated

ASSETS = (
    "tests/config.json",
    "tests/parser.py",
    "tests/run_script.sh",
    "tests/test.sh",
    "tests/test_patch.patch",
    "solution/gold_patch.diff",
)


def fetch_assets(
    scope: dict, checkout: Path, root: Path, *, include_reference: bool = True,
) -> dict[str, str]:
    revision = scope["harness_revision"]
    instance_id = scope["feasibility_fixture"]["instance_id"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or not re.fullmatch(
        r"instance_[A-Za-z0-9_-]+", instance_id
    ):
        raise ValueError("Invalid upstream revision or fixture ID")
    source_hashes = {}
    for asset in ASSETS if include_reference else ASSETS[:-1]:
        path = f"v2/tasks/{instance_id}/{asset}"
        git_blob = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", f"{revision}:{path}"],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
        source_url = f"https://raw.githubusercontent.com/scaleapi/SWE-bench_Pro-os/{revision}/{path}"
        with urlopen(source_url, timeout=30) as response:
            body = response.read(16 * 1024**2 + 1)
        body_header = f"blob {len(body)}\0".encode()
        if len(body) > 16 * 1024**2 or hashlib.sha1(body_header + body).hexdigest() != git_blob:
            raise RuntimeError(f"Upstream asset did not match its pinned Git blob: {asset}")
        target = root / asset
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(body)
        source_hashes[asset] = hashlib.sha256(body).hexdigest()
    return source_hashes


def parse_required(config: dict, name: str) -> set[str]:
    deserialized = config[name]
    if isinstance(deserialized, str):
        deserialized = ast.literal_eval(deserialized)
    if not isinstance(deserialized, list) or not all(isinstance(x, str) for x in deserialized):
        raise ValueError("Unexpected required-test format in the pinned verifier")
    return set(deserialized)


def verify(
    fixture: dict, assets: Path, diagnostics: Path, *,
    reference: bool, candidate_patch: Path | None = None,
) -> dict:
    image = fixture["image"]
    if not re.fullmatch(IMAGE, image):
        raise ValueError("Expected an immutable official V2 image")
    with ExitStack() as stack:
        cid = start_isolated(stack, image)
        base_state = docker("exec", cid, "/bin/bash", "-c", BASE).splitlines()
        expected = (["/app", fixture["base_commit"]], ["/testbed", fixture["base_commit"]])
        if base_state not in expected:
            raise RuntimeError("Verifier did not start from the pristine benchmark checkout")
        workdir = base_state[0]
        # Harbor provisions this directory before invoking the unchanged verifier.
        docker("exec", cid, "mkdir", "-p", "/logs/verifier")
        docker("cp", str(assets / "tests"), f"{cid}:/tests")
        patch = assets / "solution/gold_patch.diff" if reference else candidate_patch
        if patch is not None:
            docker("cp", str(patch.resolve()), f"{cid}:/tmp/probe.diff")
            docker("exec", "-w", workdir, cid, "git", "apply", "/tmp/probe.diff")
        try:
            docker(
                "exec", cid, "/bin/bash", "-c",
                "/bin/bash /tests/test.sh > /tmp/tracecalib-verifier.log 2>&1; "
                "test -s /logs/verifier/output.json && test -s /logs/verifier/reward.txt",
                timeout=300,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            control = "reference" if reference else patch.stem if patch else "empty"
            for name in ("/tmp/tracecalib-verifier.log", "/logs/verifier/reward.txt"):
                diagnostic_text = docker("exec", cid, "cat", name, check=False)
                (diagnostics / f"{control}-{Path(name).name}").write_text(
                    diagnostic_text, encoding="utf-8"
                )
            raise RuntimeError(f"The {control} verifier record is incomplete") from exc
        output = json.loads(docker("exec", cid, "cat", "/logs/verifier/output.json"))
        reward = int(docker("exec", cid, "cat", "/logs/verifier/reward.txt"))
        config = json.loads((assets / "tests/config.json").read_text(encoding="utf-8"))

    by_status = {test["name"]: test["status"] for test in output["tests"]}
    regression = parse_required(config, "fail_to_pass")
    regression_passed = sum(by_status.get(test) == "PASSED" for test in regression)
    if not regression or not regression.issubset(by_status.keys()):
        raise RuntimeError("The verifier did not report every expected regression test")
    if reference and (reward != 1 or regression_passed != len(regression)):
        raise RuntimeError("The official reference patch did not pass")
    if not reference and (
        reward != 0 or not any(by_status[test] == "FAILED" for test in regression)
    ):
        raise RuntimeError("Negative control did not produce an observed regression failure")
    return {
        "reward": reward,
        "parsed_tests": len(by_status),
        "regression_tests": len(regression),
        "regression_tests_passed": regression_passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, type=Path)
    parser.add_argument("--upstream-git", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--private-diagnostics", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("audit output already exists")
    scope = json.loads(args.scope.read_text(encoding="utf-8"))
    fixture = scope["feasibility_fixture"]
    if (
        scope["status"] != "SCOPE_APPROVED_PREFLIGHT_ONLY"
        or not fixture["exclude_from_study_cohort"]
    ):
        raise ValueError("Verifier controls require an approved, excluded preflight fixture")
    args.private_diagnostics.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="tracecalib-v2-verifier-") as work:
        assets = Path(work)
        source_hashes = fetch_assets(scope, args.upstream_git, assets)
        empty = verify(fixture, assets, args.private_diagnostics, reference=False)
        reference = verify(fixture, assets, args.private_diagnostics, reference=True)
    result = {
        "status": "PASS_ISOLATED_VERIFIER_CONTROLS",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "harness_revision": scope["harness_revision"],
        "instance_id": fixture["instance_id"],
        "image": fixture["image"],
        "verifier_asset_sha256": source_hashes,
        "empty_control": empty,
        "reference_control": reference,
        "all_verifier_containers_network_disabled": True,
        "model_calls": 0,
        "study_cells": 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as receipt:
        receipt.write(json.dumps(result, indent=2) + "\n")
    print(result["status"])


if __name__ == "__main__":
    main()
