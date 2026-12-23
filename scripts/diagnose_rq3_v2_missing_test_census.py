"""Repeat the pinned offline verifier while preserving its raw test-runner diagnostics."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack

from scripts.preflight_rq3_pro_v2_checkpoint import BASE, docker, start_isolated
from scripts.run_rq3_v2_cohort_baseline import (
    COHORT,
    REPOSITORY,
    ROOT,
    VERIFIERS,
    digest,
    now,
    read,
    write_json,
)

RECORDS = (
    "output.json",
    "reward.txt",
    "run-script-stdout.txt",
    "run-script-stderr.txt",
)


def diagnose(instance: str) -> dict:
    root = ROOT / instance
    attempt = read(root / "acceptance.json")
    grade_log = (root / "grade.log").read_text(encoding="utf-8")
    if (
        attempt["status"] != "UNSCORED_BASELINE_ATTEMPT"
        or "Incomplete required-test census" not in grade_log
        or (root / "candidate.diff").read_bytes().strip()
    ):
        raise ValueError("This diagnostic is limited to the recorded empty-candidate verifier stop")
    [task] = [row for row in read(COHORT)["tasks"] if row["instance_id"] == instance]
    image = f"{REPOSITORY}@{task['image_digest']}"
    source = root / "offline_verification"
    target = root / "offline_census_diagnostic"
    entries = read(VERIFIERS)["entries"][instance]
    copies = {name: (source / name).read_bytes() for name in entries}
    if any(digest(value) != entries[name]["sha256"] for name, value in copies.items()):
        raise ValueError("A staged verifier input differs from the original frozen bytes")
    target.mkdir(exist_ok=False)
    (target / "tests").mkdir()
    for name, body in copies.items():
        (target / name).write_bytes(body)
    with ExitStack() as stack:
        cid = start_isolated(stack, image)
        cwd, sha = docker("exec", cid, "/bin/bash", "-c", BASE).splitlines()
        if sha != task["base_commit"]:
            raise ValueError("Offline diagnostic did not start at the pinned clean checkout")
        docker("exec", cid, "mkdir", "-p", "/logs/verifier")
        docker("cp", str((target / "tests").resolve()), f"{cid}:/tests")
        docker(
            "exec",
            "-w",
            cwd,
            cid,
            "/bin/bash",
            "-c",
            "/bin/bash /tests/test.sh >/tmp/tracecalib-census.log 2>&1; "
            "test -r /logs/verifier/output.json && test -r /logs/verifier/reward.txt",
            timeout=300,
        )
        for name in RECORDS:
            value = docker("exec", cid, "cat", f"/logs/verifier/{name}")
            (target / name).write_text(value + "\n", encoding="utf-8", newline="\n")
        trace = docker("exec", cid, "cat", "/tmp/tracecalib-census.log")
        (target / "verifier.log").write_text(trace + "\n", encoding="utf-8", newline="\n")
    return {
        "status": "OFFLINE_TEST_CENSUS_DIAGNOSTIC",
        "instance_id": instance,
        "checked_at_utc": now(),
        "image": image,
        "original_attempt_sha256": digest((root / "acceptance.json").read_bytes()),
        "parsed_tests": len(json.loads((target / "output.json").read_bytes())["tests"]),
        "official_reward": (target / "reward.txt").read_text(encoding="utf-8").strip(),
        "artifacts": {
            name: digest((target / name).read_bytes()) for name in (*RECORDS, "verifier.log")
        },
        "study_cells_scored": 0,
        "model_calls": 0,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("instance_id")
    args = cli.parse_args()
    record = diagnose(args.instance_id)
    write_json(ROOT / args.instance_id / "offline_census_diagnostic.json", record)
    print(record["status"])
