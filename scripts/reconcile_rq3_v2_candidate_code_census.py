"""Reproduce the two authorized candidate-code census stops without inference."""

from __future__ import annotations

import argparse
import re
from contextlib import ExitStack
from pathlib import Path

from scripts import run_rq3_v2_cohort_baseline as base
from scripts.preflight_rq3_pro_v2_checkpoint import BASE, docker, start_isolated

RULE = Path("artifacts/protocol_amendments/rq3-v2-candidate-code-census-v1.candidate.json")
AUTH = RULE.with_name("rq3-v2-candidate-code-census-v1.approved.json")
OUT = base.ROOT.parent / "authorized_candidate_code_census_v1"
APPROVED_HASH = "4f7457d9038403c252d782fb9b2a6ce31b49e424dc9f147ab3eb20bf46b99826"
CASES = {
    7: ("rq3_v2_roster07_midpoint_census_stop.json", "lib/ansible/module_utils/__init__.py"),
    10: ("rq3_v2_roster09_11_census_stop.json", "lib/ansible/utils/py3compat.py"),
}
RAW_NAMES = ("output.json", "reward.txt", "run-script-stdout.txt", "run-script-stderr.txt")


def verify_error(raw: str, required: set[str], source: str, added: set[str], kind: str) -> None:
    for path in {test.split("::")[0] for test in required}:
        if not (f"ERROR collecting {path}" in raw or f"ERROR {path}" in raw):
            raise ValueError("The exception does not account for a required test file")
    if kind == "SYNTAX_ERROR":
        frames = re.findall(
            r'(?m)^E\s+File "(/[^"\n]+)", line \d+\s*\nE\s+([^\n]+)\nE\s+\^\s*\nE\s+SyntaxError:',
            raw,
        )
        errors = re.findall(r"(?m)^E\s+(\w*Error):", raw)
        if not frames or errors != ["SyntaxError"] * len(frames):
            raise ValueError("Only the named syntax error is eligible")
        if any(path != "/app/" + source or line.strip() not in added for path, line in frames):
            raise ValueError("Syntax error did not originate in the added task source")
        if len({line.strip() for _, line in frames}) != 1:
            raise ValueError("Multiple changed source lines were implicated")
    elif kind == "DIRECT_CIRCULAR_SELF_IMPORT":
        matches = re.findall(
            r"(?m)^"
            + re.escape(source)
            + r":\d+: in <module>\n\s+(from \S+ import \w+)\nE\s+ImportError: "
            + r"cannot import name '(\w+)' from partially initialized module '([\w.]+)'[^\n]*$",
            raw,
        )
        if not matches or len(re.findall(r"(?m)^E\s+\w*Error:", raw)) != len(matches):
            raise ValueError("The authenticated exception must be one direct circular self-import")
        if any(
            line not in added
            or line != f"from {module} import {symbol}"
            or source != "lib/" + module.replace(".", "/") + "/__init__.py"
            for line, symbol, module in matches
        ):
            raise ValueError(
                "The circular import did not originate in a line added to its own module"
            )
        if len(set(matches)) != 1:
            raise ValueError("Multiple self-imports were implicated")
    else:
        raise ValueError("Error class is outside the approved amendment")


def reproduce(image: str, commit: str, assets: Path, target: Path, patch: Path | None) -> None:
    target.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        cid = start_isolated(stack, image)
        cwd, actual = docker("exec", cid, "/bin/bash", "-c", BASE).splitlines()
        if (cwd, actual) != ("/app", commit):
            raise ValueError("Offline verifier checkout differs from the scope")
        docker("exec", cid, "mkdir", "-p", "/logs/verifier")
        if patch:
            docker("cp", str(patch.resolve()), f"{cid}:/tmp/candidate.diff")
            docker("exec", "-w", cwd, cid, "git", "apply", "/tmp/candidate.diff")
        docker("cp", str(assets.resolve()), f"{cid}:/tests")
        docker(
            "exec",
            "-w",
            cwd,
            cid,
            "/bin/bash",
            "-c",
            "/bin/bash /tests/test.sh >/tmp/tracecalib-census.log 2>&1; "
            "test -s /logs/verifier/output.json && test -s /logs/verifier/reward.txt",
            timeout=300,
        )
        for name in RAW_NAMES:
            (target / name).write_text(
                docker("exec", cid, "cat", f"/logs/verifier/{name}") + "\n", encoding="utf-8"
            )
        (target / "verifier.log").write_text(
            docker("exec", cid, "cat", "/tmp/tracecalib-census.log") + "\n", encoding="utf-8"
        )


def reconcile(position: int) -> dict:
    from scripts.preflight_rq3_pro_v2_verifier import parse_required

    rule, auth = base.read(RULE), base.read(AUTH)

    def digest(path: Path) -> str:
        return base.digest(path.read_bytes())

    if (
        digest(RULE) != APPROVED_HASH
        or auth["candidate_sha256"] != APPROVED_HASH
        or auth["status"] != "AUTHORIZED_OFFLINE_ONLY"
        or digest(base.FROZEN) != rule["baseline_freeze_sha256"]
        or digest(base.COHORT) != rule["cohort_sha256"]
    ):
        raise ValueError("Authorization or frozen inputs changed")
    [case] = [row for row in rule["motivating_cases"] if row["roster_position"] == position]
    name, source = CASES[position]
    audit = Path("artifacts/audits") / name
    instance = base.read(base.FROZEN)["task_order"][position - 1]
    _, task, prompt = base.exact_inputs(instance, rule["baseline_freeze_sha256"])
    if digest(audit) != case["diagnostic_audit_sha256"] or source.removeprefix(
        "lib/"
    ) not in prompt.read_text(encoding="utf-8"):
        raise ValueError("Original evidence or task ownership differs")
    root = base.ROOT / instance
    attempt = root if position == 10 else root / "mid_finish"
    branches = [root] if position == 10 else [attempt / str(b) for b in (512, 1024)]
    graded = branches[0]
    patch = graded / "candidate.diff"
    assets = graded / ("offline_verification" if position == 10 else "grade")
    original = attempt / "acceptance.json"
    prev_audit = base.read(audit)
    source_attempt = prev_audit[
        "roster10_attempt_sha256" if position == 10 else "private_panel_sha256"
    ]
    if (
        digest(original) != source_attempt
        or "Incomplete required-test census" not in (graded / "grade.log").read_text()
        or (assets / "reward.txt").read_text().strip() != "0"
        or digest(assets / "candidate.diff") != case["candidate_sha256"]
    ):
        raise ValueError("The original unscored verifier evidence changed")
    bindings = {}
    for branch in branches:
        native = branch / ("native_receipt.json" if position == 10 else "native_suffix.json")
        if (
            digest(branch / "candidate.diff") != case["candidate_sha256"]
            or base.read(native)["candidate_sha256"] != case["candidate_sha256"]
        ):
            raise ValueError("Offline reuse requires identical recorded candidates")
        names = (
            (
                "native_trajectory.json",
                "terminal_checkpoint.json",
                "half_checkpoint.json",
                "terminal_features.json",
                f"server/{base.MODEL_KEY}.requests.jsonl",
            )
            if position == 10
            else ("trajectory.json", "suffix_requests.jsonl")
        )
        bindings[branch.name] = {n: digest(branch / n) for n in (*names, native.name)}
    entries = base.read(base.VERIFIERS)["entries"][instance]
    if any(digest(assets / n) != r["sha256"] for n, r in entries.items()):
        raise ValueError("Offline verifier assets changed")
    config = base.read(assets / "tests/config.json")
    required = parse_required(config, "fail_to_pass") | parse_required(config, "pass_to_pass")
    original_names = {row["name"] for row in base.read(assets / "output.json")["tests"]}
    if not required or required <= original_names:
        raise ValueError("The original required-test census was not incomplete")
    image = f"{base.REPOSITORY}@{task['image_digest']}"
    folder = OUT / f"roster{position:02d}"
    for mode, candidate in (("candidate", patch), ("pristine", None)):
        reproduce(image, task["base_commit"], assets / "tests", folder / mode, candidate)
    patched, pristine = folder / "candidate", folder / "pristine"
    if (patched / "reward.txt").read_text().strip() != "0" or "RESULT: FAILED" not in (
        patched / "verifier.log"
    ).read_text():
        raise ValueError("Candidate did not reproduce binary reward zero")
    if (
        not required <= {r["name"] for r in base.read(pristine / "output.json")["tests"]}
        or base.read(patched / "output.json")["tests"]
    ):
        raise ValueError("Expected a complete pristine census and an empty patched census")
    chunk = [
        section
        for section in patch.read_text().split("diff --git ")
        if section.startswith(f"a/{source} b/{source}\n")
    ]
    if len(chunk) != 1:
        raise ValueError("The named task source is not part of the original candidate")
    added = {
        line[1:].strip()
        for line in chunk[0].splitlines()
        if line.startswith("+") and not line.startswith("+++")
    }
    verify_error(
        (patched / "run-script-stdout.txt").read_text(),
        required,
        source,
        added,
        case["error_class"],
    )
    verdict = {
        "status": "VERIFIED_AUTHORIZED_CANDIDATE_CODE_CENSUS_FAILURE",
        "classification": rule["reconciled_disposition"],
        "roster_position": position,
        "instance_id": instance,
        "resolved": False,
        "reward": 0,
        "strict_census_eligible": False,
        "candidate_sha256": case["candidate_sha256"],
        "before_sha256": source_attempt,
        "rule_sha256": APPROVED_HASH,
        "approval_sha256": digest(AUTH),
        "diagnostic_audit_sha256": digest(audit),
        "required_tests": len(required),
        "parsed_tests": 0,
        "model_calls_added": 0,
        "error_class": case["error_class"],
        "source_path": source,
        "image": image,
        "base_commit": task["base_commit"],
        "attempt_files_sha256": bindings,
        "fresh_verifier_sha256": {
            mode.name: {p.name: digest(p) for p in sorted(mode.iterdir())}
            for mode in (patched, pristine)
        },
        "checked_at_utc": base.now(),
    }
    base.write_json(folder / "reconciliation.json", verdict)
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("position", type=int, choices=CASES)
    result = reconcile(parser.parse_args().position)
    print(result["status"], result["roster_position"], flush=True)
