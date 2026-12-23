"""Prepare outcome-blind condition candidates for human review, without authorizing runs."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from scripts.freeze_rq5_siliconflow_tranche01 import (
    AMENDMENT,
    CONDITIONS,
    CONDITIONS_SHA256,
    checked_bytes,
)
from scripts.prepare_rq5_siliconflow_tranche import DATASET, PUBLIC_FIELDS
from tracecalib.instrumentation.redaction import redact_text
from tracecalib.pilot.conditions import sha256_text

# Start anchor, exclusive end anchor (None means EOF), and the context kept for review.
EDITS = {
    "astropy__astropy-7166": (
        "Inside the InheritDocstrings metaclass",
        None,
        "Retains the affected metaclass, property case, and docstring-inheritance symptom. "
        "The candidate is unusually terse and needs an explicit solvability check.",
    ),
    "psf__requests-2317": (
        "I'm not sure if this is a bug with neutronclient",
        "Also, I tried in python2.6",
        "Retains the byte-valued method example, observed string conversion and versions. "
        "Withholds the proposed behavior for the request method.",
    ),
    "sphinx-doc__sphinx-10673": (
        "**Describe the solution you'd like**",
        None,
        "Retains the generated-document entries, failing directive and build warnings. "
        "Withholds the explicit no-warning acceptance criterion and repeated directive.",
    ),
    "sphinx-doc__sphinx-7910": (
        "And the root cause of the issue is in this line of code:",
        "### Environment info",
        "Retains the decorated constructor, Sphinx option, wraps usage and observed omission. "
        "Withholds the proposed implementation diagnosis.",
    ),
    "sphinx-doc__sphinx-8551": (
        "**Expected behavior**",
        "**Environment info**",
        "Retains the explicit and implicit cross-reference examples and the warnings. "
        "Withholds the explicit expected resolution rule.",
    ),
    "sympy__sympy-13372": (
        "Based on the code, I think the elif clauses",
        None,
        "Retains both argument orders, the comparison output and the error stack. "
        "Withholds the suggested exception-handling change.",
    ),
    "sympy__sympy-13852": (
        "The answer should be -log(2)**2/2 + pi**2/12",
        "```",
        "Retains the unevaluated polylog input and output. Withholds the exact closed form "
        "and its demonstration. The separate branch discussion remains as in the source.",
    ),
    "sympy__sympy-18211": (
        "Here `solveset` raises `NotImplementedError`",
        "_Originally posted by",
        "Retains the equation reproducer, observed exception and expected return type in "
        "the title. Withholds the fully specified expected object.",
    ),
    "sympy__sympy-20428": (
        "Looking at the underlying DMP,",
        None,
        "Retains the reproducer, contradictory zero checks and downstream errors. "
        "Withholds the proposed internal representation and the exact comparison example.",
    ),
    "sympy__sympy-24066": (
        ", but it should be Dimension(1)",
        "```",
        "Retains the executable example, the intermediate dimensionless assertion and the "
        "observed ValueError. Withholds the exact dimension in the requested outcome.",
    ),
}


def propose(problem: str, start_anchor: str, end_anchor: str | None) -> tuple[int, int, str]:
    if problem.count(start_anchor) != 1:
        raise ValueError("Candidate start anchor missing or duplicated")
    start = problem.index(start_anchor)
    end = len(problem)
    if end_anchor is not None:
        end = problem.index(end_anchor, start + len(start_anchor))
        while end > start and problem[end - 1] in "\r\n":
            end -= 1
    revised = problem[:start] + problem[end:]
    # The source may already have an unclosed fence. The proposed omission may remove it.
    if not revised.strip() or (revised.count("```") % 2 and not problem.count("```") % 2):
        raise ValueError("Candidate is empty or introduces an unclosed code fence")
    return start, end, revised


def prepare(repo: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    amendment_bytes, amendment_hash = checked_bytes(repo / AMENDMENT)
    amendment = json.loads(amendment_bytes)
    design = amendment["design"]
    task_path = Path(design["task_source"])
    task_bytes, task_hash = checked_bytes(repo / task_path, design["task_source_sha256"])
    task_rows = json.loads(task_bytes)["tasks"]
    tasks = {row["instance_id"]: row for row in task_rows}
    condition_bytes, condition_hash = checked_bytes(repo / CONDITIONS, CONDITIONS_SHA256)
    conditions = json.loads(condition_bytes)
    if len(tasks) != len(task_rows) or len(tasks) != design["task_count"]:
        raise ValueError("Frozen task census differs")
    if conditions["status"] != "HUMAN_VALIDATED_FROZEN" or conditions["gold_changed_files_used"]:
        raise ValueError("Base conditions are not eligible")
    by_id = {row["instance_id"]: row for row in conditions["tasks"]}
    covered = {
        key
        for key in tasks.keys() & by_id.keys()
        if all(
            by_id[key].get(condition) for condition in design["conditions"] if condition != "clean"
        )
        and by_id[key]["ambiguous_specification"]["human_validation"]["status"] == "APPROVED"
    }
    if tasks.keys() - covered != EDITS.keys():
        raise ValueError("Prospective candidates differ from the frozen coverage gap")
    retrieval_rows = {
        json.dumps(by_id[key]["retrieval_degradation"], sort_keys=True) for key in covered
    }
    if len(retrieval_rows) != 1:
        raise ValueError("Covered tasks do not share one frozen retrieval degradation policy")
    retrieval = json.loads(retrieval_rows.pop())
    if retrieval["uses_gold_changed_files"] or set(retrieval["agent_parameters"]) != set(
        design["agents"]
    ):
        raise ValueError("Frozen retrieval policy differs from the public agent contract")

    public_rows = parquet.read_table(
        repo / DATASET, columns=PUBLIC_FIELDS, filters=[("instance_id", "in", sorted(EDITS))]
    ).to_pylist()
    if (
        len(public_rows) != len(EDITS)
        or {row["instance_id"] for row in public_rows} != EDITS.keys()
    ):
        raise ValueError("Public projection must contain exactly one row for every candidate")

    result = []
    private = []
    for number, row in enumerate(sorted(public_rows, key=lambda item: item["instance_id"]), 1):
        key = row["instance_id"]
        if (row["repo"], row["base_commit"]) != (tasks[key]["repo"], tasks[key]["base_commit"]):
            raise ValueError(f"Public row does not match the frozen task: {key}")
        problem = row["problem_statement"]
        if redact_text(problem) != problem:
            raise ValueError(
                f"Public issue resembles a credential and requires separate review: {key}"
            )
        start_anchor, end_anchor, rationale = EDITS[key]
        try:
            start, end, transformed = propose(problem, start_anchor, end_anchor)
        except ValueError as error:
            raise ValueError(f"{key}: {error}") from error
        record = {
            "candidate_id": f"SF-COND-{number:02d}",
            "instance_id": key,
            "repository": row["repo"],
            "base_commit": row["base_commit"],
            "clean_problem_sha256": sha256_text(problem),
            "ambiguous_specification": {
                "method": "remove_acceptance_or_solution_detail",
                "candidate_rationale": rationale,
                "removals": [
                    {
                        "remove_start": start,
                        "remove_end": end,
                        "removed_text_sha256": sha256_text(problem[start:end]),
                    }
                ],
                "transformed_problem_sha256": sha256_text(transformed),
                "human_validation": {
                    "status": "PENDING",
                    "reviewer": None,
                    "reviewed_at_utc": None,
                },
            },
            "retrieval_degradation": retrieval,
        }
        result.append(record)
        private.append(
            {
                **record,
                "original_issue": problem,
                "candidate_issue": transformed,
                "removed_text": problem[start:end],
            }
        )

    return {
        "schema_version": 1,
        "status": "CANDIDATES_PENDING_HUMAN_REVIEW_NOT_FROZEN",
        "input_sha256": {
            AMENDMENT.as_posix(): amendment_hash,
            CONDITIONS.as_posix(): condition_hash,
            task_path.as_posix(): task_hash,
        },
        "public_projection": PUBLIC_FIELDS,
        "frozen_tasks": len(tasks),
        "already_covered_tasks": len(covered),
        "pending_candidate_tasks": len(result),
        "affected_future_cells": len(result)
        * (len(design["conditions"]) - 1)
        * len(design["agents"])
        * len(amendment["models"])
        * design["replicates"],
        "run_or_scale_authorized": False,
        "tasks": result,
    }, private


def review_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# SiliconFlow scale condition review",
        "",
        "Human confirmation is required. Compare the proposed prompt with the original "
        "using the diff. Decide whether the task is still solvable under the original intended "
        "behavior after the omission. Use `SF-COND-NN → SOLVABLE`, `REVISE`, or `UNSOLVABLE`, "
        "with a short reason for the latter two. A review decision does not authorize execution.",
    ]
    for row in rows:
        original, proposal = row["original_issue"], row["candidate_issue"]
        diff = "\n".join(
            difflib.unified_diff(
                original.splitlines(),
                proposal.splitlines(),
                fromfile="original",
                tofile="candidate",
                n=2,
                lineterm="",
            )
        )
        lines.extend(
            [
                "",
                f"## {row['candidate_id']} | {row['instance_id']}",
                "",
                row["ambiguous_specification"]["candidate_rationale"],
                "",
                "````diff",
                diff,
                "````",
                "",
                "<details><summary>Full candidate prompt</summary>",
                "",
                "````text",
                proposal.rstrip(),
                "````",
                "",
                "</details>",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit, private = prepare(args.repo)
    private_root = args.repo / "artifacts/private/protocol_amendments"
    private_root.mkdir(parents=True, exist_ok=True)
    detail = private_root / "rq5_siliconflow_scale_condition_review.json"
    detail_bytes = (json.dumps(private, ensure_ascii=False, indent=2) + "\n").encode()
    detail.write_bytes(detail_bytes)
    audit["private_review_packet_sha256"] = hashlib.sha256(detail_bytes).hexdigest()
    review_bytes = review_markdown(private).encode()
    (private_root / "RQ5_SILICONFLOW_SCALE_CONDITION_REVIEW.md").write_bytes(review_bytes)
    audit["private_review_markdown_sha256"] = hashlib.sha256(review_bytes).hexdigest()
    args.out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"{audit['status']}: {audit['pending_candidate_tasks']} tasks")


if __name__ == "__main__":
    main()
