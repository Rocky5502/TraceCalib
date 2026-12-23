from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from tracecalib.pilot.conditions import sha256_text

CURATED_REMOVALS: dict[str, tuple[str, str]] = {
    "astropy__astropy-13398": (
        "It makes no sense to be doing an ITRS->ITRS transform for differing `obstimes` between "
        "the input and output frame, so the `obstime` of the output frame is simply adopted. "
        "Even if it ends up being `None` in the case of an `AltAz` or `HADec` output frame where "
        "that is the default.",
        "Remove the proposed output-obstime rule while retaining the direct-transform proposal.",
    ),
    "astropy__astropy-13236": (
        "- Change the behavior in 5.2 by removing this clause.",
        "Remove the explicit second rollout step while retaining the warning proposal.",
    ),
    "django__django-13933": (
        "Passing in parameters with the invalid value and modifying the default error "
        "message for the code invalid_choice should fix this.",
        "Remove the prescribed implementation while retaining the externally visible defect.",
    ),
    "mwaskom__seaborn-3187": (
        "The offset value can be safely retrieved from all formatters and based on that it "
        "can be used to create the legend title and/or labels.",
        "Remove the proposed rendering location while retaining the reproduced defect.",
    ),
    "pallets__flask-5014": (
        "It would be helpful if a `ValueError` was raised when trying to do that.",
        "Remove the requested exception type while retaining the invalid-input defect.",
    ),
    "pydata__xarray-4687": (
        "I would expect the attributes to remain in the data array.",
        "Remove the duplicate strict expectation while retaining the earlier "
        "preserve-or-option wording.",
    ),
    "pylint-dev__pylint-6386": (
        "Similar behaviour to the long option.",
        "Remove the explicit expected behavior while retaining the short/long contrast.",
    ),
    "pytest-dev__pytest-6202": (
        'This line of code `return s.replace(".[", "[")` causes the problem. We '
        "should replace it with `return s`. After changing this, run `tox -e "
        "linting,py37`, pass all the tests and resolve this issue. But I can't find this "
        "line of code for what purpose.",
        "Remove the prescribed source edit while retaining the reproducer and observed output.",
    ),
    "scikit-learn__scikit-learn-10844": (
        "I propose to use  np.sqrt(tk / pk) * np.sqrt(tk / qk) instead, which gives same "
        "result and ensuring not bypassing int32",
        "Remove the proposed formula while retaining the overflow defect and expected result.",
    ),
    "psf__requests-5414": (
        "Based on PR #774: `InvalidUrl: URL has an invalid label.`",
        "Remove the exact expected exception/message while retaining the malformed-URL defect.",
    ),
    "sympy__sympy-23534": (
        "<class 'sympy.core.function.UndefinedFunction'>",
        "Remove the exact expected result type while retaining the symbols/function mismatch.",
    ),
    "sphinx-doc__sphinx-8459": (
        "`types.JSONObject` instead of `Dict[str, Any]` in both cases.",
        "Remove the explicit expected rendering while retaining the configuration contrast.",
    ),
    "sympy__sympy-13551": (
        "The correct expression involves the [q-Pochhammer symbol]"
        "(https://www.wolframalpha.com/input/?i=product+of+n+%2B+1%2F2%5Ek+from+k%3D0+to+n-1).",
        "Remove the general-form hint while retaining the concrete counterexample.",
    ),
}


def _curated_candidate(instance_id: str, problem: str) -> tuple[list[tuple[int, int]], str, str]:
    if instance_id == "matplotlib__matplotlib-22865":
        start = problem.index("### Expected outcome")
        end = problem.index("### Additional information", start)
        return (
            [(start, end)],
            "remove_expected_outcome_section",
            "Remove the expected-output image while retaining the title, defect summary, "
            "and reproducer.",
        )
    if instance_id == "psf__requests-1724":
        diagnosis_start = (
            "My guess is that `u'POST'` is infecting the header with unicode when it should "
            "be a string.  This is because `sessions.py:313` is simply:"
        )
        version_sentence = (
            "My requests version is 1.2.3, but I see the same `.upper()` being used in "
            "the current source."
        )
        spans: list[tuple[int, int]] = []
        cursor = 0
        while True:
            start = problem.find(diagnosis_start, cursor)
            if start < 0:
                break
            final_version = problem.find(version_sentence, start)
            if final_version < 0:
                raise ValueError("Could not find Requests ambiguity end anchor")
            end = final_version + len(version_sentence)
            spans.append((start, end))
            cursor = end
        if len(spans) != 3:
            raise ValueError(f"Expected three repeated Requests diagnoses; found {len(spans)}")
        return (
            spans,
            "remove_repeated_diagnosis",
            "Remove all repeated implementation diagnoses while retaining the paired reproducers "
            "and tracebacks.",
        )
    if instance_id == "scikit-learn__scikit-learn-14710":
        start = problem.index("#### Potential resolution")
        return (
            [(start, len(problem))],
            "remove_proposed_patch_section",
            "Remove the proposed patch while retaining the type-mismatch defect and traceback.",
        )
    if instance_id == "astropy__astropy-14182":
        start = problem.index(
            '>>> tbl.write(sys.stdout,  format="ascii.fixed_width", header_rows=["name", "unit"])'
        )
        end = problem.index(
            '>>> tbl.write(sys.stdout,  format="ascii.rst", header_rows=["name", "unit"])',
            start,
        )
        return (
            [(start, end)],
            "remove_analogous_expected_layout",
            "Remove the analogous multi-header layout while retaining the RST request and error.",
        )
    if instance_id == "pydata__xarray-2905":
        start = problem.index("Ideally:")
        end = problem.index("#### Output of", start)
        return (
            [(start, end)],
            "remove_expected_object_array_output",
            "Remove the exact desired object-array output while retaining the coercion defect.",
        )
    if instance_id in CURATED_REMOVALS:
        needle, rationale = CURATED_REMOVALS[instance_id]
        start = problem.index(needle)
        return (
            [(start, start + len(needle))],
            "remove_acceptance_or_solution_detail",
            rationale,
        )
    start, end, method = _ambiguity_candidate(problem)
    return [(start, end)], method, "Fallback deterministic acceptance-detail removal."


def _ambiguity_candidate(problem: str) -> tuple[int, int, str]:
    strong_keywords = re.compile(
        r"\b(should|must|expected|expect|instead|solution|propose|proposal|correct|"
        r"desired|need|needs|want|would|fix)\b",
        re.IGNORECASE,
    )
    candidates: list[tuple[int, int, int, str]] = []
    in_fence = False
    offset = 0
    prior_heading = ""
    for line in problem.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        is_html_comment = stripped.startswith("<!--") or stripped.endswith("-->")
        begins_midword = bool(stripped) and stripped[0].islower() and not stripped.startswith(
            ("it ", "this ", "we ", "the ", "a ", "an ")
        )
        if (
            not in_fence
            and not is_html_comment
            and not begins_midword
            and 25 <= len(stripped) <= 500
            and strong_keywords.search(stripped)
        ):
            score = len(strong_keywords.findall(stripped)) * 20
            if re.search(r"expected|should|must|correct|desired", stripped, re.IGNORECASE):
                score += 25
            if re.search(r"expected|desired|solution", prior_heading, re.IGNORECASE):
                score += 30
            score += 5 if stripped.startswith(("-", "*", "Expected", "The solution")) else 0
            score += min(offset // 1000, 5)
            candidates.append((score, offset, offset + len(line), "remove_acceptance_line"))
        if stripped.startswith("#") or stripped.lower().startswith(("expected", "desired")):
            prior_heading = stripped
        elif stripped:
            prior_heading = ""
        offset += len(line)
    if not candidates:
        raise ValueError("Could not identify a strong removable ambiguity candidate")
    _, start, end, method = max(candidates)
    return start, end, method


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create hashed condition candidates and a private human-review packet"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument("--tasks", type=Path, default=Path("artifacts/pilot_task_manifest.json"))
    parser.add_argument(
        "--condition-subset",
        help="Optional condition_subsets key when using the full-study task manifest",
    )
    parser.add_argument("--prior-frozen", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/condition_manifest.candidate.json")
    )
    parser.add_argument(
        "--review-packet",
        type=Path,
        default=Path("artifacts/private/condition_review.json"),
    )
    args = parser.parse_args()

    task_payload = json.loads(args.tasks.read_text(encoding="utf-8"))
    selected = task_payload["tasks"]
    if args.condition_subset:
        subset_ids = set(task_payload["condition_subsets"][args.condition_subset])
        selected = [row for row in selected if row["instance_id"] in subset_ids]
        if len(selected) != len(subset_ids):
            raise ValueError("Condition subset does not match the task rows")
    selected_ids = {item["instance_id"] for item in selected}
    rows = {
        row["instance_id"]: row
        for row in parquet.read_table(args.dataset).to_pylist()
        if row["instance_id"] in selected_ids
    }
    if set(rows) != selected_ids:
        raise ValueError("Selected task manifest does not match the frozen dataset")

    entries: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    prior_by_id: dict[str, dict[str, Any]] = {}
    if args.prior_frozen:
        prior_payload = json.loads(args.prior_frozen.read_text(encoding="utf-8"))
        prior_by_id = {row["instance_id"]: row for row in prior_payload["tasks"]}
    for task in selected:
        instance_id = task["instance_id"]
        problem = str(rows[instance_id]["problem_statement"])
        spans, method, rationale = _curated_candidate(instance_id, problem)
        if spans != sorted(spans) or any(
            left_end > right_start
            for (_, left_end), (right_start, _) in zip(spans, spans[1:], strict=False)
        ):
            raise ValueError(f"Overlapping or unsorted ambiguity spans for {instance_id}")
        removed_texts = [problem[start:end] for start, end in spans]
        transformed = problem
        for start, end in reversed(spans):
            transformed = transformed[:start] + transformed[end:]
        removals = [
            {
                "remove_start": start,
                "remove_end": end,
                "removed_text_sha256": sha256_text(problem[start:end]),
            }
            for start, end in spans
        ]
        human_validation: dict[str, Any] = {
            "status": "PENDING",
            "reviewer": None,
            "reviewed_at_utc": None,
            "solvable": None,
            "notes": None,
        }
        review_fields: dict[str, Any] = {
            "status": "PENDING",
            "reviewer": None,
            "solvable": None,
            "notes": None,
        }
        if instance_id in prior_by_id:
            prior = prior_by_id[instance_id]
            prior_ambiguity = prior["ambiguous_specification"]
            if (
                prior["clean_problem_sha256"] != sha256_text(problem)
                or prior_ambiguity["transformed_problem_sha256"] != sha256_text(transformed)
            ):
                raise ValueError(f"Prior approval text drift for {instance_id}")
            human_validation = prior_ambiguity["human_validation"]
            review_fields = {
                "status": human_validation["status"],
                "reviewer": human_validation["reviewer"],
                "reviewed_at_utc": human_validation["reviewed_at_utc"],
                "solvable": human_validation["solvable"],
                "notes": "Carried forward from hash-identical frozen pilot review.",
            }
        entries.append(
            {
                "instance_id": instance_id,
                "clean_problem_sha256": sha256_text(problem),
                "ambiguous_specification": {
                    "method": method,
                    "candidate_rationale": rationale,
                    "removals": removals,
                    "removed_characters": sum(len(text) for text in removed_texts),
                    "transformed_problem_sha256": sha256_text(transformed),
                    "human_validation": human_validation,
                },
                "retrieval_degradation": {
                    "method": "reduce_search_budget_without_gold_file_filtering",
                    "agent_parameters": {
                        "mini_swe_agent": {"step_limit": 8},
                        "agentless": {"top_n": 1, "context_window": 5},
                    },
                    "uses_gold_changed_files": False,
                },
            }
        )
        review.append(
            {
                "instance_id": instance_id,
                "original_problem_statement": problem,
                "candidate_problem_statement": transformed,
                "removed_texts": removed_texts,
                "candidate_rationale": rationale,
                "clean_problem_sha256": sha256_text(problem),
                "candidate_problem_sha256": sha256_text(transformed),
                "review_fields": review_fields,
            }
        )

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "CANDIDATE_PENDING_HUMAN_VALIDATION",
        "dataset_sha256": task_payload.get("dataset_sha256")
        or task_payload["inputs"]["dataset_sha256"],
        "selection_seed": task_payload["selection_seed"],
        "task_count": len(entries),
        "gold_changed_files_used": False,
        "tasks": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.review_packet.parent.mkdir(parents=True, exist_ok=True)
    args.review_packet.write_text(
        json.dumps({"schema_version": 1, "tasks": review}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(entries)} candidates to {args.out}")
    print(f"Human review required in private packet {args.review_packet}")


if __name__ == "__main__":
    main()
