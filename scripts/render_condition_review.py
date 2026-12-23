from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _context(original: str, removed: str, radius: int = 220) -> tuple[str, str]:
    start = original.index(removed)
    before = original[max(0, start - radius) : start]
    after = original[start + len(removed) : start + len(removed) + radius]
    return before, after


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the private ambiguity review packet")
    parser.add_argument(
        "--input", type=Path, default=Path("artifacts/private/condition_review.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/private/condition_review.md")
    )
    args = parser.parse_args()

    payload = _load(args.input)
    sections: list[str] = []
    for index, task in enumerate(payload.get("tasks", []), start=1):
        original = str(task["original_problem_statement"])
        removed_texts = [str(value) for value in task["removed_texts"]]
        contexts = [_context(original, removed) for removed in removed_texts]
        removed_blocks = "\n\n".join(
            f"Removal {number}:\n\n```text\n{removed.rstrip()}\n```"
            for number, removed in enumerate(removed_texts, start=1)
        )
        context_blocks = "\n\n".join(
            f"Context {number}:\n\n```text\n{before.rstrip()}\n<<< REMOVED >>>\n"
            f"{after.lstrip()}\n```"
            for number, (before, after) in enumerate(contexts, start=1)
        )
        sections.append(
            f"""## {index}. `{task["instance_id"]}`

Candidate rationale: {task["candidate_rationale"]}

Review decision (record in `condition_review.json`): **PENDING**

Confirm both conditions before approval:

- The transformed issue remains solvable without gold-patch or changed-file information.
- The removal creates a plausible specification ambiguity rather than deleting irrelevant text.

### Removed text

{removed_blocks}

### Local context after removal

{context_blocks}

Hashes: clean `{task["clean_problem_sha256"]}`; candidate `{task["candidate_problem_sha256"]}`.
"""
        )

    report = """# TraceCalib-SE Ambiguity Candidate Review

This is a private scientific-review packet. It contains issue text and is intentionally ignored by
Git. Approval is not an authorization checkbox: a named human reviewer must judge each candidate's
solvability and whether it creates a meaningful ambiguity.

For every task, edit `review_fields` in `condition_review.json` to set `status` to `APPROVED`,
`solvable` to `true`, a non-empty `reviewer`, and optional notes. Rejected candidates should use
`REJECTED` with an explanation. Then run `scripts/freeze_condition_manifest.py`; it refuses partial,
anonymous, hash-mismatched, or non-solvable approvals.

""" + "\n".join(sections)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
