from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

TEXT_SUFFIXES = {
    ".cfg",
    ".csv",
    ".env",
    ".ini",
    ".json",
    ".jsonl",
    ".md",
    ".ps1",
    ".py",
    ".sh",
    ".tex",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
STRONG_SECRET_PATTERNS = {
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "huggingface_token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    "anthropic_key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    "assigned_secret": re.compile(
        r"\b(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|DEEPSEEK_API_KEY|GEMINI_API_KEY|"
        r"SILICONFLOW_API_KEY|HF_TOKEN)"
        r"\s*=\s*[^.\s][^\s]{7,}",
        re.IGNORECASE,
    ),
}


def repository_candidates(repo: Path) -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    relative_paths = [
        Path(value.decode("utf-8", errors="surrogateescape"))
        for value in result.stdout.split(b"\0")
        if value
    ]
    return sorted(repo / path for path in relative_paths)


def scan_paths(repo: Path, paths: list[Path]) -> dict[str, object]:
    findings: list[dict[str, str]] = []
    scanned = 0
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if path.stat().st_size > 10 * 1024 * 1024:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        scanned += 1
        for label, pattern in STRONG_SECRET_PATTERNS.items():
            if pattern.search(text):
                findings.append(
                    {"path": path.relative_to(repo).as_posix(), "pattern": label}
                )
    return {
        "schema_version": 1,
        "scanned_at_utc": datetime.now(UTC).isoformat(),
        "scope": "tracked_and_nonignored_untracked_text_files",
        "files_scanned": scanned,
        "finding_count": len(findings),
        "findings": findings,
        "passed": not findings,
        "note": "Findings contain path and pattern class only; secret values are never emitted.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fail closed on strong credential patterns before a frozen-study launch"
    )
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    repo = args.repo.resolve()
    payload = scan_paths(repo, repository_candidates(repo))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
