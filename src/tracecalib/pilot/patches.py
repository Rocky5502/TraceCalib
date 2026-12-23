from __future__ import annotations

import re


def canonicalize_patch(patch: str) -> str:
    """Map whitespace-only agent submissions to the harness empty-patch form."""
    return "" if not patch.strip() else patch


def filter_patch_paths(patch: str, excluded: set[str]) -> tuple[str, list[str]]:
    """Remove file sections whose deltas predate the agent trajectory."""
    sections = re.split(r"(?=^diff --git )", patch, flags=re.MULTILINE)
    kept: list[str] = []
    removed: list[str] = []
    for section in sections:
        if not section.strip():
            continue
        match = re.match(r"diff --git a/(.+?) b/(.+?)\n", section)
        if not match:
            kept.append(section)
            continue
        path = match.group(2)
        if path in excluded:
            removed.append(path)
        else:
            kept.append(section)
    return "".join(kept), removed


def recover_file_paths(response: str, known_files: list[str]) -> list[str]:
    """Resolve model-emitted Python filenames against a frozen repository tree."""
    known = set(known_files)
    recovered: list[str] = []
    current_directory = ""
    for raw_line in response.splitlines():
        line = raw_line.strip().strip("`*- ")
        directories = re.findall(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+/", line)
        if directories:
            current_directory = directories[-1]
        candidates = re.findall(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.py", line)
        for candidate in candidates:
            options = [candidate]
            if "/" not in candidate and current_directory:
                options.insert(0, current_directory + candidate)
            for option in options:
                if option in known and option not in recovered:
                    recovered.append(option)
                    break
    return recovered
