"""Deterministically replay the context construction that failed for astropy-13977."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pyarrow.parquet as parquet

from tracecalib.pilot.conditions import apply_condition, load_condition_manifest


def main() -> None:
    sys.path.insert(0, str(Path("external/Agentless").resolve()))
    from agentless.fl import FL as agentless_fl
    from agentless.fl.FL import LLMFL
    from agentless.repair.repair import construct_topn_file_context
    from agentless.util.api_requests import num_tokens_from_messages
    from agentless.util.preprocess_data import (
        filter_none_python,
        filter_out_test_files,
        get_repo_files,
    )

    instance_id = "astropy__astropy-13977"
    rows = parquet.read_table(
        "data/raw/swebench_verified/data/test-00000-of-00001.parquet"
    ).to_pylist()
    instance = next(row for row in rows if row["instance_id"] == instance_id)
    instance, _ = apply_condition(
        instance,
        "ambiguous_specification",
        load_condition_manifest(Path("artifacts/study_condition_manifest.amendment02.json")),
    )
    structure = json.loads(
        Path(f"data/cache/agentless_structures/{instance_id}.json").read_text()
    )["structure"]
    filter_none_python(structure)
    filter_out_test_files(structure)
    files = [
        "astropy/units/quantity.py",
        "astropy/units/core.py",
        "astropy/units/equivalencies.py",
    ]
    coarse = {
        files[0]: ["function: __array_ufunc__", "class: Quantity", "function: _condition_arg"],
        files[1]: ["function: _condition_arg"],
        files[2]: [],
    }

    class QuietLogger:
        def info(self, *_args: object, **_kwargs: object) -> None:
            return None

    agentless_fl.MAX_CONTEXT_LENGTH = 12_000
    localizer = LLMFL(
        instance_id,
        structure,
        instance["problem_statement"],
        "Qwen/Qwen3-8B",
        "openai",
        QuietLogger(),
    )
    repo_files = get_repo_files(structure, files)
    remaining = copy.deepcopy(coarse)
    counts = []
    while remaining:
        content, _ = construct_topn_file_context(
            remaining,
            files,
            repo_files,
            structure,
            context_window=5,
            loc_interval=True,
            add_space=False,
            sticky_scroll=False,
            no_line_number=False,
        )
        prompt = localizer.obtain_relevant_code_combine_top_n_prompt.format(
            problem_statement=instance["problem_statement"], file_contents=content
        )
        counts.append(
            {
                "remaining_files": list(remaining),
                "serialized_input_tokens": num_tokens_from_messages(
                    prompt, localizer.model_name
                ),
            }
        )
        remaining.popitem()
    raised = None
    try:
        localizer.localize_line_from_coarse_function_locs(
            files,
            copy.deepcopy(coarse),
            5,
            False,
            False,
            False,
            mock=True,
        )
    except ValueError as exc:
        raised = str(exc)
    print(
        json.dumps(
            {
                "instance_id": instance_id,
                "condition": "ambiguous_specification",
                "frozen_cap": 12_000,
                "runtime_selected_files": files,
                "token_counts_after_each_reduction": counts,
                "reproduced_exception": raised,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
