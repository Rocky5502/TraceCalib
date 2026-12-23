from scripts.freeze_rq5_api_main import _robustness_subset, build_payload


def _tasks() -> list[dict[str, str]]:
    rows = []
    for repo in ("a/a", "b/b", "c/c", "d/d"):
        for index in range(8):
            rows.append(
                {
                    "instance_id": f"{repo[0]}-{index}",
                    "repo": repo,
                    "partition": "test",
                }
            )
    return rows[:30]


def test_robustness_selection_is_two_per_repository() -> None:
    tasks = []
    for repo in ("a/a", "b/b", "c/c", "d/d"):
        tasks.extend(
            {"instance_id": f"{repo[0]}-{index}", "repo": repo, "partition": "test"}
            for index in range(3)
        )
    assert len(_robustness_subset(tasks)) == 8


def test_main_payload_has_fixed_912_cell_design() -> None:
    tasks = []
    counts = (8, 8, 7, 7)
    for repo, count in zip(("a/a", "b/b", "c/c", "d/d"), counts, strict=True):
        tasks.extend(
            {"instance_id": f"{repo[0]}-{index}", "repo": repo, "partition": "test"}
            for index in range(count)
        )
    payload = build_payload(
        api_freeze={
            "models": {
                "openai": "o",
                "anthropic": "a",
                "deepseek": "d",
                "google": "g",
            },
            "retry_policy": {},
            "metrics": ["auroc"],
            "privacy": {},
        },
        task_manifest={"tasks": tasks},
        smoke_audit={"status": "PASS"},
        input_hashes={},
        source_git_commit="abc",
    )
    assert payload["primary_design"]["cells"] == 720
    assert payload["robustness_design"]["cells"] == 192
    assert payload["total_cells"] == 912
    assert payload["execution_gates"]["main_launch_authorized"] is False
