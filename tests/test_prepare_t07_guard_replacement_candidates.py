from scripts.prepare_t07_guard_replacement_candidates import build


def test_builds_non_executable_same_repository_candidates() -> None:
    reconciliation = {
        "tranche_id": "T07",
        "unresolved_guard_stops": 1,
        "cases": [
            {
                "classification": "D",
                "condition": "clean",
                "run_id": "run-1",
                "task": "repo__source",
                "repository": "repo/project",
                "model": "model",
                "agent": "agentless",
                "seed": 1,
                "candidates": [
                    {"instance_id": "repo__candidate", "final_eligibility": "unscreened_candidate"}
                ],
            }
        ],
    }
    reserve = {
        "sources": [
            {
                "source_instance_id": "repo__source",
                "ordered_reserve": [
                    {
                        "instance_id": "repo__candidate",
                        "repo": "repo/project",
                        "reserve_position": 1,
                    }
                ],
            }
        ]
    }

    payload = build(reconciliation, reserve)

    assert payload["status"] == "CANDIDATE_PENDING_TECHNICAL_SCREEN_NOT_FROZEN"
    assert payload["positions"][0]["candidate_instance_id"] == "repo__candidate"
    assert payload["replacement_execution_permitted"] is False
    assert payload["outcomes_loaded"] is False
