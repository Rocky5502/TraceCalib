import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.run_rq5_siliconflow_offline_harness import classify, isolate_docker, produce_report


def test_evaluator_uses_exact_cached_image_without_network() -> None:
    image = "swebench/example:latest"
    digest = "sha256:fixture"
    getter = Mock(return_value=SimpleNamespace(id=digest))
    create = Mock()
    client = SimpleNamespace(
        images=SimpleNamespace(get=getter),
        api=SimpleNamespace(create_container=create, pull=Mock(), build=Mock()),
    )

    with pytest.raises(ValueError, match="differs"):
        isolate_docker(client, image, "sha256:other")
    isolate_docker(client, image, digest)
    getter.assert_called_with(image)
    with pytest.raises(ValueError, match="unexpected Docker image"):
        client.api.create_container(image="other")
    with pytest.raises(ValueError, match="forbids"):
        client.api.pull(image)
    with pytest.raises(ValueError, match="forbids"):
        client.api.build()
    client.api.create_container(image=image, command="fixture", host_config={"NetworkMode": "host"})
    create.assert_called_once_with(
        image=digest, command="fixture", host_config={"NetworkMode": "none"}
    )


@pytest.mark.parametrize(
    ("update", "empty", "expected"),
    [
        ({"completed_ids": ["one"], "resolved_ids": ["one"]}, False, "SCORED_RESOLVED"),
        ({"completed_ids": ["one"]}, False, "SCORED_UNRESOLVED"),
        ({"empty_patch_ids": ["one"]}, True, "SCORED_UNRESOLVED"),
        ({}, False, "HARNESS_INVALID_REPORT"),
        ({"error_ids": ["one"]}, False, "HARNESS_INFRASTRUCTURE_FAILURE"),
        ({"submitted_ids": ["different"]}, False, "HARNESS_INVALID_REPORT"),
        ({"completed_ids": ["one", "one"]}, False, "HARNESS_INVALID_REPORT"),
    ],
)
def test_only_reconciled_reports_become_agent_outcomes(
    update: dict, empty: bool, expected: str
) -> None:
    report = {"submitted_ids": ["one"]} | update
    assert classify(report, "one", empty) == expected


@pytest.mark.skipif(
    os.getenv("TRACECALIB_RUN_DOCKER_FIXTURE") != "1",
    reason="requires the existing WSL harness runtime and cached image",
)
def test_synthetic_empty_report(tmp_path: Path) -> None:
    """Run only the reporting path on synthetic inputs in the real WSL harness runtime."""
    instance = "fixture__synthetic-001"
    run = "non-study-offline-check"
    directory = tmp_path
    dataset = directory / "dataset.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "instance_id": instance,
                    "repo": "astropy/astropy",
                    "version": "5.0",
                    "base_commit": "6ed769d58d89380ebaa1ef52b300691eefda8928",
                    "test_patch": "",
                }
            ]
        ),
        encoding="utf-8",
    )
    prediction = directory / "prediction.json"
    prediction.write_text(
        json.dumps([{"instance_id": instance, "model_name_or_path": "fixture", "model_patch": ""}]),
        encoding="utf-8",
    )
    old_cwd = Path.cwd()
    try:
        produce_report(
            image="swebench/sweb.eval.x86_64.astropy_1776_astropy-13236:latest",
            image_id="sha256:98ecd819c7c599075f8b267aea8b9a4a2df9a558e73e4fb42fd60eb742fe3a7c",
            dataset=dataset,
            prediction=prediction,
            instance_id=instance,
            run_id=run,
            evaluation=directory,
        )
    finally:
        os.chdir(old_cwd)
    report = json.loads((directory / f"fixture.{run}.json").read_bytes())
    assert classify(report, instance, True) == "SCORED_UNRESOLVED"
