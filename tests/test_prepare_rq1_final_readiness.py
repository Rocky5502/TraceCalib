from __future__ import annotations

import pandas as pd

from scripts.prepare_rq1_final_readiness import build_readiness
from tracecalib.analysis.rq1_models import METHOD_FEATURES


def test_build_readiness_marks_all_methods_ready_without_test_outcomes() -> None:
    features = []
    outcomes = []
    for partition in ("train", "calibration"):
        for index in range(6):
            run_id = f"{partition}-{index}"
            outcomes.append(
                {"run_id": run_id, "partition": partition, "resolved": index % 2 == 0}
            )
            for checkpoint in (0.25, 0.5, 0.75, 1.0):
                row = {"run_id": run_id, "partition": partition, "checkpoint": checkpoint}
                for field in set().union(*map(set, METHOD_FEATURES.values())):
                    row[field] = float(index + checkpoint)
                row.update(
                    {
                        "event_count": 1,
                        "input_tokens": 1,
                        "output_tokens": 1,
                    }
                )
                features.append(row)
    payload = build_readiness(pd.DataFrame(features), pd.DataFrame(outcomes))
    assert payload["status"] == "READY"
    assert payload["sealed_test_outcomes_loaded"] is False
    assert all(row["status"] == "READY" for row in payload["methods"].values())
