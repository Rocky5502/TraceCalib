from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def test_sparse_contract_matches_locked_target_census() -> None:
    contract = json.loads(
        Path("artifacts/protocol_amendments/rq2-sparse-class-contract-v1.json").read_text(
            encoding="utf-8"
        )
    )
    targets = pd.read_parquet(contract["input"]["path"])
    observed = targets.groupby(["final_stage", "partition"]).size().to_dict()
    for label, counts in contract["locked_census"].items():
        assert observed.get((label, "train"), 0) == counts["train"]
        assert observed.get((label, "calibration"), 0) == counts["calibration"]
        assert counts["train"] + counts["calibration"] == counts["total"]
    assert sum(item["total"] for item in contract["locked_census"].values()) == 107


def test_primary_macro_f1_excludes_non_estimable_classes() -> None:
    contract = json.loads(
        Path("artifacts/protocol_amendments/rq2-sparse-class-contract-v1.json").read_text(
            encoding="utf-8"
        )
    )
    classes = contract["primary_estimand"]["macro_f1_denominator_classes"]
    assert classes == ["retrieval", "planning", "execution", "repair"]
    assert contract["locked_census"]["specification"]["total"] == 0
    assert contract["locked_census"]["generation"]["total"] == 2
    assert "unclear_multi_causal" not in classes
