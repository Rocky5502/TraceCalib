import json
from pathlib import Path

from scripts.finalize_rq2_human_targets import build


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_build_requires_exact_disagreement_coverage(tmp_path):
    a, b, j = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "j.jsonl"
    agreement = tmp_path / "agreement.json"
    rows_a, rows_b = [], []
    for i in range(127):
        packet = f"RQ2-PKT-{i:04d}"
        a_label = "planning"
        b_label = "retrieval" if i < 40 else "planning"
        base = {"packet_id": packet, "confidence": "high", "evidence_event_ids": [f"{packet}-E001"]}
        rows_a.append({**base, "primary_stage": a_label})
        rows_b.append({**base, "primary_stage": b_label})
    _write_jsonl(a, rows_a); _write_jsonl(b, rows_b)
    _write_jsonl(j, [{"packet_id": f"RQ2-PKT-{i:04d}", "adjudicated_label": "planning", "confidence": "HIGH", "rationale": "Human decision.", "adjudicated_at_utc": "2026-01-01T00:00:00Z"} for i in range(40)])
    agreement.write_text(json.dumps({"disagreement_count": 40, "adjudication_performed": False}), encoding="utf-8")
    out = tmp_path / "out"
    result = build(a, b, j, agreement, out)
    assert result["status"] == "PASS"
    final = [json.loads(line) for line in (out / "final_stage_targets.jsonl").read_text().splitlines()]
    assert len(final) == 127
    assert sum(row["resolution_source"] == "human_adjudication" for row in final) == 40
    assert sum(row["resolution_source"] == "reviewer_exact_match" for row in final) == 87
