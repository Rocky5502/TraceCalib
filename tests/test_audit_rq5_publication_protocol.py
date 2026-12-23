from pathlib import Path

from scripts.audit_rq5_publication_protocol import audit


def test_publication_matches_canonical_protocol(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    overleaf = repo.parent / "Overleaf/TraceCalib-SE-TOSEM-Overleaf-v7"
    result = audit(repo, overleaf, tmp_path / "audit.md")
    assert result["status"] == "PASS"
    assert all(result["checks"].values())
