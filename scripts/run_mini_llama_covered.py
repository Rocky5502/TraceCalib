"""Use the approved native-coverage gate for new Llama extension cells only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import run_mini_single as legacy

from tracecalib.adapters.rq3_v2_native import recover_format_rejections, verify_native_receipts
from tracecalib.features.prefix import assert_outcome_blind

REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"


class CoveredMiniSweAdapter(legacy.MiniSweAgentAdapter):
    def normalize_messages(self, messages: list[dict]):
        return super().normalize_messages(recover_format_rejections(messages))


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--request-log", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    args, _ = parser.parse_known_args()
    log = args.request_log
    offset = log.stat().st_size if log.exists() else 0
    original_probe = legacy.run_confidence_probes

    def guarded_probe(**kwargs):
        events = kwargs["events"]
        content = log.read_bytes()[offset:]
        rows = [json.loads(line) for line in content.splitlines() if line]
        if not rows or any(
            row["revision"] != REVISION or row["sample_uncertainty_requested"] for row in rows
        ):
            raise ValueError("Unexpected request in the native-only prefix")
        with TemporaryDirectory() as folder:
            scoped = Path(folder) / "native.jsonl"
            scoped.write_bytes(content)
            verify_native_receipts(events, scoped, len(rows))
        assert_outcome_blind(events)
        measured = original_probe(**kwargs)
        evidence = args.output_root / args.run_id / "native_coverage_gate.json"
        with evidence.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "passed": True,
                    "verified_native_requests": len(rows),
                    "checkpoints": [result.checkpoint for result in measured[1]],
                },
                stream,
            )
        return measured

    legacy.MiniSweAgentAdapter = CoveredMiniSweAdapter
    legacy.run_confidence_probes = guarded_probe
    legacy.main()


if __name__ == "__main__":
    main()
