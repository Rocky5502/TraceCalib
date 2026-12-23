from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from tracecalib.pilot.patches import filter_patch_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove pre-existing benchmark-image deltas from a generated prediction"
    )
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", action="append", required=True)
    parser.add_argument("--run-record", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite filtered prediction: {args.out}")

    predictions = json.loads(args.prediction.read_text(encoding="utf-8"))
    if not isinstance(predictions, list) or len(predictions) != 1:
        raise SystemExit("Expected a one-element prediction list")
    original = str(predictions[0].get("model_patch", ""))
    filtered, removed = filter_patch_paths(original, set(args.exclude))
    predictions[0]["model_patch"] = filtered
    args.out.write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")

    if args.run_record:
        raw_record = json.loads(args.run_record.read_text(encoding="utf-8"))
        evaluation_dir = args.run_record.parent / "evaluation"
        prior_summary = evaluation_dir / "summary.json"
        if prior_summary.exists():
            invalid_path = evaluation_dir / "invalid_baseline_contaminated.json"
            invalid = json.loads(prior_summary.read_text(encoding="utf-8")) | {
                "protocol_exclusion_reason": "prediction included benchmark-image baseline delta",
                "excluded_files": removed,
            }
            invalid_path.write_text(json.dumps(invalid, indent=2) + "\n", encoding="utf-8")
            raw_record["protocol_exclusion_prior_evaluation"] = str(invalid_path)
        raw_record.update(
            {
                "prediction_path": str(args.out),
                "submission_sha256": hashlib.sha256(filtered.encode()).hexdigest(),
                "baseline_dirty_files": args.exclude,
                "baseline_filtered_files": removed,
            }
        )
        args.run_record.write_text(json.dumps(raw_record, indent=2) + "\n", encoding="utf-8")

    print(f"removed_files={','.join(removed)}")
    print(f"filtered_patch_empty={not bool(filtered.strip())}")
    print(f"filtered_patch_sha256={hashlib.sha256(filtered.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
