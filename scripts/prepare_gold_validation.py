from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as parquet


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an isolated one-row SWE-bench gold-validation dataset"
    )
    parser.add_argument("instance_id")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/raw/swebench_verified/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    table = parquet.read_table(args.dataset)
    rows = [row for row in table.to_pylist() if row["instance_id"] == args.instance_id]
    if len(rows) != 1:
        raise SystemExit(f"Expected one row for {args.instance_id}; found {len(rows)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")
    patch_sha256 = hashlib.sha256(rows[0]["patch"].encode()).hexdigest()
    print(
        json.dumps(
            {
                "instance_id": args.instance_id,
                "source_dataset": str(args.dataset),
                "output": str(args.out),
                "row_count": 1,
                "gold_patch_sha256": patch_sha256,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
