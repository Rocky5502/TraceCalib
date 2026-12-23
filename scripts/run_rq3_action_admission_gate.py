"""Freeze and run one local TRAIN-only format admission gate for prospective RQ3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import time
from contextlib import ExitStack
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import httpx

from scripts import run_scientific_pilot as runtime
from scripts.run_full_study import resolve_model_source
from scripts.run_rq3_real_action_smoke import _directive
from tracecalib.config import load_yaml
from tracecalib.control.rq3 import ResourceUsage
from tracecalib.control.rq3_action_recovery import ActionReply, admit_action

MODEL_KEY = "mistral_7b_instruct_v03"
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"
CONTEXT = 32_768
PORT = 8001
TIMEOUT = 120
QUOTE = ResourceUsage(input_tokens=CONTEXT, output_tokens=512, wall_seconds=TIMEOUT + 5)
BUDGET = ResourceUsage(input_tokens=2 * CONTEXT, output_tokens=1024, wall_seconds=2 * (TIMEOUT + 5))
BASE = Path("artifacts/private/rq3_action_admission_train_gate_v1")
FROZEN = Path("artifacts/protocol_amendments/rq3-mini-action-admission-train-gate-v1.json")
REPLAY = Path("artifacts/audits/rq3_action_recovery_train_replay_20261202.json")
OLD_STOP = Path("artifacts/rq3/action_smokes/terminal_disposition.json")
SOURCE_INPUTS = (
    Path(__file__).resolve().relative_to(Path(__file__).resolve().parents[1]),
    Path("src/tracecalib/control/rq3_action_recovery.py"),
    Path("src/tracecalib/control/rq3.py"),
    Path("src/tracecalib/providers/chat_messages.py"),
    Path("scripts/serve_local_openai.py"),
    Path("scripts/run_scientific_pilot.py"),
    Path("scripts/run_rq3_real_action_smoke.py"),
    Path("scripts/run_full_study.py"),
    Path("configs/models.yaml"),
    Path("artifacts/frozen/rq3_policy_calibration.966.resource-amended.json"),
    REPLAY,
    OLD_STOP,
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True).encode()


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _select_prefix() -> tuple[dict, list[dict[str, str]]]:
    replay = json.loads(REPLAY.read_bytes())
    if replay["status"] != "PASS_OFFLINE" or replay["partition"] != "train":
        raise ValueError("expected the frozen TRAIN parser replay")
    row = min(
        (r for r in replay["rows"] if r["model_id"] == MODEL),
        key=lambda r: digest(r["run_id"].encode()),
    )
    raw = (Path("artifacts/runs") / row["run_id"] / "native_trajectory.json").read_bytes()
    if digest(raw) != row["native_trajectory_sha256"]:
        raise ValueError("TRAIN fixture trajectory hash changed")

    prefix = []
    action_count = 0
    for msg in json.loads(raw.decode("utf-8-sig"))["messages"]:
        if msg["role"] not in {"system", "user", "assistant"}:
            break
        content = msg["content"]
        if not isinstance(content, str):
            raise ValueError("TRAIN fixture contains a non-text message")
        prefix.append({"role": msg["role"], "content": content})
        extra = msg.get("extra") or {}
        if msg["role"] == "assistant" and len(extra.get("actions", [])) == 1:
            action_count += 1
        if action_count == 2 and msg["role"] == "user" and "raw_output" in extra:
            return row, prefix
    raise ValueError("TRAIN fixture does not contain two observed command steps")


def freeze() -> str:
    row, prefix = _select_prefix()
    frozen = {
        "schema_version": 1,
        "scope": "post_confirmatory_train_action_format_feasibility_only",
        "frozen_at_utc": now(),
        "partition": "train",
        "model": MODEL,
        "revision": REVISION,
        "source_run_id": row["run_id"],
        "source_trajectory_sha256": row["native_trajectory_sha256"],
        "source_prefix_sha256": digest(canonical(prefix)),
        "source_selection": "lowest TRAIN Mistral replay run-ID hash, first two observations",
        "seed": 20260825,
        "temperature": 0.0,
        "max_model_calls": 2,
        "budget": asdict(BUDGET),
        "per_call_reservation": asdict(QUOTE),
        "action_dispatch_allowed": False,
        "intervention_cells_allowed": False,
        "input_sha256": {p.as_posix(): digest(p.read_bytes()) for p in SOURCE_INPUTS},
    }
    with FROZEN.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(frozen, indent=2) + "\n")
    return digest(FROZEN.read_bytes())


def _record(path: Path, event: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({"at": now(), **event}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def execute(manifest_sha256: str) -> dict:
    frozen_bytes = FROZEN.read_bytes()
    if digest(frozen_bytes) != manifest_sha256:
        raise ValueError("live feasibility requires the exact frozen manifest digest")
    frozen = json.loads(frozen_bytes)
    if any(digest(Path(p).read_bytes()) != h for p, h in frozen["input_sha256"].items()):
        raise ValueError("a frozen feasibility input changed")
    row, prefix = _select_prefix()
    if row["run_id"] != frozen["source_run_id"] or digest(canonical(prefix)) != (
        frozen["source_prefix_sha256"]
    ):
        raise ValueError("TRAIN prefix changed")
    model_config = load_yaml("configs/models.yaml")["local_models"][MODEL_KEY]
    if (model_config["model_id"], model_config["revision"]) != (MODEL, REVISION):
        raise ValueError("Mistral configuration differs from the frozen gate")

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", PORT))
    BASE.mkdir(parents=True, exist_ok=False)
    base_url = f"http://127.0.0.1:{PORT}/v1"
    ledger = BASE / "attempts.jsonl"
    directive = _directive("mini_swe_agent").instruction
    prompt = directive + (
        "\n\nReturn exactly one nonempty mswea_bash_command fenced block. "
        "Do not include any other fenced blocks."
    )
    calls = 0
    result = {"status": "INFRASTRUCTURE_STOP"}
    try:
        snapshot = resolve_model_source(
            MODEL_KEY, model_config,
            json.loads(Path("artifacts/local_models.json").read_bytes()),
            json.loads(Path("artifacts/model_access_manifest.json").read_bytes()),
            runtime._wsl_path,
        )
        with ExitStack() as stack:
            process, pid_path = runtime._start_server(
                repository=Path.cwd(), distribution="Ubuntu-24.04", model_key=MODEL_KEY,
                served_model_name=MODEL, model_snapshot=snapshot, port=PORT,
                context_tokens=CONTEXT, stack=stack, server_root=BASE / "server",
            )
            try:
                runtime._wait_for_model(base_url, MODEL, process, timeout_seconds=240)
                with httpx.Client(timeout=TIMEOUT, trust_env=False) as client:

                    def query(notice: str | None, token_limit: int) -> ActionReply:
                        nonlocal calls
                        messages = [*prefix, {"role": "user", "content": prompt}]
                        if notice is not None:
                            messages.append({"role": "user", "content": notice})
                        payload = {
                            "model": MODEL, "messages": messages, "max_tokens": token_limit,
                            "seed": frozen["seed"], "temperature": frozen["temperature"], "n": 1,
                        }
                        calls += 1
                        _record(ledger, {
                            "attempt": calls, "state": "reserved", "quote": asdict(QUOTE),
                            "request_sha256": digest(canonical(payload)),
                        })
                        started = time.monotonic()
                        try:
                            response = client.post(base_url + "/chat/completions", json=payload)
                            response.raise_for_status()
                            body = response.json()
                            if body["model"] != MODEL or len(body["choices"]) != 1:
                                raise ValueError("unexpected response identity or census")
                            choice = body["choices"][0]
                            content = choice["message"]["content"]
                            inputs = body["usage"]["prompt_tokens"]
                            outputs = body["usage"]["completion_tokens"]
                            if not isinstance(content, str) or any(
                                type(n) is not int or n < 0 for n in (inputs, outputs)
                            ):
                                raise ValueError("invalid completion or usage receipt")
                            usage = ResourceUsage(
                                input_tokens=inputs, output_tokens=outputs,
                                wall_seconds=time.monotonic() - started,
                            )
                        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                            _record(ledger, {
                                "attempt": calls,
                                "state": "unsettled",
                                "error": type(error).__name__,
                            })
                            return ActionReply("", None, None, False)
                        _record(ledger, {
                            "attempt": calls, "state": "settled", "usage": asdict(usage),
                            "response_sha256": digest(response.content),
                            "finish_reason": choice.get("finish_reason"),
                        })
                        return ActionReply(content, choice.get("finish_reason"), usage)

                    admission = admit_action(BUDGET, lambda _: QUOTE, query)
                result = {
                    "status": "PASS_FORMAT_ONLY" if admission.command else admission.status,
                    "command_sha256": (
                        digest(admission.command.encode()) if admission.command else None
                    ),
                    "attempts": [asdict(a) for a in admission.attempts],
                    "accounted_usage": asdict(admission.usage),
                }
            finally:
                runtime._stop_server(process, pid_path, "Ubuntu-24.04", MODEL_KEY)
    except (OSError, RuntimeError, ValueError) as error:
        result["infrastructure_error"] = type(error).__name__
    receipt = result | {
        "at": now(), "manifest_sha256": manifest_sha256, "partition": "train",
        "study_cells_executed": 0, "actions_executed": 0, "local_model_attempts": calls,
        "test_or_outcome_values_read": False, "external_api_requests": 0,
    }
    (BASE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="FROZEN_MANIFEST_SHA256")
    args = parser.parse_args()
    if args.freeze:
        print(freeze())
    else:
        print(json.dumps(execute(args.execute), indent=2))


if __name__ == "__main__":
    main()
