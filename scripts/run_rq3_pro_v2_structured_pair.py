"""Launch the approved structured-decoder recovery without changing the failed gate."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import httpx

from scripts import run_rq3_pro_v2_live_pair as gate
from scripts import run_scientific_pilot as runtime
from tracecalib.control.rq3 import ResourceUsage
from tracecalib.control.rq3_action_recovery import ActionReply, admit_action
from tracecalib.control.rq3_single_action import ACTION_SCHEMA, DECODER_VERSION, recovery_wire_text
from tracecalib.providers.chat_messages import mistral_alternating_messages

DEPS = Path("artifacts/private/rq3_v2/decoder_deps")
CONTRACT = Path("artifacts/protocol_amendments/rq3-pro-v2-structured-decoder-v1.json")
PYTHON = ".venv-wsl/bin/python"
SERVER = "scripts.serve_rq3_single_action"
RETRY = "The structured output was incomplete or invalid. Return the JSON object again in full."


def start_server(**config):
    root = config["server_root"]
    root.mkdir(parents=True, exist_ok=False)
    key = config["model_key"]
    log = config["stack"].enter_context((root / f"{key}.log").open("wb"))
    pid = root / f"{key}.pid"
    args = [
        "env", f"PYTHONPATH=.:src:{DEPS.as_posix()}",
        "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", PYTHON, "-m", SERVER, key,
        "--port", str(config["port"]), "--served-model-name", config["served_model_name"],
        "--model-path", config["model_snapshot"], "--context-tokens", str(config["context_tokens"]),
        "--request-log", runtime._wsl_path(root / f"{key}.requests.jsonl"),
        "--provenance-out", runtime._wsl_path(root / f"{key}.provenance.json"),
    ]
    command = (
        f"cd {shlex.quote(runtime._wsl_path(config['repository']))} && "
        f"printf '%s' \"$$\" > {shlex.quote(runtime._wsl_path(pid))} && exec {shlex.join(args)}"
    )
    process = subprocess.Popen(
        ["wsl.exe", "-d", config["distribution"], "--", "bash", "-lc", command],
        stdout=log, stderr=subprocess.STDOUT,
    )
    return process, pid


def stop_server(process, pid_path: Path, distribution: str, model_key: str) -> None:
    if pid_path.is_file():
        pid = pid_path.read_text().strip()
        if pid.isdigit():
            wsl = ["wsl.exe", "-d", distribution, "--"]
            command = subprocess.run(
                [*wsl, "ps", "-p", pid, "-o", "args="],
                check=False, text=True, capture_output=True, timeout=15,
            ).stdout
            if SERVER in command and model_key in command:
                subprocess.run([*wsl, "kill", "-TERM", pid], check=False, timeout=15)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait(timeout=15)


def request_arm(client: httpx.Client, frozen: dict, arm: str, messages: list[dict]):
    attempts = 0
    reservation = ResourceUsage(**frozen["request_reservation"])

    def query(notice: str | None, limit: int) -> ActionReply:
        nonlocal attempts
        attempts += 1
        sent = messages if notice is None else [*messages, {"role": "user", "content": RETRY}]
        payload = {
            "model": gate.MODEL, "messages": mistral_alternating_messages(sent)[0],
            "max_tokens": limit, "seed": frozen["seed"], "temperature": frozen["temperature"],
            "n": 1,
        }
        ledger = gate.ROOT / "attempts.jsonl"
        tag = {"arm": arm, "attempt": attempts}
        gate._record(ledger, tag | {
            "state": "reserved", "request_sha256": gate.digest(gate.canonical(payload)),
        })
        start = time.monotonic()
        try:
            response = client.post(
                f"http://127.0.0.1:{gate.PORT}/v1/chat/completions", json=payload,
            )
            response.raise_for_status()
            data = response.json()
            [choice] = data["choices"]
            content = choice["message"]["content"]
            tokens = (data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"])
            if data["model"] != gate.MODEL or not isinstance(content, str) or any(
                type(value) is not int or value < 0 for value in tokens
            ):
                raise ValueError("Invalid structured response receipt")
            usage = ResourceUsage(
                input_tokens=tokens[0], output_tokens=tokens[1],
                wall_seconds=time.monotonic() - start,
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            gate._record(ledger, tag | {"state": "unsettled", "error": type(error).__name__})
            return ActionReply("", None, None, False)
        finish = choice.get("finish_reason")
        wire = recovery_wire_text(content, finish)
        gate._record(ledger, tag | {
            "state": "settled", "usage": asdict(usage), "retry": notice is not None,
            "response_sha256": gate.digest(response.content), "finish_reason": finish,
            "structured_parse_valid": bool(wire),
        })
        gate.write_json(gate.ROOT / f"{arm}-attempt-{attempts}.json", data)
        return ActionReply(wire, finish, usage)

    return admit_action(
        ResourceUsage(**frozen["request_budget_per_arm"]), lambda _: reservation, query,
    ), attempts


def configure() -> None:
    gate.ROOT = Path("artifacts/private/rq3_v2/structured_live_pair_v1")
    gate.AUDIT = Path("artifacts/audits/rq3_pro_v2_structured_live_pair_v1.json")
    gate.FROZEN = Path("artifacts/protocol_amendments/rq3-pro-v2-structured-live-pair-v1.json")
    gate.PROMPT = (
        "Return exactly one JSON object with a single string field named command. "
        "Copy the following shell command exactly as its value:\n\n" + gate.COMMAND
    )
    package_inputs = tuple(sorted(
        path for package in ("lmformatenforcer", "interegular")
        for path in (DEPS / package).rglob("*.py")
    ))
    if not package_inputs or not CONTRACT.is_file():
        raise RuntimeError("The tested decoder release and contract must be installed")
    gate.INPUTS = (
        Path("scripts/run_rq3_pro_v2_structured_pair.py"),
        Path("scripts/serve_rq3_single_action.py"),
        Path("scripts/audit_rq3_decoder_tokenizer.py"),
        Path("src/tracecalib/control/rq3_single_action.py"),
        Path("artifacts/audits/rq3_pro_v2_live_pair_v1.json"),
        Path("artifacts/audits/rq3_pro_v2_decoder_tokenizer_fixture_v1.json"),
        CONTRACT,
        *gate.INPUTS,
        *package_inputs,
    )
    gate.runtime = SimpleNamespace(
        _start_server=start_server, _stop_server=stop_server,
        _wait_for_model=runtime._wait_for_model, _wsl_path=runtime._wsl_path,
    )
    gate.request_arm = request_arm


if __name__ == "__main__":
    configure()
    contract = json.loads(CONTRACT.read_bytes())
    if contract["decoder"] != DECODER_VERSION or contract["schema"] != ACTION_SCHEMA:
        raise ValueError("Structured decoder contract does not match code")
    gate.main()
