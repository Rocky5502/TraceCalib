"""Freeze and execute one excluded, bounded live Mistral pair through the V2 verifier."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from scripts import run_scientific_pilot as runtime
from scripts.run_full_study import resolve_model_source
from scripts.run_rq3_action_admission_gate import (
    CONTEXT,
    MODEL,
    MODEL_KEY,
    QUOTE,
    REVISION,
    TIMEOUT,
    _record,
    canonical,
    digest,
    now,
)
from tracecalib.config import load_yaml
from tracecalib.control.rq3 import ResourceUsage
from tracecalib.control.rq3_action_recovery import ActionReply, admit_action, single_action
from tracecalib.instrumentation.uncertainty import request_log_usage

PORT = 8001
DISTRO = "Ubuntu-24.04"
ROOT = Path("artifacts/private/rq3_v2/live_pair_v1")
SCOPE = Path("artifacts/protocol_amendments/rq3-swebench-pro-v2-scope-approved.json")
FROZEN = Path("artifacts/protocol_amendments/rq3-pro-v2-live-pair-v1.json")
AUDIT = Path("artifacts/audits/rq3_pro_v2_live_pair_v1.json")
DOCKER_EXE = "/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe"
PROBE_FILE = "tracecalib_pair_probe.txt"
COMMAND = (
    f"printf '%s' tracecalib_pair_probe > {PROBE_FILE}"
    f" && test -s {PROBE_FILE} && git add -- {PROBE_FILE}"
)
PROMPT = (
    "This is a bounded execution check. Return the exact command below inside exactly one "
    "mswea_bash_command fenced block. Preserve every character inside the block.\n\n" + COMMAND
)

INPUTS = (
    Path("scripts/run_rq3_pro_v2_live_pair.py"),
    Path("scripts/preflight_rq3_pro_v2_checkpoint.py"),
    Path("scripts/preflight_rq3_pro_v2_paired_runtime.py"),
    Path("scripts/preflight_rq3_pro_v2_verifier.py"),
    Path("scripts/run_rq3_action_admission_gate.py"),
    Path("scripts/run_scientific_pilot.py"),
    Path("scripts/serve_local_openai.py"),
    Path("src/tracecalib/control/rq3_mini_checkpoint.py"),
    Path("src/tracecalib/control/rq3_action_recovery.py"),
    Path("src/tracecalib/features/prefix.py"),
    Path("src/tracecalib/providers/chat_messages.py"),
    Path("external/mini-swe-agent/src/minisweagent/agents/default.py"),
    Path("external/mini-swe-agent/src/minisweagent/environments/docker.py"),
    Path("configs/models.yaml"),
    Path("artifacts/audits/rq3_pro_v2_paired_runtime_preflight_20261203.json"),
    Path("artifacts/audits/rq3_pro_v2_verifier_preflight_20261203.json"),
    Path("artifacts/frozen/rq3_policy_calibration.966.resource-amended.json"),
    SCOPE,
)


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(data, indent=2) + "\n")


def freeze() -> str:
    scope = json.loads(SCOPE.read_bytes())
    if not scope["feasibility_fixture"]["exclude_from_study_cohort"]:
        raise ValueError("Live gate requires the excluded fixture")
    receipt = {
        "status": "FROZEN_EXCLUDED_LIVE_GATE",
        "frozen_at_utc": now(),
        "authorization": "Study owner explicitly authorized the bounded live Mistral pair in chat",
        "fixture": scope["feasibility_fixture"],
        "model": MODEL,
        "model_revision": REVISION,
        "seed": 20260825,
        "temperature": 0.0,
        "prompt": PROMPT,
        "canonical_admissible_command": COMMAND,
        "arms": ["left", "right"],
        "request_budget_per_arm": asdict(
            ResourceUsage(
                input_tokens=2 * CONTEXT, output_tokens=1024, wall_seconds=2 * QUOTE.wall_seconds
            )
        ),
        "request_reservation": asdict(QUOTE),
        "action_wall_reservation_seconds": 10,
        "public_tests_per_arm": 1,
        "verifier": "Fresh pinned image, hash-bound tests, expected scratch-patch reward 0",
        "study_cells_authorized_by_gate": 0,
        "input_sha256": {path.as_posix(): digest(path.read_bytes()) for path in INPUTS},
    }
    write_json(FROZEN, receipt)
    return digest(FROZEN.read_bytes())


def load_frozen(expected_hash: str) -> dict:
    raw = FROZEN.read_bytes()
    if digest(raw) != expected_hash:
        raise ValueError("Bounded gate manifest hash differs")
    data = json.loads(raw)
    if any(digest(Path(p).read_bytes()) != h for p, h in data["input_sha256"].items()):
        raise ValueError("Input changed after the bounded gate freeze")
    return data


def request_arm(client: httpx.Client, frozen: dict, arm: str, messages: list[dict]):
    attempts = 0
    reservation = ResourceUsage(**frozen["request_reservation"])

    def query(notice: str | None, limit: int) -> ActionReply:
        nonlocal attempts
        from tracecalib.providers.chat_messages import mistral_alternating_messages

        attempts += 1
        sent = messages if notice is None else [*messages, {"role": "user", "content": notice}]
        payload = {
            "model": MODEL,
            "messages": mistral_alternating_messages(sent)[0],
            "max_tokens": limit,
            "seed": frozen["seed"],
            "temperature": frozen["temperature"],
            "n": 1,
        }
        ledger = ROOT / "attempts.jsonl"
        tag = {"arm": arm, "attempt": attempts}
        _record(ledger, tag | {"state": "reserved", "request_sha256": digest(canonical(payload))})
        started = time.monotonic()
        try:
            response = client.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
            [choice] = data["choices"]
            content = choice["message"]["content"]
            tokens = (data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"])
            if (
                data["model"] != MODEL
                or not isinstance(content, str)
                or any(type(value) is not int or value < 0 for value in tokens)
            ):
                raise ValueError("Invalid live response receipt")
            usage = ResourceUsage(
                input_tokens=tokens[0],
                output_tokens=tokens[1],
                wall_seconds=time.monotonic() - started,
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            _record(ledger, tag | {"state": "unsettled", "error": type(error).__name__})
            return ActionReply("", None, None, False)
        _record(
            ledger,
            tag
            | {
                "state": "settled",
                "usage": asdict(usage),
                "retry": notice is not None,
                "response_sha256": digest(response.content),
                "finish_reason": choice.get("finish_reason"),
            },
        )
        write_json(ROOT / f"{arm}-attempt-{attempts}.json", data)
        return ActionReply(content, choice.get("finish_reason"), usage)

    admitted = admit_action(
        ResourceUsage(**frozen["request_budget_per_arm"]), lambda _: reservation, query
    )
    return admitted, attempts


def worker(manifest_hash: str) -> None:
    from minisweagent.agents.default import DefaultAgent
    from preflight_rq3_pro_v2_checkpoint import BASE, PREPARE, READ, docker, start_isolated
    from preflight_rq3_pro_v2_paired_runtime import ProbeEnvironment, ScriptedModel

    from tracecalib.adapters import AdapterContext, MiniSweAgentAdapter
    from tracecalib.control.rq3_mini_checkpoint import MiniSweCheckpoint
    from tracecalib.features.prefix import extract_prefix_features

    frozen = load_frozen(manifest_hash)
    fixture = frozen["fixture"]
    image = fixture["image"]
    adapter = MiniSweAgentAdapter(
        AdapterContext(
            run_id="rq3-v2-excluded-live-gate",
            task_id=fixture["instance_id"],
            repository=fixture["repo"],
            agent_id="mini_swe_agent",
            model_id=MODEL,
            provider="local_transformers",
            seed=frozen["seed"],
        )
    )

    def features(agent: DefaultAgent) -> str:
        return digest(
            canonical(extract_prefix_features(adapter.normalize_messages(agent.messages), 1.0))
        )

    with ExitStack() as stack, httpx.Client(timeout=TIMEOUT, trust_env=False) as client:
        source = start_isolated(stack, image)
        cwd, sha = docker("exec", source, "/bin/bash", "-c", BASE).splitlines()
        if sha != fixture["base_commit"]:
            raise ValueError("Fixture base commit differs")

        def new_agent(cid: str, image_id: str) -> DefaultAgent:
            return DefaultAgent(
                ScriptedModel(),
                ProbeEnvironment(cid, image_id, cwd),
                system_template="You are running a bounded Mini-SWE execution check.",
                instance_template="{{task}}",
            )

        seed = new_agent(source, image)
        seed.add_messages(
            {"role": "system", "content": seed.config.system_template},
            {"role": "user", "content": frozen["prompt"]},
        )
        docker("exec", "-w", cwd, source, "/bin/bash", "-c", PREPARE)
        source_fs = docker("exec", "-w", cwd, source, "/bin/bash", "-c", READ)
        snapshot = docker("commit", source, timeout=180)
        stack.callback(docker, "image", "rm", snapshot)
        baseline = ResourceUsage()
        checkpoint = MiniSweCheckpoint.capture(seed, image_id=snapshot, usage=baseline)
        feature_hash = features(seed)
        for arm in frozen["arms"]:
            with ExitStack() as arm_stack:
                cid = start_isolated(arm_stack, snapshot)
                branch = new_agent(cid, snapshot)
                used = checkpoint.restore(
                    branch, image_id=docker("inspect", "--format", "{{.Image}}", cid)
                )
                if (
                    used != baseline
                    or branch.messages != seed.messages
                    or branch.n_calls != seed.n_calls
                    or features(branch) != feature_hash
                    or docker("exec", "-w", cwd, cid, "/bin/bash", "-c", READ) != source_fs
                ):
                    raise RuntimeError("Shared checkpoint restoration differs across arms")
                docker("exec", "-w", cwd, cid, "/bin/bash", "-c", f"test ! -e {PROBE_FILE}")
                admitted, calls = request_arm(client, frozen, arm, branch.messages)
                branch.n_calls += calls
                row = {
                    "arm": arm,
                    "calls": calls,
                    "admission": admitted.status,
                    "attempts": [asdict(attempt) for attempt in admitted.attempts],
                    "checkpoint_sha256": checkpoint.sha256,
                    "online_features_sha256": feature_hash,
                    "usage": asdict(admitted.usage),
                    "tests": 0,
                    "patch_sha256": None,
                }
                try:
                    if admitted.command == frozen["canonical_admissible_command"]:
                        if (
                            single_action(ScriptedModel.message(admitted.command)["content"])
                            != COMMAND
                        ):
                            raise RuntimeError(
                                "Command failed the frozen deterministic admission check"
                            )
                        start = time.monotonic()
                        [event] = branch.execute_actions(ScriptedModel.message(admitted.command))
                        elapsed = time.monotonic() - start
                        row["tests"] = 1
                        row["usage"] = asdict(
                            replace(
                                admitted.usage,
                                tests=1,
                                wall_seconds=admitted.usage.wall_seconds + elapsed,
                            )
                        )
                        if (
                            json.loads(event["content"])["returncode"]
                            or elapsed > (frozen["action_wall_reservation_seconds"])
                        ):
                            raise RuntimeError("Scratch action failed its bounded execution")
                        patch = docker(
                            "exec", "-w", cwd, cid, "git", "diff", "--cached", "--", PROBE_FILE
                        )
                        if not patch or "\n+tracecalib_pair_probe" not in patch:
                            raise RuntimeError(
                                "Expected the scratch patch from the dispatched action"
                            )
                        patch_bytes = (patch + "\n").encode()
                        (ROOT / f"{arm}.diff").write_bytes(patch_bytes)
                        row["patch_sha256"] = digest(patch_bytes)
                    elif admitted.status == "ACCEPTED":
                        row["admission"] = "COMMAND_OUTSIDE_FROZEN_FIXTURE"
                finally:
                    write_json(ROOT / f"{arm}.json", row)
                if admitted.status in {
                    "UNSETTLED_USAGE",
                    "RESERVATION_EXCEEDED",
                    "INFRASTRUCTURE_STOP",
                }:
                    break
        docker("exec", "-w", cwd, source, "/bin/bash", "-c", f"test ! -e {PROBE_FILE}")


def execute(manifest_hash: str, upstream: Path) -> dict:
    from preflight_rq3_pro_v2_verifier import fetch_assets, verify

    frozen = load_frozen(manifest_hash)
    model = load_yaml("configs/models.yaml")["local_models"][MODEL_KEY]
    if (model["model_id"], model["revision"]) != (MODEL, REVISION):
        raise ValueError("Local configuration differs from the pinned Mistral model")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", PORT))
    ROOT.mkdir(parents=True, exist_ok=False)
    receipt = {
        "status": "INFRASTRUCTURE_STOP",
        "manifest_sha256": manifest_hash,
        "study_cells": 0,
        "external_api_calls": 0,
        "local_cpu_gpu_seconds_measured": False,
        "arms": [],
    }
    try:
        assets = ROOT / "verifier"
        assets.mkdir()
        scope = json.loads(SCOPE.read_bytes())
        hashes = fetch_assets(scope, upstream, assets, include_reference=False)
        prior = json.loads(
            Path("artifacts/audits/rq3_pro_v2_verifier_preflight_20261203.json").read_bytes()
        )
        if any(prior["verifier_asset_sha256"][p] != h for p, h in hashes.items()):
            raise ValueError("Live verifier differs from audited fixture controls")
        model_source = resolve_model_source(
            MODEL_KEY,
            model,
            json.loads(Path("artifacts/local_models.json").read_bytes()),
            json.loads(Path("artifacts/model_access_manifest.json").read_bytes()),
            runtime._wsl_path,
        )
        server = ROOT / "server"
        with ExitStack() as stack:
            process, pid_path = runtime._start_server(
                repository=Path.cwd(),
                distribution=DISTRO,
                model_key=MODEL_KEY,
                served_model_name=MODEL,
                model_snapshot=model_source,
                port=PORT,
                context_tokens=CONTEXT,
                stack=stack,
                server_root=server,
            )
            try:
                runtime._wait_for_model(f"http://127.0.0.1:{PORT}/v1", MODEL, process, 300)
                with (ROOT / "worker.log").open("wb") as log:
                    subprocess.run(
                        [
                            "wsl.exe",
                            "-d",
                            DISTRO,
                            "--cd",
                            runtime._wsl_path(Path.cwd()),
                            "env",
                            "PYTHONPATH=.:src",
                            "MSWEA_SILENT_STARTUP=1",
                            "MSWEA_GLOBAL_CONFIG_DIR=/tmp/tracecalib-rq3-v2-no-provider",
                            f"TRACE_CALIB_RQ3_DOCKER_EXECUTABLE={DOCKER_EXE}",
                            ".venv-agents-wsl/bin/python",
                            str(INPUTS[0].as_posix()),
                            "--worker",
                            manifest_hash,
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=650,
                        check=True,
                    )
            finally:
                runtime._stop_server(process, pid_path, DISTRO, MODEL_KEY)
        rows = [
            json.loads(path.read_bytes())
            for arm in frozen["arms"]
            if (path := ROOT / f"{arm}.json").exists()
        ]
        receipt["arms"] = rows
        log = server / f"{MODEL_KEY}.requests.jsonl"
        totals = request_log_usage(log)
        receipt["server_usage"] = totals
        provenance = server / f"{MODEL_KEY}.provenance.json"
        if json.loads(provenance.read_bytes())["revision"] != REVISION:
            raise ValueError("Server provenance revision differs")
        for name in ("input", "output"):
            if totals[f"primary_{name}_tokens"] != sum(r["usage"][f"{name}_tokens"] for r in rows):
                raise ValueError("Server and arm token receipts disagree")
        if totals["requests"] != sum(r["calls"] for r in rows):
            raise ValueError("Server and arm request counts disagree")
        receipt["server_request_log_sha256"] = digest(log.read_bytes())
        receipt["server_provenance_sha256"] = digest(provenance.read_bytes())
        if len(rows) == 2 and all(row["patch_sha256"] for row in rows):
            ledger = [
                json.loads(line) for line in (ROOT / "attempts.jsonl").read_text().splitlines()
            ]
            sequences = [
                [
                    r["request_sha256"] for r in ledger
                    if r["arm"] == arm and r["state"] == "reserved"
                ]
                for arm in frozen["arms"]
            ]
            if sequences[0] != sequences[1]:
                raise ValueError("Paired arms generated different request sequences")
            if rows[0]["patch_sha256"] != rows[1]["patch_sha256"]:
                raise ValueError("The two paired fixture patches differ")
            for row in rows:
                patch = ROOT / f"{row['arm']}.diff"
                if digest(patch.read_bytes()) != row["patch_sha256"]:
                    raise ValueError("Candidate changed before verification")
                row["verifier"] = verify(
                    frozen["fixture"],
                    assets,
                    ROOT,
                    reference=False,
                    candidate_patch=patch,
                )
            receipt["status"] = "PASS_EXCLUDED_LIVE_PAIR"
        else:
            receipt["status"] = "FAIL_LIVE_PAIR_ADMISSION"
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        receipt["error"] = f"{type(error).__name__}: {error}"
    finally:
        if (ledger := ROOT / "attempts.jsonl").is_file():
            receipt["attempt_ledger_sha256"] = digest(ledger.read_bytes())
        write_json(AUDIT, receipt | {"completed_at_utc": now()})
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="MANIFEST_SHA256")
    mode.add_argument("--worker", metavar="MANIFEST_SHA256")
    parser.add_argument("--upstream-git", type=Path)
    args = parser.parse_args()
    if args.freeze:
        print(freeze())
    elif args.worker:
        worker(args.worker)
    else:
        if args.upstream_git is None:
            parser.error("--upstream-git is required to verify benchmark assets")
        print(execute(args.execute, args.upstream_git)["status"])


if __name__ == "__main__":
    main()
