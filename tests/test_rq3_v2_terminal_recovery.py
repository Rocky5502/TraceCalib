from subprocess import CompletedProcess

import pytest

from scripts import recover_rq3_v2_terminal_study as recovery


def test_missing_command_inside_container_has_settled_shell_status(tmp_path, monkeypatch):
    def missing_command(args, **kwargs):
        receipt = f"\nTRACE_CALIB_SHELL_{args[-1]}:127\n".encode()
        return CompletedProcess(args, 0, b"", b"command not found\n" + receipt)

    monkeypatch.setattr(recovery.subprocess, "run", missing_command)
    code, _ = recovery.dispatch("container", "/app", "missing", tmp_path, 10)
    assert code == 127
    assert (tmp_path / "dispatch.json").is_file()


def test_docker_failure_is_not_a_settled_shell_status(tmp_path, monkeypatch):
    def docker_failure(args, **kwargs):
        return CompletedProcess(args, 125, b"", b"daemon unavailable")

    monkeypatch.setattr(recovery.subprocess, "run", docker_failure)
    with pytest.raises(RuntimeError, match="no settled"):
        recovery.dispatch("container", "/app", "missing", tmp_path, 10)
    assert not (tmp_path / "dispatch.json").exists()
