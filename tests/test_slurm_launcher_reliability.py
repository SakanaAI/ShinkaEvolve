"""Reliability tests for Slurm batch generation, temp-file cleanup, and GPU allocation."""

import os
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from shinka.launch import slurm


def _sbatch_lines(script: str) -> list[str]:
    return [line.strip() for line in script.splitlines() if line.strip()]


def test_submit_docker_formats_multiple_sbatch_kwargs_on_separate_lines(tmp_path):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["script"] = Path(cmd[-1]).read_text(encoding="utf-8")
        return MagicMock(stdout="Submitted batch job 101\n")

    with (
        patch.object(slurm, "get_local_image", return_value="repo/img:latest"),
        patch.object(slurm.subprocess, "run", side_effect=fake_run),
    ):
        job_id = slurm.submit_docker(
            log_dir=str(tmp_path / "logs"),
            cmd=["python", "run.py"],
            time="00:10:00",
            partition="gpu",
            cpus=4,
            gpus=1,
            mem="32G",
            docker_flags="",
            image="repo/img:latest",
            account="research",
            qos="normal",
        )

    assert job_id == "101"
    lines = _sbatch_lines(captured["script"])
    assert "#SBATCH --mem=32G" in lines
    assert "#SBATCH --account=research" in lines
    assert "#SBATCH --qos=normal" in lines
    assert not any(line.count("#SBATCH") > 1 for line in lines)


def test_submit_conda_formats_multiple_sbatch_kwargs_on_separate_lines(tmp_path):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["script"] = Path(cmd[-1]).read_text(encoding="utf-8")
        return MagicMock(stdout="Submitted batch job 202\n")

    with patch.object(slurm.subprocess, "run", side_effect=fake_run):
        job_id = slurm.submit_conda(
            log_dir=str(tmp_path / "logs"),
            cmd=["python", "run.py"],
            time="00:10:00",
            partition="gpu",
            cpus=4,
            gpus=1,
            mem="64G",
            conda_env="env_a",
            constraint="a100",
            reservation="eval_pool",
        )

    assert job_id == "202"
    lines = _sbatch_lines(captured["script"])
    assert "#SBATCH --mem=64G" in lines
    assert "#SBATCH --constraint=a100" in lines
    assert "#SBATCH --reservation=eval_pool" in lines
    assert not any(line.count("#SBATCH") > 1 for line in lines)


@pytest.mark.parametrize("submitter", ["docker", "conda"])
def test_sbatch_temp_file_cleaned_up_on_success_and_error(tmp_path, submitter):
    recorded_paths: list[Path] = []

    def fake_ok(cmd, **kwargs):
        path = Path(cmd[-1])
        recorded_paths.append(path)
        assert path.exists()
        return MagicMock(stdout="Submitted batch job 303\n")

    def fake_fail(cmd, **kwargs):
        path = Path(cmd[-1])
        recorded_paths.append(path)
        assert path.exists()
        raise subprocess.CalledProcessError(1, cmd, stderr="sbatch: error")

    common = dict(
        log_dir=str(tmp_path / "logs"),
        cmd=["python", "run.py"],
        time="00:05:00",
        partition="gpu",
        cpus=2,
        gpus=1,
        mem="16G",
    )

    with patch.object(slurm.subprocess, "run", side_effect=fake_ok):
        if submitter == "docker":
            with patch.object(slurm, "get_local_image", return_value="repo/img:latest"):
                assert slurm.submit_docker(**common, docker_flags="", image="repo/img:latest") == "303"
        else:
            assert slurm.submit_conda(**common, conda_env="env_a") == "303"

    assert len(recorded_paths) == 1
    assert not recorded_paths[0].exists()

    with patch.object(slurm.subprocess, "run", side_effect=fake_fail):
        with pytest.raises(subprocess.CalledProcessError):
            if submitter == "docker":
                with patch.object(slurm, "get_local_image", return_value="repo/img:latest"):
                    slurm.submit_docker(**common, docker_flags="", image="repo/img:latest")
            else:
                slurm.submit_conda(**common, conda_env="env_a")

    assert len(recorded_paths) == 2
    assert not recorded_paths[1].exists()


def _wait_for_popen(job_id: str, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        entry = slurm.LOCAL_JOBS.get(job_id)
        if entry and entry.get("popen") is not None:
            return entry["popen"]
        time.sleep(0.01)
    raise AssertionError(f"Local job {job_id!r} did not launch within {timeout}s")


def test_launch_local_subprocess_zero_gpus_skips_nvidia_smi_and_preserves_env(monkeypatch):
    monkeypatch.setattr(slurm, "LOCAL_JOBS", {})
    monkeypatch.setattr(slurm, "_RESERVED_GPUS", {})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "parent-sentinel")

    proc = MagicMock()
    with (
        patch.object(slurm.subprocess, "run") as mock_smi,
        patch.object(slurm.subprocess, "Popen", return_value=proc) as mock_popen,
    ):
        slurm.launch_local_subprocess("cpu-job", ["python", "eval.py"], gpus=0, poll_interval=0.01)
        launched = _wait_for_popen("cpu-job")

    assert launched is proc
    mock_smi.assert_not_called()
    mock_popen.assert_called_once_with(["python", "eval.py"])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "parent-sentinel"


def test_launch_local_subprocess_isolates_child_env_and_prevents_gpu_double_allocation(
    monkeypatch,
):
    monkeypatch.setattr(slurm, "LOCAL_JOBS", {})
    monkeypatch.setattr(slurm, "_RESERVED_GPUS", {})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "parent-sentinel")

    launch_envs: list[tuple[list[str], dict[str, str]]] = []
    running_procs: list[MagicMock] = []

    def fake_popen(cmd, env=None):
        launch_envs.append((cmd, dict(env or {})))
        proc = MagicMock()
        proc.poll.return_value = None
        running_procs.append(proc)
        return proc

    # nvidia-smi keeps reporting both GPUs idle even after launch (e.g. before
    # process VRAM allocation completes), testing in-process reservation tracking.
    smi_output = "0, 0\n1, 0\n"
    with (
        patch.object(
            slurm.subprocess,
            "run",
            return_value=MagicMock(stdout=smi_output),
        ),
        patch.object(slurm.subprocess, "Popen", side_effect=fake_popen),
    ):
        slurm.launch_local_subprocess("job-1", ["python", "a.py"], gpus=1, poll_interval=0.01)
        slurm.launch_local_subprocess("job-2", ["python", "b.py"], gpus=1, poll_interval=0.01)
        slurm.launch_local_subprocess("job-3", ["python", "c.py"], gpus=1, poll_interval=0.01)
        _wait_for_popen("job-1")
        _wait_for_popen("job-2")

        # Third job must wait while both GPUs are reserved by live jobs.
        time.sleep(0.05)
        assert len(launch_envs) == 2
        assert slurm.LOCAL_JOBS["job-3"]["popen"] is None

        assigned = sorted(env["CUDA_VISIBLE_DEVICES"] for _, env in launch_envs)
        assert assigned == ["0", "1"]
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "parent-sentinel"

        # Simulate job-1 exiting so GPU 0 becomes available again.
        running_procs[0].poll.return_value = 0
        _wait_for_popen("job-3")

    assert len(launch_envs) == 3
    assert launch_envs[2][1]["CUDA_VISIBLE_DEVICES"] == "0"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "parent-sentinel"


def test_launch_local_subprocess_retries_transient_nvidia_smi_failures(monkeypatch):
    monkeypatch.setattr(slurm, "LOCAL_JOBS", {})
    monkeypatch.setattr(slurm, "_RESERVED_GPUS", {})

    smi_responses = [
        subprocess.CalledProcessError(1, ["nvidia-smi"], stderr="driver busy"),
        MagicMock(stdout="malformed line\n"),
        MagicMock(stdout="0, 1024\n1, 0\n"),
    ]
    call_idx = 0

    def fake_smi(*args, **kwargs):
        nonlocal call_idx
        resp = smi_responses[min(call_idx, len(smi_responses) - 1)]
        call_idx += 1
        if isinstance(resp, Exception):
            raise resp
        return resp

    proc = MagicMock()
    with (
        patch.object(slurm.subprocess, "run", side_effect=fake_smi),
        patch.object(slurm.subprocess, "Popen", return_value=proc) as mock_popen,
    ):
        slurm.launch_local_subprocess("retry-job", ["python", "eval.py"], gpus=1, poll_interval=0.01)
        launched = _wait_for_popen("retry-job")

    assert launched is proc
    assert call_idx == 3
    mock_popen.assert_called_once()
    assert mock_popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"
