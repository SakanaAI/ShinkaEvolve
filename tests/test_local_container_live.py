"""The container launcher against a real Docker or Podman.

Runs only where ``SHINKA_CONTAINER_LIVE_IMAGE`` names a local image with
Python (the ``container-launcher`` CI job pulls one), with the runtime from
``SHINKA_CONTAINER_LIVE_RUNTIME`` (default ``docker``). The probe evaluator is
plain Python, so that image needs no ``shinka``. The bundled-example test also
needs ``SHINKA_CONTAINER_LIVE_TASK_IMAGE``, an image with ``shinka`` installed.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

import shinka.launch.local_container as local_container
from shinka.launch import JobScheduler, LocalContainerJobConfig, LocalJobConfig

IMAGE = os.environ.get("SHINKA_CONTAINER_LIVE_IMAGE", "")
TASK_IMAGE = os.environ.get("SHINKA_CONTAINER_LIVE_TASK_IMAGE", "")
RUNTIME = os.environ.get("SHINKA_CONTAINER_LIVE_RUNTIME", "docker")
ROOT = Path(__file__).resolve().parents[1]
SECRET = "sk-live-container-secret-0123456789"
JUDGE = "judge-live-value-9876543210"

pytestmark = pytest.mark.skipif(
    not IMAGE or os.name != "posix",
    reason="set SHINKA_CONTAINER_LIVE_IMAGE to run against a real runtime",
)

EVALUATOR = """
import argparse, json, os, signal, socket, subprocess, sys, time

parser = argparse.ArgumentParser()
parser.add_argument("--program_path")
parser.add_argument("--results_dir")
parser.add_argument("--mode", default="probe")
parser.add_argument("--host_secret", default="")
args = parser.parse_args()


def ready_then_sleep():
    print("READY", flush=True)
    time.sleep(600)


if args.mode == "sleep":
    ready_then_sleep()
if args.mode == "hold_init":
    with open("/proc/1/cmdline", "rb") as handle:
        first = handle.read()
    # The deadline process, not an init a runtime put in front of it.
    print("PID1=" + ("deadline" if b"container deadline" in first else "other"))
    for signum in (signal.SIGSTOP, signal.SIGKILL):
        try:
            os.kill(1, signum)  # dropped by the kernel for a namespace's init
        except OSError:
            pass
    ready_then_sleep()
if args.mode == "link":
    os.symlink(args.host_secret, os.path.join(args.results_dir, "metrics.json"))
    with open(os.path.join(args.results_dir, "correct.json"), "w") as handle:
        json.dump({"correct": True, "error": None}, handle)
    sys.exit(0)


def can_write(path):
    try:
        with open(path, "w") as handle:
            handle.write("x")
        return True
    except OSError:
        return False


def runs_from_tmp():
    script = "/tmp/shinka-probe.sh"
    try:
        with open(script, "w") as handle:
            handle.write("#!/bin/sh\\necho ok\\n")
        os.chmod(script, 0o755)
        return subprocess.run([script], capture_output=True, text=True).stdout.strip()
    except OSError as e:
        return type(e).__name__


def connects():
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=3).close()
        return True
    except OSError:
        return False


def read(path):
    try:
        with open(path, "rb") as handle:
            return handle.read().decode("utf-8", "replace").strip()
    except OSError as e:
        return "unreadable: " + type(e).__name__


def mounts():
    found = {}
    for line in read("/proc/self/mountinfo").splitlines():
        fields, _, tail = line.partition(" - ")
        fields = fields.split()
        found[fields[4]] = {"options": fields[5].split(","), "type": tail.split()[0]}
    return found


status = dict(
    line.split(":", 1) for line in read("/proc/self/status").splitlines() if ":" in line
)
observed = {
    "uid": os.getuid(),
    "home": os.environ.get("HOME"),
    "provider_key": os.environ.get("OPENAI_API_KEY"),
    "judge": os.environ.get("JUDGE_API_KEY"),
    "proxy": os.environ.get("HTTPS_PROXY"),
    "host_secret_visible": os.path.exists(args.host_secret),
    "program": read(args.program_path),
    "asset": read("asset.txt"),
    "write_rootfs": can_write("/usr/shinka-probe"),
    "write_run": can_write("/run/shinka-probe"),
    "write_var_tmp": can_write("/var/tmp/shinka-probe"),
    "write_tmp": can_write("/tmp/shinka-probe"),
    "write_shm": can_write("/dev/shm/shinka-probe"),
    "exec_tmp": runs_from_tmp(),
    "write_program": can_write(args.program_path),
    "write_evaluator_dir": can_write("/shinka/evaluator/probe"),
    "network": connects(),
    "interfaces": sorted(os.listdir("/sys/class/net")),
    "no_new_privs": status.get("NoNewPrivs", "").strip(),
    "cap_eff": status.get("CapEff", "").strip(),
    "memory_max": read("/sys/fs/cgroup/memory.max"),
    "swap_max": read("/sys/fs/cgroup/memory.swap.max"),
    "pids_max": read("/sys/fs/cgroup/pids.max"),
    "pid1_environ": read("/proc/1/environ"),
    "mounts": mounts(),
}
with open(os.path.join(args.results_dir, "metrics.json"), "w") as handle:
    json.dump(observed, handle)
with open(os.path.join(args.results_dir, "correct.json"), "w") as handle:
    json.dump({"correct": True, "error": None}, handle)
"""


def _runtime(*args: str) -> str:
    return subprocess.run(
        [RUNTIME, *args], capture_output=True, text=True, timeout=60, check=True
    ).stdout


def _containers(run_id: str) -> List[str]:
    return _runtime(
        "ps", "-aq", "--filter", f"label={local_container.RUN_LABEL}={run_id}"
    ).split()


def _wait_until_gone(run_id: str, seconds: float) -> List[str]:
    deadline = time.monotonic() + seconds
    left = _containers(run_id)
    while left and time.monotonic() < deadline:
        time.sleep(1)
        left = _containers(run_id)
    return left


def _wait_until_ready(results: str, seconds: float = 120) -> None:
    log = Path(results, "job_log.out")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if log.is_file() and "READY" in log.read_text(errors="replace"):
            return
        time.sleep(0.5)
    raise AssertionError(
        f"the evaluator never got ready: {Path(results, 'job_log.err').read_text(errors='replace')}"
    )


def _task(tmp_path: Path, **overrides: Any) -> Tuple[JobScheduler, str, str]:
    task = tmp_path / "task"
    task.mkdir()
    (task / "evaluate.py").write_text(EVALUATOR, encoding="utf-8")
    (task / "asset.txt").write_text("task asset", encoding="utf-8")
    gen_dir = tmp_path / "results_live" / "gen_0"
    results = gen_dir / "results"
    results.mkdir(parents=True)
    program = gen_dir / "main.py"
    program.write_text("VALUE = 42\n", encoding="utf-8")
    values: Dict[str, Any] = {
        "runtime": RUNTIME,
        "image": IMAGE,
        "eval_program_path": str(task / "evaluate.py"),
    }
    values.update(overrides)
    scheduler = JobScheduler(
        "local_container", LocalContainerJobConfig(**values), verbose=True
    )
    return scheduler, str(program), str(results)


def test_evaluation_runs_isolated_and_results_stay_the_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    host_secret = tmp_path / "credentials"
    host_secret.write_text(SECRET, encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("JUDGE_API_KEY", JUDGE)
    monkeypatch.setenv("HTTPS_PROXY", f"http://user:{SECRET}@proxy.invalid:3128")
    scheduler, program, results = _task(
        tmp_path,
        eval_env_passthrough=["JUDGE_API_KEY"],
        extra_cmd_args={"host_secret": str(host_secret)},
    )

    with caplog.at_level(logging.INFO):
        outcome, _ = scheduler.run(program, results)
    scheduler.shutdown()

    observed = outcome["metrics"]
    assert outcome["correct"]["correct"] is True, outcome
    assert observed["home"] == "/tmp"
    assert observed["provider_key"] is None
    assert observed["judge"] == JUDGE
    assert not observed["proxy"]
    assert observed["host_secret_visible"] is False
    assert observed["program"] == "VALUE = 42"
    assert observed["asset"] == "task asset"
    mounts = observed["mounts"]
    assert "ro" in mounts["/"]["options"]
    assert "ro" in mounts["/shinka/evaluator"]["options"]
    assert "ro" in mounts["/shinka/program/main.py"]["options"]
    assert "rw" in mounts["/shinka/results"]["options"]
    assert observed["write_rootfs"] is False
    for directory in ("/run", "/var/tmp"):
        writable = observed[f"write_{directory.strip('/').replace('/', '_')}"]
        if RUNTIME == "podman":
            # Podman mounts both as tmpfs in the container's memory. Whether
            # this user can create files there depends on the image's modes.
            assert mounts[directory]["type"] == "tmpfs", directory
            assert "rw" in mounts[directory]["options"], directory
        else:
            assert writable is False, directory
    assert observed["write_tmp"] is True
    assert observed["write_shm"] is True
    assert observed["exec_tmp"] == "ok"
    assert observed["write_program"] is False
    assert observed["write_evaluator_dir"] is False
    assert observed["network"] is False
    assert observed["interfaces"] == ["lo"]
    assert observed["no_new_privs"] == "1"
    assert int(observed["cap_eff"], 16) == 0
    assert observed["memory_max"] == str(2048 * 1024 * 1024)
    assert observed["swap_max"] == "0"
    assert observed["pids_max"] == "256"
    assert SECRET not in observed["pid1_environ"]
    assert JUDGE not in caplog.text  # the logged command holds names only
    assert SECRET not in caplog.text
    assert "Launched local command" in caplog.text
    host_uid = getattr(os, "getuid")()  # POSIX only, like this module
    for name in ("metrics.json", "correct.json", "job_log.out"):
        assert os.stat(Path(results, name)).st_uid == host_uid
    assert list(Path(results).parent.glob(".container-output-*")) == []


def test_tmp_noexec_stops_binaries_in_tmp(tmp_path: Path) -> None:
    scheduler, program, results = _task(tmp_path, tmp_noexec=True)

    outcome, _ = scheduler.run(program, results)
    scheduler.shutdown()

    assert outcome["metrics"]["exec_tmp"] == "PermissionError"
    assert outcome["metrics"]["write_tmp"] is True


def test_a_link_the_candidate_leaves_is_never_followed(tmp_path: Path) -> None:
    host_secret = tmp_path / "id_rsa"
    host_secret.write_text(SECRET, encoding="utf-8")
    scheduler, program, results = _task(
        tmp_path, extra_cmd_args={"mode": "link", "host_secret": str(host_secret)}
    )

    outcome, _ = scheduler.run(program, results)
    scheduler.shutdown()

    assert not Path(results, "metrics.json").exists()
    assert SECRET not in repr(outcome)
    assert Path(results, "correct.json").is_file()


def test_timeout_removes_the_container(tmp_path: Path) -> None:
    scheduler, program, results = _task(
        tmp_path, time="00:00:05", extra_cmd_args={"mode": "sleep"}
    )

    with pytest.raises(TimeoutError):
        scheduler.run(program, results)

    assert _wait_until_gone(scheduler.run_id, 30) == []
    scheduler.shutdown()


@pytest.mark.parametrize("mode", ["sleep", "hold_init"])
def test_container_ends_at_its_deadline_when_the_launcher_cannot_act(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setattr(local_container, "DEADLINE_GRACE_SECONDS", 0.0)
    scheduler, program, results = _task(
        tmp_path, time="00:00:20", extra_cmd_args={"mode": mode}
    )
    process = scheduler.submit_async(program, results)
    try:
        _wait_until_ready(results)
        if mode == "hold_init":
            log = Path(results, "job_log.out").read_text(errors="replace")
            assert "PID1=deadline" in log
        # What a fatal signal does: kill the client and nothing else.
        process.kill_without_reaping()
        process.wait(timeout=60)
        assert _containers(scheduler.run_id) != []
        assert _wait_until_gone(scheduler.run_id, 90) == []
    finally:
        process.cleanup_logging()
        scheduler.shutdown()


def test_shutdown_removes_containers_whose_client_is_gone(tmp_path: Path) -> None:
    scheduler, program, results = _task(tmp_path, extra_cmd_args={"mode": "sleep"})
    process = scheduler.submit_async(program, results)
    _wait_until_ready(results)
    process.kill_without_reaping()
    process.wait(timeout=60)
    assert _containers(scheduler.run_id) != []

    scheduler.shutdown()  # before anyone collects the client's results

    assert _wait_until_gone(scheduler.run_id, 30) == []
    assert list(Path(results).parent.glob(".container-output-*")) == []


def test_a_missing_image_fails_before_any_evaluation(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="--pull=never"):
        _task(tmp_path, image="shinka-missing-image-for-tests:never")


@pytest.mark.skipif(not TASK_IMAGE, reason="set SHINKA_CONTAINER_LIVE_TASK_IMAGE")
def test_bundled_example_scores_the_same_in_a_container(tmp_path: Path) -> None:
    example = ROOT / "examples" / "circle_packing"
    outcomes = {}
    for job_type in ("local", "local_container"):
        gen_dir = tmp_path / job_type / "gen_0"
        results = gen_dir / "results"
        results.mkdir(parents=True)
        program = gen_dir / "main.py"
        shutil.copyfile(example / "initial.py", program)
        if job_type == "local":
            scheduler = JobScheduler(
                job_type, LocalJobConfig(eval_program_path=str(example / "evaluate.py"))
            )
        else:
            scheduler = JobScheduler(
                job_type,
                LocalContainerJobConfig(
                    runtime=RUNTIME,
                    image=TASK_IMAGE,
                    eval_program_path=str(example / "evaluate.py"),
                    time="00:10:00",
                ),
            )
        outcome, seconds = scheduler.run(str(program), str(results))
        scheduler.shutdown()
        outcomes[job_type] = outcome
        print(
            f"circle_packing initial.py, {job_type} ({RUNTIME}): "
            f"correct={outcome['correct'].get('correct')} "
            f"combined_score={outcome['metrics'].get('combined_score')} "
            f"seconds={seconds:.2f}"
        )

    local, container = outcomes["local"], outcomes["local_container"]
    assert local["correct"]["correct"] is True, local
    assert container["correct"] == local["correct"]
    # The image may hold another numpy than the host: equal up to rounding.
    assert container["metrics"]["combined_score"] == pytest.approx(
        local["metrics"]["combined_score"], rel=1e-9
    )
