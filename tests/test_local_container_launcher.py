"""The opt-in local container launcher, ``job_type="local_container"``.

Nothing here needs Docker or Podman: the runtime is replaced by a fake that
answers the probes and records every call. The live checks against a real
runtime are in ``test_local_container_live.py``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

import shinka.launch.local as local_module
import shinka.launch.local_container as local_container
import shinka.launch.scheduler as scheduler_module
from shinka.core import ShinkaEvolveRunner
from shinka.launch import (
    JobScheduler,
    LocalContainerJobConfig,
    LocalJobConfig,
    ProcessWithLogging,
    SlurmCondaJobConfig,
)
from shinka.launch.job_config import (
    CONTAINER_ENV_VARS,
    LOCAL_JOB_TYPES,
    is_local_job_config,
)
from shinka.launch.local import monitor_evaluation, submit

SECRET = "sk-container-test-secret-0123456789"
IMAGE = "shinka-task:latest"
IMAGE_ID = "sha256:" + "ab" * 32
SLEEPER = [sys.executable, "-c", "import time; time.sleep(60)"]
POSIX_ONLY = pytest.mark.skipif(os.name != "posix", reason="POSIX file types")


class FakeRuntime:
    """Answers the runtime's CLI the way Docker or Podman would."""

    def __init__(self) -> None:
        self.calls: List[Tuple[List[str], Dict[str, Any]]] = []
        self.rootless = False
        self.remote = False
        self.cgroup_v2 = True
        self.info_returncode = 0
        self.limits = {"MemoryLimit": True, "SwapLimit": True, "PidsLimit": True}
        self.controllers = ["cpu", "io", "memory", "pids"]
        self.image_returncode = 0
        self.image_answer: Optional[Any] = None
        self.volumes: Optional[Dict[str, Any]] = None
        self.applied: Optional[Dict[str, Any]] = None
        self.running: List[str] = []
        self.rm_answers: List[Tuple[int, str]] = []
        self.timeout_on: Optional[str] = None

    def __call__(
        self, cmd: Sequence[str], **kwargs: Any
    ) -> subprocess.CompletedProcess:
        argv = list(cmd)
        self.calls.append((argv, kwargs))
        verb = argv[1]
        if self.timeout_on == verb:
            raise subprocess.TimeoutExpired(argv, kwargs.get("timeout") or 0)
        if verb == "info":
            if "podman" in argv[0]:
                info: Dict[str, Any] = {
                    "host": {
                        "security": {"rootless": self.rootless},
                        "cgroupVersion": "v2" if self.cgroup_v2 else "v1",
                        "cgroupControllers": self.controllers,
                        "serviceIsRemote": self.remote,
                    }
                }
            else:
                options = ["name=seccomp,profile=builtin", "name=cgroupns"]
                if self.rootless:
                    options.append("name=rootless")
                info = {
                    "SecurityOptions": options,
                    "CgroupVersion": "2" if self.cgroup_v2 else "1",
                    **self.limits,
                }
            return self._answer(argv, self.info_returncode, info, "cannot connect")
        if verb == "image":
            # Both runtimes describe an image as a list of one object with
            # "Id" and "Config"; only their --format templates differ.
            assert argv[1:] == ["image", "inspect", argv[-1]], argv
            answer = self.image_answer
            if answer is None:
                config = {"User": "", "Entrypoint": None, "Volumes": self.volumes}
                answer = [{"Id": IMAGE_ID, "Config": config, "Os": "linux"}]
            return self._answer(argv, self.image_returncode, answer, "No such image")
        if verb == "run":
            memory = next(a for a in argv if a.startswith("--memory="))
            pids = next(a for a in argv if a.startswith("--pids-limit="))
            applied = {
                "memory": str(int(memory.split("=")[1][:-1]) * 1024 * 1024),
                "swap": "0",
                "pids": pids.split("=")[1],
                "host_swap_kb": 4096,
            }
            applied.update(self.applied or {})
            return self._answer(argv, 0, applied, "")
        if verb == "ps":
            listed = "".join(f"{c}\n" for c in self.running)
            return subprocess.CompletedProcess(argv, 0, listed, "")
        if verb == "rm":
            status, error = self.rm_answers.pop(0) if self.rm_answers else (0, "")
            return subprocess.CompletedProcess(argv, status, "", error)
        raise AssertionError(f"unexpected runtime call {argv}")

    @staticmethod
    def _answer(
        argv: List[str], status: int, value: Any, error: str
    ) -> subprocess.CompletedProcess:
        stdout = json.dumps(value) + "\n" if status == 0 else ""
        return subprocess.CompletedProcess(argv, status, stdout, error)

    def verbs(self) -> List[List[str]]:
        return [argv[1:] for argv, _ in self.calls]

    def probe_run(self) -> List[str]:
        return next(argv for argv, _ in self.calls if argv[1] == "run")


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch) -> FakeRuntime:
    fake = FakeRuntime()
    monkeypatch.setattr(local_container.subprocess, "run", fake)
    monkeypatch.setattr(
        local_container.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in ("docker", "podman") else None,
    )
    monkeypatch.setattr(local_container, "_host_identity", lambda: (1000, 1001))
    monkeypatch.setattr(local_container.time, "sleep", lambda seconds: None)
    return fake


def _evaluator(tmp_path: Path, name: str = "evaluate.py") -> Path:
    task = tmp_path / "task"
    task.mkdir(exist_ok=True)
    evaluator = task / name
    evaluator.write_text("print('evaluating')\n", encoding="utf-8")
    return evaluator


def _config(tmp_path: Path, **overrides: Any) -> LocalContainerJobConfig:
    values: Dict[str, Any] = {
        "runtime": "docker",
        "image": IMAGE,
        "eval_program_path": str(_evaluator(tmp_path)),
    }
    values.update(overrides)
    return LocalContainerJobConfig(**values)


def _generation(tmp_path: Path) -> Tuple[str, str]:
    gen_dir = tmp_path / "results_run" / "gen_3"
    results = gen_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    program = gen_dir / "main.py"
    program.write_text("def run():\n    return 1\n", encoding="utf-8")
    return str(program), str(results)


def _command(scheduler: JobScheduler, tmp_path: Path) -> List[str]:
    program, results = _generation(tmp_path)
    container = scheduler._new_container_evaluation(results)
    return scheduler._build_command(program, results, container)


def _after_image(cmd: List[str]) -> List[str]:
    assert cmd.count(IMAGE_ID) == 1
    return cmd[cmd.index(IMAGE_ID) + 1 :]


def _options(cmd: List[str]) -> List[str]:
    return cmd[2 : cmd.index(IMAGE_ID)]


def _env_settings(cmd: List[str]) -> List[str]:
    return [value for flag, value in zip(cmd, cmd[1:]) if flag == "-e"]


def _output_dirs(tmp_path: Path) -> List[Path]:
    return list(tmp_path.rglob(f"{local_container.OUTPUT_PREFIX}*"))


# --- Configuration -----------------------------------------------------------


def test_runtime_and_image_are_required() -> None:
    with pytest.raises(TypeError):
        LocalContainerJobConfig()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        LocalContainerJobConfig(runtime="docker")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        LocalContainerJobConfig(image=IMAGE)  # type: ignore[call-arg]


def test_unknown_runtime_is_refused() -> None:
    with pytest.raises(ValueError, match="runtime"):
        LocalContainerJobConfig(runtime="lxc", image=IMAGE)


@pytest.mark.parametrize(
    "image",
    ["", "--privileged", "-v", " task", "task name", "task\n", "task;rm", 7],
)
def test_image_that_is_not_a_plain_reference_is_refused(image: Any) -> None:
    with pytest.raises(ValueError, match="image"):
        LocalContainerJobConfig(runtime="docker", image=image)


@pytest.mark.parametrize(
    "image",
    [
        "python:3.12-slim",
        "localhost:5000/team/task:v1",
        "ghcr.io/org/task@sha256:" + "a" * 64,
    ],
)
def test_image_references_are_accepted(image: str) -> None:
    assert LocalContainerJobConfig(runtime="podman", image=image).image == image


@pytest.mark.parametrize("field", ["memory_mb", "pids_limit", "tmpfs_mb", "shm_mb"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "64", None])
def test_limits_must_be_positive_integers(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        LocalContainerJobConfig(runtime="docker", image="task", **{field: value})


@pytest.mark.parametrize("field", ["tmp_noexec", "allow_network"])
@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_switches_must_be_booleans(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        LocalContainerJobConfig(runtime="docker", image="task", **{field: value})


def test_time_is_validated() -> None:
    with pytest.raises(ValueError):
        LocalContainerJobConfig(runtime="docker", image="task", time="one hour")


@pytest.mark.parametrize("name", ["FOO=bar", "FOO BAR", "1FOO", "-e", "FOO-BAR"])
def test_passthrough_names_must_be_plain_identifiers(name: str) -> None:
    with pytest.raises(ValueError, match="eval_env_passthrough"):
        LocalContainerJobConfig(
            runtime="docker", image="task", eval_env_passthrough=[name]
        )


@pytest.mark.parametrize(
    "name",
    [
        "HOME",
        "PYTHONUNBUFFERED",
        "SHINKA_SKIP_DOTENV",
        "SHINKA_DEADLINE_INIT",
        "OMP_NUM_THREADS",
    ],
)
def test_passthrough_cannot_override_the_container_environment(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        LocalContainerJobConfig(
            runtime="docker", image="task", eval_env_passthrough=[name]
        )


def test_launcher_set_variables_cannot_be_passed_through() -> None:
    thread_caps = scheduler_module._numeric_thread_env(1)
    eval_env = JobScheduler("slurm_conda", SlurmCondaJobConfig())._build_eval_env()

    assert set(thread_caps) | set(eval_env) <= CONTAINER_ENV_VARS


@pytest.mark.parametrize(
    "container_path",
    [
        "data",
        "/",
        "/shinka",
        "/shinka/extra",
        "/tmp/data",
        "/proc",
        "/dev/data",
        "/sys",
        "/data/../etc",
        "/data/",
        "/data//x",
        "/a,b",
        "/data\nx",
    ],
)
def test_ro_mount_targets_are_validated(container_path: str) -> None:
    with pytest.raises(ValueError, match="ro_mounts"):
        LocalContainerJobConfig(
            runtime="docker", image="task", ro_mounts={"/srv/data": container_path}
        )


@pytest.mark.parametrize(
    "mounts", [["/srv/data"], {"/srv/a,b": "/data"}, {"": "/data"}]
)
def test_ro_mounts_must_map_plain_host_paths(mounts: Any) -> None:
    with pytest.raises(ValueError, match="ro_mounts"):
        LocalContainerJobConfig(runtime="docker", image="task", ro_mounts=mounts)


def test_hydra_instantiates_the_config() -> None:
    config = instantiate(
        OmegaConf.create(
            {
                "_target_": "shinka.launch.LocalContainerJobConfig",
                "runtime": "podman",
                "image": "shinka-task:1",
                "time": "00:05:00",
                "eval_env_passthrough": ["JUDGE_API_KEY"],
                "ro_mounts": {"/srv/data": "/data"},
            }
        )
    )

    assert isinstance(config, LocalContainerJobConfig)
    assert config.runtime == "podman"
    assert config.eval_env_passthrough == ["JUDGE_API_KEY"]
    assert config.ro_mounts == {"/srv/data": "/data"}
    assert type(config.ro_mounts) is dict


def test_hydra_reports_a_missing_image() -> None:
    with pytest.raises(Exception, match="image"):
        instantiate(
            OmegaConf.create(
                {
                    "_target_": "shinka.launch.LocalContainerJobConfig",
                    "runtime": "docker",
                }
            )
        )


def test_both_local_job_types_count_as_local(tmp_path: Path) -> None:
    assert LOCAL_JOB_TYPES == ("local", "local_container")
    assert is_local_job_config(LocalJobConfig())
    assert is_local_job_config(_config(tmp_path))


# --- Startup probe: fail closed ------------------------------------------------


def test_missing_runtime_binary_fails_closed(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_container.shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="docker.*not found"):
        JobScheduler("local_container", _config(tmp_path))
    assert fake_runtime.calls == []


def test_unreachable_runtime_fails_closed(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    fake_runtime.info_returncode = 1

    with pytest.raises(RuntimeError, match="cannot connect"):
        JobScheduler("local_container", _config(tmp_path))


@pytest.mark.parametrize("runtime", ["docker", "podman"])
def test_runtime_without_cgroup_v2_fails_closed(
    tmp_path: Path, fake_runtime: FakeRuntime, runtime: str
) -> None:
    fake_runtime.cgroup_v2 = False

    with pytest.raises(RuntimeError, match="cgroup v2"):
        JobScheduler("local_container", _config(tmp_path, runtime=runtime))


@pytest.mark.parametrize("limit", ["MemoryLimit", "PidsLimit"])
def test_docker_that_cannot_enforce_a_limit_fails_closed(
    tmp_path: Path, fake_runtime: FakeRuntime, limit: str
) -> None:
    fake_runtime.limits[limit] = False

    with pytest.raises(RuntimeError, match="cannot enforce"):
        JobScheduler("local_container", _config(tmp_path))


@pytest.mark.parametrize("controller", ["memory", "pids"])
def test_podman_without_a_cgroup_controller_fails_closed(
    tmp_path: Path, fake_runtime: FakeRuntime, controller: str
) -> None:
    fake_runtime.controllers.remove(controller)

    with pytest.raises(RuntimeError, match=f"cannot enforce {controller}"):
        JobScheduler("local_container", _config(tmp_path, runtime="podman"))


@pytest.mark.parametrize(
    "applied",
    [
        {"memory": "max"},
        {"pids": "max"},
        {"swap": "max"},
        {"memory": None, "pids": None, "swap": None},
    ],
    ids=["memory", "pids", "swap", "no-cgroup-files"],
)
def test_limits_the_probe_container_does_not_get_fail_closed(
    tmp_path: Path, fake_runtime: FakeRuntime, applied: Dict[str, Any]
) -> None:
    fake_runtime.applied = applied

    with pytest.raises(RuntimeError, match="does not apply the requested limits"):
        JobScheduler("local_container", _config(tmp_path))


def test_swap_limit_is_moot_on_a_host_without_swap(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    # Docker reports SwapLimit=False on swapless hosts without memory.swap.max.
    fake_runtime.limits["SwapLimit"] = False
    fake_runtime.applied = {"swap": None, "host_swap_kb": 0}

    JobScheduler("local_container", _config(tmp_path)).shutdown()


def test_docker_without_swap_limit_fails_when_host_has_swap(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    fake_runtime.limits["SwapLimit"] = False
    fake_runtime.applied = {"swap": None, "host_swap_kb": 4096}

    with pytest.raises(RuntimeError, match="memory.swap.max"):
        JobScheduler("local_container", _config(tmp_path))


@pytest.mark.parametrize("runtime", ["docker", "podman"])
def test_probe_container_runs_isolated_with_the_requested_limits(
    tmp_path: Path, fake_runtime: FakeRuntime, runtime: str
) -> None:
    JobScheduler(
        "local_container",
        _config(tmp_path, runtime=runtime, memory_mb=512, pids_limit=32),
    ).shutdown()
    probe = fake_runtime.probe_run()

    for flag in [
        "--rm",
        "--pull=never",
        "--read-only",
        "--cap-drop=ALL",
        "--network=none",
        "--init",
        "--memory=512m",
        "--memory-swap=512m",
        "--pids-limit=32",
        "--entrypoint=python",
        "--user=1000:1001",
    ]:
        assert flag in probe, flag
    assert probe[probe.index(IMAGE_ID) + 1 :] == ["-c", local_container.LIMITS_PROBE]
    assert not any(a.startswith("--mount") for a in probe)


def test_probe_container_matches_init_setting_when_time_is_set(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    JobScheduler(
        "local_container", _config(tmp_path, runtime="podman", time="00:05:00")
    ).shutdown()
    probe = fake_runtime.probe_run()

    assert "--init=false" in probe and "--init" not in probe


def test_missing_image_fails_closed_and_is_never_pulled(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    fake_runtime.image_returncode = 1

    with pytest.raises(RuntimeError, match="shinka-task:latest.*--pull=never"):
        JobScheduler("local_container", _config(tmp_path))
    assert not any(verb[0] == "pull" for verb in fake_runtime.verbs())


def test_image_declaring_volumes_is_refused(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    fake_runtime.volumes = {"/data": {}}

    with pytest.raises(ValueError, match="/data"):
        JobScheduler("local_container", _config(tmp_path))


@pytest.mark.parametrize(
    "answer",
    [
        {"Id": IMAGE_ID, "Config": {}},
        [],
        [{"Id": IMAGE_ID, "Config": {}}, {"Id": IMAGE_ID, "Config": {}}],
        [{"Id": "latest", "Config": {}}],
        [{"Id": IMAGE_ID}],
        [{"Id": IMAGE_ID, "Config": None}],
        [{"ID": IMAGE_ID, "Config": {}}],
        "x",
    ],
)
def test_unexpected_image_description_fails_closed(
    tmp_path: Path, fake_runtime: FakeRuntime, answer: Any
) -> None:
    fake_runtime.image_answer = answer

    with pytest.raises(RuntimeError, match="Unexpected description"):
        JobScheduler("local_container", _config(tmp_path))


@pytest.mark.parametrize("verb", ["info", "image", "run"])
def test_a_probe_that_hangs_fails_closed(
    tmp_path: Path, fake_runtime: FakeRuntime, verb: str
) -> None:
    fake_runtime.timeout_on = verb

    with pytest.raises(RuntimeError, match="did not answer"):
        JobScheduler("local_container", _config(tmp_path))


def test_missing_evaluator_is_refused(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    config = _config(tmp_path, eval_program_path=str(tmp_path / "nowhere.py"))

    with pytest.raises(ValueError, match="nowhere.py"):
        JobScheduler("local_container", config)


def test_hydra_evaluator_is_refused_until_containers_get_its_config(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    hydra_evaluator = _evaluator(tmp_path, "eval_hydra.py")

    with pytest.raises(ValueError, match="eval_hydra.py"):
        JobScheduler(
            "local_container",
            _config(tmp_path, eval_program_path=str(hydra_evaluator)),
        )


@pytest.mark.parametrize(
    "secret",
    [".env", ".env.local", ".envrc", ".git", "assets/.env", "vendor/lib/.git"],
)
def test_evaluator_directory_holding_secrets_is_refused(
    tmp_path: Path, fake_runtime: FakeRuntime, secret: str
) -> None:
    config = _config(tmp_path)
    path = Path(config.eval_program_path or "").parent / secret
    path.parent.mkdir(parents=True, exist_ok=True)
    if secret.endswith(".git"):
        path.mkdir()
    else:
        path.write_text(f"OPENAI_API_KEY={SECRET}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"\.env|\.git"):
        JobScheduler("local_container", config)


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no Unix sockets")
def test_evaluator_directory_holding_a_socket_is_refused(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    config = _config(tmp_path)
    task = Path(config.eval_program_path or "").parent
    listener = socket.socket(getattr(socket, "AF_UNIX"))
    try:
        try:
            listener.bind(str(task / "docker.sock"))
        except OSError as e:
            pytest.skip(f"cannot bind a Unix socket here: {e}")
        with pytest.raises(ValueError, match="socket, pipe or device"):
            JobScheduler("local_container", config)
    finally:
        listener.close()


@pytest.mark.parametrize(
    "kind", [stat.S_IFSOCK, stat.S_IFIFO, stat.S_IFCHR, stat.S_IFBLK]
)
def test_evaluator_directory_holding_a_special_file_is_refused(
    tmp_path: Path,
    fake_runtime: FakeRuntime,
    monkeypatch: pytest.MonkeyPatch,
    kind: int,
) -> None:
    config = _config(tmp_path)
    special = Path(config.eval_program_path or "").parent / "endpoint"
    special.write_text("", encoding="utf-8")
    real_lstat = os.lstat

    def lstat(path: Any) -> os.stat_result:
        result = real_lstat(path)
        if Path(path) == special:
            fields = list(result)
            fields[stat.ST_MODE] = kind | 0o600
            return os.stat_result(fields)
        return result

    monkeypatch.setattr(local_container.os, "lstat", lstat)

    with pytest.raises(ValueError, match="socket, pipe or device"):
        JobScheduler("local_container", config)


@POSIX_ONLY
def test_evaluator_directory_holding_a_named_pipe_is_refused(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    config = _config(tmp_path)
    getattr(os, "mkfifo")(Path(config.eval_program_path or "").parent / "channel")

    with pytest.raises(ValueError, match="socket, pipe or device"):
        JobScheduler("local_container", config)


def test_single_file_ro_mount_checks_regular_files_and_refuses_secrets(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    asset = tmp_path / "weights.bin"
    asset.write_bytes(b"1234")
    scheduler = JobScheduler(
        "local_container", _config(tmp_path, ro_mounts={str(asset): "/data/weights.bin"})
    )
    try:
        assert scheduler._container is not None
        assert scheduler._container.ro_mounts == ((asset.resolve(), "/data/weights.bin"),)
    finally:
        scheduler.shutdown()

    dotenv = tmp_path / ".env"
    dotenv.write_text(f"OPENAI_API_KEY={SECRET}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.env"):
        JobScheduler(
            "local_container", _config(tmp_path, ro_mounts={str(dotenv): "/data/env"})
        )


@POSIX_ONLY
def test_single_file_ro_mount_refuses_named_pipe(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    pipe = tmp_path / "stream.fifo"
    getattr(os, "mkfifo")(pipe)

    with pytest.raises(ValueError, match="not a regular file"):
        JobScheduler(
            "local_container", _config(tmp_path, ro_mounts={str(pipe): "/data/stream"})
        )


@pytest.mark.parametrize("where", ["evaluator", "ro_mount"])
def test_a_mount_inside_a_mounted_directory_is_refused(
    tmp_path: Path,
    fake_runtime: FakeRuntime,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
) -> None:
    # A bind mount of the same filesystem keeps its device number, and may
    # stay writable inside a read-only mount.
    data = tmp_path / "data"
    (data / "inner").mkdir(parents=True)
    config = _config(tmp_path, ro_mounts={str(data): "/data"})
    task = Path(config.eval_program_path or "").parent
    (task / "inner").mkdir()
    inner = (task if where == "evaluator" else data) / "inner"
    mounts = [os.path.realpath(tmp_path.anchor), os.path.realpath(inner)]
    monkeypatch.setattr(local_container, "_mount_points", lambda: mounts)

    with pytest.raises(ValueError, match="another mount"):
        JobScheduler("local_container", config)


def test_a_mount_at_or_above_a_mounted_directory_is_fine(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    task = Path(config.eval_program_path or "").parent
    mounts = [os.path.realpath(tmp_path.anchor), os.path.realpath(task)]
    monkeypatch.setattr(local_container, "_mount_points", lambda: mounts)

    JobScheduler("local_container", config).shutdown()


def test_mount_points_are_read_with_their_escapes(tmp_path: Path) -> None:
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
        "35 22 8:1 /srv/x /home/me/task\\040data/in rw - ext4 /dev/sda1 rw\n",
        encoding="utf-8",
    )

    assert local_container._mount_points(str(mountinfo)) == [
        "/",
        "/home/me/task data/in",
    ]


def test_mount_points_keep_whitespace_the_kernel_does_not_escape(
    tmp_path: Path,
) -> None:
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_bytes(
        "35 22 8:1 /srv/x /home/me/task dir/in rw - ext4 /dev/sda1 rw\n".encode()
    )

    assert local_container._mount_points(str(mountinfo)) == ["/home/me/task dir/in"]


def test_mount_points_keep_ascii_whitespace_the_kernel_does_not_escape(
    tmp_path: Path,
) -> None:
    # The kernel escapes space, tab, newline and backslash, nothing else.
    point = "/home/me/a\x0bb\x0cc/in"
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_bytes(
        f"35 22 8:1 /srv/x {point} rw - ext4 /dev/sda1 rw\n".encode("utf-8")
    )

    assert local_container._mount_points(str(mountinfo)) == [point]


def test_an_unreadable_mount_table_fails_closed_where_one_is_required(
    tmp_path: Path,
) -> None:
    absent = str(tmp_path / "absent")

    with pytest.raises(ValueError, match="mounts inside"):
        local_container._mount_points(absent, required=True)
    assert local_container._mount_points(absent, required=False) == []


def test_evaluator_directory_spanning_filesystems_is_refused(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    mounted = Path(config.eval_program_path or "").parent / "dataset"
    mounted.mkdir()
    real_lstat = os.lstat

    def lstat(path: Any) -> os.stat_result:
        result = real_lstat(path)
        if Path(path) == mounted:
            fields = list(result)
            fields[stat.ST_DEV] = result.st_dev + 1
            return os.stat_result(fields)
        return result

    monkeypatch.setattr(local_container.os, "lstat", lstat)

    with pytest.raises(ValueError, match="another filesystem"):
        JobScheduler("local_container", config)


def test_evaluator_directory_without_secrets_is_accepted(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    config = _config(tmp_path)
    task = Path(config.eval_program_path or "").parent
    (task / "environment.yml").write_text("name: task\n", encoding="utf-8")
    (task / ".environment").write_text("x\n", encoding="utf-8")
    (task / "env.py").write_text("X = 1\n", encoding="utf-8")
    (task / "data").mkdir()

    JobScheduler("local_container", config).shutdown()


def test_ro_mounts_must_exist_and_hold_no_secrets(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    missing = _config(tmp_path, ro_mounts={str(tmp_path / "absent"): "/data"})
    with pytest.raises(ValueError, match="absent"):
        JobScheduler("local_container", missing)

    data = tmp_path / "data"
    data.mkdir()
    (data / ".env").write_text(f"KEY={SECRET}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.env"):
        JobScheduler(
            "local_container", _config(tmp_path, ro_mounts={str(data): "/data"})
        )


@pytest.mark.parametrize(
    ("runtime", "rootless", "identity", "expected"),
    [
        ("docker", False, (1000, 1001), ("--user=1000:1001",)),
        ("docker", True, (1000, 1001), ("--user=0:0",)),
        ("podman", True, (1000, 1001), ("--userns=keep-id", "--user=1000:1001")),
        ("podman", False, (1000, 1001), ("--user=1000:1001",)),
        ("docker", False, None, ()),
        ("podman", True, None, ()),
    ],
    ids=[
        "rootful-docker",
        "rootless-docker",
        "rootless-podman",
        "rootful-podman",
        "docker-desktop-on-windows",
        "podman-on-windows",
    ],
)
def test_results_stay_owned_by_the_launching_user(
    runtime: str,
    rootless: bool,
    identity: Optional[Tuple[int, int]],
    expected: Tuple[str, ...],
) -> None:
    assert local_container.identity_args(runtime, rootless, identity) == expected


@pytest.mark.parametrize("runtime", ["docker", "podman"])
@pytest.mark.parametrize("rootless", [False, True])
def test_probe_reads_whether_the_runtime_is_rootless(
    tmp_path: Path, fake_runtime: FakeRuntime, runtime: str, rootless: bool
) -> None:
    fake_runtime.rootless = rootless
    scheduler = JobScheduler("local_container", _config(tmp_path, runtime=runtime))

    options = _options(_command(scheduler, tmp_path))

    expected = local_container.identity_args(runtime, rootless, (1000, 1001))
    assert tuple(o for o in options if o.startswith(("--user", "--userns"))) == expected


def test_control_commands_get_no_credentials(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("JUDGE_API_KEY", SECRET)
    monkeypatch.setenv("DOCKER_HOST", "unix:///run/user/1000/docker.sock")
    fake_runtime.running = ["c0ffee"]

    scheduler = JobScheduler(
        "local_container", _config(tmp_path, eval_env_passthrough=["JUDGE_API_KEY"])
    )
    scheduler.shutdown()

    assert len(fake_runtime.calls) >= 5  # info, image, probe run, ps, rm
    for _, kwargs in fake_runtime.calls:
        env = kwargs["env"]
        assert "OPENAI_API_KEY" not in env
        assert "JUDGE_API_KEY" not in env  # passed through to `run` only
        assert env["DOCKER_HOST"] == "unix:///run/user/1000/docker.sock"
        assert kwargs["timeout"] > 0


# --- The container command ----------------------------------------------------


def test_command_runs_the_evaluator_isolated(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    program, results = _generation(tmp_path)
    container = scheduler._new_container_evaluation(results)
    assert container is not None
    cmd = scheduler._build_command(program, results, container)
    options = _options(cmd)

    assert cmd[:2] == ["/usr/bin/docker", "run"]
    for flag in [
        "--rm",
        "--init",
        "--pull=never",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--network=none",
        "--memory=2048m",
        "--memory-swap=2048m",
        "--pids-limit=256",
        "--shm-size=64m",
        "--tmpfs=/tmp:rw,nosuid,nodev,exec,size=512m",
        "--workdir=/shinka/evaluator",
        "--entrypoint=python",
        f"--name={container.name}",
        f"--label=shinka.run={scheduler.run_id}",
        "--user=1000:1001",
    ]:
        assert flag in options, flag
    task_dir = Path(scheduler.config.eval_program_path or "").resolve().parent
    mounts = [o for o in options if o.startswith("--mount")]
    assert mounts == [
        f"--mount=type=bind,src={task_dir},dst=/shinka/evaluator,readonly",
        f"--mount=type=bind,src={Path(program).resolve()},"
        "dst=/shinka/program/main.py,readonly",
        f"--mount=type=bind,src={container.output_dir},dst=/shinka/results",
    ]
    assert IMAGE not in cmd  # the inspected image id, which no tag can move
    assert _after_image(cmd) == [
        "/shinka/evaluator/evaluate.py",
        "--program_path",
        "/shinka/program/main.py",
        "--results_dir",
        "/shinka/results",
    ]


def test_container_writes_to_an_output_directory_of_its_own(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    _, results = _generation(tmp_path)

    first = scheduler._new_container_evaluation(results)
    second = scheduler._new_container_evaluation(results)

    assert first is not None and second is not None
    assert first.name != second.name
    assert first.output_dir != second.output_dir
    for container in (first, second):
        assert container.staging_dir is not None
        assert container.staging_dir.parent == Path(results).resolve().parent
        assert container.output_dir == container.staging_dir / "out"
        assert container.output_dir.is_dir()
        assert list(container.output_dir.iterdir()) == []
        if os.name == "posix":
            assert stat.S_IMODE(container.staging_dir.stat().st_mode) == 0o700
            assert stat.S_IMODE(container.output_dir.stat().st_mode) == 0o700
        assert container.results_dir == Path(results).resolve()


def test_ro_mounts_are_read_only_and_nothing_else_is_writable(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    scheduler = JobScheduler(
        "local_container", _config(tmp_path, ro_mounts={str(data): "/data"})
    )
    options = _options(_command(scheduler, tmp_path))
    mounts = [o for o in options if o.startswith("--mount")]

    assert f"--mount=type=bind,src={data.resolve()},dst=/data,readonly" in mounts
    writable = [m for m in mounts if not m.endswith(",readonly")]
    assert len(writable) == 1
    assert writable[0].endswith(",dst=/shinka/results")
    assert local_container.OUTPUT_PREFIX in writable[0]
    assert not any(o.startswith(("-v", "--volume")) for o in options)


@pytest.mark.parametrize("remote", [False, True])
def test_podman_takes_nothing_implicit_from_its_configuration(
    tmp_path: Path, fake_runtime: FakeRuntime, remote: bool
) -> None:
    fake_runtime.remote = remote
    scheduler = JobScheduler("local_container", _config(tmp_path, runtime="podman"))
    options = _options(_command(scheduler, tmp_path))

    assert "--http-proxy=false" in options
    assert "--pid=private" in options
    # A remote Podman client does not know the option.
    assert ("--env-host=false" in options) is not remote
    assert not any(o.startswith("--read-only-tmpfs") for o in options)


def test_docker_gets_no_podman_only_options(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path, time="00:01:00"))
    options = _options(_command(scheduler, tmp_path))

    assert not any(
        o.startswith(("--http-proxy", "--env-host", "--pid=", "--timeout"))
        for o in options
    )


def test_network_and_noexec_switches(tmp_path: Path, fake_runtime: FakeRuntime) -> None:
    scheduler = JobScheduler(
        "local_container", _config(tmp_path, allow_network=True, tmp_noexec=True)
    )
    options = _options(_command(scheduler, tmp_path))

    assert not any(o.startswith("--network") for o in options)
    assert "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=512m" in options


def test_passthrough_values_never_reach_the_command(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", SECRET)
    scheduler = JobScheduler(
        "local_container", _config(tmp_path, eval_env_passthrough=["JUDGE_API_KEY"])
    )
    cmd = _command(scheduler, tmp_path)

    assert SECRET not in " ".join(cmd)
    assert not any(part.startswith("JUDGE_API_KEY=") for part in cmd)
    assert "JUDGE_API_KEY" in _env_settings(cmd)


def test_runtime_proxy_settings_are_blanked_unless_passed_through(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", f"http://user:{SECRET}@proxy:3128")
    scheduler = JobScheduler(
        "local_container", _config(tmp_path, eval_env_passthrough=["NO_PROXY"])
    )
    cmd = _command(scheduler, tmp_path)
    settings = _env_settings(cmd)

    assert SECRET not in " ".join(cmd)
    for name in local_container.PROXY_ENV_VARS:
        if name == "NO_PROXY":
            assert "NO_PROXY" in settings
            assert "NO_PROXY=" not in settings
        else:
            assert f"{name}=" in settings, name


def test_container_environment_is_fixed_and_carries_the_eval_settings(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler(
        "local_container",
        _config(tmp_path, numeric_threads_per_job=2, eval_verbose=False),
    )
    cmd = _command(scheduler, tmp_path)
    settings = _env_settings(cmd)

    for setting in [
        "HOME=/tmp",
        "TMPDIR=/tmp",
        "PYTHONUNBUFFERED=1",
        "PYTHONDONTWRITEBYTECODE=1",
        "SHINKA_SKIP_DOTENV=1",
        "PYTHONIOENCODING=utf-8",
        "SHINKA_EVAL_VERBOSE=0",
        "OMP_NUM_THREADS=2",
        "OPENBLAS_NUM_THREADS=2",
    ]:
        assert setting in settings, setting
    assert "SHINKA_DEADLINE_INIT=1" not in settings
    assert not any(o.startswith("--env-file") for o in cmd)


@pytest.mark.parametrize("runtime", ["docker", "podman"])
def test_time_puts_a_deadline_process_first_in_the_container(
    tmp_path: Path, fake_runtime: FakeRuntime, runtime: str
) -> None:
    scheduler = JobScheduler(
        "local_container", _config(tmp_path, runtime=runtime, time="00:01:00")
    )
    cmd = _command(scheduler, tmp_path)
    options = _options(cmd)
    tail = _after_image(cmd)
    deadline = 60 + local_container.DEADLINE_GRACE_SECONDS

    # Explicitly no init: one configured in the runtime would come first.
    assert "--init=false" in options and "--init" not in options
    assert "--entrypoint=python" in options
    assert "SHINKA_DEADLINE_INIT=1" in _env_settings(cmd)
    assert tail[:2] == ["-c", local_container.DEADLINE_INIT]
    assert float(tail[2]) == deadline
    assert tail[3:5] == ["python", "/shinka/evaluator/evaluate.py"]
    timeouts = [o for o in options if o.startswith("--timeout")]
    assert timeouts == ([f"--timeout={int(deadline)}"] if runtime == "podman" else [])


def test_extra_cmd_args_follow_the_evaluator(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler(
        "local_container", _config(tmp_path, extra_cmd_args={"num_runs": 3})
    )

    assert _after_image(_command(scheduler, tmp_path))[-2:] == ["--num_runs", "3"]


def test_extra_cmd_args_none_is_tolerated(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler(
        "local_container", _config(tmp_path, extra_cmd_args=None)
    )

    tail = _after_image(_command(scheduler, tmp_path))
    assert tail == [
        "/shinka/evaluator/evaluate.py",
        "--program_path",
        "/shinka/program/main.py",
        "--results_dir",
        "/shinka/results",
    ]


def test_find_unsafe_entries_prunes_foreign_filesystems_and_stops_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "task"
    foreign = root / "mounted_dataset"
    deep = foreign / "deep"
    deep.mkdir(parents=True)
    (deep / "file.txt").write_text("x", encoding="utf-8")
    real_lstat = os.lstat
    visited: List[Path] = []

    def fake_lstat(path: Any) -> os.stat_result:
        p = Path(path)
        visited.append(p)
        result = real_lstat(path)
        if p == foreign:
            fields = list(result)
            fields[stat.ST_DEV] = result.st_dev + 1
            return os.stat_result(fields)
        return result

    monkeypatch.setattr(local_container.os, "lstat", fake_lstat)
    monkeypatch.setattr(local_container, "_mount_points", lambda: [])

    found = local_container.find_unsafe_entries(root)

    assert found == [f"{foreign} (another filesystem)"]
    assert deep not in visited
    assert visited.count(foreign) == 1


def test_paths_the_mount_syntax_cannot_carry_are_refused(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    gen_dir = tmp_path / "gen,1"
    (gen_dir / "results").mkdir(parents=True)
    (gen_dir / "main.py").write_text("x = 1\n", encoding="utf-8")
    results = str(gen_dir / "results")
    container = scheduler._new_container_evaluation(results)

    with pytest.raises(ValueError, match=","):
        scheduler._build_command(str(gen_dir / "main.py"), results, container)


def test_candidate_must_be_a_regular_file(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    program, results = _generation(tmp_path)
    container = scheduler._new_container_evaluation(results)

    with pytest.raises(ValueError, match="not a regular file"):
        scheduler._build_command(str(tmp_path), results, container)
    link = tmp_path / "linked.py"
    try:
        link.symlink_to(program)
    except OSError as e:
        pytest.skip(f"cannot create symbolic links here: {e}")
    with pytest.raises(ValueError, match="not a regular file"):
        scheduler._build_command(str(link), results, container)


# --- The deadline process -----------------------------------------------------


@pytest.mark.parametrize(("child_exit", "expected"), [(0, 0), (3, 3)])
def test_deadline_process_passes_the_exit_status_through(
    child_exit: int, expected: int
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            local_container.DEADLINE_INIT,
            "30",
            sys.executable,
            "-c",
            f"raise SystemExit({child_exit})",
        ],
        timeout=60,
    )

    assert result.returncode == expected


def test_deadline_process_ends_an_evaluation_that_overruns() -> None:
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-c", local_container.DEADLINE_INIT, "1", *SLEEPER],
        timeout=60,
        capture_output=True,
        text=True,
    )

    assert result.returncode == local_container.DEADLINE_EXIT_STATUS
    assert "deadline" in result.stderr
    assert time.monotonic() - started < 30


def test_deadline_process_refuses_to_run_other_than_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # In a container it must be the first process; here it is not.
    result = subprocess.run(
        [sys.executable, "-c", local_container.DEADLINE_INIT, "30", *SLEEPER],
        timeout=60,
        capture_output=True,
        text=True,
        env={**os.environ, "SHINKA_DEADLINE_INIT": "1"},
    )

    assert result.returncode == 125
    assert "first" in result.stderr


@POSIX_ONLY
def test_deadline_process_forwards_signal_and_exits_with_orphan_alive() -> None:
    import signal

    # Child spawns a sleeping grandchild, then exits with code 7 on SIGTERM.
    child_code = (
        "import signal, subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "signal.signal(signal.SIGTERM, lambda s, f: sys.exit(7)); "
        "print('READY', flush=True); "
        "time.sleep(30)"
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            local_container.DEADLINE_INIT,
            "30",
            sys.executable,
            "-c",
            child_code,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        started = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=10)
        assert code == 7
        assert time.monotonic() - started < 10
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait(timeout=10)


# --- Collecting the output ----------------------------------------------------


def _output(tmp_path: Path) -> Tuple[Path, Path]:
    output = tmp_path / "output"
    results = tmp_path / "results"
    output.mkdir()
    results.mkdir()
    return output, results


def test_regular_files_and_directories_are_collected(tmp_path: Path) -> None:
    output, results = _output(tmp_path)
    (output / "metrics.json").write_text('{"score": 1}', encoding="utf-8")
    (output / "plots").mkdir()
    (output / "plots" / "best.png").write_bytes(b"\x89PNG")

    local_container.collect_output(output, results)

    assert (results / "metrics.json").read_text(encoding="utf-8") == '{"score": 1}'
    assert (results / "plots" / "best.png").read_bytes() == b"\x89PNG"


def test_launcher_logs_are_never_replaced(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output, results = _output(tmp_path)
    (results / "job_log.out").write_text("real log", encoding="utf-8")
    (output / "job_log.out").write_text("forged log", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        local_container.collect_output(output, results)

    assert (results / "job_log.out").read_text(encoding="utf-8") == "real log"
    assert "job_log.out (the launcher's log)" in caplog.text


def test_stale_results_are_replaced_not_reused(tmp_path: Path) -> None:
    output, results = _output(tmp_path)
    (results / "metrics.json").write_text('{"score": "old"}', encoding="utf-8")
    (results / "plots").write_text("a file where a directory goes", encoding="utf-8")
    (output / "metrics.json").write_text('{"score": "new"}', encoding="utf-8")
    (output / "plots").mkdir()
    (output / "plots" / "a.png").write_bytes(b"png")

    local_container.collect_output(output, results)

    assert (results / "metrics.json").read_text(encoding="utf-8") == '{"score": "new"}'
    assert (results / "plots" / "a.png").read_bytes() == b"png"


def test_a_stale_link_in_the_results_is_replaced_not_followed(tmp_path: Path) -> None:
    output, results = _output(tmp_path)
    secret = tmp_path / "id_rsa"
    secret.write_text(SECRET, encoding="utf-8")
    try:
        (results / "metrics.json").symlink_to(secret)
    except OSError as e:
        pytest.skip(f"cannot create symbolic links here: {e}")
    (output / "metrics.json").write_text("{}", encoding="utf-8")

    local_container.collect_output(output, results)

    assert not (results / "metrics.json").is_symlink()
    assert (results / "metrics.json").read_text(encoding="utf-8") == "{}"
    assert secret.read_text(encoding="utf-8") == SECRET


def test_links_into_the_host_are_left_behind(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output, results = _output(tmp_path)
    secret = tmp_path / "id_rsa"
    secret.write_text(SECRET, encoding="utf-8")
    try:
        (output / "metrics.json").symlink_to(secret)
        (output / "logs").symlink_to(tmp_path, target_is_directory=True)
    except OSError as e:  # Windows without the privilege to make links
        pytest.skip(f"cannot create symbolic links here: {e}")

    with caplog.at_level(logging.WARNING):
        local_container.collect_output(output, results)

    assert list(results.iterdir()) == []
    assert "metrics.json" in caplog.text


@POSIX_ONLY
def test_pipes_are_left_behind(tmp_path: Path) -> None:
    output, results = _output(tmp_path)
    getattr(os, "mkfifo")(output / "correct.json")

    local_container.collect_output(output, results)  # must not block

    assert list(results.iterdir()) == []


def test_output_beyond_the_size_limit_is_left_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_container, "MAX_OUTPUT_BYTES", 10)
    output, results = _output(tmp_path)
    (output / "a.txt").write_bytes(b"123456")
    (output / "b.txt").write_bytes(b"123456")  # fits alone, not with a.txt
    (output / "c.txt").write_bytes(b"x" * 20)

    local_container.collect_output(output, results)

    collected = sorted(p.name for p in results.iterdir())
    assert len(collected) == 1 and collected[0] in ("a.txt", "b.txt")
    assert (results / collected[0]).read_bytes() == b"123456"


def test_output_beyond_the_file_and_depth_limits_is_left_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_container, "MAX_OUTPUT_FILES", 2)
    monkeypatch.setattr(local_container, "MAX_OUTPUT_DEPTH", 1)
    output, results = _output(tmp_path)
    for name in ("a", "b", "c"):
        (output / name).write_text(name, encoding="utf-8")
    (output / "d1" / "d2").mkdir(parents=True)
    (output / "d1" / "d2" / "deep.txt").write_text("deep", encoding="utf-8")

    local_container.collect_output(output, results)

    assert len([p for p in results.iterdir() if p.is_file()]) == 2
    assert (results / "d1").is_dir()
    assert not (results / "d1" / "d2").exists()


def test_collection_stops_at_the_entry_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(local_container, "MAX_OUTPUT_ENTRIES", 5)
    output, results = _output(tmp_path)
    for index in range(20):
        (output / f"dir{index}").mkdir()
        (output / f"dir{index}" / "f").write_text("x", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        local_container.collect_output(output, results)

    assert len(list(results.rglob("*"))) <= 5
    assert "Stopped collecting the output" in caplog.text


def test_left_behind_entries_are_counted_but_listed_only_by_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(local_container, "MAX_OUTPUT_FILES", 0)
    output, results = _output(tmp_path)
    for index in range(40):
        (output / f"f{index}").write_text("x", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        local_container.collect_output(output, results)

    assert "Left 40 entries" in caplog.text
    assert caplog.text.count("past a limit") == 10
    assert len(caplog.records) == 1


def test_a_verdict_left_from_an_earlier_evaluation_is_cleared(
    tmp_path: Path,
) -> None:
    results = tmp_path / "gen_1" / "results"
    results.mkdir(parents=True)
    (results / "metrics.json").write_text('{"score": "old"}', encoding="utf-8")
    (results / "correct.json").write_text('{"correct": true}', encoding="utf-8")
    (results / "job_log.out").write_text("old log", encoding="utf-8")

    evaluation = local_container.new_evaluation("run", str(results))

    assert not (results / "metrics.json").exists()
    assert not (results / "correct.json").exists()
    assert (results / "job_log.out").exists()
    local_container.discard_evaluation(evaluation)


def test_output_is_deleted_even_when_collecting_fails(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, results = _output(tmp_path)
    evaluation = local_container.ContainerEvaluation("c1", output, results)

    def broken(source: Path, target: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(local_container, "collect_output", broken)

    with pytest.raises(OSError, match="disk full"):
        local_container.finish_evaluation("/usr/bin/docker", evaluation, {})
    assert not output.exists()


def test_finishing_removes_the_container_before_collecting(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    output, results = _output(tmp_path)
    (output / "metrics.json").write_text("{}", encoding="utf-8")
    evaluation = local_container.ContainerEvaluation("c1", output, results)
    fake_runtime.rm_answers = [(1, "Error: No such container: c1")]

    local_container.finish_evaluation("/usr/bin/docker", evaluation, {})

    assert fake_runtime.verbs() == [["rm", "-f", "c1"]]
    assert (results / "metrics.json").exists()
    assert not output.exists()


def test_a_removal_in_progress_is_waited_out_before_collecting(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    output, results = _output(tmp_path)
    (output / "metrics.json").write_text("{}", encoding="utf-8")
    evaluation = local_container.ContainerEvaluation("c1", output, results)
    in_progress = (
        "Error response from daemon: removal of container c1 is already in progress"
    )
    fake_runtime.rm_answers = [(1, in_progress), (1, in_progress), (0, "")]

    local_container.finish_evaluation("/usr/bin/docker", evaluation, {})

    assert fake_runtime.verbs() == [["rm", "-f", "c1"]] * 3
    assert (results / "metrics.json").exists()


def test_a_removal_that_stays_in_progress_collects_nothing(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_container, "CONTROL_TIMEOUT_SECONDS", -1.0)
    output, results = _output(tmp_path)
    (output / "metrics.json").write_text("{}", encoding="utf-8")
    evaluation = local_container.ContainerEvaluation("c1", output, results)
    fake_runtime.rm_answers = [(1, "removal of container c1 is already in progress")]

    local_container.finish_evaluation("/usr/bin/docker", evaluation, {})

    assert not (results / "metrics.json").exists()
    assert not output.exists()


def test_remove_shrinks_timeout_to_remaining_deadline_on_retries(
    fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]

    def fake_monotonic() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(local_container, "CONTROL_TIMEOUT_SECONDS", 10.0)
    monkeypatch.setattr(local_container.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(local_container.time, "sleep", fake_sleep)

    in_progress = "removal of container c1 is already in progress"
    timeouts: List[float] = []

    def fake_run(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
        timeouts.append(kwargs["timeout"])
        now[0] += 4.0  # simulate a 4s daemon response
        if len(timeouts) == 1:
            return subprocess.CompletedProcess(list(cmd), 1, "", in_progress)
        return subprocess.CompletedProcess(list(cmd), 0, "", "")

    monkeypatch.setattr(local_container.subprocess, "run", fake_run)

    assert local_container._remove("/usr/bin/docker", "c1", {}) is True
    assert timeouts[0] == 10.0
    assert 0 < timeouts[1] <= 6.0


def test_output_of_a_container_that_may_still_run_is_not_collected(
    tmp_path: Path, fake_runtime: FakeRuntime, caplog: pytest.LogCaptureFixture
) -> None:
    output, results = _output(tmp_path)
    (output / "metrics.json").write_text("{}", encoding="utf-8")
    evaluation = local_container.ContainerEvaluation("c1", output, results)
    fake_runtime.rm_answers = [(1, "permission denied")]

    with caplog.at_level(logging.WARNING):
        local_container.finish_evaluation("/usr/bin/docker", evaluation, {})

    assert not (results / "metrics.json").exists()
    assert not output.exists()
    assert "may still be running" in caplog.text


@POSIX_ONLY
def test_output_the_container_made_read_only_is_still_deleted(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    output, results = _output(tmp_path)
    locked = output / "locked"
    locked.mkdir()
    (locked / "x").write_text("x", encoding="utf-8")
    locked.chmod(0o500)
    evaluation = local_container.ContainerEvaluation("c1", output, results)

    local_container.finish_evaluation("/usr/bin/docker", evaluation, {})

    assert not output.exists()


@pytest.mark.parametrize("gone", [True, False])
def test_permissions_come_back_only_once_the_container_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone: bool
) -> None:
    output = tmp_path / "output"
    (output / "a" / "b").mkdir(parents=True)
    (output / "file").write_text("x", encoding="utf-8")
    changed: List[str] = []
    real_chmod = os.chmod

    def chmod(path: Any, mode: int, **kwargs: Any) -> None:
        if kwargs.get("dir_fd") is not None:
            changed.append(str(path))
        else:
            changed.append(os.path.relpath(path, output))
        real_chmod(path, mode, **kwargs)

    monkeypatch.setattr(local_container.os, "chmod", chmod)

    local_container._remove_output_dir(output, container_gone=gone)

    # Directories only, top down: a running container could swap one for a
    # link between the check and the change.
    expected = [".", "a", "b"] if local_container._CLEANUP_DIR_FDS else [
        ".",
        "a",
        os.path.join("a", "b"),
    ]
    assert changed == (expected if gone else [])
    assert not output.exists()


def test_wide_sibling_directories_keep_open_fds_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, results = _output(tmp_path)
    for index in range(150):
        subdir = output / f"d{index:03d}"
        subdir.mkdir()
        (subdir / "ok.txt").write_text("ok", encoding="utf-8")
    (output / "metrics.json").write_text('{"score": 1}', encoding="utf-8")

    open_dirs = 0
    peak_dirs = 0
    real_child = local_container._SourceDir.child
    real_close = local_container._SourceDir.close

    def tracked_child(self: local_container._SourceDir, name: str) -> local_container._SourceDir:
        nonlocal open_dirs, peak_dirs
        child = real_child(self, name)
        open_dirs += 1
        peak_dirs = max(peak_dirs, open_dirs)
        return child

    def tracked_close(self: local_container._SourceDir) -> None:
        nonlocal open_dirs
        if self.fd is not None:
            open_dirs = max(0, open_dirs - 1)
        real_close(self)

    monkeypatch.setattr(local_container._SourceDir, "child", tracked_child)
    monkeypatch.setattr(local_container._SourceDir, "close", tracked_close)

    local_container.collect_output(output, results)

    assert peak_dirs <= 2
    assert (results / "metrics.json").read_text(encoding="utf-8") == '{"score": 1}'
    assert (results / "d149" / "ok.txt").read_text(encoding="utf-8") == "ok"


@POSIX_ONLY
def test_deep_locked_output_tree_is_removed_without_recursion_error(
    tmp_path: Path,
) -> None:
    output = tmp_path / "deep_output"
    output.mkdir()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    depth = 1200  # deeper than Python's recursion limit and Linux's PATH_MAX (>4096)
    fd = os.open(output, flags)
    locked_parent_fd: Optional[int] = None
    try:
        for level in range(depth):
            name = "abcd"
            os.mkdir(name, 0o700, dir_fd=fd)
            next_fd = os.open(name, flags, dir_fd=fd)
            if level == depth - 5:
                locked_parent_fd = os.dup(fd)
            os.close(fd)
            fd = next_fd
        leaf_fd = os.open("leaf.txt", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
        os.write(leaf_fd, b"x")
        os.close(leaf_fd)
    finally:
        os.close(fd)
    assert locked_parent_fd is not None
    try:
        os.chmod("abcd", 0o000, dir_fd=locked_parent_fd)
    finally:
        os.close(locked_parent_fd)

    local_container._remove_output_dir(output, container_gone=True)

    assert not output.exists()


def test_best_solution_export_leaves_raw_container_output_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = object.__new__(ShinkaEvolveRunner)
    runner.lang_ext = "py"
    monkeypatch.setattr(
        ShinkaEvolveRunner,
        "_uses_generation_artifacts",
        staticmethod(lambda p, g: True),
    )
    gen_dir = tmp_path / "gen_3"
    (gen_dir / "results").mkdir(parents=True)
    (gen_dir / "main.py").write_text("x = 1\n", encoding="utf-8")
    (gen_dir / "results" / "metrics.json").write_text("{}", encoding="utf-8")
    leftover = gen_dir / f"{local_container.OUTPUT_PREFIX}abc"
    leftover.mkdir()
    (leftover / "raw").write_text("raw", encoding="utf-8")
    program = SimpleNamespace(generation=3, code="x = 1\n")
    # What an evaluator writes keeps its name, whatever it is: a file at the
    # top, and a directory deeper down.
    (gen_dir / f"{local_container.OUTPUT_PREFIX}notes.txt").write_text(
        "kept", encoding="utf-8"
    )
    nested = gen_dir / "results" / f"{local_container.OUTPUT_PREFIX}plots"
    nested.mkdir()
    (nested / "a.png").write_bytes(b"png")

    runner._export_best_solution(program, [], tmp_path / "best")

    best = tmp_path / "best"
    assert (best / "results" / "metrics.json").exists()
    assert not (best / leftover.name).exists()
    assert (best / f"{local_container.OUTPUT_PREFIX}notes.txt").exists()
    assert (best / "results" / nested.name / "a.png").exists()


# --- Scheduler dispatch -------------------------------------------------------


class SubmitSpy:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, List[str], Dict[str, Any]]] = []

    def __call__(self, log_dir: str, cmd: List[str], **kwargs: Any) -> object:
        self.calls.append((log_dir, cmd, kwargs))
        return object()


@pytest.fixture
def submit_spy(monkeypatch: pytest.MonkeyPatch) -> SubmitSpy:
    spy = SubmitSpy()
    monkeypatch.setattr(scheduler_module, "submit_local", spy)
    monkeypatch.setattr(
        scheduler_module,
        "monitor_local_evaluation",
        lambda job, results_dir, timeout: {
            "correct": {"correct": True},
            "metrics": {"combined_score": 1.0},
        },
    )
    return spy


def test_wrong_config_for_the_container_job_type_is_refused() -> None:
    with pytest.raises(ValueError, match="LocalContainerJobConfig"):
        JobScheduler("local_container", LocalJobConfig())


@pytest.mark.parametrize("job_type", ["local", "slurm_docker", "slurm_conda"])
def test_container_config_never_runs_under_another_job_type(
    tmp_path: Path, fake_runtime: FakeRuntime, job_type: str
) -> None:
    # EvolutionConfig.job_type defaults to "local": forgetting to change it
    # must not run the evaluations outside a container.
    with pytest.raises(ValueError, match="local_container"):
        JobScheduler(job_type, _config(tmp_path))
    assert fake_runtime.calls == []


def test_unknown_job_type_lists_the_container_type() -> None:
    with pytest.raises(ValueError, match="local_container"):
        JobScheduler("bwrap", LocalJobConfig())


def test_seed_evaluation_launches_the_container_client(
    tmp_path: Path,
    fake_runtime: FakeRuntime,
    submit_spy: SubmitSpy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("JUDGE_API_KEY", "judge-value")
    monkeypatch.setenv("DOCKER_HOST", "unix:///run/docker.sock")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    scheduler = JobScheduler(
        "local_container", _config(tmp_path, eval_env_passthrough=["JUDGE_API_KEY"])
    )
    program, results = _generation(tmp_path)

    outcome, _ = scheduler.run(program, results)

    assert outcome["correct"] == {"correct": True}
    (log_dir, cmd, kwargs) = submit_spy.calls[0]
    assert log_dir == results
    assert cmd[:2] == ["/usr/bin/docker", "run"]
    base_env = kwargs["base_env"]
    assert "OPENAI_API_KEY" not in base_env
    assert base_env["JUDGE_API_KEY"] == "judge-value"
    assert base_env["DOCKER_HOST"] == "unix:///run/docker.sock"
    assert base_env["XDG_RUNTIME_DIR"] == "/run/user/1000"
    assert callable(kwargs["on_kill"])
    assert callable(kwargs["on_finish"])
    assert scheduler.longest_successful_runtime is not None


def test_local_evaluations_get_no_container_hooks(
    tmp_path: Path, submit_spy: SubmitSpy
) -> None:
    scheduler = JobScheduler("local", LocalJobConfig(eval_program_path="evaluate.py"))
    program, results = _generation(tmp_path)

    scheduler.submit_async(program, results)

    kwargs = submit_spy.calls[0][2]
    assert kwargs["on_kill"] is None and kwargs["on_finish"] is None


def test_each_evaluation_gets_its_own_container(
    tmp_path: Path, fake_runtime: FakeRuntime, submit_spy: SubmitSpy
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    program, results = _generation(tmp_path)

    scheduler.submit_async(program, results)
    scheduler.submit_async(program, results)

    names = [
        next(o for o in cmd if o.startswith("--name="))
        for _, cmd, _ in submit_spy.calls
    ]
    assert len(set(names)) == 2
    assert all(n.startswith(f"--name=shinka-eval-{scheduler.run_id}-") for n in names)


def test_kill_hook_removes_the_container(
    tmp_path: Path, fake_runtime: FakeRuntime, submit_spy: SubmitSpy
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    program, results = _generation(tmp_path)
    scheduler.submit_async(program, results)
    _, cmd, kwargs = submit_spy.calls[0]
    name = next(o for o in cmd if o.startswith("--name=")).split("=", 1)[1]

    kwargs["on_kill"]()

    assert fake_runtime.verbs()[-1] == ["rm", "-f", name]


def test_finish_hook_collects_into_the_results_and_forgets_the_container(
    tmp_path: Path, fake_runtime: FakeRuntime, submit_spy: SubmitSpy
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    program, results = _generation(tmp_path)
    scheduler.submit_async(program, results)
    _, cmd, kwargs = submit_spy.calls[0]
    output = (
        next(o for o in cmd if o.endswith(",dst=/shinka/results"))
        .split("src=", 1)[1]
        .rsplit(",dst=", 1)[0]
    )
    Path(output, "metrics.json").write_text('{"combined_score": 2}', encoding="utf-8")
    assert len(scheduler._live_containers) == 1

    kwargs["on_finish"]()

    assert Path(results, "metrics.json").read_text(encoding="utf-8") == (
        '{"combined_score": 2}'
    )
    assert not Path(output).exists()
    assert _output_dirs(tmp_path) == []
    assert scheduler._live_containers == {}


@pytest.mark.parametrize(
    "stderr",
    [
        "Error response from daemon: No such container: shinka-eval-x",
        'Error: no container with name or ID "shinka-eval-x" found: no such container',
    ],
)
def test_a_container_that_is_already_gone_is_not_a_failure(
    fake_runtime: FakeRuntime, caplog: pytest.LogCaptureFixture, stderr: str
) -> None:
    fake_runtime.rm_answers = [(1, stderr)]

    with caplog.at_level(logging.WARNING):
        local_container.remove_container("/usr/bin/docker", "shinka-eval-x", {})

    assert caplog.records == []


def test_a_container_that_cannot_be_removed_is_reported(
    fake_runtime: FakeRuntime, caplog: pytest.LogCaptureFixture
) -> None:
    fake_runtime.rm_answers = [(1, "permission denied")]

    with caplog.at_level(logging.WARNING):
        local_container.remove_container("/usr/bin/docker", "shinka-eval-x", {})

    assert "shinka-eval-x" in caplog.text
    assert "permission denied" in caplog.text


def test_shutdown_removes_the_containers_of_this_run_only(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    fake_runtime.running = ["c0ffee", "beef01"]

    scheduler.shutdown()

    verbs = fake_runtime.verbs()
    assert ["ps", "-aq", "--filter", f"label=shinka.run={scheduler.run_id}"] in verbs
    assert verbs[-2:] == [["rm", "-f", "c0ffee"], ["rm", "-f", "beef01"]]


def test_shutdown_with_nothing_left_runs_no_removal(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))

    scheduler.shutdown()

    assert fake_runtime.verbs()[-1][0] == "ps"


def test_shutdown_ends_every_container_it_launched(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    launched = [object(), object()]
    monkeypatch.setattr(
        scheduler_module, "submit_local", lambda *a, **k: launched.pop(0)
    )
    cancelled: List[object] = []
    monkeypatch.setattr(scheduler, "_cancel_job", cancelled.append)
    program, results = _generation(tmp_path)
    first = scheduler.submit_async(program, results)
    second = scheduler.submit_async(program, results)
    names = list(scheduler._live_containers)

    scheduler.shutdown()

    assert cancelled == [first, second]
    removed = [verb[2] for verb in fake_runtime.verbs() if verb[:2] == ["rm", "-f"]]
    assert removed == names


def test_no_container_is_launched_after_shutdown(
    tmp_path: Path, fake_runtime: FakeRuntime, submit_spy: SubmitSpy
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    scheduler.shutdown()
    program, results = _generation(tmp_path)

    with pytest.raises(RuntimeError, match="shut down"):
        scheduler.submit_async(program, results)
    with pytest.raises(RuntimeError, match="shut down"):
        scheduler.run(program, results)
    assert submit_spy.calls == []
    assert _output_dirs(tmp_path) == []


def test_container_launched_during_shutdown_is_cancelled(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    cancelled: List[object] = []
    launched = object()

    def launch_while_shutting_down(*args: Any, **kwargs: Any) -> object:
        with scheduler._state_lock:
            scheduler._closed = True
        return launched

    monkeypatch.setattr(scheduler_module, "submit_local", launch_while_shutting_down)
    monkeypatch.setattr(scheduler, "_cancel_job", cancelled.append)
    program, results = _generation(tmp_path)

    assert scheduler.submit_async(program, results) is launched
    assert cancelled == [launched]


@pytest.mark.parametrize("failing", ["command", "launch"])
def test_a_launch_that_fails_leaves_no_output_directory(
    tmp_path: Path,
    fake_runtime: FakeRuntime,
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    program, results = _generation(tmp_path)
    if failing == "command":
        program = str(tmp_path / "missing.py")
    else:

        def no_client(*args: Any, **kwargs: Any) -> object:
            raise OSError("docker vanished")

        monkeypatch.setattr(scheduler_module, "submit_local", no_client)

    with pytest.raises((ValueError, OSError)):
        scheduler.submit_async(program, results)

    assert _output_dirs(tmp_path) == []
    assert scheduler._live_containers == {}


def test_failed_log_threads_never_regrants_permissions_if_container_still_running(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    fake_runtime.rm_answers = [(1, "permission denied"), (1, "permission denied")]
    program, results = _generation(tmp_path)
    gone_flags: List[bool] = []
    real_remove_output = local_container._remove_output_dir

    def spy_remove_output(path: Path, container_gone: bool) -> None:
        gone_flags.append(container_gone)
        real_remove_output(path, container_gone)

    def fail_to_start(process: Any, files: Any, verbose: bool, group_id: Any) -> Any:
        local_module._kill_and_reap(process, group_id)
        raise RuntimeError("no more threads")

    monkeypatch.setattr(local_container, "_remove_output_dir", spy_remove_output)
    monkeypatch.setattr(local_module, "_start_log_threads", fail_to_start)
    monkeypatch.setattr(
        scheduler, "_build_command", lambda *a, **k: [sys.executable, "-c", "pass"]
    )

    with pytest.raises(RuntimeError, match="no more threads"):
        scheduler.submit_async(program, results)

    assert gone_flags == [False]
    assert scheduler._live_containers == {}


def test_run_failure_before_submit_discards_container_staging(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    program, results = _generation(tmp_path)

    def fail_signals() -> None:
        raise RuntimeError("signal hook failed")

    monkeypatch.setattr(
        scheduler_module, "kill_evaluators_on_fatal_signals", fail_signals
    )

    with pytest.raises(RuntimeError, match="signal hook failed"):
        scheduler.run(program, results)

    assert _output_dirs(tmp_path) == []
    assert scheduler._live_containers == {}


def test_shutdown_skips_redundant_rm_after_cancel_finished_container(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    program, results = _generation(tmp_path)
    monkeypatch.setattr(scheduler, "_build_command", lambda *a, **k: list(SLEEPER))

    scheduler.submit_async(program, results)
    name = next(iter(scheduler._live_containers))
    fake_runtime.calls.clear()

    scheduler.shutdown()

    rm_calls = [v for v in fake_runtime.verbs() if v == ["rm", "-f", name]]
    # Once from on_kill and once from on_finish; not a third time from shutdown.
    assert len(rm_calls) == 2
    assert scheduler._live_containers == {}


def test_timed_out_container_job_is_killed_and_removed(
    tmp_path: Path, fake_runtime: FakeRuntime
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path, time="00:00:01"))
    removed: List[str] = []
    process = submit(
        str(tmp_path / "logs"), SLEEPER, on_kill=lambda: removed.append("gone")
    )
    job = SimpleNamespace(job_id=process, start_time=time.time() - 5, generation=1)

    try:
        assert scheduler.check_job_status(job) is False
    finally:
        process.kill_group()
        process.cleanup_logging()
    assert removed == ["gone"]


# --- Hooks on ProcessWithLogging ----------------------------------------------


def test_kill_hook_runs_after_a_timeout(tmp_path: Path) -> None:
    calls: List[Optional[int]] = []
    process: ProcessWithLogging

    def hook() -> None:
        calls.append(process.returncode)

    process = submit(str(tmp_path), SLEEPER, on_kill=hook)

    with pytest.raises(TimeoutError):
        monitor_evaluation(process, str(tmp_path), timeout="00:00:01")

    assert len(calls) == 1
    assert calls[0] is not None  # the client was reaped first


def test_kill_hook_runs_when_a_running_job_is_cancelled(tmp_path: Path) -> None:
    calls: List[str] = []
    process = submit(str(tmp_path), SLEEPER, on_kill=lambda: calls.append("x"))

    assert process.kill_group() is True
    process.cleanup_logging()
    assert calls == ["x"]


def test_kill_hook_does_not_run_for_an_evaluator_that_already_exited(
    tmp_path: Path,
) -> None:
    calls: List[str] = []
    process = submit(
        str(tmp_path), [sys.executable, "-c", "pass"], on_kill=lambda: calls.append("x")
    )
    process.wait(timeout=60)

    assert process.kill_group() is False
    process.cleanup_logging()
    assert calls == []


def test_kill_hook_is_not_run_from_the_signal_path(tmp_path: Path) -> None:
    calls: List[str] = []
    process = submit(str(tmp_path), SLEEPER, on_kill=lambda: calls.append("x"))

    process.kill_without_reaping()
    process.wait(timeout=60)
    process.cleanup_logging()

    assert calls == []


def test_a_failing_hook_is_logged_and_does_not_raise(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def hook() -> None:
        raise OSError("runtime vanished")

    process = submit(str(tmp_path), SLEEPER, on_kill=hook)

    with caplog.at_level(logging.WARNING):
        assert process.kill_group() is True
    process.cleanup_logging()
    assert "runtime vanished" in caplog.text


def test_finish_hook_runs_once_after_the_evaluator_exits(tmp_path: Path) -> None:
    calls: List[Optional[int]] = []
    process: ProcessWithLogging

    def hook() -> None:
        calls.append(process.returncode)

    process = submit(str(tmp_path), [sys.executable, "-c", "pass"], on_finish=hook)

    monitor_evaluation(process, str(tmp_path), timeout=None)
    process.cleanup_logging()

    assert calls == [0]


def test_finish_hook_waits_for_the_exit(tmp_path: Path) -> None:
    calls: List[str] = []
    process = submit(str(tmp_path), SLEEPER, on_finish=lambda: calls.append("x"))

    try:
        process.cleanup_logging()  # still running: nothing to collect yet
        assert calls == []
    finally:
        process.kill_group()
        process.cleanup_logging()
    assert calls == ["x"]


def test_a_second_cleanup_waits_until_the_results_are_in_place(
    tmp_path: Path,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    collected = threading.Event()

    def finish() -> None:
        entered.set()
        release.wait(timeout=30)
        collected.set()

    process = submit(str(tmp_path), [sys.executable, "-c", "pass"], on_finish=finish)
    process.wait(timeout=60)
    first = threading.Thread(target=process.cleanup_logging)
    first.start()
    assert entered.wait(timeout=30)  # the first cleanup is now inside the hook
    second_done = threading.Event()

    def second_cleanup() -> None:
        process.cleanup_logging()
        second_done.set()

    second = threading.Thread(target=second_cleanup)
    second.start()
    assert not second_done.wait(timeout=0.1)  # it would read results not yet collected
    release.set()
    first.join(timeout=30)
    second.join(timeout=30)
    assert collected.is_set() and second_done.is_set()


def test_async_lifecycle_collects_output_before_get_job_results(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = JobScheduler("local_container", _config(tmp_path))
    program, results = _generation(tmp_path)
    real_build = scheduler._build_command

    def fake_container_cmd(
        exec_fname_t: str,
        results_dir_t: str,
        container: Optional[local_container.ContainerEvaluation] = None,
    ) -> List[str]:
        cmd = real_build(exec_fname_t, results_dir_t, container)
        assert container is not None
        assert cmd[:2] == ["/usr/bin/docker", "run"]
        writer = (
            "import json, pathlib; "
            f"out = pathlib.Path({str(container.output_dir)!r}); "
            "(out / 'metrics.json').write_text(json.dumps({'combined_score': 7.5}), encoding='utf-8'); "
            "(out / 'correct.json').write_text(json.dumps({'correct': True, 'error': None}), encoding='utf-8')"
        )
        return [sys.executable, "-c", writer]

    monkeypatch.setattr(scheduler, "_build_command", fake_container_cmd)

    try:
        process = scheduler.submit_async(program, results)
        assert isinstance(process, ProcessWithLogging)
        job = SimpleNamespace(job_id=process, start_time=time.time(), generation=3)
        deadline = time.monotonic() + 30
        while scheduler.check_job_status(job):
            assert time.monotonic() < deadline
            time.sleep(0.05)

        outcome = scheduler.get_job_results(process, results)

        assert outcome is not None
        assert outcome["correct"] == {"correct": True, "error": None}
        assert outcome["metrics"] == {"combined_score": 7.5}
        assert _output_dirs(tmp_path) == []
        assert scheduler._live_containers == {}
    finally:
        scheduler.shutdown()


def test_hooks_run_when_the_log_threads_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: List[str] = []

    def fail_to_start(process: Any, files: Any, verbose: bool, group_id: Any) -> Any:
        local_module._kill_and_reap(process, group_id)
        raise RuntimeError("no more threads")

    monkeypatch.setattr(local_module, "_start_log_threads", fail_to_start)

    with pytest.raises(RuntimeError, match="no more threads"):
        submit(
            str(tmp_path),
            SLEEPER,
            on_kill=lambda: calls.append("kill"),
            on_finish=lambda: calls.append("finish"),
        )
    assert calls == ["kill", "finish"]


def test_finish_hook_runs_even_if_kill_reap_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: List[str] = []
    process = submit(
        str(tmp_path),
        SLEEPER,
        on_kill=lambda: calls.append("kill"),
        on_finish=lambda: calls.append("finish"),
    )
    real_kill_and_reap = local_module._kill_and_reap

    try:
        # Simulate _kill_and_reap timing out with returncode still None.
        monkeypatch.setattr(local_module, "_kill_and_reap", lambda proc, gid: None)
        process.kill_for_timeout()
        assert process.returncode is None
        process.cleanup_logging()
        assert calls == ["kill", "finish"]
    finally:
        monkeypatch.setattr(local_module, "_kill_and_reap", real_kill_and_reap)
        process.kill_for_timeout()
        process.cleanup_logging()


# --- The async runner treats container jobs as local --------------------------


def _runner(job_config: Any) -> ShinkaEvolveRunner:
    runner = object.__new__(ShinkaEvolveRunner)
    runner.job_config = job_config
    runner.verbose = False
    return runner


def test_container_evaluations_are_clamped_like_local_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shinka.core.async_runner as async_runner

    monkeypatch.setattr(
        async_runner.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=64 * 1024**3),
    )
    runner = _runner(_config(tmp_path))

    assert runner._validate_concurrency_settings(16, 16, 4, 10) == (10, 16, 4)


def test_container_evaluations_get_a_numeric_thread_cap(tmp_path: Path) -> None:
    runner = _runner(_config(tmp_path))
    runner.max_evaluation_jobs = 10

    runner._configure_local_job_runtime(cpu_count=32)

    assert runner.job_config.numeric_threads_per_job == 3


def test_resumed_container_run_restores_its_hang_limit(tmp_path: Path) -> None:
    noted: List[float] = []
    runner = _runner(_config(tmp_path))
    runner.scheduler = SimpleNamespace(
        job_type="local_container", note_successful_runtime=noted.append
    )

    async def best_program() -> SimpleNamespace:
        return SimpleNamespace(correct=True, metadata={"evaluation_seconds": 120.0})

    runner.async_db = SimpleNamespace(get_best_program_async=best_program)

    asyncio.run(runner._restore_hang_limit_from_history())

    assert noted == [120.0]


def test_evaluate_str_uses_isolated_subdirectory_for_containers(
    tmp_path: Path, fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shinka.core.async_runner as async_runner
    from shinka.core import EvolutionConfig
    from shinka.database import DatabaseConfig

    monkeypatch.setattr(
        async_runner, "_validate_evo_config_model_env_access", lambda cfg: None
    )
    monkeypatch.setattr(async_runner, "AsyncLLMClient", lambda **kwargs: object())
    results_dir = tmp_path / "run_out"
    evo_config = EvolutionConfig(
        job_type="local_container",
        results_dir=str(results_dir),
        embedding_model=None,
    )
    job_config = LocalContainerJobConfig(runtime="docker", image=IMAGE)

    runner = ShinkaEvolveRunner(
        evo_config=evo_config,
        job_config=job_config,
        db_config=DatabaseConfig(),
        evaluate_str="print('ok')\n",
        init_program_str="x = 1\n",
        verbose=False,
    )
    try:
        eval_path = Path(runner.job_config.eval_program_path or "").resolve()
        assert eval_path == (results_dir / "_evaluator" / "evaluate.py").resolve()
        assert runner.scheduler._container is not None
        assert runner.scheduler._container.evaluator_dir == eval_path.parent
        assert runner.scheduler._container.evaluator_dir != results_dir.resolve()
        assert sorted(p.name for p in eval_path.parent.iterdir()) == ["evaluate.py"]
    finally:
        runner.scheduler.shutdown()
