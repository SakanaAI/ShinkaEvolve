"""Local evaluations in a Docker or Podman container (``job_type="local_container"``).

The launcher runs ``<runtime> run`` as the evaluation process, so log
streaming, timeouts and cancellation work as for ``job_type="local"``. What a
container adds is decided here:

- Read-only root filesystem, no capabilities, no privilege escalation, no
  network unless asked for, and memory, swap and process limits that a probe
  container has shown the runtime applies.
- The evaluator's directory, the candidate and ``ro_mounts`` mounted
  read-only. The container writes to a fresh output directory of its own;
  once it is gone, regular files are copied from there into the results
  directory, so Shinka never opens a link or a pipe the candidate left.
- Only the variables set here reach the container. Passthrough variables go
  as ``-e NAME``: the value comes from the client's environment, never the
  command line, which is logged. The runtime's own proxy settings are blanked.
- Results stay owned by the launching user (see ``identity_args``).

Killing the ``run`` client does not stop its container, so every kill path
removes it by name, ``JobScheduler.shutdown`` removes those of its run, and
with ``time`` set the container's first process ends it at a deadline.
Nothing is started from a signal handler: after an abrupt end of the
launcher, a container without ``time`` keeps running until removed.

The image and the runtime's configuration are trusted. Linux hosts with
cgroup v2 are tested; Docker Desktop and Podman machines are not.
"""

import json
import logging
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple
from uuid import uuid4

from shinka.env import SKIP_DOTENV_ENV
from shinka.utils import parse_time_to_seconds

from .job_config import LocalContainerJobConfig, has_unsafe_mount_characters

logger = logging.getLogger(__name__)

EVALUATOR_DIR = "/shinka/evaluator"
PROGRAM_DIR = "/shinka/program"
RESULTS_DIR = "/shinka/results"
RUN_LABEL = "shinka.run"
OUTPUT_PREFIX = ".container-output-"
# How long a `docker`/`podman` control command (probe, removal) may take.
CONTROL_TIMEOUT_SECONDS = 30.0
# Starting the probe container can take longer than a control command.
PROBE_TIMEOUT_SECONDS = 120.0
# The container's own deadline comes this long after `time`, so the launcher's
# timeout, which also removes the container, normally acts first.
DEADLINE_GRACE_SECONDS = 30.0
DEADLINE_EXIT_STATUS = 137
# With `time` set, this runs as the container's first process instead of an
# init. It reaps orphans like one, and at the deadline it exits, which ends
# every process in the container. The kernel drops SIGKILL and SIGSTOP that
# processes inside the container send to their first process, and it makes
# itself undumpable against ptrace. In a container it refuses to run unless
# both hold.
DEADLINE_INIT = """\
import os, signal, subprocess, sys, time
if os.environ.pop("SHINKA_DEADLINE_INIT", "") == "1":
    import ctypes
    if os.getpid() != 1:
        sys.stderr.write("shinka: the deadline process must be the container's first\\n")
        os._exit(125)
    if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE, 0
        sys.stderr.write("shinka: cannot make the deadline process undumpable\\n")
        os._exit(125)
deadline = time.monotonic() + float(sys.argv[1])
child = subprocess.Popen(sys.argv[2:])
pending_signals = []


def forward(signum, frame):
    if signum not in pending_signals:
        pending_signals.append(signum)


for name in ("SIGTERM", "SIGINT", "SIGHUP"):
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), forward)


def leave(code):
    os._exit(code if code >= 0 else 128 - code)


while True:
    while pending_signals:
        signum = pending_signals.pop(0)
        try:
            if os.name == "posix":
                os.kill(child.pid, signum)
            else:
                child.send_signal(signum)
        except OSError:
            pass
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        try:
            child.kill()
        except OSError:
            pass
        try:  # never wait on a full pipe
            os.set_blocking(2, False)
            os.write(2, b"shinka: evaluation stopped at its container deadline\\n")
        except Exception:
            pass
        os._exit(137)
    if os.name != "posix":
        try:
            leave(child.wait(timeout=min(0.05, remaining)))
        except subprocess.TimeoutExpired:
            continue
    try:
        pid, status = os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        leave(child.returncode or 0)
    if pid == child.pid:
        leave(os.waitstatus_to_exitcode(status))
    if pid == 0:
        time.sleep(min(0.05, remaining))
"""
# Run in a container with the requested limits, to see that they apply.
LIMITS_PROBE = """\
import json
def read(path):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return None
swap = [line.split()[1] for line in open("/proc/meminfo") if line.startswith("SwapTotal:")]
print(json.dumps({
    "memory": read("/sys/fs/cgroup/memory.max"),
    "swap": read("/sys/fs/cgroup/memory.swap.max"),
    "pids": read("/sys/fs/cgroup/pids.max"),
    "host_swap_kb": int(swap[0]) if swap else 0,
}))
"""
# Proxy settings the runtime would otherwise hand to the container (Podman
# from the client's environment, Docker from its client configuration). They
# can hold credentials, so they are blanked unless passed through by name.
PROXY_ENV_VARS = tuple(
    name
    for base in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "NO_PROXY", "ALL_PROXY")
    for name in (base, base.lower())
)
# What is copied back from a container's output directory.
MAX_OUTPUT_FILES = 10_000
MAX_OUTPUT_ENTRIES = 100_000
MAX_OUTPUT_BYTES = 1 << 30
MAX_OUTPUT_DEPTH = 32
LAUNCHER_LOGS = ("job_log.out", "job_log.err")
# Files and directories that must not be mounted into an evaluation.
_SECRET_NAMES = (".env", ".envrc", ".git")
_GONE_MESSAGES = ("no such container", "no container with name or id")
_IN_PROGRESS_MESSAGE = "already in progress"
_HYDRA_EVALUATOR = "eval_hydra.py"
_IMAGE_ID = re.compile(r"(sha256:)?[0-9a-f]{64}")
_DIR_FDS = (
    os.open in os.supports_dir_fd
    and os.scandir in os.supports_fd
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
)
_CLEANUP_DIR_FDS = (
    _DIR_FDS
    and os.unlink in os.supports_dir_fd
    and os.rmdir in os.supports_dir_fd
    and os.chmod in os.supports_dir_fd
)
_CLEANUP_FD_WINDOW = 64


@dataclass(frozen=True)
class ContainerSetup:
    """What the startup probe established, used for every evaluation."""

    executable: str
    runtime: str
    image_id: str
    identity_args: Tuple[str, ...]
    runtime_args: Tuple[str, ...]
    evaluator_dir: Path
    evaluator_name: str
    ro_mounts: Tuple[Tuple[Path, str], ...]


@dataclass(frozen=True)
class ContainerEvaluation:
    """One evaluation's container and the directory it writes to."""

    name: str
    output_dir: Path
    results_dir: Path
    staging_dir: Optional[Path] = None


def _host_identity() -> Optional[Tuple[int, int]]:
    """The launching user's uid and gid, or None where there are none."""
    getuid = getattr(os, "getuid", None)
    getgid = getattr(os, "getgid", None)
    if os.name != "posix" or getuid is None or getgid is None:
        return None
    return getuid(), getgid()


def identity_args(
    runtime: str, rootless: bool, identity: Optional[Tuple[int, int]]
) -> Tuple[str, ...]:
    """Options that keep results owned by the launching user.

    Rootful runtimes get the user's ids. Rootless Podman maps the user to
    container root; keep-id maps it to itself instead. Rootless Docker maps
    the user to container root, so that is the user to run as, whatever the
    image's USER says. Without host ids (Docker Desktop on Windows), the
    runtime's VM is the boundary.
    """
    if identity is None:
        return ()
    user = f"--user={identity[0]}:{identity[1]}"
    if runtime == "podman":
        return ("--userns=keep-id", user) if rootless else (user,)
    return ("--user=0:0",) if rootless else (user,)


def _is_secret_name(name: str) -> bool:
    name = name.casefold()
    return name in _SECRET_NAMES or name.startswith(".env.")


def find_unsafe_entries(
    directory: Path, *, limit: Optional[int] = 5
) -> List[str]:
    """What must not be mounted into an evaluation, anywhere under a directory.

    Dotenv files and git metadata hold secrets. A read-only mount does not
    stop a candidate from talking to a socket or a device, and another
    filesystem mounted inside may not be read-only in the container.
    """

    def unreadable(error: OSError) -> None:
        raise ValueError(
            f"Cannot check {error.filename} before mounting it: {error}"
        ) from None

    root = os.path.realpath(directory)
    found: List[str] = []
    for point in _mount_points():
        if point != root and os.path.commonpath([point, root]) == root:
            found.append(f"{point} (another mount)")
            if limit is not None and len(found) >= limit:
                return found

    device = os.lstat(directory).st_dev
    for walk_root, dirs, files in os.walk(directory, onerror=unreadable):
        pruned = set()
        for name in (*dirs, *files):
            path = os.path.join(walk_root, name)
            if _is_secret_name(name):
                found.append(path)
                pruned.add(name)
            else:
                info = os.lstat(path)
                mode = info.st_mode
                if stat.S_ISREG(mode) or stat.S_ISLNK(mode):
                    continue  # a link resolves inside the container, not here
                if not stat.S_ISDIR(mode):
                    found.append(f"{path} (a socket, pipe or device)")
                elif info.st_dev != device:
                    found.append(f"{path} (another filesystem)")
                    pruned.add(name)
            if limit is not None and len(found) >= limit:
                return found
        dirs[:] = [name for name in dirs if name not in pruned]
    return found


def _mount_points(
    mountinfo: str = "/proc/self/mountinfo",
    required: bool = sys.platform.startswith("linux"),
) -> List[str]:
    """Where filesystems are mounted, bind mounts included.

    Required on Linux: without it a nested mount would go unseen, so an
    unreadable table is an error. Elsewhere there is none to read.
    """
    try:
        with open(mountinfo, "rb") as info:
            table = info.read()
    except OSError as e:
        if required:
            raise ValueError(
                f"Cannot read {mountinfo} to check for mounts inside the "
                f"directories mounted into evaluation containers: {e}"
            ) from None
        return []
    points = []
    # Bytes, split on newline and ASCII space only: the kernel escapes those
    # in paths (\012, \040), but not other whitespace a path may hold.
    for line in table.split(b"\n"):
        fields = line.split(b" ")
        if len(fields) > 4:
            point = re.sub(
                rb"\\([0-7]{3})", lambda m: bytes([int(m.group(1), 8)]), fields[4]
            )
            points.append(os.fsdecode(point))
    return points


def _refuse_unsafe(path: Path, what: str) -> None:
    if path.is_dir():
        found = find_unsafe_entries(path)
    else:
        mode = os.lstat(path).st_mode
        found = [] if stat.S_ISREG(mode) else [f"{path} (not a regular file)"]
    if _is_secret_name(path.name):
        found.append(str(path))
    if found:
        raise ValueError(
            f"The {what} {path} is mounted into evaluation containers and holds "
            f"{', '.join(found[:5])}. Move the evaluator, or the data, to a "
            "directory without dotenv files, git metadata, sockets, devices or "
            "other mounted filesystems."
        )


def _existing(path: str, what: str) -> Path:
    try:
        return Path(path).resolve(strict=True)
    except OSError as e:
        raise ValueError(f"The {what} {path!r} does not exist: {e}") from None


def _control(
    cmd: List[str], env: Mapping[str, str], timeout: float = CONTROL_TIMEOUT_SECONDS
) -> subprocess.CompletedProcess:
    """Run a runtime control command; a hang is an error."""
    try:
        return subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            env=dict(env),
            # Out of the terminal's process group, like `scancel`: the signal
            # that stops the run must not end its cleanup.
            start_new_session=os.name == "posix",
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"`{shlex.join(cmd)}` did not answer within {timeout:.0f}s"
        ) from None


def _failure(result: subprocess.CompletedProcess) -> str:
    return (result.stderr or result.stdout or "").strip() or f"exit {result.returncode}"


def _json_answer(
    cmd: List[str],
    env: Mapping[str, str],
    what: str,
    timeout: float = CONTROL_TIMEOUT_SECONDS,
) -> Any:
    result = _control(cmd, env, timeout)
    if result.returncode != 0:
        raise RuntimeError(f"{what}: {_failure(result)}")
    try:
        return json.loads(result.stdout)
    except ValueError:
        raise RuntimeError(
            f"Unexpected answer from `{shlex.join(cmd[:2])}`: {result.stdout.strip()!r}"
        ) from None


def _probe_runtime(
    executable: str, runtime: str, env: Mapping[str, str]
) -> Tuple[bool, Tuple[str, ...]]:
    """Whether the runtime is rootless, and the options it needs."""
    unusable = f"{runtime} is not usable"
    if runtime == "podman":
        info = _json_answer([executable, "info", "--format", "json"], env, unusable)
        host = info.get("host") if isinstance(info, dict) else None
        if not isinstance(host, dict):
            raise RuntimeError("Unexpected answer from `podman info`")
        rootless = bool((host.get("security") or {}).get("rootless"))
        cgroup_v2 = host.get("cgroupVersion") == "v2"
        controllers = host.get("cgroupControllers") or []
        missing = [c for c in ("memory", "pids") if c not in controllers]
        # Not from containers.conf: the host environment, another PID
        # namespace, or automatic proxies.
        options = ["--http-proxy=false", "--pid=private"]
        if not host.get("serviceIsRemote"):
            options.append("--env-host=false")  # a local-only option
    else:
        info = _json_answer(
            [executable, "info", "--format", "{{json .}}"], env, unusable
        )
        if not isinstance(info, dict):
            raise RuntimeError("Unexpected answer from `docker info`")
        rootless = any(
            isinstance(option, str) and "name=rootless" in option.split(",")
            for option in info.get("SecurityOptions") or []
        )
        cgroup_v2 = str(info.get("CgroupVersion")) == "2"
        missing = [
            limit
            for limit, key in (
                ("memory", "MemoryLimit"),
                ("pids", "PidsLimit"),
            )
            if info.get(key) is not True
        ]
        options = []
    if not cgroup_v2:
        raise RuntimeError(
            f"{runtime} does not use cgroup v2, which evaluation containers "
            "need for their memory, swap and process limits"
        )
    if missing:
        raise RuntimeError(
            f"{runtime} cannot enforce {', '.join(missing)} limits here (cgroup "
            "controllers not available, e.g. rootless without cgroup v2 "
            "delegation), so evaluation containers would run without them"
        )
    return rootless, tuple(options)


def _probe_image(
    executable: str, config: LocalContainerJobConfig, env: Mapping[str, str]
) -> str:
    """The image's immutable id, after checking it declares no volumes."""
    # The plain JSON description: Docker and Podman name its fields alike,
    # while their --format templates do not (`.Id` against `.ID`).
    answer = _json_answer(
        [executable, "image", "inspect", config.image],
        env,
        f"Image {config.image!r} is not available to {config.runtime}. Evaluations "
        "run with --pull=never: build or pull the image first",
    )
    image = answer[0] if isinstance(answer, list) and len(answer) == 1 else None
    image_id = image.get("Id") if isinstance(image, dict) else None
    image_config = image.get("Config") if isinstance(image, dict) else None
    if (
        not isinstance(image_id, str)
        or not _IMAGE_ID.fullmatch(image_id)
        or not isinstance(image_config, dict)
    ):
        raise RuntimeError(f"Unexpected description of image {config.image!r}")
    volumes = image_config.get("Volumes")
    if volumes:
        raise ValueError(
            f"Image {config.image!r} declares volumes ({', '.join(sorted(volumes))}), "
            "which the runtime would mount writable into every evaluation. Use an "
            "image without VOLUME instructions."
        )
    return image_id


def _limit_args(config: LocalContainerJobConfig) -> List[str]:
    return [
        f"--memory={config.memory_mb}m",
        f"--memory-swap={config.memory_mb}m",
        f"--pids-limit={config.pids_limit}",
    ]


def _isolation_args(config: LocalContainerJobConfig) -> List[str]:
    return [
        "--rm",
        "--pull=never",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        *([] if config.allow_network else ["--network=none"]),
    ]


def _probe_limits(
    executable: str,
    config: LocalContainerJobConfig,
    image_id: str,
    identity: Tuple[str, ...],
    runtime_args: Tuple[str, ...],
    env: Mapping[str, str],
) -> None:
    """Run a container with the limits and check that its cgroup has them."""
    seen = _json_answer(
        [
            executable,
            "run",
            "--rm",
            "--pull=never",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--network=none",
            "--init=false" if config.time else "--init",
            *runtime_args,
            *_limit_args(config),
            *identity,
            "--entrypoint=python",
            image_id,
            "-c",
            LIMITS_PROBE,
        ],
        env,
        f"A probe container of image {config.image!r} did not run",
        timeout=PROBE_TIMEOUT_SECONDS,
    )
    if not isinstance(seen, dict):
        raise RuntimeError(f"Unexpected answer from the limits probe: {seen!r}")
    wrong = []
    if seen.get("memory") != str(config.memory_mb * 1024 * 1024):
        wrong.append(f"memory.max is {seen.get('memory')!r}")
    if seen.get("pids") != str(config.pids_limit):
        wrong.append(f"pids.max is {seen.get('pids')!r}")
    if seen.get("swap") != "0" and seen.get("host_swap_kb") != 0:
        wrong.append(f"memory.swap.max is {seen.get('swap')!r} with swap on the host")
    if wrong:
        raise RuntimeError(
            f"{config.runtime} does not apply the requested limits to evaluation "
            f"containers ({'; '.join(wrong)})"
        )


def prepare_container_setup(
    config: LocalContainerJobConfig, env: Mapping[str, str]
) -> ContainerSetup:
    """Check everything an evaluation needs, failing before any is launched."""
    evaluator = _existing(config.eval_program_path or "", "evaluator")
    if not evaluator.is_file():
        raise ValueError(f"The evaluator {evaluator} is not a file")
    if evaluator.name == _HYDRA_EVALUATOR:
        raise ValueError(
            f"{_HYDRA_EVALUATOR} reads the run's .hydra configuration, which "
            "evaluation containers do not get yet. Set eval_program_path to the "
            "task's own evaluator, such as examples/circle_packing/evaluate.py."
        )
    _refuse_unsafe(evaluator.parent, "evaluator directory")
    ro_mounts = []
    for host, target in config.ro_mounts.items():
        path = _existing(host, "ro_mounts path")
        _refuse_unsafe(path, "ro_mounts path")
        ro_mounts.append((path, target))

    executable = shutil.which(config.runtime)
    if executable is None:
        raise RuntimeError(
            f"Container runtime {config.runtime!r} not found on PATH. "
            "job_type='local_container' never runs an evaluation outside a container."
        )
    rootless, runtime_args = _probe_runtime(executable, config.runtime, env)
    image_id = _probe_image(executable, config, env)
    identity = _host_identity()
    user_args = identity_args(config.runtime, rootless, identity)
    _probe_limits(executable, config, image_id, user_args, runtime_args, env)
    if identity is not None and identity[0] == 0 and not rootless:
        logger.warning(
            "Shinka runs as root, so candidates run as UID 0 inside the "
            "evaluation containers"
        )
    return ContainerSetup(
        executable=executable,
        runtime=config.runtime,
        image_id=image_id,
        identity_args=user_args,
        runtime_args=runtime_args,
        evaluator_dir=evaluator.parent,
        evaluator_name=evaluator.name,
        ro_mounts=tuple(ro_mounts),
    )


def new_evaluation(run_id: str, results_dir: str) -> ContainerEvaluation:
    """Name a container and give it an empty output directory of its own."""
    results = Path(results_dir).resolve()
    results.mkdir(parents=True, exist_ok=True)
    # A verdict left from an earlier evaluation here must not pass for this one's.
    for name in ("metrics.json", "correct.json"):
        if os.path.lexists(results / name):
            _clear(results / name)
    # Keep an unmounted 0700 parent around the mounted output directory so the
    # candidate (running as the launching user) cannot relax traversal modes on
    # the host staging root or expose files it chmods (e.g. S_ISUID) to peers.
    staging = Path(tempfile.mkdtemp(prefix=OUTPUT_PREFIX, dir=results.parent))
    output = staging / "out"
    try:
        output.mkdir(mode=0o700)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return ContainerEvaluation(
        name=f"shinka-eval-{run_id}-{uuid4().hex[:12]}",
        output_dir=output,
        results_dir=results,
        staging_dir=staging,
    )


def _mount(source: Path, target: str, *, readonly: bool) -> str:
    for path in (str(source), target):
        if has_unsafe_mount_characters(path):
            raise ValueError(
                f"Cannot mount {path!r} into an evaluation container: a --mount "
                "option cannot carry ',', '\"' or control characters"
            )
    option = f"--mount=type=bind,src={source},dst={target}"
    return option + ",readonly" if readonly else option


def build_container_command(
    config: LocalContainerJobConfig,
    setup: ContainerSetup,
    evaluation: ContainerEvaluation,
    *,
    run_id: str,
    program: str,
    eval_env: Mapping[str, str],
) -> List[str]:
    """The `<runtime> run` command that evaluates one candidate."""
    if os.path.islink(program) or not os.path.isfile(program):
        raise ValueError(f"The candidate {program} is not a regular file")
    program_path = Path(program).resolve()
    program_target = f"{PROGRAM_DIR}/{program_path.name}"
    deadline: Optional[float] = None
    if config.time:
        deadline = parse_time_to_seconds(config.time) + DEADLINE_GRACE_SECONDS
    options = [
        *_isolation_args(config),
        f"--name={evaluation.name}",
        f"--label={RUN_LABEL}={run_id}",
        *setup.runtime_args,
        *_limit_args(config),
        f"--shm-size={config.shm_mb}m",
        "--tmpfs=/tmp:rw,nosuid,nodev,"
        f"{'noexec' if config.tmp_noexec else 'exec'},size={config.tmpfs_mb}m",
        *setup.identity_args,
        _mount(setup.evaluator_dir, EVALUATOR_DIR, readonly=True),
        _mount(program_path, program_target, readonly=True),
        _mount(evaluation.output_dir, RESULTS_DIR, readonly=False),
        *(_mount(host, target, readonly=True) for host, target in setup.ro_mounts),
        f"--workdir={EVALUATOR_DIR}",
        "--entrypoint=python",
    ]
    if deadline is None:
        options.append("--init")
    else:
        # Explicitly off: a runtime configured with an init would put it first.
        options.append("--init=false")
        if setup.runtime == "podman":
            # Enforced by Podman itself as well, from outside the container.
            options.append(f"--timeout={math.ceil(deadline)}")
    container_env: Dict[str, str] = {
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        SKIP_DOTENV_ENV: "1",
        **eval_env,
    }
    if deadline is not None:
        container_env["SHINKA_DEADLINE_INIT"] = "1"
    for name, value in container_env.items():
        options += ["-e", f"{name}={value}"]
    for name in PROXY_ENV_VARS:
        if name not in config.eval_env_passthrough:
            options += ["-e", f"{name}="]
    for name in config.eval_env_passthrough:
        options += ["-e", name]  # The value comes from the client's environment.

    evaluator = [
        f"{EVALUATOR_DIR}/{setup.evaluator_name}",
        "--program_path",
        program_target,
        "--results_dir",
        RESULTS_DIR,
    ]
    for key, value in (config.extra_cmd_args or {}).items():
        evaluator += [f"--{key}", str(value)]
    if deadline is not None:
        evaluator = ["-c", DEADLINE_INIT, str(float(deadline)), "python", *evaluator]
    return [setup.executable, "run", *options, setup.image_id, *evaluator]


def _remove(executable: str, container: str, env: Mapping[str, str]) -> bool:
    """Remove a container; True once it is known to be gone."""
    deadline = time.monotonic() + CONTROL_TIMEOUT_SECONDS
    attempt = 0
    while True:
        remaining = deadline - time.monotonic()
        if attempt > 0 and remaining <= 0:
            logger.warning(
                "Could not remove evaluation container %s: timed out", container
            )
            return False
        timeout = (
            CONTROL_TIMEOUT_SECONDS
            if attempt == 0 or CONTROL_TIMEOUT_SECONDS <= 0
            else remaining
        )
        attempt += 1
        try:
            result = _control([executable, "rm", "-f", container], env, timeout=timeout)
        except (OSError, RuntimeError) as e:
            logger.warning("Could not remove evaluation container %s: %s", container, e)
            return False
        if result.returncode == 0:
            return True
        failure = _failure(result)
        if any(message in failure.casefold() for message in _GONE_MESSAGES):
            return True
        # Another removal is under way, possibly still killing the container.
        remaining = deadline - time.monotonic()
        if _IN_PROGRESS_MESSAGE not in failure.casefold() or remaining <= 0:
            logger.warning(
                "Could not remove evaluation container %s: %s", container, failure
            )
            return False
        time.sleep(min(0.5, remaining))


def remove_container(executable: str, name: str, env: Mapping[str, str]) -> None:
    """Remove a container whose client was killed; one already gone is fine."""
    _remove(executable, name, env)


def remove_run_containers(executable: str, run_id: str, env: Mapping[str, str]) -> None:
    """Remove whatever containers of this run are left."""
    try:
        result = _control(
            [executable, "ps", "-aq", "--filter", f"label={RUN_LABEL}={run_id}"], env
        )
    except (OSError, RuntimeError) as e:
        logger.warning(
            "Could not list the evaluation containers of run %s: %s", run_id, e
        )
        return
    if result.returncode != 0:
        logger.warning(
            "Could not list the evaluation containers of run %s: %s",
            run_id,
            _failure(result),
        )
        return
    for container in result.stdout.split():
        _remove(executable, container, env)


class _SourceDir:
    """A directory of the container's output, opened without following links.

    On POSIX every step goes through a descriptor of the directory above it,
    so no component of a path is ever looked up again.
    """

    def __init__(self, path: str, fd: Optional[int] = None) -> None:
        self.path = path
        self.fd = fd

    @classmethod
    def open_root(cls, path: Path) -> "_SourceDir":
        if not _DIR_FDS:
            return cls(str(path))
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        return cls(str(path), os.open(path, flags))

    def entries(self) -> Iterator["os.DirEntry[str]"]:
        with os.scandir(self.path if self.fd is None else self.fd) as listing:
            yield from listing

    def child(self, name: str) -> "_SourceDir":
        if self.fd is None:
            return _SourceDir(os.path.join(self.path, name))
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        return _SourceDir(
            os.path.join(self.path, name), os.open(name, flags, dir_fd=self.fd)
        )

    def open_file(self, name: str) -> int:
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        if self.fd is None:
            return os.open(os.path.join(self.path, name), flags)
        return os.open(name, flags, dir_fd=self.fd)

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)


class _Collection:
    def __init__(self) -> None:
        self.budget = MAX_OUTPUT_BYTES
        self.files = 0
        self.entries = 0
        self.left_behind = 0
        self.examples: List[str] = []
        self.stopped = False

    def leave(self, what: str) -> None:
        self.left_behind += 1
        if len(self.examples) < 10:
            self.examples.append(what)


def _clear(destination: Path) -> None:
    """Remove a stale entry of the results directory, never following links."""
    if stat.S_ISDIR(os.lstat(destination).st_mode):
        shutil.rmtree(destination)
    else:
        destination.unlink()


def _copy_file(source: _SourceDir, name: str, destination: Path, limit: int) -> int:
    """Copy one regular file; the bytes copied, or -1 when it is not one."""
    fd = source.open_file(name)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return -1
        out = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
            0o666,
        )
        copied = 0
        try:
            while chunk := os.read(fd, 1 << 20):
                copied += len(chunk)
                if copied > limit:
                    break
                view = memoryview(chunk)
                while view:
                    view = view[os.write(out, view) :]
        except BaseException:
            os.close(out)
            destination.unlink()
            raise
        os.close(out)
        if copied > limit:
            destination.unlink()
            return -1
        return copied
    finally:
        os.close(fd)


def collect_output(source: Path, target: Path) -> None:
    """Copy regular files and directories from a container's output.

    Links, pipes, sockets and devices are left behind. An entry of the same
    name already in the results is replaced, except the launcher's logs.
    """
    progress = _Collection()
    root = _SourceDir.open_root(source)
    try:
        _collect_directory(root, target, 0, progress)
    finally:
        root.close()
    if progress.stopped:
        logger.warning(
            "Stopped collecting the output for %s after %d entries",
            target,
            MAX_OUTPUT_ENTRIES,
        )
    if progress.left_behind:
        logger.warning(
            "Left %d entries out of the results in %s: %s",
            progress.left_behind,
            target,
            "; ".join(progress.examples),
        )


def _collect_directory(
    directory: _SourceDir,
    destination_dir: Path,
    depth: int,
    progress: _Collection,
) -> None:
    # Descend one child at a time after closing scandir so open directory FDs
    # stay O(depth) (<= MAX_OUTPUT_DEPTH + 2) instead of O(width).
    subdirs: List[Tuple[str, Path]] = []
    for entry in directory.entries():
        progress.entries += 1
        relative = os.path.join(directory.path, entry.name)
        if progress.entries > MAX_OUTPUT_ENTRIES:
            progress.stopped = True
            return
        destination = destination_dir / entry.name
        try:
            mode = entry.stat(follow_symlinks=False).st_mode
            if depth == 0 and entry.name in LAUNCHER_LOGS:
                progress.leave(f"{entry.name} (the launcher's log)")
            elif stat.S_ISDIR(mode) and depth < MAX_OUTPUT_DEPTH:
                subdirs.append((entry.name, destination))
            elif stat.S_ISREG(mode) and progress.files < MAX_OUTPUT_FILES:
                if os.path.lexists(destination):
                    _clear(destination)
                copied = _copy_file(directory, entry.name, destination, progress.budget)
                if copied < 0:
                    progress.leave(f"{relative} (not a regular file, or too big)")
                else:
                    progress.files += 1
                    progress.budget -= copied
            else:
                progress.leave(f"{relative} (not a file or directory, or past a limit)")
        except OSError as e:
            progress.leave(f"{relative} ({e})")

    for name, destination in subdirs:
        if progress.stopped:
            return
        relative = os.path.join(directory.path, name)
        try:
            child = directory.child(name)
        except OSError as e:
            progress.leave(f"{relative} ({e})")
            continue
        try:
            if not (destination.is_dir() and not destination.is_symlink()):
                if os.path.lexists(destination):
                    _clear(destination)
                destination.mkdir()
            _collect_directory(child, destination, depth + 1, progress)
        except OSError as e:
            progress.leave(f"{relative} ({e})")
        finally:
            child.close()


@dataclass
class _CleanupFrame:
    name: str
    fd: Optional[int]
    subdirs: Optional[List[str]] = None


def _reopen_cleanup_tail(
    frames: List[_CleanupFrame], open_indices: List[int]
) -> bool:
    """Re-open the top of a deep cleanup stack from root_fd without using '..'."""
    if frames[-1].fd is not None:
        return True
    root_fd = frames[0].fd
    if root_fd is None:
        return False
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    keep_from = max(1, len(frames) - (_CLEANUP_FD_WINDOW - 1))
    cur_fd = root_fd
    temp_fd: Optional[int] = None
    try:
        for index in range(1, len(frames)):
            next_fd = os.open(frames[index].name, flags, dir_fd=cur_fd)
            if temp_fd is not None:
                os.close(temp_fd)
                temp_fd = None
            if index >= keep_from:
                frames[index].fd = next_fd
                open_indices.append(index)
            else:
                temp_fd = next_fd
            cur_fd = next_fd
    except OSError:
        if temp_fd is not None:
            os.close(temp_fd)
        return False
    except BaseException:
        if temp_fd is not None:
            os.close(temp_fd)
        raise
    return True


def _rmtree_dir_fd(path: Path, *, restore_permissions: bool) -> None:
    """Iteratively remove a directory tree via dir_fd with bounded FDs.

    Handles arbitrarily deep trees without hitting Python's recursion limit,
    PATH_MAX, or RLIMIT_NOFILE, and never follows symlinks or '..'.
    """
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return
    if not stat.S_ISDIR(mode):
        try:
            path.unlink()
        except OSError:
            pass
        return
    if restore_permissions:
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        root_fd = os.open(path, flags)
    except OSError:
        return
    frames: List[_CleanupFrame] = [_CleanupFrame("", root_fd)]
    open_indices: List[int] = [0]
    try:
        while frames:
            if not _reopen_cleanup_tail(frames, open_indices):
                frame = frames.pop()
                if frame.fd is not None:
                    os.close(frame.fd)
                    open_indices.pop()
                continue
            frame = frames[-1]
            assert frame.fd is not None
            if frame.subdirs is None:
                subdirs: List[str] = []
                try:
                    with os.scandir(frame.fd) as listing:
                        for entry in listing:
                            try:
                                if entry.is_dir(follow_symlinks=False):
                                    subdirs.append(entry.name)
                                else:
                                    os.unlink(entry.name, dir_fd=frame.fd)
                            except OSError:
                                continue
                except OSError:
                    pass
                frame.subdirs = subdirs
            if frame.subdirs:
                child_name = frame.subdirs.pop()
                if restore_permissions:
                    try:
                        os.chmod(child_name, 0o700, dir_fd=frame.fd)
                    except OSError:
                        pass
                try:
                    child_fd = os.open(child_name, flags, dir_fd=frame.fd)
                except OSError:
                    continue
                if len(open_indices) >= _CLEANUP_FD_WINDOW:
                    evict = open_indices.pop(1)
                    evicted_fd = frames[evict].fd
                    if evicted_fd is not None:
                        os.close(evicted_fd)
                        frames[evict].fd = None
                frames.append(_CleanupFrame(child_name, child_fd))
                open_indices.append(len(frames) - 1)
            else:
                done = frames.pop()
                if done.fd is not None:
                    os.close(done.fd)
                    open_indices.pop()
                if frames and _reopen_cleanup_tail(frames, open_indices):
                    parent_fd = frames[-1].fd
                    if parent_fd is not None:
                        try:
                            os.rmdir(done.name, dir_fd=parent_fd)
                        except OSError:
                            pass
    finally:
        for frame in frames:
            if frame.fd is not None:
                try:
                    os.close(frame.fd)
                except OSError:
                    pass
    try:
        os.rmdir(path)
    except OSError:
        pass


def _grant_directories(path: Path) -> None:
    """Make every directory under path writable again, top down.

    Only once the container is gone: nothing can swap a directory for a link
    between the check and the change.
    """
    stack = [str(path)]
    while stack:
        directory = stack.pop()
        try:
            if not stat.S_ISDIR(os.lstat(directory).st_mode):
                continue
            os.chmod(directory, 0o700)
            with os.scandir(directory) as listing:
                stack.extend(
                    entry.path
                    for entry in listing
                    if entry.is_dir(follow_symlinks=False)
                )
        except OSError:
            continue


def _remove_output_dir(path: Path, container_gone: bool) -> None:
    """Delete an output directory, even parts the container made read-only."""
    if _CLEANUP_DIR_FDS:
        _rmtree_dir_fd(path, restore_permissions=container_gone)
    else:
        if container_gone:
            _grant_directories(path)
        try:
            shutil.rmtree(path, ignore_errors=True)
        except RecursionError:
            pass
    if os.path.lexists(path):
        logger.error(
            "Could not delete %s, which holds an evaluation container's raw "
            "output; delete it by hand",
            path,
        )


def finish_evaluation(
    executable: str, evaluation: ContainerEvaluation, env: Mapping[str, str]
) -> None:
    """Remove the container, then take what it wrote into the results."""
    gone = _remove(executable, evaluation.name, env)
    try:
        if gone:
            collect_output(evaluation.output_dir, evaluation.results_dir)
        else:
            logger.warning(
                "Container %s may still be running, so nothing it wrote is collected",
                evaluation.name,
            )
    finally:
        # Deleting the directory also cuts off a container that is still running.
        _remove_output_dir(evaluation.staging_dir or evaluation.output_dir, gone)


def raw_container_output(
    generation_dir: Path,
) -> Callable[[str, List[str]], List[str]]:
    """A `copytree` ignore that leaves out raw container output directories.

    Only directories at the top of the generation directory, where the
    launcher puts them; anything an evaluator wrote is copied as before.
    """
    root = os.path.realpath(generation_dir)

    def ignore(directory: str, names: List[str]) -> List[str]:
        if os.path.realpath(directory) != root:
            return []
        return [
            name
            for name in names
            if name.startswith(OUTPUT_PREFIX)
            and stat.S_ISDIR(os.lstat(os.path.join(directory, name)).st_mode)
        ]

    return ignore


def discard_evaluation(evaluation: ContainerEvaluation) -> None:
    """Delete the output directory of an evaluation that never launched."""
    _remove_output_dir(
        evaluation.staging_dir or evaluation.output_dir, container_gone=True
    )
