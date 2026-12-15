"""Configuration of the jobs that evaluate candidate programs."""

import re
from dataclasses import dataclass, asdict, field
from typing import Optional, Dict, Any, List, Mapping

from shinka.env import SKIP_DOTENV_ENV
from shinka.utils import parse_time_to_seconds

_UNLIMITED_SLURM_TIMES = frozenset({"unlimited", "infinite", "-1"})

# Job types whose evaluations run on this machine, under its process limits.
LOCAL_JOB_TYPES = ("local", "local_container")
CONTAINER_RUNTIMES = ("docker", "podman")
# A plain image reference. Anything else could be read as an option of `run`.
_IMAGE_REFERENCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@-]{0,511}")
_ENV_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Set by the launcher inside the container; a passthrough must not replace them.
CONTAINER_ENV_VARS = frozenset(
    {
        "HOME",
        "TMPDIR",
        "PYTHONUNBUFFERED",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONIOENCODING",
        SKIP_DOTENV_ENV,
        "SHINKA_EVAL_VERBOSE",
        "SHINKA_DEADLINE_INIT",
        # Numeric-library thread caps (see `numeric_threads_per_job`).
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "OMP_DYNAMIC",
        "OMP_WAIT_POLICY",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "MKL_DYNAMIC",
        "NUMEXPR_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "GOTO_NUM_THREADS",
    }
)
# Container paths the launcher owns or that hold the kernel's interfaces.
_RESERVED_CONTAINER_DIRS = ("/shinka", "/tmp", "/dev", "/proc", "/sys")


def _has_value(value: Optional[str]) -> bool:
    return value is not None and value.strip() != ""


def _validate_activation_config(
    conda_env: Optional[str],
    activate_script: Optional[str],
) -> None:
    if _has_value(conda_env) and _has_value(activate_script):
        raise ValueError("conda_env and activate_script are mutually exclusive")


def _env_var_names(names: Any) -> List[str]:
    """A list of environment variable names, from any sequence of them.

    None means no names, as for the other optional lists of a job config.
    """
    if names is None:
        return []
    if isinstance(names, (str, bytes)):
        raise ValueError(
            "eval_env_passthrough must be a list of variable names, "
            f"not the string {names!r}"
        )
    if isinstance(names, Mapping):
        # Iterating it would take its keys and drop the values without a word.
        raise ValueError(
            "eval_env_passthrough must be a list of variable names, "
            f"not a mapping with the keys {sorted(map(str, names))}"
        )
    try:
        names = list(names)
    except TypeError:
        raise ValueError(
            "eval_env_passthrough must be a list of variable names, "
            f"not {type(names).__name__}"
        ) from None
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"eval_env_passthrough holds {name!r}, which is not a variable name"
            )
    return [name.strip() for name in names]


def _validate_slurm_time(time_limit: str) -> None:
    """Reject a ``time`` that ``sbatch --time`` would not accept."""
    if str(time_limit).strip().lower() not in _UNLIMITED_SLURM_TIMES:
        parse_time_to_seconds(time_limit)


@dataclass
class JobConfig:
    """Base job configuration"""

    eval_program_path: Optional[str] = "evaluate.py"
    extra_cmd_args: Dict[str, Any] = field(default_factory=dict)
    eval_verbose: bool = True  # emit per-run eval banners to stdout
    # Cap numeric-library threads (OMP/BLAS/MKL/...) per eval subprocess.
    # None = leave unset. Applied for both local and SLURM jobs.
    numeric_threads_per_job: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        job_to_dict = asdict(self)
        return {k: v for k, v in job_to_dict.items() if v is not None}


@dataclass
class LocalJobConfig(JobConfig):
    """Configuration for local jobs"""

    time: Optional[str] = None
    conda_env: Optional[str] = None
    activate_script: Optional[str] = None
    python_executable: Optional[str] = None
    # Withheld credential variables the evaluation process keeps. It starts
    # without the others (see shinka.launch.eval_env).
    eval_env_passthrough: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_activation_config(self.conda_env, self.activate_script)
        if self.time:
            parse_time_to_seconds(self.time)
        self.eval_env_passthrough = _env_var_names(self.eval_env_passthrough)


@dataclass
class SlurmDockerJobConfig(JobConfig):
    """Configuration for SLURM jobs using Docker"""

    image: str = "ubuntu:latest"
    image_tar_path: Optional[str] = None
    docker_flags: str = ""
    partition: str = "gpu"
    time: str = "01:00:00"
    cpus: int = 1
    gpus: int = 1
    mem: Optional[str] = "8G"

    def __post_init__(self) -> None:
        _validate_slurm_time(self.time)


@dataclass
class SlurmCondaJobConfig(JobConfig):
    """Configuration for SLURM jobs using Conda environment"""

    conda_env: str = ""
    activate_script: Optional[str] = None
    modules: Optional[List[str]] = None
    partition: str = "gpu"
    time: str = "01:00:00"
    cpus: int = 1
    gpus: int = 1
    mem: Optional[str] = "8G"

    def __post_init__(self):
        _validate_activation_config(self.conda_env, self.activate_script)
        _validate_slurm_time(self.time)
        if self.modules is None:
            self.modules = []


SlurmEnvJobConfig = SlurmCondaJobConfig


def has_unsafe_mount_characters(path: str) -> bool:
    """Whether a path holds characters a `--mount` option cannot carry."""
    return any(c in ',"' or ord(c) < 32 or ord(c) == 127 for c in path)


def _positive_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, not {value!r}")
    return value


def _switch(name: str, value: Any) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be true or false, not {value!r}")
    return value


def _container_env_var_names(names: Any) -> List[str]:
    """Passthrough names, each passed to the container as `-e NAME`."""
    names = _env_var_names(names)
    for name in names:
        if not _ENV_VAR_NAME.fullmatch(name):
            raise ValueError(
                f"eval_env_passthrough holds {name!r}, which is not a plain "
                "variable name (letters, digits and underscores)"
            )
        if name in CONTAINER_ENV_VARS:
            raise ValueError(
                f"eval_env_passthrough cannot pass {name}: the container launcher "
                "sets it"
            )
    return names


def _container_target(target: Any) -> str:
    if not isinstance(target, str) or not target.startswith("/"):
        raise ValueError(
            f"ro_mounts targets must be absolute container paths, not {target!r}"
        )
    if has_unsafe_mount_characters(target) or any(
        part in ("", ".", "..") for part in target.split("/")[1:]
    ):
        raise ValueError(f"ro_mounts target {target!r} is not a plain absolute path")
    for reserved in _RESERVED_CONTAINER_DIRS:
        if target == reserved or target.startswith(reserved + "/"):
            raise ValueError(
                f"ro_mounts target {target!r} is inside {reserved}, which the "
                "container launcher manages"
            )
    return target


def _ro_mounts(mounts: Any) -> Dict[str, str]:
    """Extra read-only mounts, from host path to container path."""
    if mounts is None:
        return {}
    if not isinstance(mounts, Mapping):
        raise ValueError(
            "ro_mounts must map host paths to container paths, "
            f"not {type(mounts).__name__}"
        )
    checked: Dict[str, str] = {}
    for host, target in mounts.items():
        if not isinstance(host, str) or not host or has_unsafe_mount_characters(host):
            raise ValueError(f"ro_mounts host path {host!r} cannot be mounted")
        checked[host] = _container_target(target)
    return checked


@dataclass(kw_only=True)
class LocalContainerJobConfig(JobConfig):
    """Local evaluations, each in its own Docker or Podman container.

    The image must hold `shinka` and the task's dependencies; it is never
    pulled. The container sees the evaluator's directory, the candidate and
    `ro_mounts` read-only. Its writable mounts are an output directory of its
    own, `/tmp` and `/dev/shm` (Podman adds tmpfs at `/run` and `/var/tmp`).
    It has no network unless `allow_network` is set. Of the Shinka process's
    environment it gets only `eval_env_passthrough`; the launcher sets a few
    variables of its own, and the trusted image may define others.
    """

    runtime: str  # "docker" or "podman"
    image: str
    time: Optional[str] = None
    memory_mb: int = 2048
    pids_limit: int = 256
    tmpfs_mb: int = 512
    tmp_noexec: bool = False
    shm_mb: int = 64
    allow_network: bool = False
    eval_env_passthrough: List[str] = field(default_factory=list)
    ro_mounts: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.runtime not in CONTAINER_RUNTIMES:
            raise ValueError(
                f"runtime must be 'docker' or 'podman', not {self.runtime!r}"
            )
        if not isinstance(self.image, str) or not _IMAGE_REFERENCE.fullmatch(
            self.image
        ):
            raise ValueError(f"image must be an image reference, not {self.image!r}")
        if self.time:
            parse_time_to_seconds(self.time)
        for name in ("memory_mb", "pids_limit", "tmpfs_mb", "shm_mb"):
            _positive_int(name, getattr(self, name))
        for name in ("tmp_noexec", "allow_network"):
            _switch(name, getattr(self, name))
        self.eval_env_passthrough = _container_env_var_names(self.eval_env_passthrough)
        self.ro_mounts = _ro_mounts(self.ro_mounts)


def is_local_job_config(config: Any) -> bool:
    """Whether a job config runs its evaluations on this machine."""
    return isinstance(config, (LocalJobConfig, LocalContainerJobConfig))
