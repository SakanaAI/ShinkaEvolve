import functools
import logging
import os
import subprocess
import threading
import time
import asyncio
import shlex
import sys
from typing import Callable, Optional, Dict, Any, Tuple, Union, List
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
from .local import submit as submit_local, monitor as monitor_local
from .local import monitor_evaluation as monitor_local_evaluation
from .local import ProcessWithLogging
from . import local_container
from .eval_env import evaluation_env, unset_passthrough, withheld_variables
from .fatal_signals import kill_evaluators_on_fatal_signals
from .job_config import (
    LOCAL_JOB_TYPES,
    JobConfig,
    LocalContainerJobConfig,
    LocalJobConfig,
    SlurmCondaJobConfig,
    SlurmDockerJobConfig,
    SlurmEnvJobConfig,
    _has_value,
)
from .slurm_evaluation import monitor_evaluation as monitor_slurm_evaluation
from .slurm_evaluation import CONTROL_COMMAND_TIMEOUT_SECONDS
from .slurm import (
    submit_docker as submit_slurm_docker,
    submit_conda as submit_slurm_conda,
    monitor as monitor_slurm,
)
from .slurm_status import SlurmQueuePoller, is_unknown_job_error
from .evaluation_runtimes import LongestRuntimes, reports_correct
from shinka.utils import parse_time_to_seconds

logger = logging.getLogger(__name__)
SLURM_CANCEL_TIMEOUT_SECONDS = 30
SLURM_JOB_TYPES = ("slurm_docker", "slurm_conda")
# A job whose results are being collected has left the queue or was just
# cancelled. Give a cancelled one this long to leave before reading its files.
SLURM_RESULTS_SETTLE_SECONDS = 20.0
SLURM_RESULTS_POLL_SECONDS = 2.0


def _numeric_thread_env(numeric_threads: Optional[int]) -> Dict[str, str]:
    """Numeric-library thread-cap env vars for a given per-process thread limit.

    Returns an empty dict when ``numeric_threads`` is None (no capping).
    """
    if numeric_threads is None:
        return {}
    thread_value = str(max(1, int(numeric_threads)))
    return {
        "OMP_NUM_THREADS": thread_value,
        "OMP_THREAD_LIMIT": thread_value,
        "OMP_DYNAMIC": "FALSE",
        "OMP_WAIT_POLICY": "PASSIVE",
        "OPENBLAS_NUM_THREADS": thread_value,
        "MKL_NUM_THREADS": thread_value,
        "MKL_DYNAMIC": "FALSE",
        "NUMEXPR_NUM_THREADS": thread_value,
        "NUMEXPR_MAX_THREADS": thread_value,
        "VECLIB_MAXIMUM_THREADS": thread_value,
        "BLIS_NUM_THREADS": thread_value,
        "GOTO_NUM_THREADS": thread_value,
    }


class JobScheduler:
    def __init__(
        self,
        job_type: str,
        config: Union[
            LocalJobConfig,
            LocalContainerJobConfig,
            SlurmDockerJobConfig,
            SlurmCondaJobConfig,
        ],
        verbose: bool = False,
        max_workers: int = 4,
    ):
        self.job_type = job_type
        self.config = config
        self.verbose = verbose
        # Labels this scheduler's evaluation containers, for `shutdown`.
        self.run_id = uuid4().hex[:12]
        self._container: Optional[local_container.ContainerSetup] = None
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self._slurm_queue = SlurmQueuePoller()
        self._state_lock = threading.Lock()
        self._runtimes = LongestRuntimes()
        # Evaluations `run` is blocked on, so that `shutdown` can release it.
        self._seed_jobs: List[Union[str, ProcessWithLogging]] = []
        # Containers this scheduler launched and has not finished with, by
        # name, with their client once it runs: `shutdown` removes them all.
        self._live_containers: Dict[str, Optional[ProcessWithLogging]] = {}
        self._closed = False
        if self.job_type == "slurm_env":
            self.job_type = "slurm_conda"

        if isinstance(config, LocalContainerJobConfig) != (
            self.job_type == "local_container"
        ):
            # Either way round, the evaluations would run without a container.
            raise ValueError(
                "job_type 'local_container' and LocalContainerJobConfig go "
                f"together; got job_type {job_type!r} with {type(config).__name__}"
            )
        if self.job_type in LOCAL_JOB_TYPES:
            if isinstance(config, LocalContainerJobConfig):
                # Fails here, before anything runs, if no container can.
                self._container = local_container.prepare_container_setup(
                    config, self._control_env()
                )
            self.monitor = monitor_local
            # Hooked now and again before each evaluation: an application may
            # add and remove a handler of its own, which leaves the default.
            kill_evaluators_on_fatal_signals()
            self._log_withheld_variables()
        elif self.job_type in SLURM_JOB_TYPES:
            self.monitor = monitor_slurm
        else:
            raise ValueError(
                f"Unknown job type: {job_type}. Must be 'local', "
                "'local_container', 'slurm_docker', 'slurm_conda', or 'slurm_env'"
            )

    def _control_env(self) -> Dict[str, str]:
        """Environment of `docker`/`podman` commands other than `run`."""
        return evaluation_env(os.environ, ())

    def _new_container_evaluation(
        self, results_dir_t: str
    ) -> Optional[local_container.ContainerEvaluation]:
        """Register a container before its launch, so `shutdown` sees it."""
        if self._container is None:
            return None
        with self._state_lock:
            if self._closed:
                raise RuntimeError(
                    "JobScheduler is shut down and runs no more evaluations"
                )
            evaluation = local_container.new_evaluation(self.run_id, results_dir_t)
            self._live_containers[evaluation.name] = None
        return evaluation

    def _track_container(
        self,
        evaluation: Optional[local_container.ContainerEvaluation],
        process: ProcessWithLogging,
    ) -> None:
        """Note a launched container's client; cancel it if shutdown came first."""
        if evaluation is None:
            return
        with self._state_lock:
            if evaluation.name in self._live_containers:
                self._live_containers[evaluation.name] = process
            closed = self._closed
        if closed:
            self._cancel_job(process)

    def _forget_container(
        self, evaluation: local_container.ContainerEvaluation
    ) -> bool:
        sentinel = object()
        with self._state_lock:
            return self._live_containers.pop(evaluation.name, sentinel) is not sentinel

    def _discard_container(
        self, evaluation: Optional[local_container.ContainerEvaluation]
    ) -> None:
        """Clean up after an evaluation whose launch failed."""
        if evaluation is None:
            return
        # If `_finish_container` already ran (e.g. submit_local failed after
        # Popen) and popped this entry, do not re-run cleanup with
        # container_gone=True.
        if self._forget_container(evaluation):
            local_container.discard_evaluation(evaluation)

    def _finish_container(
        self, evaluation: local_container.ContainerEvaluation, env: Dict[str, str]
    ) -> None:
        assert self._container is not None
        try:
            local_container.finish_evaluation(
                self._container.executable, evaluation, env
            )
        finally:
            self._forget_container(evaluation)

    def _container_hooks(
        self, evaluation: Optional[local_container.ContainerEvaluation]
    ) -> Dict[str, Optional[Callable[[], None]]]:
        """Remove the container after a kill; collect its output at the end."""
        setup = self._container
        if setup is None or evaluation is None:
            return {"on_kill": None, "on_finish": None}
        env = self._control_env()
        return {
            "on_kill": functools.partial(
                local_container.remove_container, setup.executable, evaluation.name, env
            ),
            "on_finish": functools.partial(self._finish_container, evaluation, env),
        }

    def _build_command(
        self,
        exec_fname_t: str,
        results_dir_t: str,
        container: Optional[local_container.ContainerEvaluation] = None,
    ) -> List[str]:
        if self._container is not None:
            if container is None or not isinstance(
                self.config, LocalContainerJobConfig
            ):
                raise ValueError("A container evaluation needs its container")
            return local_container.build_container_command(
                self.config,
                self._container,
                container,
                run_id=self.run_id,
                program=exec_fname_t,
                eval_env=self._build_eval_env(),
            )

        python_executable = "python"
        if self.job_type == "local" and isinstance(self.config, LocalJobConfig):
            if not (
                _has_value(self.config.conda_env)
                or _has_value(self.config.activate_script)
            ):
                python_executable = (
                    self.config.python_executable or sys.executable or "python"
                )

        if self.job_type == "slurm_docker":
            assert isinstance(self.config, SlurmDockerJobConfig)
            python_cmd = [
                "python",
                f"/workspace/{self.config.eval_program_path}",
                "--program_path",
                f"/workspace/{exec_fname_t}",
                "--results_dir",
                results_dir_t,
            ]
        else:
            python_cmd = [
                python_executable,
                f"{self.config.eval_program_path}",
                "--program_path",
                f"{exec_fname_t}",
                "--results_dir",
                results_dir_t,
            ]
        if self.config.extra_cmd_args:
            for k, v in self.config.extra_cmd_args.items():
                python_cmd.extend([f"--{k}", str(v)])

        if self.job_type == "local" and isinstance(self.config, LocalJobConfig):
            if _has_value(self.config.conda_env):
                return [
                    "conda",
                    "run",
                    "-n",
                    self.config.conda_env.strip(),
                    *python_cmd,
                ]
            if _has_value(self.config.activate_script):
                activate_script = self.config.activate_script.strip().replace('"', '\\"')
                return [
                    "bash",
                    "-lc",
                    f'set -e; source "{activate_script}"; exec {shlex.join(python_cmd)}',
                ]

        return python_cmd

    def _build_eval_env(self) -> Dict[str, str]:
        """Set evaluator output encoding, verbosity, and numeric-thread caps.

        Shared by both the local path (Popen env overrides) and the SLURM path
        (exported inside the batch script), so behaviour is identical across
        job types.
        """
        env: Dict[str, str] = {
            "PYTHONIOENCODING": "utf-8",
            "SHINKA_EVAL_VERBOSE": "1" if self.config.eval_verbose else "0",
        }
        env.update(_numeric_thread_env(self.config.numeric_threads_per_job))
        return env

    def _build_local_env_overrides(self) -> Optional[Dict[str, str]]:
        """Build environment overrides for local evaluation subprocesses.

        A container's evaluation settings are on its command line instead.
        """
        if self.job_type != "local" or not isinstance(self.config, LocalJobConfig):
            return None
        return self._build_eval_env()

    def _build_local_base_env(self) -> Dict[str, str]:
        """This process's environment without provider credentials.

        For a container, the `docker`/`podman` client's environment: it keeps
        what the client needs (`DOCKER_HOST`, `XDG_RUNTIME_DIR`) and holds the
        passthrough values that `-e NAME` hands to the container.
        """
        if not isinstance(self.config, (LocalJobConfig, LocalContainerJobConfig)):
            raise TypeError(f"Not a local job config: {type(self.config).__name__}")
        return evaluation_env(os.environ, self.config.eval_env_passthrough)

    def _log_withheld_variables(self) -> None:
        """Say once, by name, which variables local evaluations start without.

        Also warns about passthrough names that pass nothing on.
        """
        if not isinstance(self.config, (LocalJobConfig, LocalContainerJobConfig)):
            return
        withheld = withheld_variables(os.environ, self.config.eval_env_passthrough)
        if withheld:
            logger.info(
                "Local evaluations start without these credential variables: %s. "
                "An evaluator that needs one gets it when the job config names "
                "it in eval_env_passthrough.",
                ", ".join(withheld),
            )
        unset = unset_passthrough(os.environ, self.config.eval_env_passthrough)
        if unset:
            logger.warning(
                "eval_env_passthrough names variables that are not set in this "
                "environment: %s. Evaluations start without them; check the "
                "spelling, upper and lower case included.",
                ", ".join(unset),
            )

    @property
    def longest_successful_runtime(self) -> Optional[float]:
        """Seconds the longest local evaluation with a correct result took."""
        return self._runtimes.successful

    @property
    def longest_finished_runtime(self) -> Optional[float]:
        """Seconds the longest local evaluation took, whatever its outcome."""
        return self._runtimes.finished

    def note_successful_runtime(self, seconds: float) -> None:
        """Record how long a successful evaluation took, e.g. in an earlier run."""
        self._runtimes.note_successful(seconds)

    def run(
        self, exec_fname_t: str, results_dir_t: str
    ) -> Tuple[Dict[str, Any], float]:
        if self._closed:
            raise RuntimeError("JobScheduler is shut down and runs no more evaluations")
        job_id: Union[str, ProcessWithLogging]
        container = self._new_container_evaluation(results_dir_t)
        start_time = time.time()
        timeout = None
        job_name = f"shinka-seed-{uuid4().hex}"
        try:
            cmd = self._build_command(exec_fname_t, results_dir_t, container)
            if self.job_type in LOCAL_JOB_TYPES:
                assert isinstance(self.config, (LocalJobConfig, LocalContainerJobConfig))
                timeout = self.config.time or None
                if timeout is not None:
                    # Reject an invalid timeout before starting the subprocess.
                    parse_time_to_seconds(timeout)
                kill_evaluators_on_fatal_signals()
                job_id = submit_local(
                    results_dir_t,
                    cmd,
                    verbose=self.verbose,
                    env_overrides=self._build_local_env_overrides(),
                    timeout=timeout,
                    base_env=self._build_local_base_env(),
                    **self._container_hooks(container),
                )
        except BaseException:
            self._discard_container(container)
            raise

        if self.job_type in LOCAL_JOB_TYPES:
            if isinstance(job_id, ProcessWithLogging):
                self._track_container(container, job_id)
        elif self.job_type == "slurm_docker":
            assert isinstance(self.config, SlurmDockerJobConfig)
            job_id = submit_slurm_docker(
                results_dir_t,
                cmd,
                self.config.time,
                self.config.partition,
                self.config.cpus,
                self.config.gpus,
                self.config.mem,
                self.config.docker_flags,
                self.config.image,
                image_tar_path=self.config.image_tar_path,
                verbose=self.verbose,
                eval_env=self._build_eval_env(),
                command_timeout=CONTROL_COMMAND_TIMEOUT_SECONDS,
                job_name=job_name,
                seed_results_dir=results_dir_t,
            )
        elif self.job_type == "slurm_conda":
            assert isinstance(self.config, SlurmCondaJobConfig)
            job_id = submit_slurm_conda(
                results_dir_t,
                cmd,
                self.config.time,
                self.config.partition,
                self.config.cpus,
                self.config.gpus,
                self.config.mem,
                self.config.conda_env,
                self.config.activate_script,
                self.config.modules,
                verbose=self.verbose,
                eval_env=self._build_eval_env(),
                command_timeout=CONTROL_COMMAND_TIMEOUT_SECONDS,
                job_name=job_name,
                seed_results_dir=results_dir_t,
            )
        else:
            raise ValueError(f"Unknown job type: {self.job_type}")

        with self._state_lock:
            self._seed_jobs.append(job_id)
            closed = self._closed
        try:
            if closed:
                # Shut down while the evaluation was being launched.
                self._cancel_job(job_id)
            if isinstance(job_id, str):
                results = monitor_slurm_evaluation(
                    job_id, results_dir_t, job_name=job_name
                )
            else:
                results = monitor_local_evaluation(
                    job_id, results_dir_t, timeout=timeout
                )
        finally:
            with self._state_lock:
                self._seed_jobs.remove(job_id)
            if isinstance(job_id, ProcessWithLogging):
                # Also when the seed crashed or timed out.
                self._runtimes.note_finished(job_id.runtime_seconds())

        end_time = time.time()
        rtime = end_time - start_time

        # Ensure results is not None
        if results is None:
            results = {"correct": {"correct": False}, "metrics": {}}
        if self.job_type in LOCAL_JOB_TYPES and reports_correct(results):
            self._runtimes.note_successful(rtime)

        return results, rtime

    def submit_async(
        self, exec_fname_t: str, results_dir_t: str
    ) -> Union[str, ProcessWithLogging]:
        """Submit a job asynchronously and return the job ID or process."""
        # Raises once shut down: a container launched after its sweep would stay.
        container = self._new_container_evaluation(results_dir_t)
        try:
            cmd = self._build_command(exec_fname_t, results_dir_t, container)
            if self.job_type in LOCAL_JOB_TYPES:
                kill_evaluators_on_fatal_signals()
                process = submit_local(
                    results_dir_t,
                    cmd,
                    verbose=self.verbose,
                    env_overrides=self._build_local_env_overrides(),
                    base_env=self._build_local_base_env(),
                    **self._container_hooks(container),
                )
        except BaseException:
            self._discard_container(container)
            raise
        if self.job_type in LOCAL_JOB_TYPES:
            self._track_container(container, process)
            return process
        elif self.job_type == "slurm_docker":
            assert isinstance(self.config, SlurmDockerJobConfig)
            return submit_slurm_docker(
                results_dir_t,
                cmd,
                self.config.time,
                self.config.partition,
                self.config.cpus,
                self.config.gpus,
                self.config.mem,
                self.config.docker_flags,
                self.config.image,
                image_tar_path=self.config.image_tar_path,
                verbose=self.verbose,
                eval_env=self._build_eval_env(),
            )
        elif self.job_type == "slurm_conda":
            assert isinstance(self.config, SlurmCondaJobConfig)
            return submit_slurm_conda(
                results_dir_t,
                cmd,
                self.config.time,
                self.config.partition,
                self.config.cpus,
                self.config.gpus,
                self.config.mem,
                self.config.conda_env,
                self.config.activate_script,
                self.config.modules,
                verbose=self.verbose,
                eval_env=self._build_eval_env(),
            )
        raise ValueError(f"Unknown job type: {self.job_type}")

    def _check_slurm_jobs(self, jobs: List) -> List[bool]:
        """Whether each job is still queued or running, from one queue query."""
        job_ids = [job.job_id for job in jobs if isinstance(job.job_id, str)]
        active = self._slurm_queue.active_jobs(job_ids) if job_ids else set()
        return [isinstance(job.job_id, str) and job.job_id in active for job in jobs]

    def check_job_status(self, job) -> bool:
        """Check if job is running. Returns True if running, False if done."""
        if self.job_type in SLURM_JOB_TYPES:
            return self._check_slurm_jobs([job])[0]
        else:
            if isinstance(job.job_id, ProcessWithLogging):
                if (
                    isinstance(self.config, (LocalJobConfig, LocalContainerJobConfig))
                    and self.config.time
                    and job.start_time
                ):
                    timeout = parse_time_to_seconds(self.config.time)
                    if time.time() - job.start_time > timeout:
                        if self.verbose:
                            logger.warning(
                                f"Process {job.job_id.pid} exceeded "
                                f"timeout of {self.config.time}. Killing. "
                                f"=> Gen. {job.generation}"
                            )
                        job.job_id.kill_group()
                        return False

                # More robust status checking with exception handling
                try:
                    return not job.job_id.has_exited()
                except Exception as e:
                    # If poll() fails, try alternative methods to determine if process is running
                    logger.warning(f"poll() failed for PID {job.job_id.pid}: {e}")
                    try:
                        # Try using psutil as fallback if available
                        import psutil

                        return psutil.pid_exists(job.job_id.pid)
                    except ImportError:
                        # Fallback: check if PID exists using os.kill with signal 0
                        try:
                            import os

                            os.kill(job.job_id.pid, 0)
                            return True  # Process exists
                        except (OSError, ProcessLookupError):
                            return False  # Process doesn't exist
                    except Exception as e2:
                        logger.warning(
                            f"All status check methods failed for PID {job.job_id.pid}: {e2}"
                        )
                        # If all methods fail, assume process is dead
                        return False
            return False

    def get_job_results(
        self, job_id: Union[str, ProcessWithLogging], results_dir: str
    ) -> Optional[Dict[str, Any]]:
        """Get results from a completed job."""
        if self.job_type in SLURM_JOB_TYPES:
            if isinstance(job_id, str):
                return monitor_slurm(
                    job_id,
                    results_dir,
                    poll_interval=SLURM_RESULTS_POLL_SECONDS,
                    verbose=self.verbose,
                    max_wait=SLURM_RESULTS_SETTLE_SECONDS,
                )
        else:
            if isinstance(job_id, ProcessWithLogging):
                job_id.wait()
                results = monitor_local(
                    job_id,
                    results_dir,
                    verbose=self.verbose,
                    timeout=self.config.time or None,
                )
                job_id.has_exited()
                seconds = job_id.runtime_seconds()
                self._runtimes.note_finished(seconds)
                if not job_id.was_killed and reports_correct(results):
                    self._runtimes.note_successful(seconds)
                return results
        return None

    async def submit_async_nonblocking(
        self, exec_fname_t: str, results_dir_t: str
    ) -> Union[str, ProcessWithLogging]:
        """Submit a job asynchronously without blocking the event loop."""
        loop = asyncio.get_event_loop()
        if self.job_type in LOCAL_JOB_TYPES:
            # Here, in the loop's thread: the executor's cannot hook signals.
            kill_evaluators_on_fatal_signals()

        return await loop.run_in_executor(
            self.executor, self.submit_async, exec_fname_t, results_dir_t
        )

    async def check_job_status_async(self, job) -> bool:
        """Async version of job status checking."""
        loop = asyncio.get_event_loop()

        return await loop.run_in_executor(self.executor, self.check_job_status, job)

    async def get_job_results_async(
        self, job_id: Union[str, ProcessWithLogging], results_dir: str
    ) -> Optional[Dict[str, Any]]:
        """Async version of getting job results."""
        loop = asyncio.get_event_loop()

        return await loop.run_in_executor(
            self.executor, self.get_job_results, job_id, results_dir
        )

    async def batch_check_status_async(self, jobs: List) -> List[bool]:
        """Check status of multiple jobs concurrently."""
        if self.job_type in SLURM_JOB_TYPES:
            loop = asyncio.get_event_loop()
            try:
                return await loop.run_in_executor(
                    self.executor, self._check_slurm_jobs, jobs
                )
            except Exception as e:
                # Reported per job, like a failed individual check.
                return [e] * len(jobs)
        tasks = [self.check_job_status_async(job) for job in jobs]
        return await asyncio.gather(*tasks, return_exceptions=True)

    def _cancel_job(self, job_id: Union[str, ProcessWithLogging]) -> bool:
        """Cancel a job. Blocks, so the event loop calls it through the executor."""
        try:
            if self.job_type in SLURM_JOB_TYPES:
                if isinstance(job_id, str):
                    result = subprocess.run(
                        ["scancel", job_id],
                        capture_output=True,
                        text=True,
                        timeout=SLURM_CANCEL_TIMEOUT_SECONDS,
                        # Out of the terminal's process group: the hangup
                        # that stops this run must not end its `scancel`.
                        start_new_session=True,
                    )
                    # A job the controller no longer knows is already gone.
                    return result.returncode == 0 or is_unknown_job_error(
                        result.stderr
                    )
            elif isinstance(job_id, ProcessWithLogging):
                # Kill the evaluator with everything it started.
                job_id.kill_group()
                job_id.cleanup_logging()
                return True
            return False
        except Exception as e:
            logger.error(f"Error cancelling job {job_id}: {e}")
            return False

    async def cancel_job_async(self, job_id: Union[str, ProcessWithLogging]) -> bool:
        """Cancel a running job asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self._cancel_job, job_id)

    def shutdown(self):
        """Cancel evaluations `run` still waits on, then stop the executor.

        Then end every container this scheduler launched and has not finished
        with, and remove whatever else carries its run label, such as one whose
        client died on its own. Only this scheduler's: a sweep of every Shinka
        container would end concurrent runs on the same machine.
        """
        with self._state_lock:
            self._closed = True
            seed_jobs = list(self._seed_jobs)
        for job_id in seed_jobs:
            self._cancel_job(job_id)
        self.executor.shutdown(wait=True)
        if self._container is None:
            return
        with self._state_lock:
            containers = dict(self._live_containers)
        env = self._control_env()
        for name, process in containers.items():
            if process is not None:
                # Kills a running client; either way removes the container
                # and collects or discards its output.
                self._cancel_job(process)
                with self._state_lock:
                    still_live = name in self._live_containers
                if not still_live:
                    continue
            local_container.remove_container(self._container.executable, name, env)
        local_container.remove_run_containers(
            self._container.executable, self.run_id, env
        )
