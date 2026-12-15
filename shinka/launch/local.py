import atexit
from contextlib import ExitStack
import locale
import subprocess
import time
import threading
import os
import signal
from pathlib import Path
from typing import Callable, Optional, Tuple, TextIO, Dict, Mapping
from shinka.utils import load_results, parse_time_to_seconds
import logging

logger = logging.getLogger(__name__)

# How long a killed evaluator is waited for. One stuck in an uninterruptible
# wait (a dead network mount) must not stall whoever cancelled it.
KILL_REAP_SECONDS = 30.0

# Evaluators lead their own process group, so signals sent to this process's
# group (Ctrl-C, a terminal hangup) no longer reach them. Whatever is still
# running when this process ends is killed from here instead. Entries are held
# until their exit is seen: a launched evaluator nobody kept a handle on is
# exactly the one that needs killing.
_LIVE_PROCESSES: "set[ProcessWithLogging]" = set()

if hasattr(os, "register_at_fork"):
    # A forked child inherits the evaluator set and the exit hook, but the
    # evaluators belong to its parent.
    os.register_at_fork(after_in_child=_LIVE_PROCESSES.clear)


class ProcessWithLogging:
    """Wrapper for subprocess.Popen with real-time logging capabilities."""

    def __init__(
        self,
        process: subprocess.Popen,
        log_files: Tuple[TextIO, TextIO],
        log_threads: Tuple[threading.Thread, threading.Thread],
        *,
        process_group_id: Optional[int] = None,
        launched_at: Optional[float] = None,
        on_kill: Optional[Callable[[], None]] = None,
        on_finish: Optional[Callable[[], None]] = None,
    ):
        self.process = process
        self.log_files = log_files
        self.log_threads = log_threads
        self._process_group_id = process_group_id
        self.launched_at = time.monotonic() if launched_at is None else launched_at
        self._exit_observed_at: Optional[float] = None
        self.was_killed = False
        self._kill_attempted = False
        # Hooks for a container client, never run from a signal handler.
        # on_kill runs after a kill has reaped the process: killing the client
        # leaves its container running. on_finish runs once, when the logs of
        # an exited process are closed, before anyone reads its results.
        self._on_kill = on_kill
        self._on_finish = on_finish
        self._finish_lock = threading.Lock()

    def __getattr__(self, name):
        """Delegate attribute access to the wrapped process."""
        return getattr(self.process, name)

    def __str__(self):
        """Return a string representation showing the PID."""
        return f"ProcessWithLogging(PID: {self.process.pid})"

    def __repr__(self):
        """Return a detailed string representation."""
        return f"ProcessWithLogging(PID: {self.process.pid}, returncode: {self.process.returncode})"

    def kill_for_timeout(self) -> None:
        """Kill the evaluator's isolated group when available and reap the root."""
        self.was_killed = True
        _kill_and_reap(self.process, self._process_group_id)
        self._kill_attempted = True
        if self.process.returncode is not None:
            _LIVE_PROCESSES.discard(self)
        _run_hook(self._on_kill, self.process.pid)

    def kill_group(self) -> bool:
        """Kill a running evaluator together with its descendants.

        Returns False when the evaluator had already exited. Its group id is
        then free for reuse, so nothing is signalled.
        """
        if self.has_exited():
            return False
        self.kill_for_timeout()
        return True

    def kill_without_reaping(self) -> None:
        """Kill the evaluator's group and return at once, for a signal handler.

        Reaping takes a lock that the interrupted code may hold. An evaluator
        nobody reaped still owns its group id, so nothing else is signalled.
        """
        if self.process.returncode is None:
            _kill_group(self.process, self._process_group_id)

    def has_exited(self) -> bool:
        """Poll the evaluator and remember when its exit was first seen."""
        self._kill_group_of_exited_leader()
        if self.process.poll() is None:
            return False
        if self._exit_observed_at is None:
            self._exit_observed_at = time.monotonic()
        _LIVE_PROCESSES.discard(self)
        return True

    def _kill_group_of_exited_leader(self) -> None:
        """Kill what an evaluator that exited on its own left running.

        Only while the evaluator is unreaped: its pid, and with it the group
        id, cannot have passed to another process until then.
        """
        if self.process.returncode is not None or self._process_group_id is None:
            return
        if _has_exited_unreaped(self.process.pid):
            _kill_group(self.process, self._process_group_id)

    def runtime_seconds(self) -> float:
        """Seconds from launch until the exit was observed, or until now."""
        end = self._exit_observed_at
        return (time.monotonic() if end is None else end) - self.launched_at

    def cleanup_logging(self):
        """Clean up logging threads and files."""
        if self.process.returncode is not None:
            _LIVE_PROCESSES.discard(self)
        # Wait for logging threads to finish
        for thread in self.log_threads:
            thread.join(timeout=1.0)

        # Close log files
        for file_handle in self.log_files:
            try:
                file_handle.close()
            except Exception as e:
                logger.error(f"Error closing log file: {e}")

        if self.process.returncode is not None or self._kill_attempted:
            # Held while the hook runs: a second caller, about to read the
            # results, waits until they are in place.
            with self._finish_lock:
                on_finish, self._on_finish = self._on_finish, None
                _run_hook(on_finish, self.process.pid)


def _run_hook(hook: Optional[Callable[[], None]], pid: int) -> None:
    if hook is None:
        return
    try:
        hook()
    except Exception as e:
        logger.warning("Cleanup after evaluator %s failed: %s", pid, e)


def _has_exited_unreaped(pid: int) -> bool:
    """Whether a child has exited and nobody has collected its status yet."""
    waitid = getattr(os, "waitid", None)
    if waitid is None:  # macOS before Python 3.13
        return False
    try:
        return waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:
        return False  # Another thread collected it.


def _kill_group(process: subprocess.Popen, group_id: Optional[int]) -> None:
    try:
        if group_id is None:
            process.kill()
        else:
            os.killpg(group_id, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        # macOS reports a group whose members have all exited this way.
        process.kill()


def _kill_and_reap(process: subprocess.Popen, group_id: Optional[int]) -> None:
    _kill_group(process, group_id)
    try:
        process.wait(timeout=KILL_REAP_SECONDS)
    except subprocess.TimeoutExpired:
        logger.warning(
            "Evaluator %s has not exited %.0fs after it was killed; no longer "
            "waiting for it",
            process.pid,
            KILL_REAP_SECONDS,
        )


@atexit.register
def _kill_live_evaluators() -> None:
    for process in list(_LIVE_PROCESSES):
        try:
            process.kill_group()
        except Exception as e:
            logger.warning(f"Could not kill evaluator {process}: {e}")


def kill_live_evaluators_without_reaping() -> None:
    """Kill every running evaluator's group and return at once."""
    for process in list(_LIVE_PROCESSES):
        process.kill_without_reaping()


def _stream_output(pipe, file_handle, verbose_prefix=None):
    """
    Read from a pipe and write to a file handle in real-time.

    Args:
        pipe: The subprocess pipe to read from
        file_handle: The file handle to write to
        verbose_prefix: Optional prefix for verbose logging
    """
    try:
        for line in iter(pipe.readline, ""):
            if line:
                try:
                    file_handle.write(line)
                except UnicodeEncodeError:
                    # Native tools can write in the host locale to the same pipe.
                    raw_line = line.encode(pipe.encoding, errors="surrogateescape")
                    line = raw_line.decode(
                        locale.getpreferredencoding(False), errors="replace"
                    )
                    file_handle.write(line)
                file_handle.flush()  # Force immediate write to disk
                if verbose_prefix:
                    logger.debug(f"{verbose_prefix}: {line.strip()}")
    except Exception as e:
        logger.error(f"Error in stream output thread: {e}")
    finally:
        pipe.close()


def _start_log_threads(
    process: subprocess.Popen,
    files: Tuple[TextIO, TextIO],
    verbose: bool,
    group_id: Optional[int],
) -> Tuple[threading.Thread, threading.Thread]:
    stdout, stderr = process.stdout, process.stderr
    assert stdout is not None and stderr is not None
    pipes = (stdout, stderr)
    threads: list[threading.Thread] = []
    try:
        for pipe, file, prefix in zip(pipes, files, ("STDOUT", "STDERR")):
            thread = threading.Thread(
                target=_stream_output,
                args=(pipe, file, prefix if verbose else None),
                daemon=True,
            )
            thread.start()
            threads.append(thread)
    except BaseException:
        _kill_and_reap(process, group_id)
        for thread in threads:
            thread.join(timeout=1.0)
        for pipe in pipes[len(threads) :]:
            pipe.close()
        raise
    return threads[0], threads[1]


def submit(
    log_dir: str,
    cmd: list[str],
    verbose: bool = False,
    env_overrides: Optional[Dict[str, str]] = None,
    *,
    timeout: Optional[str] = None,
    base_env: Optional[Mapping[str, str]] = None,
    on_kill: Optional[Callable[[], None]] = None,
    on_finish: Optional[Callable[[], None]] = None,
):
    """
    Submits a command for local execution with real-time logging.

    Args:
        log_dir: The directory to store logs.
        cmd: The command and its arguments as a list of strings.
        verbose: Whether to enable verbose logging.
        env_overrides: Variables set on top of the base environment.
        base_env: The environment the process starts from. None means this
            process's own environment.
        timeout: Accepted for callers that monitor with a timeout. Every
            evaluator leads its own process group, with or without one, so a
            timeout or cancellation can take its descendants down with it.
        on_kill: Called after the process is killed and reaped, never from a
            signal handler.
        on_finish: Called once the process has exited and its logs are
            closed, before its results are read.

    Returns:
        ProcessWithLogging: Wrapper containing the Popen object and logging.
    """
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)

    stdout_path = log_dir_path / "job_log.out"
    stderr_path = log_dir_path / "job_log.err"

    # Set up environment to force unbuffered output
    env = dict(os.environ if base_env is None else base_env)
    env["PYTHONUNBUFFERED"] = "1"  # Force Python to be unbuffered
    env["PYTHONIOENCODING"] = "utf-8"  # Ensure proper encoding
    if env_overrides:
        env.update(env_overrides)
    pipe_encoding = env["PYTHONIOENCODING"].partition(":")[0] or None

    start_new_session = os.name == "posix"
    with ExitStack() as cleanup:
        files = (
            cleanup.enter_context(
                open(stdout_path, "w", encoding="utf-8", buffering=1)
            ),
            cleanup.enter_context(
                open(stderr_path, "w", encoding="utf-8", buffering=1)
            ),
        )
        launched_at = time.monotonic()
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding=pipe_encoding,
            errors="surrogateescape",
            bufsize=1,
            env=env,
            start_new_session=start_new_session,
        )
        group_id = process.pid if start_new_session else None
        try:
            threads = _start_log_threads(process, files, verbose, group_id)
        except BaseException:
            # The process was killed and reaped: clean up as after any kill.
            _run_hook(on_kill, process.pid)
            _run_hook(on_finish, process.pid)
            raise
        wrapped_process = ProcessWithLogging(
            process,
            files,
            threads,
            process_group_id=group_id,
            launched_at=launched_at,
            on_kill=on_kill,
            on_finish=on_finish,
        )
        cleanup.pop_all()
    _LIVE_PROCESSES.add(wrapped_process)

    if verbose:
        logger.info(f"Submitted local process with PID: {process.pid}")
        logger.info(f"Launched local command: {' '.join(cmd)}")
    return wrapped_process


def monitor(
    process: ProcessWithLogging,
    results_dir: str,
    poll_interval: float = 0.5,
    verbose: bool = False,
    timeout: Optional[str] = None,
):
    """Monitor an ordinary Local job and load any available results."""
    _wait_for_completion(process, poll_interval, verbose, timeout)
    return load_results(results_dir)


def monitor_evaluation(
    process: ProcessWithLogging, results_dir: str, *, timeout: Optional[str]
) -> dict:
    """Load seed artifacts only after the evaluator exits successfully."""
    _wait_for_completion(process, timeout=timeout)
    if process.returncode:
        raise RuntimeError(f"Local evaluator exited with status {process.returncode}")
    return load_results(results_dir)


def _wait_for_completion(
    process: ProcessWithLogging,
    poll_interval: float = 0.5,
    verbose: bool = False,
    timeout: Optional[str] = None,
) -> None:
    if verbose:
        logger.info(f"Monitoring local process with PID: {process.pid}...")

    timeout_seconds = parse_time_to_seconds(timeout) if timeout is not None else None

    try:
        if timeout_seconds is None:
            while not process.has_exited():
                if verbose:
                    logger.info(f"Process {process.pid} is still running...")
                time.sleep(poll_interval)
        elif process.returncode is None:
            deadline = process.launched_at + timeout_seconds
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                expired = True
            else:
                # A wait can observe an exit after its timeout if it wakes late.
                expired = time.monotonic() > deadline
            if expired:
                process.kill_for_timeout()
                raise TimeoutError(f"Local evaluator exceeded timeout of {timeout}")
    except BaseException:
        # An interrupted wait, such as Ctrl-C in a notebook, ends the wait but
        # not the interpreter: nothing else would stop the evaluator then.
        process.kill_group()
        raise
    finally:
        process.cleanup_logging()

    return_code = process.returncode
    if verbose:
        logger.info(f"Process {process.pid} completed with return code: {return_code}")
