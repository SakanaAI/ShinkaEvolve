"""
Async Evolution Runner for concurrent proposal generation and job management.
Provides fully asynchronous evolution pipeline with concurrent LLM sampling.
"""

import json
import asyncio
import contextlib
import hashlib
import logging
import shutil
import time
import uuid
import os
import math
import psutil
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextvars import ContextVar, Token
from collections.abc import Awaitable, Callable
from datetime import datetime
from functools import partial
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from typing import List, Optional, Dict, Any, Set, Tuple, Union, Iterable
from dataclasses import dataclass, field
from rich.console import Console
from rich.table import Table
import rich.box

from shinka.api_budget import (
    APIBudgetExceeded,
    ApiCostScope,
    api_cost_lock,
    cost_scope,
    may_charge,
)
from shinka.database import ProgramDatabase, DatabaseConfig, Program
from shinka.database.async_dbase import AsyncProgramDatabase
from shinka.database.prompt_dbase import (
    SystemPromptDatabase,
    SystemPromptConfig,
    create_system_prompt,
)
from shinka.llm import (
    AsyncLLMClient,
    extract_between,
    BanditBase,
    FixedSampler,
    AsymmetricUCB,
    ThompsonSampler,
)
from shinka.llm.prioritization import ProposalOutcomes
from shinka.llm.providers.errors import (
    BilledCancellationError,
    LLMEndpointError,
    NonRetryableLLMError,
)
from shinka.core.endpoint_failures import (
    endpoint_failures_before_stop,
    probabilities_without,
)
from shinka.embed import AsyncEmbeddingClient
from shinka.launch import JobScheduler, JobConfig
from shinka.launch.job_config import (
    LOCAL_JOB_TYPES,
    LocalContainerJobConfig,
    is_local_job_config,
)
from shinka.launch.local_container import raw_container_output
from shinka.edit.async_apply import (
    apply_patch_async,
    get_code_embedding_async,
    write_file_async,
)
from shinka.edit import has_editable_region, summarize_diff
from shinka.core.sampler import PromptSampler
from shinka.core.summarizer import MetaSummarizer
from shinka.core.async_summarizer import AsyncMetaSummarizer
from shinka.core.async_novelty_judge import AsyncNoveltyJudge
from shinka.core.novelty_judge import NoveltyJudge
from shinka.core.config import EvolutionConfig, FOLDER_PREFIX
from shinka.core.billing import (
    BillingPersistenceError,
    GeneratedSeedHandoff,
    api_cost_in_metadata,
    cancellation_with_cost,
    failed_proposal_generations,
    finish_cost_recording,
    load_generated_seed_handoff,
    program_db_costs,
    stored_prompt_evolution_cost,
    stored_proposal_costs,
)
from shinka.core.pipeline_timing import (
    summarize_timing_metadata,
    with_pipeline_timing,
    with_side_effect_timing,
)
from shinka.core.prompt_evolver import (
    SystemPromptSampler,
    AsyncSystemPromptEvolver,
)
from shinka.core.runtime_slots import LogicalSlotPool
from shinka.core.seed_results import SeedResultAttempt
from shinka.core.evaluation_results import (
    failed_evaluation,
    validate_evaluation_results,
)
from shinka.logo import BannerStyle, get_logo_ascii, print_gradient_logo
from shinka.model_availability import validate_model_env_access
from shinka.pricing.catalog import (
    activate_model_catalog,
    load_run_pricing_snapshot,
    refresh_model_catalog,
    write_run_pricing_snapshot,
)
from shinka.wandb_logging import ShinkaWandbLogger
from shinka.wandb_metrics import build_program_log_payload, is_island_copy
from shinka.utils import (
    get_language_extension,
    parse_time_to_seconds,
    truncate_log_tail,
)
from shinka.utils.general import load_result_logs
from shinka.utils.languages import get_evolve_comment_prefix

logger = logging.getLogger(__name__)

# Settings of AsymmetricUCB's cost term, among them the default selection kwargs.
_UCB_COST_KWARGS = (
    "cost_aware_coef",
    "cost_exploration_coef",
    "cost_power",
    "cost_ref_percentile",
)

# The outcomes of the proposal task this coroutine runs in, if it runs in one.
_task_outcomes: ContextVar[Optional[ProposalOutcomes]] = ContextVar(
    "task_outcomes", default=None
)

_WANDB_CANDIDATE_QUEUE_SIZE = 256
_WANDB_DROP_WARNING_INTERVAL_SECONDS = 30.0
_WANDB_POPULATION_INTERVAL_SECONDS = 5.0
_WANDB_CANDIDATE_STOP = object()
# How long a run that a signal stopped waits for a database lock before it
# leaves the write-ahead log as it is. The fold itself takes milliseconds for
# the few megabytes a log usually holds, and half a second for 300 MB.
_WAL_FOLD_LOCK_SECONDS = 5.0
# While no local evaluation has succeeded, each one killed for running too long
# raises the hang limit fivefold. It stops at the `time` Slurm job configs
# default to, or a few hung candidates in a row would stall the run for days.
_PROVISIONAL_HANG_LIMIT_CAP_SECONDS = 3600.0
# Under a cost cap each proposal reserves what the most expensive of this many
# recent proposals cost. All of them would let one outlier hold proposals back
# for the rest of the run; the last few would forget how long the tail is.
_PROPOSAL_RESERVATION_WINDOW = 50


def _adaptive_hang_limit_seconds(longest_evaluation_seconds: float) -> float:
    return max(60.0, longest_evaluation_seconds * 5.0 + 60.0)


def _output_limit_error(response) -> Optional[str]:
    if getattr(response, "incomplete_reason", None) != "max_output_tokens":
        return None
    return (
        "LLM exhausted max_output_tokens before producing text. "
        "Raise max_tokens or lower the reasoning effort."
    )


def _print_gradient_logo_and_mirror(
    log_path: Optional[Path] = None,
    banner_style: BannerStyle = "full",
) -> None:
    """Print gradient logo to terminal and mirror plain ASCII to log."""
    logo_ascii = get_logo_ascii(banner_style)
    print_gradient_logo((255, 0, 0), (255, 255, 255), logo_ascii=logo_ascii)
    if log_path is None:
        return

    try:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(logo_ascii if logo_ascii.endswith("\n") else f"{logo_ascii}\n")
    except Exception:
        # Never break startup output if log write fails.
        pass


class RichTeeConsole:
    """Mirror rich console output to terminal and a plain-text log file."""

    def __init__(self, console: Console, log_path: Optional[Path] = None):
        self._console = console
        self._log_path = log_path
        self._capture_console = Console(
            force_terminal=False,
            no_color=True,
            highlight=False,
            emoji=False,
            width=120,
        )
        self._lock = threading.Lock()

    def __getattr__(self, name: str):
        return getattr(self._console, name)

    def print(self, *objects: Any, **kwargs: Any) -> None:
        self._console.print(*objects, **kwargs)
        if self._log_path is None:
            return

        try:
            with self._lock:
                with self._capture_console.capture() as capture:
                    self._capture_console.print(*objects, **kwargs)
                rendered = capture.get()
                if not rendered:
                    return
                with self._log_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        rendered if rendered.endswith("\n") else f"{rendered}\n"
                    )
        except Exception as e:
            logger.debug(f"Failed to mirror rich output to log file: {e}")


def evaluation_clock_start(
    proposal_started_at: float,
    evaluation_submitted_at: Optional[float],
    evaluation_started_at: Optional[float],
) -> float:
    """Reference time for the per-job timeout (``LocalJobConfig.time``).

    The scheduler kills a job once ``now - start_time`` exceeds ``job.time``. That
    budget is meant for the evaluation, so it must not include the LLM proposal that
    produced the candidate: with slow proposers (e.g. headless agents taking minutes)
    the candidate would be killed the moment its evaluation launched.
    """
    return evaluation_started_at or evaluation_submitted_at or proposal_started_at


@dataclass
class AsyncRunningJob:
    """Async version of RunningJob with additional async metadata."""

    job_id: Union[str, Any]
    exec_fname: str
    results_dir: str
    start_time: float
    proposal_started_at: float
    evaluation_submitted_at: float
    generation: int
    evaluation_started_at: Optional[float] = None
    sampling_worker_id: Optional[int] = None
    evaluation_worker_id: Optional[int] = None
    active_proposals_at_start: int = 0
    running_eval_jobs_at_submit: int = 0
    parent_id: Optional[str] = None
    archive_insp_ids: List[str] = field(default_factory=list)
    top_k_insp_ids: List[str] = field(default_factory=list)
    code_diff: Optional[str] = None
    meta_patch_data: Dict[str, Any] = field(default_factory=dict)
    code_embedding: Optional[List[float]] = None
    embed_cost: float = 0.0
    novelty_cost: float = 0.0  # Track novelty checking cost
    proposal_task_id: Optional[str] = None  # Track which proposal task created this job
    db_retry_count: int = 0  # Track number of DB write retry attempts
    last_persist_error: Optional[str] = None
    results_retrieved_at: Optional[float] = None
    results_wait_deadline: Optional[float] = None  # monotonic clock
    completion_detected_at: Optional[float] = None
    discard_if_completed: bool = False
    evaluation_slot_released: bool = False


@dataclass
class PersistedProgramEvent:
    """Durably persisted program ready for slower follow-up side effects."""

    job: AsyncRunningJob
    program: Program
    evaluation_finished_at: float
    postprocess_started_at: float
    postprocess_finished_at: float


@dataclass
class CompletedJobPersistResult:
    """Result of the hot persistence path for one completed evaluation job."""

    job: AsyncRunningJob
    success: bool
    persisted_event: Optional[PersistedProgramEvent] = None


def _dedupe_model_names(model_names: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for model_name in model_names:
        if model_name in seen:
            continue
        seen.add(model_name)
        deduped.append(model_name)
    return deduped


def _llm_kwargs_with_headless_work_dir(
    llm_kwargs: Dict[str, Any],
    results_dir: Path,
) -> Dict[str, Any]:
    return {"headless_work_dir": str(results_dir), **llm_kwargs}


def _validate_evo_config_model_env_access(evo_config: EvolutionConfig) -> None:
    llm_models = list(evo_config.llm_models)

    if evo_config.meta_rec_interval and evo_config.meta_llm_models:
        llm_models.extend(evo_config.meta_llm_models)

    if evo_config.novelty_llm_models:
        llm_models.extend(evo_config.novelty_llm_models)

    if evo_config.evolve_prompts and evo_config.prompt_llm_models:
        llm_models.extend(evo_config.prompt_llm_models)

    embedding_models = (
        [evo_config.embedding_model] if evo_config.embedding_model else []
    )

    validate_model_env_access(
        llm_models=_dedupe_model_names(llm_models),
        embedding_models=_dedupe_model_names(embedding_models),
    )


class ShinkaEvolveRunner:
    """Fully async evolution runner with concurrent proposal generation."""

    # Proposals in a row that found no working LLM endpoint, and the failure
    # that stopped the run once there were too many.
    _consecutive_endpoint_failures = 0
    _endpoint_stop: Optional[Dict[str, Any]] = None

    def __init__(
        self,
        evo_config: EvolutionConfig,
        job_config: JobConfig,
        db_config: DatabaseConfig,
        banner_style: BannerStyle = "full",
        verbose: bool = True,
        max_evaluation_jobs: int = 4,
        max_proposal_jobs: int = 6,
        max_db_workers: int = 2,
        debug: bool = False,
        init_program_str: Optional[str] = None,
        evaluate_str: Optional[str] = None,
    ):
        """Initialize async evolution runner.

        Args:
            evo_config: Evolution configuration
            job_config: Job configuration
            db_config: Database configuration
            verbose: Enable verbose logging
            max_evaluation_jobs: Maximum concurrent evaluation jobs
                (defaults to 4)
            max_proposal_jobs: Maximum concurrent proposal generation tasks
                (defaults to 6)
            max_db_workers: Maximum concurrent async DB worker threads
                (defaults to 2)
            init_program_str: Optional string content for initial program
                (will be saved to results dir and path updated in evo_config)
            evaluate_str: Optional string content for evaluate script
                (will be saved to results dir and path updated in job_config)
        """
        pricing_snapshot = (
            load_run_pricing_snapshot(Path(evo_config.results_dir))
            if evo_config.results_dir is not None
            else None
        )
        pricing_snapshot = pricing_snapshot or refresh_model_catalog()
        _validate_evo_config_model_env_access(evo_config)

        self.verbose = verbose
        # Setup results directory first
        if evo_config.results_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.results_dir = f"results_{timestamp}"
        else:
            self.results_dir = Path(evo_config.results_dir)

        self.evo_config = evo_config
        self.job_config = job_config
        self.db_config = db_config
        self.wandb_logger = ShinkaWandbLogger(enabled=evo_config.enable_wandb_logging)
        self.banner_style = banner_style
        self.enable_deadlock_debugging = debug
        log_filename = f"{self.results_dir}/evolution_run.log"

        if self.verbose:
            # Set up logging like the sync version
            Path(self.results_dir).mkdir(parents=True, exist_ok=True)

            # Configure logging with console output
            from rich.logging import RichHandler

            logging.basicConfig(
                level=logging.DEBUG if debug else logging.INFO,
                format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
                handlers=[
                    RichHandler(
                        show_time=False, show_level=False, show_path=False
                    ),  # Console output (clean)
                    logging.FileHandler(
                        log_filename, mode="a", encoding="utf-8"
                    ),  # File output (detailed)
                ],
                force=True,  # Override any existing logging config
            )
        else:
            # Ensure results directory exists even when not verbose
            Path(self.results_dir).mkdir(parents=True, exist_ok=True)

        self.pricing_snapshot = pricing_snapshot
        write_run_pricing_snapshot(pricing_snapshot, Path(self.results_dir))
        logger.info(
            "Pricing catalog: source=%s fetched_at=%s stale=%s sha256=%s",
            pricing_snapshot.source,
            pricing_snapshot.fetched_at,
            pricing_snapshot.stale,
            pricing_snapshot.sha256,
        )

        _print_gradient_logo_and_mirror(
            Path(log_filename), banner_style=self.banner_style
        )

        # Handle init_program_str: write to file and update config path
        if init_program_str is not None:
            lang_ext = get_language_extension(evo_config.language)
            init_program_path = Path(self.results_dir) / f"init_program.{lang_ext}"
            init_program_path.write_text(init_program_str, encoding="utf-8")
            self.evo_config.init_program_path = str(init_program_path)
            if self.verbose:
                logger.info(f"Saved init_program_str to {init_program_path}")

        # Handle evaluate_str: write to file and update config path
        if evaluate_str is not None:
            if isinstance(self.job_config, LocalContainerJobConfig):
                # Containers mount evaluator.parent read-only: keep it separate
                # from results_dir so candidates cannot see the run database,
                # logs, or other generations.
                eval_dir = Path(self.results_dir) / "_evaluator"
                eval_dir.mkdir(parents=True, exist_ok=True)
                evaluate_path = eval_dir / "evaluate.py"
            else:
                evaluate_path = Path(self.results_dir) / "evaluate.py"
            evaluate_path.write_text(evaluate_str, encoding="utf-8")
            self.job_config.eval_program_path = str(evaluate_path)
            if self.verbose:
                logger.info(f"Saved evaluate_str to {evaluate_path}")

        # Validate and adjust concurrency settings based on available CPU cores
        cpu_count = os.cpu_count() or 4  # Default to 4 if can't detect

        # Apply intelligent constraints
        max_evaluation_jobs, max_proposal_jobs, max_db_workers = (
            self._validate_concurrency_settings(
                max_evaluation_jobs,
                max_proposal_jobs,
                max_db_workers,
                cpu_count,
            )
        )

        self.max_evaluation_jobs = max_evaluation_jobs
        self.max_proposal_jobs = max_proposal_jobs
        self.max_db_workers = max_db_workers
        self._configure_local_job_runtime(cpu_count)

        if self.evo_config.num_generations is None:
            assert self.evo_config.max_api_costs is not None, (
                "Max API costs must be specified if num_generations is not specified"
            )
            logger.info(
                f"No target generations specified, running indefinitely until cost limit of ${self.evo_config.max_api_costs:.2f} is reached"
            )
            self.evo_config.num_generations = int(1e6)

        logger.info("=" * 80)
        logger.info("ASYNC EVOLUTION RUN STARTED")
        logger.info("=" * 80)
        logger.info(f"Max evaluation jobs: {self.max_evaluation_jobs}")
        logger.info(f"Max proposal jobs: {self.max_proposal_jobs}")
        logger.info(f"Target generations: {self.evo_config.num_generations}")
        logger.info(f"Language: {self.evo_config.language}")
        logger.info(f"Results directory: {self.results_dir}")
        logger.info(f"Log file: {log_filename}")
        if self.evo_config.max_api_costs is not None:
            logger.info(f"Max API costs: ${self.evo_config.max_api_costs:.2f}")
        logger.info("=" * 80)

        # Initialize rich console and mirror rich renderables into the run log.
        self.console = RichTeeConsole(Console(), Path(log_filename))

        # Initialize LLM selection strategy
        self.llm_selection = self._llm_selection_from(evo_config)

        # Store db_config for later initialization (after results_dir is set)
        # Database will be initialized in _setup_async()
        self.db = None
        self.async_db = None

        # LLM clients
        self.llm = AsyncLLMClient(
            model_names=evo_config.llm_models,
            **_llm_kwargs_with_headless_work_dir(
                evo_config.llm_kwargs,
                Path(self.results_dir),
            ),
        )

        # Embedding client (use async version for async runner)
        if evo_config.embedding_model:
            self.embedding_client = AsyncEmbeddingClient(
                model_name=evo_config.embedding_model
            )
        else:
            self.embedding_client = None

        # Job scheduler
        self.scheduler = JobScheduler(
            job_type=evo_config.job_type, config=job_config, verbose=verbose
        )

        # Prompt sampler
        self.prompt_sampler = PromptSampler(
            task_sys_msg=evo_config.task_sys_msg,
            language=evo_config.language,
            patch_types=evo_config.patch_types,
            patch_type_probs=evo_config.patch_type_probs,
            use_text_feedback=evo_config.use_text_feedback,
            inspiration_sort_order=evo_config.inspiration_sort_order,
        )

        # Meta summarizer (create both sync and async versions)
        if evo_config.meta_rec_interval and evo_config.meta_llm_models:
            # Create async LLM client for meta analysis
            async_meta_llm = AsyncLLMClient(
                model_names=evo_config.meta_llm_models or evo_config.llm_models,
                **_llm_kwargs_with_headless_work_dir(
                    evo_config.meta_llm_kwargs,
                    Path(self.results_dir),
                ),
            )
            # Create sync summarizer for state management
            sync_meta_summarizer = MetaSummarizer(
                meta_llm_client=None,  # Async version handles LLM calls
                language=evo_config.language,
                use_text_feedback=evo_config.use_text_feedback,
                max_recommendations=evo_config.meta_max_recommendations,
                async_mode=True,  # Enable async mode
            )
            # Create async wrapper
            self.meta_summarizer = AsyncMetaSummarizer(
                sync_meta_summarizer,
                async_meta_llm,
            )
        else:
            self.meta_summarizer = None

        # Novelty judge
        if evo_config.novelty_llm_models:
            novelty_llm = AsyncLLMClient(
                model_names=evo_config.novelty_llm_models,
                **_llm_kwargs_with_headless_work_dir(
                    evo_config.novelty_llm_kwargs,
                    Path(self.results_dir),
                ),
            )
            sync_novelty_judge = NoveltyJudge(
                novelty_llm_client=None,  # We'll use async version
                language=evo_config.language,
                similarity_threshold=evo_config.code_embed_sim_threshold,
                max_novelty_attempts=evo_config.max_novelty_attempts,
            )
            self.novelty_judge = AsyncNoveltyJudge(
                sync_novelty_judge,
                novelty_llm,
            )
        else:
            self.novelty_judge = None

        # Meta-prompt evolution components
        # These will be initialized in _setup_async after results_dir is set
        self.prompt_db: Optional[SystemPromptDatabase] = None
        self.prompt_sampler_evo: Optional[SystemPromptSampler] = None
        self.prompt_evolver: Optional[AsyncSystemPromptEvolver] = None
        self.current_prompt_id: Optional[str] = None
        self.prompt_evolution_counter = 0  # Track programs since last prompt evolution
        self.prompt_percentile_recompute_counter = (
            0  # Track programs since last percentile recompute
        )
        self.prompt_api_cost = 0.0  # Track prompt evolution API costs separately

        # Initialize prompt evolution LLM client if enabled
        if evo_config.evolve_prompts:
            prompt_llm_models = evo_config.prompt_llm_models or evo_config.llm_models
            self.prompt_llm = AsyncLLMClient(
                model_names=prompt_llm_models,
                **_llm_kwargs_with_headless_work_dir(
                    evo_config.prompt_llm_kwargs,
                    Path(self.results_dir),
                ),
            )
            logger.info(f"Prompt evolution enabled with models: {prompt_llm_models}")
        else:
            self.prompt_llm = None

        # Runtime state
        self.running_jobs: List[AsyncRunningJob] = []
        self.completed_generations = 0
        self.next_generation_to_submit = (
            1  # Start from generation 1 since 0 is handled in setup
        )
        self._settled_resume_generations: deque[int] = deque()
        self._confirmed_program_rowid = 0
        self._confirmed_generation_ids: set[int] = set()
        self.assigned_generations: Set[int] = set()  # Track assigned gens
        self.best_program_id: Optional[str] = None
        self.lang_ext = get_language_extension(evo_config.language)
        # Async coordination
        self.slot_available = asyncio.Event()
        self.should_stop = asyncio.Event()
        self.finalization_complete = asyncio.Event()
        self.proposal_queue = asyncio.Queue()
        self.active_proposal_tasks: Dict[str, asyncio.Task] = {}

        # Performance tracking
        self.total_proposals_generated = 0
        self.total_api_cost = 0.0
        self.start_time = None

        # In-flight cost estimation for accurate budget enforcement
        self.completed_proposal_costs: List[
            float
        ] = []  # Track costs of completed proposals
        self.avg_proposal_cost = 0.0  # Running average cost per proposal
        self._sampling_seconds_ewma: Optional[float] = None
        self._evaluation_seconds_ewma: Optional[float] = None
        self._proposal_timing_samples = 0
        self._last_proposal_target_log: Optional[Tuple[int, float, float]] = None

        # Robust job tracking - ensure no jobs are lost
        self.submitted_jobs: Dict[str, AsyncRunningJob] = {}  # All jobs ever submitted
        self.processing_lock = asyncio.Lock()  # Prevent concurrent processing issues
        self.sampling_slot_pool = LogicalSlotPool(self.max_proposal_jobs, "sampling")
        self.evaluation_slot_pool = LogicalSlotPool(
            self.max_evaluation_jobs, "evaluation"
        )
        self.postprocess_slot_pool = LogicalSlotPool(self.max_db_workers, "postprocess")
        self.side_effect_event_queue: asyncio.Queue = asyncio.Queue()
        self._background_side_effect_task: Optional[asyncio.Task] = None
        self._background_side_effect_tasks: Set[asyncio.Task] = set()
        self._background_side_effects_pending = 0
        self._background_side_effects_busy = False
        self._background_side_effects_busy_count = 0
        self._completed_job_batch_tasks: Set[asyncio.Task] = set()
        self._completed_jobs_pending = 0
        self._wandb_population_task: Optional[asyncio.Task] = None
        self._wandb_population_delay_task: Optional[asyncio.Task] = None
        self._wandb_population_pending = False
        self._wandb_last_population_snapshot_at: Optional[float] = None
        self._wandb_population_interval_seconds = _WANDB_POPULATION_INTERVAL_SECONDS
        self._wandb_executor: Optional[ThreadPoolExecutor] = None
        self._wandb_candidate_queue: Optional[asyncio.Queue] = None
        self._wandb_candidate_worker_task: Optional[asyncio.Task] = None
        self._wandb_candidate_queue_size = _WANDB_CANDIDATE_QUEUE_SIZE
        self._wandb_dropped_candidate_events = 0
        self._wandb_last_drop_warning_at: Optional[float] = None
        self._meta_side_effect_lock = asyncio.Lock()
        self._prompt_side_effect_lock = asyncio.Lock()
        self._best_solution_lock = asyncio.Lock()
        self._prompt_percentile_recompute_task: Optional[asyncio.Task] = None
        self._prompt_percentile_recompute_pending = False

        # Database retry mechanism
        self.failed_jobs_for_retry: Dict[
            str, AsyncRunningJob
        ] = {}  # Jobs that failed DB write
        self.MAX_DB_RETRY_ATTEMPTS = (
            5  # Maximum number of retry attempts for DB operations
        )

        # Stuck detection and recovery
        self.last_progress_time = None
        self.stuck_detection_count = 0
        self.max_stuck_detections = 3  # Allow 3 stuck detections before giving up
        self.stuck_detection_timeout = 60.0  # 60 seconds without progress = stuck
        self.cost_limit_reached = False  # Track if we've hit the cost limit

        # Meta task logging state (to reduce verbosity)
        self._last_meta_log_state: dict | None = None
        self._last_meta_log_info_time: float | None = None

    @staticmethod
    def _llm_selection_from(evo_config: EvolutionConfig) -> Optional[BanditBase]:
        """The model-selection bandit `evo_config` asks for, or None."""
        selection = evo_config.llm_dynamic_selection
        if selection is None or isinstance(selection, BanditBase):
            return selection
        name = selection.lower()
        models = evo_config.llm_models
        kwargs = dict(evo_config.llm_dynamic_selection_kwargs)
        if name == "fixed":
            return FixedSampler(arm_names=models, **kwargs)
        if name in ("ucb", "ucb1"):
            return AsymmetricUCB(arm_names=models, **kwargs)
        if name == "thompson":
            # The default kwargs set the cost term of UCB. Thompson sampling
            # has none and must still start from the default config.
            ignored = sorted(key for key in kwargs if key in _UCB_COST_KWARGS)
            if ignored:
                logger.info(
                    "Thompson sampling has no cost term; ignoring %s.",
                    ", ".join(ignored),
                )
            for key in ignored:
                del kwargs[key]
            return ThompsonSampler(arm_names=models, **kwargs)
        raise ValueError("Invalid llm_dynamic_selection")

    def _save_bandit_state(self) -> None:
        """Save the LLM selection bandit state to disk."""
        if self.llm_selection is None:
            return
        try:
            bandit_path = Path(self.results_dir) / "bandit_state.pkl"
            self.llm_selection.save_state(bandit_path)
            logger.debug(f"Saved bandit state to {bandit_path}")
        except Exception as e:
            logger.warning(f"Failed to save bandit state: {e}")

    def _load_bandit_state(self) -> None:
        """Load the LLM selection bandit state from disk."""
        if self.llm_selection is None:
            return
        try:
            bandit_path = Path(self.results_dir) / "bandit_state.pkl"
            if bandit_path.exists():
                self.llm_selection.load_state(bandit_path)
                logger.info(f"Loaded bandit state from {bandit_path}")
                if hasattr(self.llm_selection, "print_summary"):
                    self.llm_selection.print_summary(console=self.console)
            else:
                logger.debug(
                    f"No bandit state file found at {bandit_path}, "
                    "starting with fresh bandit state"
                )
        except Exception as e:
            logger.warning(f"Failed to load bandit state: {e}")

    async def _record_generation_event(
        self,
        generation: int,
        status: str,
        source_job_id: Optional[Union[str, Any]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Best-effort durable generation event logging."""
        if not getattr(self, "enable_deadlock_debugging", False):
            return
        if not hasattr(self.async_db, "record_generation_event_async"):
            return

        normalized_job_id = None
        if source_job_id is not None:
            normalized_job_id = str(source_job_id)

        try:
            await self.async_db.record_generation_event_async(
                generation=generation,
                status=status,
                source_job_id=normalized_job_id,
                details=details,
            )
        except Exception as e:
            logger.warning(
                "Failed to record generation event %s for gen %s: %s",
                status,
                generation,
                e,
            )

    async def _record_attempt_event(
        self,
        generation: int,
        stage: str,
        status: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Journal charges before relaxing admission, and log other events best effort."""
        if details and api_cost_in_metadata(details) > 0.0:
            charge_id = details.get("api_charge_id") or str(uuid.uuid4())
            key = (generation, stage, status, charge_id)
            if not hasattr(self, "_unwritten_charges"):
                self._unwritten_charges: dict[tuple[int, str, str, str], dict] = {}
            self._unwritten_charges[key] = {**details, "api_charge_id": charge_id}
            await self._write_pending_charge(key)
            return

        if not hasattr(self.async_db, "record_attempt_event_async"):
            return

        try:
            await self.async_db.record_attempt_event_async(
                generation=generation,
                stage=stage,
                status=status,
                details=details,
            )
        except Exception as e:
            logger.warning(
                "Failed to record attempt event %s/%s for gen %s: %s",
                stage,
                status,
                generation,
                e,
            )

    async def _write_pending_charge(self, key: tuple[int, str, str, str]) -> None:
        generation, stage, status, _ = key
        for attempt in range(2):
            try:
                await self.async_db.record_attempt_event_async(
                    generation=generation,
                    stage=stage,
                    status=status,
                    details=self._unwritten_charges[key],
                )
            except Exception as exc:
                self._billing_writes_blocked = True
                if attempt == 0:
                    logger.warning(
                        "Retrying API charge journal for generation %s (%s)",
                        generation, stage,
                    )
                    continue
                error = self._fail_billing(
                    f"Could not persist API charge for generation {generation} ({stage})"
                )
                raise error from exc
            else:
                del self._unwritten_charges[key]
                if not (
                    self._unwritten_charges
                    or getattr(self, "_pending_cost_reconciliations", None)
                    or getattr(self, "_billing_error", None)
                ):
                    self._billing_writes_blocked = False
                return

    def _fail_billing(self, message: str) -> BillingPersistenceError:
        error = BillingPersistenceError(message)
        self._billing_error = error
        self._billing_writes_blocked = True
        for event_name in ("should_stop", "finalization_complete"):
            event = getattr(self, event_name, None)
            if event is not None:
                event.set()
        return error

    async def _flush_unwritten_charges(self) -> None:
        error = None
        for reconciliation_key in tuple(getattr(self, "_pending_cost_reconciliations", ())):
            try:
                await finish_cost_recording(self._reconcile_pending_cost(reconciliation_key))
            except BillingPersistenceError as exc:
                error = exc
        for key in tuple(getattr(self, "_unwritten_charges", ())):
            try:
                await finish_cost_recording(self._write_pending_charge(key))
            except BillingPersistenceError as exc:
                error = exc
        if error is not None:
            raise error

    async def _reconcile_cost(
        self,
        stage: str,
        record_id: str,
        generation: int,
        read_missing_cost: Callable[[], Awaitable[float]],
    ) -> None:
        key = (stage, record_id, str(uuid.uuid4()))
        if not hasattr(self, "_pending_cost_reconciliations"):
            self._pending_cost_reconciliations: dict[
                tuple[str, str, str], tuple[int, Callable[[], Awaitable[float]]]
            ] = {}
        self._pending_cost_reconciliations[key] = (generation, read_missing_cost)
        await finish_cost_recording(self._reconcile_pending_cost(key))

    async def _reconcile_pending_cost(self, key: tuple[str, str, str]) -> None:
        stage, _, charge_id = key
        generation, read_missing_cost = self._pending_cost_reconciliations[key]
        try:
            missing_cost = await read_missing_cost()
        except Exception as exc:
            raise self._fail_billing(f"Could not reconcile {stage} charge") from exc
        # Once the read succeeds, ownership moves to the idempotent journal
        # writer before its first suspension. A failed read keeps this work queued.
        del self._pending_cost_reconciliations[key]
        if missing_cost > 0.0:
            await self._record_attempt_event(
                generation, stage, "failed",
                {
                    "node_kind": "unattached_cost",
                    "api_costs": missing_cost,
                    "api_charge_id": charge_id,
                },
            )

    async def _record_unattached_cost(self, cost: float, stage: str, generation: int) -> None:
        """Persist failed charges without manufacturing a program or prompt."""
        if cost <= 0.0:
            return
        await finish_cost_recording(
            self._record_attempt_event(
                generation,
                stage,
                "failed",
                {"node_kind": "unattached_cost", "api_costs": cost},
            )
        )

    async def _record_evaluation_charge(
        self, generation: int, charge_id: str, cost: float,
        *, seed: Optional[GeneratedSeedHandoff] = None,
    ) -> None:
        details: Dict[str, Any] = {
            "node_kind": "evaluation_cost",
            "api_charge_id": charge_id,
            "api_costs": cost,
        }
        if seed is not None:
            details["seed_handoff"] = {"code": seed.code, "metadata": seed.metadata}
        await finish_cost_recording(
            self._record_attempt_event(
                generation=generation,
                stage="evaluation",
                status="charged",
                details=details,
            )
        )

    def _known_api_cost(self) -> float:
        with api_cost_lock:
            scopes = getattr(self, "_api_cost_scopes", ())
            return math.fsum([self.total_api_cost, *(scope.pending for scope in scopes)])

    def _api_budget_exhausted(self) -> bool:
        budget = getattr(self.evo_config, "max_api_costs", None)
        if budget is None:
            return False
        cost = self._known_api_cost()
        return cost >= budget or math.isclose(cost, budget, rel_tol=1e-12)

    def _begin_api_cost_scope(self) -> tuple[ApiCostScope, Token[ApiCostScope | None]]:
        budget = getattr(getattr(self, "evo_config", None), "max_api_costs", None)
        scope = ApiCostScope(
            self._api_budget_exhausted if budget is not None else None,
            admission_closed=self._paid_admission_closed,
        )
        with api_cost_lock:
            if not hasattr(self, "_api_cost_scopes"):
                self._api_cost_scopes: set[ApiCostScope] = set()
            self._api_cost_scopes.add(scope)
        return scope, cost_scope.set(scope)

    def _paid_admission_closed(self) -> bool:
        return getattr(self, "_closing_run", False) or getattr(
            self, "_billing_writes_blocked", False
        )

    def _post_api_cost(self, cost: float) -> None:
        scope = cost_scope.get()
        with api_cost_lock:
            if scope is not None:
                scope.acknowledge(cost)
            self.total_api_cost += cost

    async def _finish_api_cost_scope(
        self,
        scope: ApiCostScope,
        token: Token[ApiCostScope | None],
        stage: str,
        generation: int,
    ) -> None:
        # Most charges are carried by program, prompt or failure records. A
        # reply can still arrive after cancellation or be lost to processing.
        cost_scope.reset(token)
        with api_cost_lock:
            self._api_cost_scopes.remove(scope)
            self.total_api_cost += scope.pending
        if scope.pending > 0.0:
            if stage == "prompt_evolution":
                self.prompt_api_cost += scope.pending
            await self._record_unattached_cost(scope.pending, stage, generation)

    async def _record_meta_cost(self, program: Program, cost: float) -> None:
        if cost <= 0.0:
            return
        self._post_api_cost(cost)
        program.metadata = dict(program.metadata or {})
        previous_cost = program.metadata.get("meta_cost") or 0.0
        program.metadata["meta_cost"] = previous_cost + cost

        async def read_missing_cost() -> float:
            stored = self.db.get(program.id)
            metadata = (stored.metadata or {}) if stored else {}
            stored_cost = metadata.get("meta_cost") or 0.0
            missing_cost = max(cost - max(stored_cost - previous_cost, 0.0), 0.0)
            if missing_cost:
                program.metadata["meta_cost"] = stored_cost
            return missing_cost

        async def persist():
            try:
                await self._persist_program_metadata_async(program)
            except Exception:
                await self._reconcile_cost(
                    "meta", program.id, program.generation, read_missing_cost
                )
                raise

        await finish_cost_recording(persist())

    async def _update_meta_memory(
        self, program: Program, best_program: Optional[Program]
    ) -> tuple[Optional[str], float]:
        scope, token = self._begin_api_cost_scope()
        try:
            try:
                recommendations, cost = (
                    await self.meta_summarizer.update_meta_memory_async(best_program)
                )
            except asyncio.CancelledError as exc:
                await self._record_meta_cost(
                    program, max(scope.pending, getattr(exc, "cost", 0.0))
                )
                raise
            cost = max(scope.pending, cost)
            await self._record_meta_cost(program, cost)
            return recommendations, cost
        finally:
            await self._finish_api_cost_scope(scope, token, "meta", program.generation)

    async def _perform_final_meta_summary(
        self, best_program: Program
    ) -> tuple[bool, float]:
        recommendations, cost = await self._update_meta_memory(best_program, best_program)
        if not recommendations:
            return False, cost
        try:
            await self.meta_summarizer.write_meta_output_async(str(self.results_dir))
        except Exception as exc:
            logger.warning("Failed to write final meta output: %s", exc)
            return False, cost
        return True, cost

    def _validate_concurrency_settings(
        self,
        max_evaluation_jobs: int,
        max_proposal_jobs: int,
        max_db_workers: int,
        cpu_count: int,
    ) -> Tuple[int, int, int]:
        """Limit each worker pool by what its workers cost on this machine.

        - Local evaluation jobs are CPU-bound subprocesses: at most one per core,
          and at most two per GB of RAM (0.5 GB assumed per evaluation).
        - Slurm evaluation jobs run on the cluster and are granted as requested.
        - Proposal jobs spend most of their time waiting on the LLM; their local
          work is patch application and one syntax-check subprocess per patch.
          They are granted as requested. The pipeline target bounds how many are
          in flight (`_compute_proposal_pipeline_target`).
        - Database workers are threads on one SQLite database. The limit of
          eight is kept from the previous rule and has not been measured.

        Every pool that is granted less than requested is logged at WARNING.
        """
        max_supported_db_workers = 8

        try:
            memory_gb = psutil.virtual_memory().total / (1024**3)
            memory_source = "installed"
        except Exception:
            memory_gb = 8
            memory_source = "assumed, memory size unknown"

        evaluation_memory_limit = max(1, int(memory_gb * 2))
        if cpu_count <= evaluation_memory_limit:
            evaluation_limit = cpu_count
            evaluation_reason = (
                f"one CPU-bound evaluation per core, {cpu_count} CPU cores"
            )
        else:
            evaluation_limit = evaluation_memory_limit
            evaluation_reason = (
                "0.5 GB of RAM assumed per evaluation, "
                f"{memory_gb:.1f} GB {memory_source}"
            )

        def grant(name: str, requested: int, limit: int, reason: str) -> int:
            granted = min(requested, limit)
            if granted < requested:
                logger.warning(
                    "Concurrency clamp: %s requested %d, granted %d (%s)",
                    name,
                    requested,
                    granted,
                    reason,
                )
            return granted

        if is_local_job_config(self.job_config):
            max_evaluation_jobs = grant(
                "max_evaluation_jobs",
                max_evaluation_jobs,
                evaluation_limit,
                evaluation_reason,
            )
        max_db_workers = grant(
            "max_db_workers",
            max_db_workers,
            max_supported_db_workers,
            f"at most {max_supported_db_workers} database workers are supported",
        )

        if self.verbose:
            logger.info("🖥️  System resources detected:")
            logger.info(f"   • CPU cores: {cpu_count}")
            logger.info(f"   • Memory: {memory_gb:.1f} GB")
            logger.info("🔧 Concurrency settings:")
            logger.info(f"   • Evaluation jobs: {max_evaluation_jobs}")
            logger.info(f"   • Proposal jobs: {max_proposal_jobs}")
            logger.info(f"   • DB workers: {max_db_workers}")

        return max_evaluation_jobs, max_proposal_jobs, max_db_workers

    def _configure_local_job_runtime(self, cpu_count: int) -> None:
        """Tune local evaluation subprocess runtime defaults for scaling."""
        if not is_local_job_config(self.job_config):
            return

        if self.job_config.numeric_threads_per_job is None:
            numeric_threads = max(1, cpu_count // max(1, self.max_evaluation_jobs))
            self.job_config.numeric_threads_per_job = numeric_threads
            if self.verbose:
                logger.info(
                    "Configured local numeric thread cap per eval process: %s",
                    numeric_threads,
                )

    async def _get_total_api_costs(self) -> float:
        """Calculate total API costs from all programs and prompt evolution."""

        def _compute_costs_thread_safe():
            """Thread-safe computation of total costs from database."""
            import sqlite3

            conn = sqlite3.connect(
                self.db.config.db_path, check_same_thread=False, timeout=60.0
            )
            try:
                return program_db_costs(conn).total
            finally:
                conn.close()

        # Call thread-safe method through executor
        loop = asyncio.get_event_loop()
        total_costs = await loop.run_in_executor(None, _compute_costs_thread_safe)

        # Old prompt charges still count when resuming with prompt evolution off.
        if self.prompt_db is not None:
            total_costs += self.prompt_db.get_total_evolution_costs()
        else:
            total_costs += stored_prompt_evolution_cost(self.db.config.db_path)

        return total_costs

    def _update_avg_proposal_cost(self, proposal_cost: float) -> None:
        """Update the running average cost per proposal.

        Called when a proposal completes to track the average cost,
        which is used to estimate in-flight costs for budget enforcement.
        """
        self.completed_proposal_costs.append(proposal_cost)
        self.avg_proposal_cost = sum(self.completed_proposal_costs) / len(
            self.completed_proposal_costs
        )

    def _proposal_reservation(self) -> float:
        """Budget set aside for one proposal: the most expensive recent one.

        Proposal costs have a long tail. A reply that spends its whole output
        budget on reasoning costs several times the average, so the average
        reserves too little exactly when the cap is close. Only the last
        _PROPOSAL_RESERVATION_WINDOW proposals count, so that one outlier does
        not hold proposals back for the rest of the run. Proposals that cost
        nothing are not among them: a reply of a free model says nothing about
        the next paid one, and a resumed run restores charged proposals only.
        """
        charged = (
            cost for cost in reversed(self.completed_proposal_costs) if cost > 0.0
        )
        return max(islice(charged, _PROPOSAL_RESERVATION_WINDOW), default=0.0)

    def _get_committed_cost(self) -> float:
        """Known charges plus a reservation for every proposal in flight.

        What a proposal in flight has been charged so far does not use up its
        reservation: it may still pay for another reply.
        """
        reserved = len(self.active_proposal_tasks) * self._proposal_reservation()
        return self._known_api_cost() + reserved

    def _awaiting_first_proposal_cost(self) -> bool:
        """True while a capped run has no proposal cost to reserve from.

        Until the first proposal has shown what one costs, every proposal
        started is a request the cap cannot account for, so one goes first.
        """
        return (
            self.evo_config.max_api_costs is not None
            and not self.completed_proposal_costs
        )

    def _proposals_covered(self, cost: float) -> Optional[int]:
        """How many proposal reservations fit between a cost and the cap.

        None when nothing limits them: no cap, or no proposal has finished yet
        and there is nothing to reserve.
        """
        budget = self.evo_config.max_api_costs
        reservation = self._proposal_reservation() if budget is not None else 0.0
        if budget is None or reservation <= 0.0:
            return None
        covered = (budget - cost) / reservation * (1 + 1e-9)
        if math.isnan(covered) or covered < 0.0:
            # A cost that is not a number cannot be compared with the cap.
            return 0
        return None if math.isinf(covered) else math.floor(covered)

    def _close_proposal_budget(self) -> bool:
        """Latch the cost limit once no further proposal fits under the cap.

        Charges only grow, and the reservation changes only when a proposal
        finishes. So once nothing is in flight, a cap that cannot cover the next
        proposal never will: the run finishes its evaluations and stops,
        instead of waiting for room that cannot come. A run that has no
        proposal left to start is not held up by a reservation: it ends as it
        would without a cap.
        """
        budget = self.evo_config.max_api_costs
        if budget is None:
            return False
        if self.cost_limit_reached:
            return True

        known_cost = self._known_api_cost()
        if self._api_budget_exhausted():
            reason = (
                f"API cost budget reached: actual=${self.total_api_cost:.4f} + "
                f"in-flight=${known_cost - self.total_api_cost:.4f} = "
                f"${known_cost:.4f} >= ${budget:.2f}."
            )
        elif (
            self._get_remaining_generation_slots() > 0
            # A proposal in flight can still move the reservation.
            and not self.active_proposal_tasks
            and self._proposals_covered(known_cost) == 0
        ):
            reason = (
                f"API cost budget cannot cover another proposal: "
                f"${known_cost:.4f} charged + ${self._proposal_reservation():.4f} "
                f"reserved (the most expensive of the last "
                f"{_PROPOSAL_RESERVATION_WINDOW} proposals) > ${budget:.2f}."
            )
        else:
            return False

        self.cost_limit_reached = True
        logger.info(f"{reason} Stopping evolution...")
        pending_jobs = len(self.running_jobs)
        pending_proposals = len(self.active_proposal_tasks)
        if pending_jobs > 0 or pending_proposals > 0:
            logger.info(
                f"⏳ Waiting for {pending_jobs} running jobs and "
                f"{pending_proposals} active proposals to complete..."
            )
        return True

    async def _restore_proposal_costs(self) -> None:
        """Reserve for a resumed run's proposals what the stored ones cost."""

        def read_stored_costs() -> List[float]:
            import sqlite3

            conn = sqlite3.connect(
                self.db.config.db_path, check_same_thread=False, timeout=60.0
            )
            try:
                return stored_proposal_costs(conn)
            finally:
                conn.close()

        loop = asyncio.get_event_loop()
        stored_costs = await loop.run_in_executor(None, read_stored_costs)
        if stored_costs:
            # Adding the last one through the update computes the average once.
            self.completed_proposal_costs.extend(stored_costs[:-1])
            self._update_avg_proposal_cost(stored_costs[-1])

    def _record_oversubscription_timing_sample(self, metadata: Dict[str, Any]) -> None:
        """Update proposal/evaluation timing EWMAs for adaptive oversubscription."""
        sampling_seconds = metadata.get("sampling_seconds")
        evaluation_seconds = metadata.get("evaluation_seconds")
        if not isinstance(sampling_seconds, (int, float)) or not isinstance(
            evaluation_seconds, (int, float)
        ):
            return
        if sampling_seconds <= 0 or evaluation_seconds <= 0:
            return

        alpha = getattr(self.evo_config, "proposal_target_ewma_alpha", 0.3)
        if self._sampling_seconds_ewma is None:
            self._sampling_seconds_ewma = float(sampling_seconds)
        else:
            self._sampling_seconds_ewma = (
                alpha * float(sampling_seconds)
                + (1 - alpha) * self._sampling_seconds_ewma
            )

        if self._evaluation_seconds_ewma is None:
            self._evaluation_seconds_ewma = float(evaluation_seconds)
        else:
            self._evaluation_seconds_ewma = (
                alpha * float(evaluation_seconds)
                + (1 - alpha) * self._evaluation_seconds_ewma
            )

        self._proposal_timing_samples += 1

    def _compute_proposal_pipeline_target(self) -> int:
        """Compute the bounded proposal target for controlled oversubscription."""
        base_target = self.max_evaluation_jobs
        if not getattr(self.evo_config, "enable_controlled_oversubscription", False):
            return base_target

        buffer_max = max(0, getattr(self.evo_config, "proposal_buffer_max", 0))
        hard_cap = getattr(self.evo_config, "proposal_target_hard_cap", None)
        if hard_cap is not None and hard_cap < base_target:
            if not getattr(
                self, "_warned_invalid_proposal_target_hard_cap", False
            ):
                logger.warning(
                    "Ignoring proposal_target_hard_cap=%s because it is below "
                    "max_evaluation_jobs=%s and would disable oversubscription.",
                    hard_cap,
                    base_target,
                )
                self._warned_invalid_proposal_target_hard_cap = True
            hard_cap = None
        effective_hard_cap = (
            self.max_proposal_jobs
            if hard_cap is None
            else min(hard_cap, self.max_proposal_jobs)
        )

        mode = getattr(self.evo_config, "proposal_target_mode", "adaptive")
        if mode == "fixed":
            raw_target = base_target + buffer_max
        else:
            min_samples = max(
                1, getattr(self.evo_config, "proposal_target_min_samples", 5)
            )
            ratio_cap = max(
                1.0, getattr(self.evo_config, "proposal_target_ratio_cap", 2.0)
            )
            if (
                self._proposal_timing_samples < min_samples
                or self._sampling_seconds_ewma is None
                or self._evaluation_seconds_ewma is None
                or self._evaluation_seconds_ewma <= 0
            ):
                raw_target = base_target + min(1, buffer_max)
            else:
                observed_ratio = min(
                    self._sampling_seconds_ewma / self._evaluation_seconds_ewma,
                    ratio_cap,
                )
                raw_target = math.ceil(base_target * observed_ratio)

        final_target = max(
            base_target,
            min(
                raw_target,
                base_target + buffer_max,
                self.max_proposal_jobs,
                effective_hard_cap,
            ),
        )
        return final_target

    def _log_proposal_target_decision(self, pipeline_target: int) -> None:
        """Log proposal target changes with current timing stats."""
        sampling_ewma = self._sampling_seconds_ewma or 0.0
        evaluation_ewma = self._evaluation_seconds_ewma or 0.0
        log_state = (
            pipeline_target,
            round(sampling_ewma, 3),
            round(evaluation_ewma, 3),
        )
        if self._last_proposal_target_log == log_state:
            return
        self._last_proposal_target_log = log_state
        logger.info(
            "Proposal target=%s (sampling_ewma=%.2fs, evaluation_ewma=%.2fs, "
            "timing_samples=%s, active_proposals=%s, running_jobs=%s)",
            pipeline_target,
            sampling_ewma,
            evaluation_ewma,
            self._proposal_timing_samples,
            len(self.active_proposal_tasks),
            len(self.running_jobs),
        )

    def run(self):
        """Synchronous convenience wrapper for script/CLI usage."""
        try:
            running_loop = asyncio.get_running_loop()
            if running_loop.is_running():
                raise RuntimeError(
                    "Event loop already running. Use `await runner.run_async()` in async contexts."
                )
        except RuntimeError as exc:
            # asyncio.get_running_loop raises RuntimeError when no loop exists.
            if "no running event loop" not in str(exc):
                raise

        # Local import: this method is the only runner region that needs it.
        from shinka.launch.fatal_signals import outlive_stopping_runs

        # A run that SIGTERM or SIGHUP stops ends the process once the loop has
        # closed and the threads it handed work to are done, as after Ctrl-C.
        until_the_loop_has_closed = outlive_stopping_runs()
        try:
            asyncio.run(self.run_async())
        finally:
            until_the_loop_has_closed.finish()

    async def run_async(self):
        """Run evolution while retaining provider clients for this loop user.

        SIGTERM and SIGHUP stop the run as Ctrl-C does, unless the application
        handles them itself. The process then dies of the signal as soon as
        the run has cleaned up: inside this call, before the application's
        own tasks and ``finally`` blocks get to run. An application that has
        more to finish holds the process until then with
        ``shinka.launch.fatal_signals.outlive_stopping_runs()``, as ``run`` does.
        """
        from shinka.llm.client import async_client_cache_scope

        async with async_client_cache_scope():
            await self._run_async()

    async def _run_async(self):
        """Main async evolution loop."""
        # Local import: this method is the only runner region that needs it.
        from shinka.launch.fatal_signals import (
            runs_are_stopping,
            stop_on_fatal_signals,
        )

        activate_model_catalog(self.pricing_snapshot)
        self.start_time = time.time()
        self.last_progress_time = self.start_time  # Initialize progress tracking
        tasks = []  # Initialize tasks list to avoid UnboundLocalError
        loop = asyncio.get_running_loop()
        run_task = asyncio.current_task()

        def stop_the_run(received) -> None:
            logger.warning(
                f"🛑 Received {received.name}: stopping the run as Ctrl-C would. "
                "A SIGTERM a second or more from now ends it at once."
            )
            # A run that is already cleaning up finishes that.
            if run_task is not None and not getattr(self, "_closing_run", False):
                run_task.cancel()

        # SIGTERM and SIGHUP cancel this task, like Ctrl-C in `asyncio.run`.
        signal_stop = stop_on_fatal_signals(
            lambda received: loop.call_soon_threadsafe(stop_the_run, received)
        )

        try:
            # Setup initial program (results_dir now set)
            await self._setup_async()

            # Ensure database is ready for sampling before starting proposal
            await self._verify_database_ready()

            # Start concurrent tasks
            tasks = [
                asyncio.create_task(self._job_monitor_task(), name="job_monitor"),
                asyncio.create_task(
                    self._proposal_coordinator_task(), name="proposal_coordinator"
                ),
            ]

            # Add meta summarizer task if enabled
            if self.meta_summarizer:
                tasks.append(
                    asyncio.create_task(
                        self._meta_summarizer_task(), name="meta_summarizer"
                    )
                )

            # Wait for the finalization signal instead of gathering all tasks
            await self.finalization_complete.wait()
            if billing_error := getattr(self, "_billing_error", None):
                raise billing_error

            await self._wait_for_completed_job_batches()

            if self._has_background_side_effect_work():
                if self.verbose:
                    logger.info(
                        "Draining %s queued background side effect(s) before finalization...",
                        self._get_background_side_effect_work_count(),
                    )
                await self._wait_for_background_side_effects()
            await self._shutdown_background_side_effect_worker()
            if self._prompt_percentile_recompute_task is not None:
                await asyncio.gather(
                    self._prompt_percentile_recompute_task,
                    return_exceptions=True,
                )

            # A settled resume has no evaluation side effects to publish the best.
            try:
                await self._update_best_solution_async()
            except Exception:
                logger.warning("Could not publish the final best solution", exc_info=True)

            # Perform final operations before cleanup
            if self.verbose:
                logger.info(
                    "🔄 Performing final embedding recomputation and meta summary..."
                )

            # Force final embedding recomputation before shutdown
            if self.embedding_client:
                try:
                    if self.verbose:
                        logger.info("Starting final PCA/embedding recomputation...")
                        logger.info("⚠️  This may take a while for large datasets...")

                    # Add timeout to prevent infinite blocking - reduced timeout for safety
                    try:
                        await asyncio.wait_for(
                            self.async_db.force_recompute_embeddings_async(),
                            timeout=120.0,  # 2 minute timeout (reduced from 5 minutes)
                        )
                        if self.verbose:
                            logger.info(
                                "Final PCA/embedding recomputation completed successfully"
                            )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "⚠️  Final embedding recomputation timed out after 2 minutes"
                        )
                        logger.warning(
                            "   This is often due to large dataset PCA/clustering computation"
                        )
                        logger.warning(
                            "   Evolution results are still valid, embeddings just not updated"
                        )
                        logger.warning(
                            "   Proceeding to finalization to avoid hanging..."
                        )

                except Exception as e:
                    logger.error(f"Error in final embedding recomputation: {e}")
                    logger.error(
                        "   Evolution results are still valid, embeddings just not updated"
                    )

            # Perform final meta summary for any remaining unprocessed programs
            if self.meta_summarizer:
                try:
                    if self.verbose:
                        logger.info("Starting final meta summary generation...")

                    # Add timeout to meta summary operations
                    try:
                        best_program = await asyncio.wait_for(
                            self.async_db.get_best_program_async(),
                            timeout=30.0,  # 30 second timeout for getting best program
                        )
                        if best_program:
                            # Run async meta summary with timeout
                            success, final_meta_cost = await asyncio.wait_for(
                                self._perform_final_meta_summary(best_program),
                                timeout=600.0,  # 10 minute timeout for final meta summary
                            )
                            if self.verbose and success:
                                if final_meta_cost > 0:
                                    logger.info(
                                        f"Final meta summary completed successfully "
                                        f"(cost: ${final_meta_cost:.4f})"
                                    )
                                else:
                                    logger.info(
                                        "Final meta summary completed successfully"
                                    )
                        else:
                            logger.warning(
                                "No best program found for final meta summary"
                            )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "⚠️  Final meta summary timed out, proceeding to cleanup..."
                        )

                except Exception as e:
                    logger.error(f"❌ Error in final meta summary: {e}")

            # Small delay to ensure all final operations are fully complete
            await asyncio.sleep(0.5)

            # Save final bandit state
            self._save_bandit_state()

            if self.verbose:
                logger.info(
                    "🏁 All final operations completed, proceeding to cleanup..."
                )

        except Exception as e:
            logger.error(f"Error in async evolution run: {e}")
            raise
        finally:
            try:
                # Stop producers before waiting on any shielded provider calls.
                self._closing_run = True
                self.should_stop.set()
                for task in (*tasks, *self.active_proposal_tasks.values()):
                    task.cancel()
                # Nobody collects the local evaluators any more. They die now
                # and not at the end of the cleanup, which still reaps them:
                # whoever sent SIGTERM may send SIGKILL before the cleanup
                # gets there.
                for job in list(getattr(self, "running_jobs", ())):
                    kill_at_once = getattr(job.job_id, "kill_without_reaping", None)
                    if kill_at_once is None:  # Slurm jobs are ids.
                        continue
                    try:
                        kill_at_once()
                    except Exception as exc:
                        # The cleanup below cancels it, and says so if it cannot.
                        logger.warning(f"Could not kill evaluator {job.job_id}: {exc}")
                await finish_cost_recording(self._drain_and_cleanup_async(tasks))
            finally:
                # A run that a signal stopped ends the process with the
                # signal's status: here, or in `run` once the loop has closed.
                if runs_are_stopping():
                    self._fold_write_ahead_logs()
                signal_stop.finish()

        if billing_error := getattr(self, "_billing_error", None):
            raise billing_error

        # Print final summary
        await self._print_final_summary()

    def _fold_write_ahead_logs(self) -> None:
        """Write what the databases hold in their `-wal` files into the files.

        A connection that closes does this, which is how Ctrl-C leaves the
        databases. A process that dies of a signal closes none: its latest
        programs would stay in `programs.sqlite-wal`, and a copy of
        `programs.sqlite` alone would lack them.
        """
        import sqlite3

        for database in (getattr(self, "db", None), getattr(self, "prompt_db", None)):
            path = getattr(getattr(database, "config", None), "db_path", None)
            if not path or not Path(path).is_file():
                continue  # No database yet, or one in memory.
            try:
                # A connection of its own: this may not be the thread that
                # opened the run's. It waits this long for a lock, no longer.
                connection = sqlite3.connect(
                    str(path), timeout=_WAL_FOLD_LOCK_SECONDS
                )
                try:
                    blocked = connection.execute(
                        "PRAGMA wal_checkpoint(TRUNCATE)"
                    ).fetchone()[0]
                finally:
                    connection.close()
                reason = "another connection is using the database"
            except sqlite3.Error as exc:
                blocked, reason = True, str(exc)
            if blocked:
                logger.warning(
                    f"Could not write all of {path}-wal into the database "
                    f"({reason}): keep the two files together"
                )

    async def _drain_and_cleanup_async(self, tasks: list[asyncio.Task]) -> None:
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._cancel_completed_job_batches()
        await self._cancel_background_side_effect_worker()
        await self._cleanup_async()

    async def _setup_async(self):
        """Setup initial program (results directory already created)."""
        # Local import: this method is the only runner region that needs it.
        from shinka.database.run_db_path import resolve_run_db_path

        # <results_dir>/<file name of db_path>, programs.sqlite by default. A
        # directory that already holds programs under another name keeps them.
        db_path = resolve_run_db_path(self.results_dir, self.db_config.db_path)

        # Update database config with results directory path
        self.db_config.db_path = str(db_path)

        # Reinitialize database with updated path
        self.db = ProgramDatabase(
            self.db_config, embedding_model=self.evo_config.embedding_model
        )
        if hasattr(self.db, "set_display_console"):
            self.db.set_display_console(self.console)
        self.async_db = AsyncProgramDatabase(
            self.db,
            max_workers=self.max_db_workers,
            enable_deadlock_debugging=self.enable_deadlock_debugging,
        )
        await self._flush_unwritten_charges()

        # Keep the meta state on disk so that a resumed run can pick it up.
        meta_summarizer = getattr(self, "meta_summarizer", None)
        if meta_summarizer:
            meta_summarizer.persist_state_in(str(self.results_dir))

        # Initialize prompt evolution database if enabled
        if self.evo_config.evolve_prompts:
            await self._setup_prompt_evolution()

        if self.wandb_logger.enabled:
            await self._run_wandb_operation(
                self.wandb_logger.start,
                evo_config=self.evo_config,
                db_config=self.db_config,
                job_config=self.job_config,
                results_dir=Path(self.results_dir),
            )

        self._confirmed_program_rowid, generation_origins = (
            await self.async_db.get_generation_updates_async(0)
        )
        if 0 in generation_origins:
            self.db.repair_legacy_failed_seeds()
        persisted_generations = {
            gen for gen, original in generation_origins.items() if original
        }
        terminal_failures = self._recover_terminal_proposal_failures(
            persisted_generations
        )
        self._restore_resume_progress(persisted_generations, terminal_failures)
        # Count recovered failure charges before initialization or scheduling.
        self.total_api_cost = await self._get_total_api_costs()
        logger.info(f"Loaded existing API costs: ${self.total_api_cost:.4f}")
        await self._restore_proposal_costs()
        configured_seed = self.evo_config.init_program_path
        seed_path = (
            Path(configured_seed)
            if configured_seed and 0 not in persisted_generations
            else None
        )
        await asyncio.to_thread(
            self._archive_interrupted_generations,
            persisted_generations.union(terminal_failures),
            seed_path,
        )

        if persisted_generations:
            logger.info("=" * 80)
            logger.info("RESUMING PREVIOUS ASYNC EVOLUTION RUN")
            logger.info("=" * 80)
            logger.info("Found %d persisted generations", len(persisted_generations))
            logger.info("=" * 80)
            seed = (
                await self._resume_seed_maintenance()
                if 0 in persisted_generations
                else None
            )
            if self.llm_selection is not None and seed:
                # The bandit state is only saved every few generations. Set the
                # baseline from the seed first so that a run interrupted before
                # the first save does not resume with a baseline of zero.
                score = seed.combined_score if seed.correct else None
                self.llm_selection.set_baseline_score(
                    score if score is not None and math.isfinite(score) else 0.0
                )
            self._load_bandit_state()
            if meta_summarizer:
                meta_summarizer.restore_persisted_state()

        if any(generation > 0 for generation in persisted_generations):
            self.db.recover_pending_child_maintenance()

        if 0 not in persisted_generations:
            initial_program_path = self._find_saved_seed(seed_path)
            if initial_program_path is not None:
                # Copy existing initial program
                if self.verbose:
                    logger.info("Copying initial program from %s", initial_program_path)
                initial_code = await self._read_file_async(str(initial_program_path))
                if initial_code:
                    await self._setup_initial_program(initial_code)
            else:
                # Generate initial program with LLM
                if self.verbose:
                    logger.info(
                        "`init_program_path` not provided, "
                        "generating initial program with LLM..."
                    )
                await self._generate_initial_program()
            self.completed_generations = (
                await self._count_completed_generations_from_db()
            )

        self._log_wandb_population_progress()

    async def _resume_seed_maintenance(self) -> Optional[Program]:
        originals = [
            program
            for program in self.db.get_programs_by_generation(0)
            if not is_island_copy(program)
        ]
        for program in originals:
            if self.db.island_manager.needs_island_copies(program):
                await self.async_db.run_program_maintenance_async(program)
        return originals[0] if originals else None

    async def _setup_prompt_evolution(self):
        """Setup prompt evolution database and components."""
        # Create prompt database path
        prompt_db_path = Path(f"{self.results_dir}/prompts.sqlite")

        # Create prompt database config
        prompt_config = SystemPromptConfig(
            db_path=str(prompt_db_path),
            archive_size=self.evo_config.prompt_archive_size,
            ucb_exploration_constant=self.evo_config.prompt_ucb_exploration_constant,
            epsilon=self.evo_config.prompt_epsilon,
        )

        # Initialize prompt database
        self.prompt_db = SystemPromptDatabase(prompt_config)

        # Check if we're resuming from existing prompt database
        prompt_count = self.prompt_db._count_prompts_in_db()
        if prompt_count > 0:
            logger.info(
                f"Resuming prompt evolution from generation "
                f"{self.prompt_db.last_generation}"
            )
            logger.info(f"Found {prompt_count} prompts in database")
        else:
            # Add initial prompt to database
            initial_prompt_text = (
                self.evo_config.task_sys_msg or "You are an expert software engineer."
            )
            initial_prompt = create_system_prompt(
                prompt_text=initial_prompt_text,
                generation=0,
                patch_type="init",
                metadata={"source": "initial_config"},
                name="initial_system_prompt",
                description="Initial system prompt provided by the user.",
            )
            self.prompt_db.add(initial_prompt, verbose=self.verbose)
            logger.info(f"Added initial prompt {initial_prompt.id[:8]}... to database")

        # Initialize prompt sampler
        self.prompt_sampler_evo = SystemPromptSampler(
            prompt_db=self.prompt_db,
            exploration_constant=self.evo_config.prompt_ucb_exploration_constant,
            epsilon=self.evo_config.prompt_epsilon,
        )

        # Initialize prompt evolver
        self.prompt_evolver = AsyncSystemPromptEvolver(
            llm_client=self.prompt_llm,
            patch_types=self.evo_config.prompt_patch_types,
            patch_type_probs=self.evo_config.prompt_patch_type_probs,
        )

        logger.info(
            f"Prompt evolution initialized with archive size "
            f"{self.evo_config.prompt_archive_size}"
        )

    def _get_current_system_prompt(self) -> Tuple[Optional[str], Optional[str]]:
        """
        Get the current system prompt text and ID.

        Returns:
            Tuple of (prompt_text, prompt_id)
            prompt_text may be None if no task_sys_msg is configured
        """
        if not self.evo_config.evolve_prompts or not self.prompt_sampler_evo:
            # Return fixed prompt from config
            return self.evo_config.task_sys_msg, None

        # Sample a prompt from the archive
        sampled_prompt = self.prompt_sampler_evo.sample()
        if sampled_prompt:
            logger.debug(
                f"Using prompt {sampled_prompt.id[:8]}... "
                f"(fitness={sampled_prompt.fitness:.4f})"
            )
            return sampled_prompt.prompt_text, sampled_prompt.id

        # Fallback to config prompt if no prompts in archive
        logger.warning("No prompts in archive, using config prompt")
        return self.evo_config.task_sys_msg, None

    async def _update_prompt_fitness(
        self,
        prompt_id: Optional[str],
        program_id: Optional[str],
        program_score: float,
        improvement: float,
        correct: bool = True,
    ):
        """
        Update the fitness of a prompt based on program performance.

        Uses percentile-based fitness which is scale-invariant and automatically
        adjusts for performance saturation. A prompt's fitness is the mean
        percentile rank over all its trials, where a failed trial counts as 0.

        Args:
            prompt_id: ID of the prompt used to generate the program
            program_id: ID of the generated program, or None for a trial that
                gave no program
            program_score: The absolute score of the program (combined_score)
            improvement: Score improvement (child_score - parent_score), kept for logging
            correct: Whether the program was correct. An incorrect program
                     adds no percentile and lowers the fitness.
        """
        if not prompt_id or not self.prompt_db:
            return

        try:
            # Compute the percentile rank of this program's score
            # Only compute percentile for correct programs to avoid noise
            if correct:
                percentile = await self.async_db.compute_percentile_async(
                    program_score, correct_only=True
                )
            else:
                percentile = 0.0  # Incorrect programs get 0 percentile

            self.prompt_db.update_fitness(
                prompt_id=prompt_id,
                percentile=percentile,
                program_id=program_id,
                correct=correct,
                improvement=improvement,  # Keep for backward compat/logging
                program_score=program_score,  # Store for percentile recomputation
            )
            logger.debug(
                f"Updated prompt {prompt_id[:8]}... fitness with "
                f"percentile={percentile:.4f} (score={program_score:.4f}, "
                f"improvement={improvement:.4f}, correct={correct})"
            )

            # Periodically recompute all prompt percentiles to avoid stale fitness values
            # As population grows, old percentiles become outdated
            if correct:
                self.prompt_percentile_recompute_counter += 1
            recompute_interval = self.evo_config.prompt_percentile_recompute_interval
            if (
                correct
                and recompute_interval > 0
                and self.prompt_percentile_recompute_counter >= recompute_interval
            ):
                self.prompt_percentile_recompute_counter = 0
                self._schedule_prompt_percentile_recompute(recompute_interval)

        except Exception as e:
            logger.error(f"Failed to update prompt fitness: {e}")

    async def _record_failed_prompt_trial(self, meta_patch_data: Dict[str, Any]) -> None:
        """Count a patch request that gave no program as a failed trial of its prompt.

        Only a request with an answer the patch step turned down counts (see
        "answer_rejected" in _run_patch_async). A request nothing answered (an
        outage, a rate limit, an unreachable endpoint) or one that failed for
        a reason outside the answer says nothing about the prompt and leaves
        it alone.

        The prompt side-effect lock is not taken: it is held across the LLM
        call of a prompt evolution, and this update does not await between
        reading and writing the prompt's row.
        """
        prompt_id = meta_patch_data.get("system_prompt_id")
        if not prompt_id or not self.evo_config.evolve_prompts:
            return
        if not meta_patch_data.get("answer_rejected"):
            return
        await self._update_prompt_fitness(
            prompt_id,
            None,
            program_score=0.0,
            improvement=0.0,
            correct=False,
        )

    def _schedule_prompt_percentile_recompute(self, recompute_interval: int) -> None:
        """Debounce global prompt percentile recomputation onto a background task."""
        if not self.prompt_db:
            return

        task = self._prompt_percentile_recompute_task
        if task is not None and not task.done():
            self._prompt_percentile_recompute_pending = True
            return

        self._prompt_percentile_recompute_pending = False
        self._prompt_percentile_recompute_task = asyncio.create_task(
            self._recompute_prompt_percentiles_async(recompute_interval),
            name="prompt_percentile_recompute",
        )

    async def _recompute_prompt_percentiles_async(self, recompute_interval: int) -> None:
        """Refresh prompt fitness percentiles without blocking side-effect workers."""
        try:
            loop = asyncio.get_event_loop()
            if hasattr(self.db, "config"):

                def load_program_scores_thread_safe() -> Tuple[List[float], Dict[str, float]]:
                    thread_db = None
                    try:
                        thread_db = ProgramDatabase(self.db.config, read_only=True)
                        all_programs = thread_db.get_all_programs()
                        all_correct_scores = [
                            p.combined_score
                            for p in all_programs
                            if p.correct and p.combined_score is not None
                        ]
                        program_id_to_score = {
                            p.id: p.combined_score
                            for p in all_programs
                            if p.correct and p.combined_score is not None
                        }
                        return all_correct_scores, program_id_to_score
                    finally:
                        if thread_db is not None:
                            thread_db.close()

                all_correct_scores, program_id_to_score = await loop.run_in_executor(
                    None, load_program_scores_thread_safe
                )
            else:
                all_programs = self.db.get_all_programs()
                all_correct_scores = [
                    p.combined_score
                    for p in all_programs
                    if p.correct and p.combined_score is not None
                ]
                program_id_to_score = {
                    p.id: p.combined_score
                    for p in all_programs
                    if p.correct and p.combined_score is not None
                }
            self.prompt_db.recompute_all_percentiles(
                all_correct_scores, program_id_to_score
            )
            logger.info(
                "Recomputed prompt fitness percentiles "
                "(every %s programs, using %s correct program scores)",
                recompute_interval,
                len(all_correct_scores),
            )
        except Exception as recompute_err:
            logger.warning(
                "Failed to recompute prompt percentiles: %s", recompute_err
            )
        finally:
            rerun_requested = self._prompt_percentile_recompute_pending
            self._prompt_percentile_recompute_pending = False
            self._prompt_percentile_recompute_task = None
            if rerun_requested:
                self._schedule_prompt_percentile_recompute(recompute_interval)

    async def _maybe_evolve_prompt(self):
        """
        Check if we should evolve a new prompt and do so if needed.

        This is triggered based on prompt_evolution_interval.
        """
        if not self.evo_config.evolve_prompts:
            return

        interval = self.evo_config.prompt_evolution_interval
        if interval is None:
            return

        self.prompt_evolution_counter += 1

        if self.prompt_evolution_counter < interval:
            return

        # Reset counter
        self.prompt_evolution_counter = 0

        logger.info("Triggering prompt evolution...")

        current_program_generation = self.completed_generations
        scope, token = self._begin_api_cost_scope()
        try:
            # Get parent prompt
            parent_prompt = self.prompt_sampler_evo.sample()
            if not parent_prompt:
                logger.warning("No parent prompt available for evolution")
                return

            # Get top-k programs for context
            top_k = self.evo_config.prompt_evo_top_k_programs
            top_programs = await self.async_db.get_top_programs_async(top_k)

            logger.info(
                f"Got {len(top_programs)} top programs for prompt evolution context"
            )

            # Get next prompt generation (chronological counter)
            next_prompt_generation = self.prompt_db.last_generation + 1
            current_program_generation = self.completed_generations

            # Get global scratchpad from meta-summarizer if available
            global_scratchpad = None
            if self.meta_summarizer:
                _, _, global_scratchpad = self.meta_summarizer.get_current()
                if global_scratchpad:
                    logger.debug("Including global scratchpad in prompt evolution")

            # Evolve new prompt
            new_prompt, patch_type, cost = await self.prompt_evolver.evolve(
                parent_prompt=parent_prompt,
                next_generation=next_prompt_generation,
                program_generation=current_program_generation,
                top_programs=top_programs,
                language=self.evo_config.language,
                include_text_feedback=self.evo_config.use_text_feedback,
                global_scratchpad=global_scratchpad,
            )

            self.prompt_api_cost += cost
            self._post_api_cost(cost)

            if new_prompt:
                try:
                    self.prompt_db.add(new_prompt, verbose=self.verbose)
                except Exception:
                    async def read_missing_cost() -> float:
                        return cost if self.prompt_db.get(new_prompt.id) is None else 0.0

                    await self._reconcile_cost(
                        "prompt_evolution", new_prompt.id, current_program_generation,
                        read_missing_cost,
                    )
                    raise
                logger.info(
                    f"Evolved new prompt {new_prompt.id[:8]}... "
                    f"(prompt_gen={new_prompt.generation}, prog_gen={current_program_generation}, "
                    f"patch={patch_type}, cost=${cost:.4f})"
                )
            else:
                await self._record_unattached_cost(
                    cost, "prompt_evolution", current_program_generation
                )
                logger.warning(f"Prompt evolution failed (patch_type={patch_type})")

        except asyncio.CancelledError as exc:
            cost = max(scope.pending, getattr(exc, "cost", 0.0))
            self.prompt_api_cost += cost
            self._post_api_cost(cost)
            await self._record_unattached_cost(
                cost, "prompt_evolution", current_program_generation
            )
            raise
        except Exception as e:
            logger.error(f"Error during prompt evolution: {e}")
        finally:
            await self._finish_api_cost_scope(
                scope, token, "prompt_evolution", current_program_generation
            )

    async def _setup_initial_program(self, code: str):
        """Setup initial program in database."""
        scope, token = self._begin_api_cost_scope()
        cost_before_setup = self.total_api_cost
        try:
            await self._setup_initial_program_with_metadata(
                code, "initial_program", "Initial program setup", 0.0
            )
        except (Exception, asyncio.CancelledError):
            if scope.pending:
                await self._settle_initial_costs(scope, cost_before_setup, scope.pending)
            raise
        finally:
            await self._finish_api_cost_scope(scope, token, "initialization", 0)

    async def _setup_initial_program_with_metadata(
        self,
        code: str,
        patch_name: Optional[str],
        patch_description: Optional[str],
        api_cost: float,
        llm_metadata: Optional[Dict[str, Any]] = None,
        *,
        prepaid_cost: float = 0.0,
    ):
        """Setup initial program in database with metadata."""
        pipeline_started_at = time.time()
        scope = cost_scope.get()
        cost_before_evaluation = scope.pending if scope is not None else 0.0
        # Create generation 0 directory structure first
        gen_dir = f"{self.results_dir}/{FOLDER_PREFIX}_0"
        results_dir = f"{gen_dir}/results"

        # Create directories synchronously to avoid race conditions
        Path(gen_dir).mkdir(parents=True, exist_ok=True)

        # Write the initial program file
        exec_fname = f"{gen_dir}/main.{self.lang_ext}"
        await write_file_async(exec_fname, code)

        evaluation_started_at = time.time()
        seed_attempt = SeedResultAttempt(results_dir)
        try:
            if self.verbose:
                logger.info(f"Starting initial program evaluation: {exec_fname}")

            # Run the evaluation synchronously for generation 0
            results, rtime = await seed_attempt.run(self.scheduler.run, exec_fname)

            if self.verbose:
                logger.info(f"Initial program evaluation completed in {rtime:.2f}s")

            evaluation = validate_evaluation_results(results, subject="seed")
        except Exception as exc:
            evaluation = failed_evaluation(
                f"Initial program evaluation failed ({type(exc).__name__}): {exc}"
            )
            results = load_result_logs(str(seed_attempt.path))

        stderr_log = results.get("stderr_log", "")
        if evaluation.diagnostic is not None:
            logger.warning("%s", evaluation.diagnostic)
            stderr_log = "\n".join(
                filter(None, (stderr_log.rstrip(), evaluation.diagnostic))
            )

        evaluation_finished_at = time.time()
        postprocess_started_at = evaluation_finished_at

        try:
            code_embedding, e_cost = await self._get_code_embedding_async(exec_fname)
        except Exception as exc:
            logger.warning("Initial program embedding failed: %s", exc)
            code_embedding, e_cost = None, 0.0
        if self.verbose and code_embedding:
            logger.info(f"Initial program embedding computed (cost: ${e_cost:.4f})")

        base_metadata = {
            "embed_cost": e_cost,
            "novelty_cost": 0.0,
            "stdout_log": truncate_log_tail(
                results.get("stdout_log", ""), self.db_config.max_stdout_log_chars
            ),
            "stderr_log": stderr_log,
            "timeline_lane_mode": "pool_slots",
            "sampling_worker_capacity": self.max_proposal_jobs,
            "evaluation_worker_capacity": self.max_evaluation_jobs,
            "postprocess_worker_capacity": self.max_db_workers,
        }
        base_metadata.update(
            llm_metadata
            or {
                "api_costs": api_cost,
                "patch_type": "init",
                "patch_name": patch_name or "initial_program",
                "patch_description": patch_description or "Initial program setup",
            }
        )
        if evaluation.failed:
            base_metadata["evaluation_failed"] = True

        base_metadata = with_pipeline_timing(
            base_metadata,
            pipeline_started_at=pipeline_started_at,
            sampling_started_at=pipeline_started_at,
            sampling_finished_at=pipeline_started_at,
            evaluation_started_at=evaluation_started_at,
            evaluation_finished_at=evaluation_finished_at,
            postprocess_started_at=postprocess_started_at,
            postprocess_finished_at=postprocess_started_at,
        )

        initial_program = Program(
            id=str(uuid.uuid4()),
            code=code,
            language=self._program_language(),
            generation=0,
            correct=evaluation.correct,
            combined_score=evaluation.combined_score,
            public_metrics=evaluation.public_metrics,
            private_metrics=evaluation.private_metrics,
            text_feedback=evaluation.text_feedback,
            timestamp=datetime.now().timestamp(),
            embedding=code_embedding,
            metadata=base_metadata,
        )

        if self.verbose:
            logger.info(
                f"Initial program evaluated - correct: {initial_program.correct}, "
                f"combined_score: {initial_program.combined_score}"
            )

        # Add to database
        if scope is not None:
            # Fallback evaluation can replace the embedding result after its
            # first request was billed. Store every observed embedding charge.
            initial_program.metadata["embed_cost"] = max(
                initial_program.metadata.get("embed_cost") or 0.0,
                scope.pending - cost_before_evaluation,
            )
        initial_api_cost = (initial_program.metadata or {}).get("api_costs", 0.0)
        initial_embed_cost = (initial_program.metadata or {}).get("embed_cost", 0.0)
        initial_novelty_cost = (initial_program.metadata or {}).get("novelty_cost", 0.0)
        new_cost = initial_embed_cost + initial_novelty_cost
        if prepaid_cost:
            initial_program.metadata["embed_cost"] = initial_embed_cost + (prepaid_cost - initial_api_cost)
        else:
            new_cost += initial_api_cost
        await finish_cost_recording(
            self.async_db.add_program_async(initial_program, verbose=self.verbose)
        )
        self._post_api_cost(new_cost)

        # Add the initial program to meta memory tracking
        if self.meta_summarizer:
            self.meta_summarizer.add_evaluated_program(initial_program)

            # Check if we should update meta memory after adding this program
            if self.meta_summarizer.should_update_meta(
                self.evo_config.meta_rec_interval
            ):
                logger.info(
                    f"Updating meta memory after processing "
                    f"{len(self.meta_summarizer.evaluated_since_last_meta)} programs..."
                )
                best_program = await self.async_db.get_best_program_async()
                # Use async meta summarizer for non-blocking meta analysis
                updated_recs, _ = await self._update_meta_memory(
                    initial_program, best_program
                )
                if updated_recs:
                    await self.meta_summarizer.write_meta_output_async(
                        str(self.results_dir)
                    )

        # Set baseline score for LLM selection
        if self.llm_selection is not None:
            self.llm_selection.set_baseline_score(
                initial_program.combined_score if initial_program.correct else 0.0,
            )

        # Mark generation 0 as completed
        self.completed_generations = 1

        # Record progress after initial setup
        self._record_progress()

        postprocess_finished_at = time.time()
        initial_program.metadata = with_pipeline_timing(
            initial_program.metadata,
            pipeline_started_at=pipeline_started_at,
            sampling_started_at=pipeline_started_at,
            sampling_finished_at=pipeline_started_at,
            evaluation_started_at=evaluation_started_at,
            evaluation_finished_at=evaluation_finished_at,
            postprocess_started_at=postprocess_started_at,
            postprocess_finished_at=postprocess_finished_at,
        )
        await self._persist_program_metadata_async(initial_program)
        self._log_program_to_wandb(initial_program)

        if self.verbose:
            logger.info(f"Setup initial program: {initial_program.id}")
            logger.info("Generation 0 completed during setup")

    async def _verify_database_ready(self):
        """Verify that the database is ready for sampling with programs."""
        if self.verbose:
            logger.info("Verifying database is ready for sampling...")

        try:
            # Use a simple count check instead of sample_async() to avoid
            # printing the sampling summary table during verification
            program_count = await self.async_db.get_total_program_count_async()

            if program_count > 0:
                if self.verbose:
                    logger.info(
                        f"Database ready - {program_count} program(s) available for sampling"
                    )
            else:
                raise RuntimeError("Database sampling failed - no programs found")

        except Exception as e:
            logger.error(f"Database not ready for sampling: {e}")
            raise RuntimeError(f"Database initialization failed: {e}")

        if self.verbose:
            logger.info(
                "Database verification completed - ready for proposal generation"
            )

    async def _generate_initial_program(self):
        """Resume a billed seed or generate an initial program using the LLM."""
        db = getattr(self, "db", None)
        seed = load_generated_seed_handoff(db.conn) if db is not None else None
        prepaid_cost = seed.cost if seed is not None else 0.0
        total_costs = 0.0

        cost_before_setup = self.total_api_cost
        scope, token = self._begin_api_cost_scope()
        try:
            if seed is not None:
                await self._setup_initial_program_with_metadata(
                    seed.code, seed.metadata.get("patch_name"),
                    seed.metadata.get("patch_description"), seed.metadata["api_costs"],
                    seed.metadata, prepaid_cost=prepaid_cost,
                )
                return

            budget = getattr(self.evo_config, "max_api_costs", None)
            if self._api_budget_exhausted() and all(
                may_charge(model) for model in self.evo_config.llm_models
            ):
                raise APIBudgetExceeded()

            model_sample_probs = None
            model_posterior = None
            if self.llm_selection is not None:
                model_sample_probs, model_posterior = self.llm_selection.select_llm()

            llm_kwargs = self.llm.get_kwargs(model_sample_probs=model_sample_probs)
            paid = budget is not None and may_charge(llm_kwargs.get("model_name") or "")
            if paid and self._api_budget_exhausted():
                raise APIBudgetExceeded()

            sys_msg, user_msg = self.prompt_sampler.initial_program_prompt()
            for attempt in range(self.evo_config.max_patch_attempts):
                if paid and budget is not None and (
                    self._api_budget_exhausted()
                    or cost_before_setup + total_costs >= budget
                ):
                    break
                response = await self.llm.query(
                    msg=user_msg,
                    system_msg=sys_msg,
                    llm_kwargs=llm_kwargs,
                    model_sample_probs=model_sample_probs,
                    model_posterior=model_posterior,
                )
                # A reply without content can still be billed.
                if response is not None:
                    total_costs += response.cost or 0.0

                if response is None or response.content is None:
                    output_limit_error = _output_limit_error(response)
                    error_msg = output_limit_error or "LLM response content was None."
                    if self.verbose:
                        logger.info(
                            f"  INITIAL PROGRAM ATTEMPT {attempt + 1}/"
                            f"{self.evo_config.max_patch_attempts} "
                            f"FAILURE. Error: {error_msg}"
                        )
                    # Save failed attempt
                    await self._save_patch_attempt_async(
                        generation=0,
                        novelty_attempt=1,
                        resample_attempt=1,
                        patch_attempt=attempt + 1,
                        response=response,
                        error_msg=error_msg,
                        patch_text=None,
                        num_applied=0,
                        patch_name=None,
                        patch_description=None,
                        success=False,
                    )
                    if output_limit_error:
                        break
                    if attempt < self.evo_config.max_patch_attempts - 1:
                        user_msg = (
                            "The previous response was empty. Please try again "
                            "and provide the full code."
                        )
                        continue
                    else:
                        break

                # Extract code using language-specific markers
                initial_code = extract_between(
                    response.content,
                    f"```{self.evo_config.language}",
                    "```",
                    False,
                )

                if initial_code:
                    # Extract patch name and description
                    patch_name = extract_between(
                        response.content, "<NAME>", "</NAME>", False
                    )
                    patch_description = extract_between(
                        response.content, "<DESCRIPTION>", "</DESCRIPTION>", False
                    )

                    # Add EVOLVE-BLOCK markers
                    comment_char = get_evolve_comment_prefix(self.evo_config.language)

                    initial_code = (
                        f"{comment_char} EVOLVE-BLOCK-START\n"
                        f"{initial_code}\n"
                        f"{comment_char} EVOLVE-BLOCK-END\n"
                    )

                    if self.verbose:
                        logger.info(
                            f"  INITIAL PROGRAM ATTEMPT {attempt + 1}/"
                            f"{self.evo_config.max_patch_attempts} "
                            "SUCCESS."
                        )

                    # Include LLM metadata for storage (structured like meta_edit_data)
                    llm_metadata = {
                        "patch_type": "init",
                        "api_costs": total_costs,
                        "num_applied": 1,  # Initial program counts as 1 application
                        "patch_name": patch_name,
                        "patch_description": patch_description,
                        "error_attempt": None,  # No error on success
                        "novelty_attempt": 1,
                        "resample_attempt": 1,
                        "patch_attempt": attempt + 1,
                        **llm_kwargs,
                        "llm_result": response.to_dict() if response else None,
                        "diff_summary": {},  # No diff for initial program
                    }

                    # Keep the paid seed recoverable even if diagnostic writes fail.
                    if total_costs > 0.0:
                        charge_id = str(uuid.uuid4())
                        llm_metadata["api_charge_id"] = charge_id
                        seed = GeneratedSeedHandoff(
                            charge_id, initial_code, llm_metadata, total_costs
                        )
                        await self._record_evaluation_charge(
                            0, charge_id, total_costs, seed=seed
                        )

                    await self._save_patch_attempt_async(
                        generation=0,
                        novelty_attempt=1,
                        resample_attempt=1,
                        patch_attempt=attempt + 1,
                        response=response,
                        error_msg=None,
                        patch_text=initial_code,
                        num_applied=1,
                        patch_name=patch_name,
                        patch_description=patch_description,
                        success=True,
                    )

                    await self._setup_initial_program_with_metadata(
                        initial_code,
                        patch_name,
                        patch_description,
                        total_costs,
                        llm_metadata,
                    )
                    return
                else:  # code extraction failed
                    error_msg = "Could not extract code from response."
                    if self.verbose:
                        logger.info(
                            f"  INITIAL PROGRAM ATTEMPT {attempt + 1}/"
                            f"{self.evo_config.max_patch_attempts} "
                            f"FAILURE. Error: {error_msg}"
                        )
                    # Save failed attempt
                    await self._save_patch_attempt_async(
                        generation=0,
                        novelty_attempt=1,
                        resample_attempt=1,
                        patch_attempt=attempt + 1,
                        response=response,
                        error_msg=error_msg,
                        patch_text=None,
                        num_applied=0,
                        patch_name=None,
                        patch_description=None,
                        success=False,
                    )
                    if attempt < self.evo_config.max_patch_attempts - 1:
                        user_msg = (
                            "Could not extract code from your last response. "
                            "Please make sure to enclose the code in "
                            f"```{self.evo_config.language}...``` tags."
                        )
                    else:  # last attempt
                        break

            raise RuntimeError(
                "LLM failed to generate a valid initial program after "
                f"{self.evo_config.max_patch_attempts} attempts."
            )
        except (Exception, asyncio.CancelledError) as exc:
            total_costs += getattr(exc, "cost", 0.0)
            await self._settle_initial_costs(
                scope, cost_before_setup, max(scope.pending, total_costs),
                seed=seed, prepaid_cost=prepaid_cost,
            )
            raise
        finally:
            await self._finish_api_cost_scope(scope, token, "initialization", 0)

    async def _settle_initial_costs(
        self, scope: ApiCostScope, cost_before_setup: float, known_cost: float,
        *, seed: Optional[GeneratedSeedHandoff] = None, prepaid_cost: float = 0.0,
    ) -> None:
        try:
            if seed is not None:
                # Reuse the receipt even when its acknowledgement was lost.
                await self._record_evaluation_charge(
                    0, seed.charge_id, prepaid_cost + known_cost, seed=seed
                )
            elif known_cost > 0.0:
                await self._reconcile_cost(
                    "initialization", "seed", 0,
                    partial(self._read_missing_initial_cost, cost_before_setup, known_cost),
                )
        finally:
            with api_cost_lock:
                scope.acknowledge(known_cost)
                self.total_api_cost = max(self.total_api_cost, cost_before_setup + known_cost)

    async def _read_missing_initial_cost(self, cost_before_setup: float, known_cost: float) -> float:
        # Setup can commit a program before posting its cost in memory.
        persisted_cost = await self._get_total_api_costs()
        posted_cost = max(persisted_cost - cost_before_setup, 0.0)
        return max(known_cost - posted_cost, 0.0)

    async def _job_monitor_task(self):
        """Monitor running jobs and process completed ones."""
        logger.info("🔄 Job monitor task started")
        await self._restore_hang_limit_from_history()

        while not self.should_stop.is_set():
            try:
                completed_jobs = []
                if not self.running_jobs:
                    logger.debug(
                        "🔍 Job monitor idle: completed_gens=%s, target=%s, "
                        "running_jobs=0, active_proposals=%s",
                        self.completed_generations,
                        self.evo_config.num_generations,
                        len(self.active_proposal_tasks),
                    )
                else:
                    monitored_jobs = list(self.running_jobs)
                    # Check job statuses concurrently
                    status_results = await self.scheduler.batch_check_status_async(
                        monitored_jobs
                    )
                    if self.verbose:
                        # Create safe status display to avoid race conditions
                        try:
                            status_display = []
                            for i, job in enumerate(monitored_jobs):
                                if i < len(status_results):
                                    status_display.append(
                                        f"{job.generation} - {status_results[i]}"
                                    )
                                else:
                                    status_display.append(
                                        f"{job.generation} - unknown"
                                    )

                            logger.debug(
                                f"Job statuses ({len(monitored_jobs)}): gen [{', '.join(status_display)}]"
                            )
                            logger.debug(
                                f"Active proposal jobs ({len(self.active_proposal_tasks)}): gen [{', '.join([task.get_name().split('_')[1] if task.get_name().startswith('proposal_') else 'unknown' for task in self.active_proposal_tasks.values()])}]"
                            )
                        except Exception as e:
                            logger.warning(f"Error in status logging: {e}")
                            logger.debug(
                                f"Running jobs: {len(self.running_jobs)}, Active proposals: {len(self.active_proposal_tasks)}"
                            )
                    current_job_ids = {id(job) for job in self.running_jobs}

                    for job, is_running in zip(monitored_jobs, status_results):
                        if id(job) not in current_job_ids:
                            continue
                        if isinstance(is_running, Exception):
                            logger.warning(
                                f"Error checking job {job.job_id}: {is_running}"
                            )
                        elif not is_running:
                            completed_jobs.append(job)
                            runtime = time.time() - job.start_time
                            if self.verbose:
                                logger.info(
                                    f"✅ Job {job.job_id} completed (gen {job.generation}) after {runtime:.1f}s"
                                )
                        elif self._is_job_hung(job):
                            runtime = time.time() - (
                                job.evaluation_started_at
                                or job.evaluation_submitted_at
                                or job.start_time
                            )
                            logger.warning(
                                f"⏱️  Hung job detected for gen {job.generation}: "
                                f"runtime={runtime:.1f}s. Cancelling for recovery."
                            )
                            cancelled = await self.scheduler.cancel_job_async(
                                job.job_id
                            )
                            current_job_ids = {id(job) for job in self.running_jobs}
                            if cancelled:
                                completed_jobs.append(job)
                            elif id(job) in current_job_ids:
                                logger.warning(
                                    f"Failed to cancel hung job {job.job_id} "
                                    f"(gen {job.generation}); keeping it running"
                                )

                    # Polling and cancellation can yield to other job updates.
                    completed_jobs = [
                        job for job in completed_jobs if id(job) in current_job_ids
                    ]
                    if completed_jobs:
                        completed_job_ids = {id(job) for job in completed_jobs}
                        self.running_jobs = [
                            job
                            for job in self.running_jobs
                            if id(job) not in completed_job_ids
                        ]

                if completed_jobs:
                    if self.verbose:
                        job_gens = [job.generation for job in completed_jobs]
                        # Format API cost info
                        if self.evo_config.max_api_costs is not None:
                            cost_pct = (
                                self.total_api_cost / self.evo_config.max_api_costs
                            ) * 100
                            cost_info = (
                                f" (cost: ${self.total_api_cost:.4f}, {cost_pct:.1f}%)"
                            )
                        else:
                            cost_info = f" (cost: ${self.total_api_cost:.4f})"

                        logger.info(
                            f"🔄 Processing {len(completed_jobs)} completed jobs: "
                            f"gens {job_gens}{cost_info}"
                        )

                    async with self.processing_lock:
                        old_retry_count = len(self.failed_jobs_for_retry)
                        self._mark_surplus_completed_jobs_for_discard(completed_jobs)
                        await self._process_completed_jobs_safely(completed_jobs)
                        old_completed = self.completed_generations
                        await self._update_completed_generations()
                        self._log_wandb_population_progress()

                        if self.verbose:
                            if self.completed_generations != old_completed:
                                if self.evo_config.max_api_costs is not None:
                                    cost_str = (
                                        f"${self.total_api_cost:.4f}/"
                                        f"${self.evo_config.max_api_costs:.2f}"
                                    )
                                    cost_pct = (
                                        self.total_api_cost
                                        / self.evo_config.max_api_costs
                                    ) * 100
                                    cost_info = f" (cost: {cost_str}, {cost_pct:.1f}%)"
                                else:
                                    cost_info = f" (cost: ${self.total_api_cost:.4f})"

                                logger.info(
                                    f"✅ Completed generations updated: "
                                    f"{old_completed} -> {self.completed_generations}"
                                    f"{cost_info}"
                                )
                            else:
                                retry_count = len(self.failed_jobs_for_retry)
                                new_retries = retry_count - old_retry_count
                                running_count = len(self.running_jobs)
                                at_target = (
                                    self.completed_generations
                                    >= self.evo_config.num_generations
                                )

                                if at_target:
                                    logger.debug(
                                        f"📊 Completed generations at target: "
                                        f"{self.completed_generations}"
                                    )
                                elif new_retries > 0:
                                    if self.evo_config.max_api_costs is not None:
                                        cost_str = (
                                            f"${self.total_api_cost:.4f}/"
                                            f"${self.evo_config.max_api_costs:.2f}"
                                        )
                                        cost_pct = (
                                            self.total_api_cost
                                            / self.evo_config.max_api_costs
                                        ) * 100
                                        cost_info = (
                                            f", cost: {cost_str} ({cost_pct:.1f}%)"
                                        )
                                    else:
                                        cost_info = (
                                            f", cost: ${self.total_api_cost:.4f}"
                                        )

                                    logger.info(
                                        f"📊 Completed generations: "
                                        f"{self.completed_generations} "
                                        f"({new_retries} new jobs in retry queue, "
                                        f"{retry_count} total pending retry"
                                        f"{cost_info})"
                                    )
                                elif retry_count > 0 or running_count > 0:
                                    logger.debug(
                                        f"📊 Completed generations: "
                                        f"{self.completed_generations} "
                                        f"(running={running_count}, "
                                        f"retry={retry_count})"
                                    )
                                else:
                                    logger.warning(
                                        f"⚠️  Completed generations unchanged "
                                        f"after processing jobs: "
                                        f"{self.completed_generations}"
                                    )

                    self._record_progress()
                    self.slot_available.set()

                # Retry any failed DB jobs
                if self.completed_generations >= self.evo_config.num_generations:
                    await self._cancel_surplus_inflight_work()

                if self.failed_jobs_for_retry:
                    try:
                        await self._retry_failed_db_jobs()
                    except Exception as e:
                        logger.error(f"Error retrying failed DB jobs: {e}")

                # The run winds down once the cap cannot cover another proposal.
                # A reservation that only holds proposals back while others are
                # in flight does not stop it.
                if self.evo_config.max_api_costs is not None:
                    if self._close_proposal_budget():
                        # Wait for ALL running jobs and proposals to
                        # complete and be processed. A finished job whose
                        # results read is still running is not processed yet.
                        if (
                            len(self.running_jobs) == 0
                            and len(self.active_proposal_tasks) == 0
                            and not any(
                                self._is_waiting_for_results(job)
                                for job in self.failed_jobs_for_retry.values()
                            )
                        ):
                            # Final retry attempt for any remaining failed jobs
                            # before cost-limit shutdown
                            if self.failed_jobs_for_retry:
                                logger.info(
                                    f"🔄 FINAL RETRY: Attempting final retry of "
                                    f"{len(self.failed_jobs_for_retry)} failed "
                                    f"DB jobs before cost-limit shutdown"
                                )
                                try:
                                    await self._retry_failed_db_jobs()
                                except Exception as e:
                                    logger.error(f"Error in final retry attempt: {e}")

                                # Log any permanently failed jobs
                                if self.failed_jobs_for_retry:
                                    failed_gens = [
                                        job.generation
                                        for job in self.failed_jobs_for_retry.values()  # noqa: E501
                                    ]
                                    logger.error(
                                        f"❌ PERMANENT FAILURES: "
                                        f"{len(self.failed_jobs_for_retry)} jobs "
                                        f"could not be saved to database: "
                                        f"gens {failed_gens}"
                                    )

                            # Double-check that all jobs have been processed
                            logger.info(
                                f"✅ All running jobs completed. "
                                f"Total programs in database: "
                                f"{len(self.submitted_jobs)} submitted, "
                                f"{len(self.running_jobs)} still running."
                            )
                            # Stop evolution due to cost limit
                            logger.info(
                                "🛑 Job monitor setting should_stop signal "
                                "(cost limit reached, all jobs processed)"
                            )
                            self.should_stop.set()
                            self.slot_available.set()
                            logger.info(
                                "🏁 Job monitor setting finalization_complete signal"
                            )
                            self.finalization_complete.set()
                            break
                        else:
                            # Continue looping to process remaining jobs
                            # and proposals
                            pending_jobs = len(self.running_jobs)
                            pending_proposals = len(self.active_proposal_tasks)
                            if self.verbose and (
                                pending_jobs > 0 or pending_proposals > 0
                            ):
                                logger.debug(
                                    f"⏳ Still waiting for {pending_jobs} "
                                    f"jobs and {pending_proposals} proposals "
                                    "to complete..."
                                )
                            # Don't check other stop conditions when
                            # waiting for cost-limited jobs
                            await asyncio.sleep(0.1)
                            continue

                # Check if we should stop
                if (
                    self.completed_generations >= self.evo_config.num_generations
                    and len(self.running_jobs) == 0
                    and len(self.active_proposal_tasks) == 0
                ):
                    # Final retry attempt for any remaining failed jobs
                    # before shutdown
                    if self.failed_jobs_for_retry:
                        logger.info(
                            f"🔄 FINAL RETRY: Attempting final retry of "
                            f"{len(self.failed_jobs_for_retry)} failed "
                            f"DB jobs before shutdown"
                        )
                        try:
                            await self._retry_failed_db_jobs()
                        except Exception as e:
                            logger.error(f"Error in final retry attempt: {e}")

                        # Log any permanently failed jobs
                        if self.failed_jobs_for_retry:
                            failed_gens = [
                                job.generation
                                for job in self.failed_jobs_for_retry.values()
                            ]
                            logger.error(
                                f"❌ PERMANENT FAILURES: "
                                f"{len(self.failed_jobs_for_retry)} jobs "
                                f"could not be saved to database: "
                                f"gens {failed_gens}"
                            )

                    if self.verbose:
                        logger.info(
                            f"Evolution stopping: "
                            f"completed_generations="
                            f"{self.completed_generations}, "
                            f"target={self.evo_config.num_generations}, "
                            f"running_jobs={len(self.running_jobs)}, "
                            f"active_proposals="
                            f"{len(self.active_proposal_tasks)}"
                        )
                    # This is the final exit point.
                    logger.info("🛑 Job monitor setting should_stop signal")
                    self.should_stop.set()
                    # Wake up coordinator so it can see the stop signal.
                    self.slot_available.set()
                    # Signal that the entire run is complete.
                    logger.info("🏁 Job monitor setting finalization_complete signal")
                    self.finalization_complete.set()
                    break
                elif self.completed_generations >= self.evo_config.num_generations:
                    # We've reached target. Any extra work is being cancelled
                    # or discarded; only wait for the cleanup to settle.
                    if self.verbose:
                        pending_jobs = len(self.running_jobs)
                        pending_proposals = len(self.active_proposal_tasks)
                        logger.debug(
                            f"⏳ Target generations reached, draining surplus "
                            f"work: {pending_jobs} running jobs and "
                            f"{pending_proposals} proposal tasks still active..."
                        )

            except Exception as e:
                logger.error(f"Error in job monitor task: {e}", exc_info=True)
                self.should_stop.set()  # Stop on error
                self.finalization_complete.set()
                break

            await asyncio.sleep(
                0.1
            )  # Check every 0.1 seconds for maximum responsiveness

        logger.info("Job monitor task exited")

    async def _proposal_coordinator_task(self):
        """Coordinate proposal generation to keep evaluation queue full."""
        while not self.should_stop.is_set():
            try:
                if self._endpoint_stop is not None:
                    # Let submitted evaluations finish, then end the run.
                    await self._cleanup_completed_proposal_tasks()
                    if self._get_in_flight_work_count() == 0:
                        await self._record_generation_event(
                            generation=self._endpoint_stop["generation"],
                            status="stopped_llm_endpoint_error",
                            details=self._endpoint_stop,
                        )
                        self.should_stop.set()
                        self.slot_available.set()
                        self.finalization_complete.set()
                        break
                    await self._wait_for_slot_or_stop(timeout=5.0)
                    continue

                # Check for stuck system before normal processing
                if self._is_system_stuck():
                    recovery_success = await self._handle_stuck_system()
                    if not recovery_success:
                        # System determined to be permanently stuck, exit
                        break

                proposals_remaining = self._get_remaining_completed_work()
                proposal_slots_remaining = self._get_remaining_generation_slots()

                if (
                    proposal_slots_remaining == 0
                    and self._get_in_flight_work_count() == 0
                    and self.completed_generations < self.evo_config.num_generations
                ):
                    missing_generations = await self._get_missing_persisted_generations()
                    await self._record_generation_event(
                        generation=self.next_generation_to_submit,
                        status="stopped_generation_budget_exhausted",
                        details={
                            "completed_generations": self.completed_generations,
                            "target_generations": self.evo_config.num_generations,
                            "next_generation_to_submit": self.next_generation_to_submit,
                            "missing_generations": missing_generations,
                        },
                    )
                    logger.warning(
                        "Generation budget exhausted before reaching target "
                        f"completed generations: completed={self.completed_generations}, "
                        f"target={self.evo_config.num_generations}, "
                        f"next_generation={self.next_generation_to_submit}, "
                        f"missing_generations={missing_generations}. "
                        "Stopping without oversampling additional generations."
                    )
                    self.should_stop.set()
                    self.slot_available.set()
                    self.finalization_complete.set()
                    break

                # A proposal starts only if the cap covers a reservation for it
                # and for every proposal in flight.
                should_generate_proposals = not self._close_proposal_budget()
                awaiting_first_cost = self._awaiting_first_proposal_cost()
                if awaiting_first_cost:
                    affordable_proposals: Optional[int] = (
                        0 if self.active_proposal_tasks else 1
                    )
                else:
                    affordable_proposals = self._proposals_covered(
                        self._get_committed_cost()
                    )

                # Determine how many proposals to generate
                # Keep the pipeline full: aim for (running_jobs + active_proposals) = max_evaluation_jobs
                # This ensures proposals are ready when evaluation slots open up
                pipeline_capacity = len(self.running_jobs) + len(
                    self.active_proposal_tasks
                )
                pipeline_target = self._compute_proposal_pipeline_target()
                self._log_proposal_target_decision(pipeline_target)
                proposals_needed = min(
                    max(0, pipeline_target - pipeline_capacity),  # Fill the pipeline
                    proposals_remaining,
                    proposal_slots_remaining,
                    self.max_proposal_jobs - len(self.active_proposal_tasks),
                )
                if (
                    should_generate_proposals
                    and affordable_proposals is not None
                    and proposals_needed > affordable_proposals
                ):
                    if self.verbose and awaiting_first_cost:
                        logger.info(
                            f"Holding back {proposals_needed - affordable_proposals} "
                            f"of {proposals_needed} proposals until the cost of the "
                            f"first proposal is known: the API budget "
                            f"(cap ${self.evo_config.max_api_costs:.2f}) has "
                            f"nothing to reserve from yet"
                        )
                    elif self.verbose:
                        logger.info(
                            f"Holding back {proposals_needed - affordable_proposals} "
                            f"of {proposals_needed} proposals at the API budget: "
                            f"${self._get_committed_cost():.4f} charged or reserved "
                            f"for proposals in flight, "
                            f"${self._proposal_reservation():.4f} reserved per "
                            f"proposal (average so far "
                            f"${self.avg_proposal_cost:.4f}), "
                            f"cap ${self.evo_config.max_api_costs:.2f}"
                        )
                    proposals_needed = affordable_proposals

                if proposals_needed > 0 and should_generate_proposals:
                    # Start the needed proposals
                    if self.verbose:
                        logger.info(
                            f"Starting {proposals_needed} new proposals. "
                            f"Pipeline: {pipeline_capacity}/{pipeline_target} "
                            f"(running_jobs={len(self.running_jobs)}, active_proposals={len(self.active_proposal_tasks)}/{self.max_proposal_jobs}), "
                            f"Remaining completed work: {proposals_remaining} "
                            f"(completed={self.completed_generations}/{self.evo_config.num_generations}, "
                            f"next_generation={self.next_generation_to_submit})"
                        )
                    await self._start_proposals(proposals_needed)
                    # Record progress when we start new proposals
                    self._record_progress()

                # Clean up completed proposal tasks
                await self._cleanup_completed_proposal_tasks()

                # Wait for slot availability or the stop signal
                await self._wait_for_slot_or_stop(timeout=5.0)

            except Exception as e:
                logger.error(f"Error in proposal coordinator: {e}")
                await asyncio.sleep(1)

    async def _wait_for_slot_or_stop(self, timeout: float):
        """Wait for either the slot_available event or the should_stop event."""
        stop_task = asyncio.create_task(self.should_stop.wait())
        slot_task = asyncio.create_task(self.slot_available.wait())

        done, pending = await asyncio.wait(
            [stop_task, slot_task],
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )

        # Cancel any pending tasks to avoid resource leaks
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        # If the slot event was what completed, clear it
        if slot_task in done:
            self.slot_available.clear()

    async def _start_proposals(self, num_proposals: int):
        """Start the specified number of concurrent proposal generation tasks.

        Proposal assignment is hard-capped by num_generations so async runs do not
        oversample more proposal generations than the configured budget.
        """
        for _ in range(num_proposals):
            # Only stop if we've reached max proposal concurrency
            if len(self.active_proposal_tasks) >= self.max_proposal_jobs:
                break

            # Assign generation atomically to prevent duplicates
            generation = self.next_generation_to_submit

            if generation >= self.evo_config.num_generations:
                break

            # Double-check this generation hasn't been assigned already
            if generation in self.assigned_generations:
                logger.warning(f"Generation {generation} already assigned, skipping")
                continue

            # Mark generation as assigned and increment counter
            self.assigned_generations.add(generation)
            self.next_generation_to_submit += 1
            self._skip_settled_resume_generations()

            # Create proposal task
            task_id = str(uuid.uuid4())
            task = asyncio.create_task(
                self._generate_proposal_async(generation, task_id),
                name=f"proposal_{generation}",
            )
            self.active_proposal_tasks[task_id] = task

            if self.verbose:
                # Format API cost info
                if self.evo_config.max_api_costs is not None:
                    cost_pct = (
                        self.total_api_cost / self.evo_config.max_api_costs
                    ) * 100
                    cost_info = f" (cost: ${self.total_api_cost:.4f}, {cost_pct:.1f}%)"
                else:
                    cost_info = f" (cost: ${self.total_api_cost:.4f})"

                logger.info(
                    f"Started proposal task for generation {generation}{cost_info}"
                )

    async def _generate_proposal_async(
        self, generation: int, task_id: str
    ) -> Optional[AsyncRunningJob]:
        """Generate a single proposal asynchronously."""
        # Count all proposal attempts (including failures)
        self.total_proposals_generated += 1
        proposal_started_at = time.time()
        sampling_worker_id = None
        active_proposals_at_start = len(self.active_proposal_tasks)
        lock_state = {
            "acquired": False,
            "abandoned": False,
            "guard": threading.Lock(),
        }
        try:
            if self.verbose:
                logger.info(f"Generating proposal for generation {generation}")

            # Setup directories - create them synchronously to avoid race conditions
            gen_dir = f"{self.results_dir}/{FOLDER_PREFIX}_{generation}"
            exec_fname = f"{gen_dir}/main.{self.lang_ext}"
            results_dir = f"{gen_dir}/results"
            lock_file = f"{gen_dir}/.generation_lock"

            # Check if another task is already working on this generation
            # Run blocking file IO in executor
            loop = asyncio.get_event_loop()

            def sync_check_and_create_lock():
                # A leftover generation directory from an interrupted or
                # endpoint-failed run must remain reusable on resume; the
                # exclusive lock file is the ownership marker.
                Path(gen_dir).mkdir(parents=True, exist_ok=True)
                Path(results_dir).mkdir(parents=True, exist_ok=True)
                try:
                    fd = os.open(lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    return False
                try:
                    os.close(fd)
                except BaseException:
                    Path(lock_file).unlink(missing_ok=True)
                    raise
                with lock_state["guard"]:
                    lock_state["acquired"] = True
                    abandoned = lock_state["abandoned"]
                    if abandoned:
                        # The awaiter was cancelled before it could take ownership.
                        lock_state["acquired"] = False
                if abandoned:
                    Path(lock_file).unlink(missing_ok=True)
                    return False
                return True

            can_proceed = await loop.run_in_executor(None, sync_check_and_create_lock)
            if not can_proceed:
                logger.warning(
                    f"Generation {generation} already being processed, aborting duplicate task"
                )
                return None

            # Get current meta recommendations (no updates here - only during evaluation completion)
            meta_recs, meta_summary, meta_scratch = None, None, None
            if self.meta_summarizer:
                logger.info(
                    f"Getting meta recs for gen {generation}, "
                    f"sample_single_meta_rec={self.evo_config.sample_single_meta_rec}"
                )
                if self.evo_config.sample_single_meta_rec:
                    meta_recs = self.meta_summarizer.get_sampled_recommendation()
                    _, meta_summary, meta_scratch = self.meta_summarizer.get_current()
                else:
                    meta_recs, meta_summary, meta_scratch = (
                        self.meta_summarizer.get_current()
                    )
                logger.info(f"meta_recs result: {bool(meta_recs)}")

            # Handle initial generation - it's already evaluated and in database
            if generation == 0:
                if self.verbose:
                    logger.info(
                        "Generation 0 already processed during setup, skipping proposal generation"
                    )
                return None

            # Generate proposal for non-initial generation
            return await self._generate_evolved_proposal(
                generation,
                task_id,
                exec_fname,
                results_dir,
                meta_recs,
                meta_summary,
                meta_scratch,
                proposal_started_at,
                sampling_worker_id,
                active_proposals_at_start,
            )

        except Exception as e:
            logger.error(f"Error generating proposal for generation {generation}: {e}")
            return None
        finally:
            # Cleanup: remove lock file and task tracking
            try:
                gen_dir = f"{self.results_dir}/{FOLDER_PREFIX}_{generation}"
                lock_file = f"{gen_dir}/.generation_lock"

                async def unlink_async():
                    loop = asyncio.get_event_loop()
                    await loop.run_in_executor(None, Path(lock_file).unlink)

                with lock_state["guard"]:
                    acquired = lock_state["acquired"]
                    if not acquired:
                        # If the executor worker is still running after
                        # cancellation, it will release the lock itself.
                        lock_state["abandoned"] = True
                if acquired and Path(lock_file).exists():
                    await unlink_async()

            except Exception as e:
                logger.warning(
                    f"Failed to cleanup lock file for generation {generation}: {e}"
                )

            await self._cleanup_proposal_task_state(
                generation=generation,
                task_id=task_id,
                sampling_worker_id=sampling_worker_id,
            )

    async def _generate_evolved_proposal(
        self,
        generation: int,
        task_id: str,
        exec_fname: str,
        results_dir: str,
        meta_recs: Optional[str],
        meta_summary: Optional[str],
        meta_scratch: Optional[str],
        proposal_started_at: float,
        sampling_worker_id: Optional[int],
        active_proposals_at_start: int,
    ) -> Optional[AsyncRunningJob]:
        """Generate an evolved proposal through the full pipeline."""
        api_costs = 0.0
        embed_cost = 0.0

        # Initialize novelty tracking variables (same as sync runner)
        novelty_checks_performed = 0
        novelty_total_cost = 0.0
        novelty_explanation = ""
        last_failure_stage = "proposal"
        last_failure_reason = "LLM failed to generate a valid proposal after all attempts"
        proposal_accepted = False
        parent_program: Optional[Program] = None
        archive_programs: List[Program] = []
        top_k_programs: List[Program] = []
        code_diff: Optional[str] = None
        meta_patch_data: Dict[str, Any] = {}
        code_embedding: Optional[List[float]] = None

        costs_transferred = False
        scope, token = self._begin_api_cost_scope()
        # The model is selected once and may be called many times below; the
        # bandit hears once per model what the task got from it.
        outcomes = ProposalOutcomes(getattr(self, "llm_selection", None))
        outcomes_token = _task_outcomes.set(outcomes)
        try:
            # Select LLM once per program generation (before all loops)
            model_sample_probs = None
            model_posterior = None
            if getattr(self, "llm_selection", None) is not None:
                model_sample_probs, model_posterior = self.llm_selection.select_llm()
            failed_models: Set[Optional[str]] = set()

            for attempt in range(self.evo_config.max_novelty_attempts):
                for resample in range(self.evo_config.max_patch_resamples):
                    try:
                        # Sample parent and inspirations with fix mode detection
                        (
                            parent_program,
                            archive_programs,
                            top_k_programs,
                            needs_fix,
                        ) = await self.async_db.sample_with_fix_mode_async(
                            target_generation=generation,
                            novelty_attempt=attempt + 1,
                            max_novelty_attempts=self.evo_config.max_novelty_attempts,
                            resample_attempt=resample + 1,
                            max_resample_attempts=self.evo_config.max_patch_resamples,
                        )

                        # Sync beam_search parent to main database if using beam_search strategy
                        # (async sampling uses read-only thread-local DBs that can't persist state)
                        if (
                            getattr(self.db_config, "parent_selection_strategy", "")
                            == "beam_search"
                            and parent_program
                        ):
                            await self.async_db.update_beam_search_parent_async(
                                parent_program.id
                            )

                        # Choose between fix mode and normal patch mode
                        if needs_fix:
                            # FIX MODE: No correct programs exist, try to fix
                            # archive_programs contains ancestors in fix mode
                            if self.verbose:
                                logger.info(
                                    f"FIX MODE: Attempting to fix incorrect program "
                                    f"{parent_program.id} (Gen: {parent_program.generation})"
                                )
                            patch_result = await self._run_fix_patch_async(
                                parent_program,
                                archive_programs,  # ancestors in fix mode
                                generation,
                                novelty_attempt=attempt + 1,
                                resample_attempt=resample + 1,
                                model_sample_probs=model_sample_probs,
                                model_posterior=model_posterior,
                            )
                        else:
                            # NORMAL MODE: Generate patch
                            patch_result = await self._run_patch_async(
                                parent_program,
                                archive_programs,
                                top_k_programs,
                                generation,
                                meta_recs,
                                novelty_attempt=attempt + 1,
                                resample_attempt=resample + 1,
                                model_sample_probs=model_sample_probs,
                                model_posterior=model_posterior,
                            )

                        if not patch_result:
                            last_failure_stage = "proposal"
                            last_failure_reason = "Patch generation returned no result"
                            continue

                        code_diff, meta_patch_data, success = patch_result
                        api_costs += meta_patch_data.get("api_costs", 0.0)
                        endpoint_failed = bool(meta_patch_data.get("endpoint_error"))
                        if not endpoint_failed:
                            self._consecutive_endpoint_failures = 0

                        if not success:
                            last_failure_stage = "proposal"
                            last_failure_reason = (
                                meta_patch_data.get("last_error_msg")
                                or meta_patch_data.get("error_attempt")
                                or "Patch generation failed before evaluation"
                            )
                            await self._record_failed_prompt_trial(meta_patch_data)
                            if endpoint_failed:
                                # Another model of the pool may still be reachable.
                                failed_models.add(meta_patch_data.get("model_name"))
                                other_models = self._other_model_probs(
                                    failed_models, model_posterior
                                )
                                if other_models is not None:
                                    logger.warning(
                                        f"{last_failure_reason} for model "
                                        f"{meta_patch_data.get('model_name')}; "
                                        f"retrying generation {generation} with "
                                        "another model of the pool"
                                    )
                                    model_sample_probs = other_models
                                    continue
                            if meta_patch_data.get("non_retryable"):
                                break
                            continue

                        # We have a successful patch, break from resample loop
                        meta_patch_data["api_costs"] = api_costs
                        break
                    except APIBudgetExceeded:
                        raise
                    except Exception as e:
                        logger.warning(
                            f"Error in patch generation attempt {resample + 1}: {e}"
                        )
                        last_failure_stage = "proposal"
                        last_failure_reason = str(e)
                        continue
                else:
                    # No successful patch in all resamples, continue to next novelty attempt
                    continue

                if meta_patch_data.get("non_retryable"):
                    break

                # Get code embedding (only once per successful patch)
                if self.verbose:
                    logger.info(f"Getting code embedding for generation {generation}...")
                code_embedding, e_cost = await self._get_code_embedding_async(exec_fname)
                embed_cost += e_cost
                if self.verbose:
                    logger.info(
                        f"Code embedding completed for generation {generation} (cost: ${e_cost:.4f})"
                    )

                if not code_embedding:
                    if self.novelty_judge:
                        self.novelty_judge.log_novelty_skip_message("no embedding")
                    proposal_accepted = True  # Accept program even without embedding
                    break

                # Novelty check (same logic as sync runner)
                if self.novelty_judge:
                    should_check = await self.novelty_judge.should_check_novelty_async(
                        code_embedding, generation, parent_program, self.db
                    )

                    if should_check:
                        (
                            should_accept,
                            novelty_metadata,
                        ) = await self.novelty_judge.assess_novelty_with_rejection_sampling_async(
                            exec_fname, code_embedding, parent_program, self.db
                        )

                        # Update costs and metadata from novelty assessment (same as sync runner)
                        novelty_cost_from_check = novelty_metadata.get(
                            "novelty_total_cost", 0.0
                        )
                        novelty_total_cost += (
                            novelty_cost_from_check  # Accumulate novelty cost separately
                        )
                        novelty_checks_performed = novelty_metadata.get(
                            "novelty_checks_performed", 0
                        )
                        novelty_explanation = novelty_metadata.get(
                            "novelty_explanation", ""
                        )
                        meta_patch_data["novelty_checks_performed"] = (
                            novelty_checks_performed
                        )
                        meta_patch_data["novelty_cost"] = novelty_total_cost
                        meta_patch_data["novelty_explanation"] = novelty_explanation
                        meta_patch_data["max_similarity"] = novelty_metadata.get(
                            "max_similarity"
                        )
                        meta_patch_data["similarity_scores"] = novelty_metadata.get(
                            "similarity_scores", []
                        )

                        if should_accept:
                            proposal_accepted = True
                            break
                        # If not accepted, continue to next attempt (rejection sampling)
                        last_failure_stage = "novelty"
                        last_failure_reason = (
                            novelty_explanation
                            or "Proposal rejected by novelty check before downstream evaluation"
                        )
                    else:
                        proposal_accepted = True
                        if not self.db.island_manager or not hasattr(
                            self.db.island_manager, "are_all_islands_initialized"
                        ):
                            self.novelty_judge.log_novelty_skip_message("no island manager")
                        elif not self.db.island_manager.are_all_islands_initialized():
                            self.novelty_judge.log_novelty_skip_message(
                                "not all islands initialized yet"
                            )
                        break
                else:
                    # No novelty judge configured, accept the program
                    proposal_accepted = True
                    break

                # If proposal was accepted, break from the outer novelty loop
                if proposal_accepted:
                    break

            outcomes.report()

            # Add meta-recommendations/summary/scratchpad to meta_patch_data (same as sync runner)
            if meta_recs is not None:
                meta_patch_data["meta_recommendations"] = meta_recs
                meta_patch_data["meta_summary"] = meta_summary
                meta_patch_data["meta_scratch_pad"] = meta_scratch

            # If we have an accepted proposal, submit it
            if proposal_accepted:
                # Add novelty check information to meta_patch_data if any checks were performed (same as sync runner)
                if generation > 0 and novelty_checks_performed > 0:
                    meta_patch_data["novelty_checks_performed"] = novelty_checks_performed
                    meta_patch_data["novelty_cost"] = (
                        novelty_total_cost  # Use "novelty_cost" key like sync
                    )
                    meta_patch_data["novelty_explanation"] = novelty_explanation

                api_costs = max(api_costs, scope.pending - embed_cost - novelty_total_cost)
                meta_patch_data["api_costs"] = api_costs
                proposal_total_cost = api_costs + embed_cost + novelty_total_cost
                self._post_api_cost(proposal_total_cost)
                costs_transferred = True
                if proposal_total_cost > 0.0:
                    await self._record_evaluation_charge(
                        generation, task_id, proposal_total_cost
                    )
                    meta_patch_data["api_charge_id"] = task_id

                try:
                    (
                        job_id,
                        evaluation_worker_id,
                        evaluation_submitted_at,
                        evaluation_started_at,
                        running_eval_jobs_at_submit,
                    ) = await self._submit_evaluation_job_with_slot(
                        exec_fname=exec_fname,
                        results_dir=results_dir,
                        sampling_worker_id=sampling_worker_id,
                    )

                    # Create running job
                    running_job = AsyncRunningJob(
                        job_id=job_id,
                        exec_fname=exec_fname,
                        results_dir=results_dir,
                        start_time=evaluation_clock_start(
                            proposal_started_at,
                            evaluation_submitted_at,
                            evaluation_started_at,
                        ),
                        proposal_started_at=proposal_started_at,
                        evaluation_submitted_at=evaluation_submitted_at,
                        generation=generation,
                        evaluation_started_at=evaluation_started_at,
                        sampling_worker_id=sampling_worker_id,
                        evaluation_worker_id=evaluation_worker_id,
                        active_proposals_at_start=active_proposals_at_start,
                        running_eval_jobs_at_submit=running_eval_jobs_at_submit,
                        parent_id=parent_program.id,
                        archive_insp_ids=[p.id for p in archive_programs],
                        top_k_insp_ids=[p.id for p in top_k_programs],
                        code_diff=code_diff,
                        meta_patch_data=meta_patch_data,
                        code_embedding=code_embedding,
                        embed_cost=embed_cost,
                        novelty_cost=novelty_total_cost,  # Store novelty cost in running job
                        proposal_task_id=task_id,
                    )

                    # Update average proposal cost for in-flight estimation
                    self._update_avg_proposal_cost(proposal_total_cost)

                    # Track job in both running list and submitted registry
                    self.running_jobs.append(running_job)
                    self.submitted_jobs[str(job_id)] = running_job

                    # Trigger immediate job status check to catch fast-completing jobs
                    self.slot_available.set()
                    if self.verbose:
                        total_cost = api_costs + embed_cost + novelty_total_cost

                        # Format total API cost info
                        if self.evo_config.max_api_costs is not None:
                            cost_pct = (
                                self.total_api_cost / self.evo_config.max_api_costs
                            ) * 100
                            total_cost_info = (
                                f", total: ${self.total_api_cost:.4f} ({cost_pct:.1f}%)"
                            )
                        else:
                            total_cost_info = f", total: ${self.total_api_cost:.4f}"

                        logger.info(
                            f"Proposal → Eval: gen {generation} submitted for eval "
                            f"(cost: ${total_cost:.4f}{total_cost_info}). "
                            f"Running jobs: {len(self.running_jobs)}/{self.max_evaluation_jobs}, "
                            f"Proposals: {len(self.active_proposal_tasks)}/{self.max_proposal_jobs}"
                        )

                    return running_job

                except Exception as e:
                    logger.error(f"Error submitting job: {e}")
                    costs_transferred = True
                    await self._record_terminal_failed_proposal(
                        generation=generation,
                        exec_fname=exec_fname,
                        proposal_started_at=proposal_started_at,
                        sampling_worker_id=sampling_worker_id,
                        active_proposals_at_start=active_proposals_at_start,
                        parent_program=parent_program,
                        archive_programs=archive_programs,
                        top_k_programs=top_k_programs,
                        code_diff=code_diff,
                        meta_patch_data=meta_patch_data,
                        code_embedding=code_embedding,
                        embed_cost=embed_cost,
                        novelty_cost=novelty_total_cost,
                        api_costs=api_costs,
                        failure_stage="evaluation_submit",
                        failure_reason=str(e),
                    )
                    return None

            endpoint_error = meta_patch_data.get("endpoint_error")
            if endpoint_error and self._endpoint_failure_stops_run(
                generation, endpoint_error
            ):
                # Not settled: a resumed run proposes this generation again.
                pending_cost = max(
                    api_costs + embed_cost + novelty_total_cost, scope.pending
                )
                self._post_api_cost(pending_cost)
                costs_transferred = True
                await self._record_unattached_cost(
                    pending_cost, "proposal_endpoint_failure", generation
                )
                return None

            logger.warning(
                f"Failed to generate proposal for generation {generation} after all attempts"
            )
            costs_transferred = True
            await self._record_terminal_failed_proposal(
                generation=generation,
                exec_fname=exec_fname,
                proposal_started_at=proposal_started_at,
                sampling_worker_id=sampling_worker_id,
                active_proposals_at_start=active_proposals_at_start,
                parent_program=parent_program,
                archive_programs=archive_programs,
                top_k_programs=top_k_programs,
                code_diff=code_diff,
                meta_patch_data=meta_patch_data,
                code_embedding=code_embedding,
                embed_cost=embed_cost,
                novelty_cost=novelty_total_cost,
                api_costs=api_costs,
                failure_stage=last_failure_stage,
                failure_reason=last_failure_reason,
            )
            return None
        except APIBudgetExceeded as exc:
            pending_cost = max(api_costs + embed_cost + novelty_total_cost + exc.cost, scope.pending)
            self._post_api_cost(pending_cost)
            await self._record_unattached_cost(pending_cost, "proposal_budget", generation)
            return None
        except asyncio.CancelledError as exc:
            if not costs_transferred:
                pending_cost = api_costs + embed_cost + novelty_total_cost
                if isinstance(exc, BilledCancellationError):
                    pending_cost += exc.cost
                pending_cost = max(pending_cost, scope.pending)
                self._post_api_cost(pending_cost)
                await self._record_unattached_cost(
                    pending_cost, "cancelled_proposal", generation
                )
            raise
        finally:
            _task_outcomes.reset(outcomes_token)
            await self._finish_api_cost_scope(scope, token, "proposal", generation)

    async def _save_patch_attempt_async(
        self,
        generation: int,
        novelty_attempt: int,
        resample_attempt: int,
        patch_attempt: int,
        response: Any,
        error_msg: Optional[str],
        patch_text: Optional[str],
        num_applied: int,
        patch_name: Optional[str],
        patch_description: Optional[str],
        success: bool,
    ):
        """Save patch attempt data to disk asynchronously for debugging and analysis."""
        # Create attempt directory structure
        attempt_dir = (
            Path(self.results_dir)
            / f"{FOLDER_PREFIX}_{generation}"
            / "attempts"
            / f"novelty_{novelty_attempt}"
            / f"resample_{resample_attempt}"
            / f"patch_{patch_attempt}"
        )

        # Run directory creation in executor to avoid blocking
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, lambda: attempt_dir.mkdir(parents=True, exist_ok=True)
        )

        # Save LLM response
        if response and response.content:
            response_file = attempt_dir / "llm_response.txt"
            await write_file_async(str(response_file), response.content)

        response_kwargs = getattr(response, "kwargs", {}) if response else {}
        headless_prompt_path = response_kwargs.get("headless_prompt_path")
        if headless_prompt_path:
            prompt_source = Path(headless_prompt_path)
            if prompt_source.exists():
                prompt_file = attempt_dir / "headless_prompt.md"
                await write_file_async(
                    str(prompt_file),
                    prompt_source.read_text(encoding="utf-8"),
                )

        # Save patch text if available
        if patch_text:
            patch_file = attempt_dir / "patch.txt"
            await write_file_async(str(patch_file), patch_text)

        # Save metadata as JSON
        metadata = {
            "generation": generation,
            "novelty_attempt": novelty_attempt,
            "resample_attempt": resample_attempt,
            "patch_attempt": patch_attempt,
            "success": success,
            "num_applied": num_applied,
            "patch_name": patch_name,
            "patch_description": patch_description,
            "error_msg": error_msg,
            "timestamp": datetime.now().isoformat(),
        }

        if response:
            metadata["llm_cost"] = response.cost
            metadata["llm_model"] = getattr(response, "model_name", None)
            if headless_prompt_path:
                metadata["headless_prompt_path"] = str(
                    attempt_dir / "headless_prompt.md"
                )

        metadata_file = attempt_dir / "metadata.json"
        await write_file_async(str(metadata_file), json.dumps(metadata, indent=2))

    def _model_refused_request(
        self, error: Exception, llm_kwargs: Dict[str, Any]
    ) -> bool:
        """Whether an error of a proposal call counts against the model called.

        A request the model's endpoint refused does. Anything else broke on
        the runner's side, a full disk or a bug in applying the patch, and
        says nothing about the model; like a cancelled call it is not
        reported. Errors of the request that may pass on a retry never get
        here: the client retries them and then returns an empty reply.
        """
        return (
            self.llm_selection is not None
            and "model_name" in llm_kwargs
            and isinstance(error, NonRetryableLLMError)
        )

    def _proposal_delivered(self, model_name: str) -> None:
        """Note that a proposal call to `model_name` returned a usable patch."""
        outcomes = _task_outcomes.get()
        if outcomes is not None:
            outcomes.delivered(model_name)
        elif self.llm_selection is not None:
            # Not inside a proposal task: the call is all there is to report.
            self.llm_selection.update_delivered(model_name)

    def _proposal_failed(self, model_name: str, cost: float) -> None:
        """Note that a proposal call to `model_name` returned no usable patch."""
        outcomes = _task_outcomes.get()
        if outcomes is not None:
            outcomes.failed(model_name, cost)
        elif self.llm_selection is not None:
            self.llm_selection.update_failed(arm=model_name, cost=cost)

    def _other_model_probs(
        self,
        failed_models: Set[Optional[str]],
        model_posterior: Optional[List[float]],
    ) -> Optional[List[float]]:
        """Sampling probabilities over the pool's models whose endpoint has not failed."""
        if None in failed_models:
            return None  # The failing model is unknown, so none can be ruled out.
        weights = (
            model_posterior
            if model_posterior is not None
            else self.llm.model_sample_probs
        )
        return probabilities_without(self.llm.model_names, failed_models, weights)

    def _endpoint_failure_stops_run(
        self, generation: int, endpoint_error: Dict[str, Any]
    ) -> bool:
        """Count a proposal that found no working endpoint; True once the run stops."""
        self._consecutive_endpoint_failures += 1
        if self._endpoint_stop is not None:
            return True
        limit = endpoint_failures_before_stop(len(self.llm.model_names))
        if self._consecutive_endpoint_failures < limit:
            return False
        self._endpoint_stop = {"generation": generation, **endpoint_error}
        logger.error(
            "Stopping the run: the LLM endpoint answered HTTP %s (%s) for generation "
            "%s and no model of the pool is reachable. Check the credentials, "
            "model access and endpoint, then resume; the generation was not consumed.",
            endpoint_error.get("status_code"),
            endpoint_error.get("code"),
            generation,
        )
        self.slot_available.set()  # Wake the coordinator.
        return True

    def _classify_failed_proposal(
        self,
        *,
        failure_stage: str,
        failure_reason: str,
        meta_patch_data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Normalize pre-evaluation failures into stable classes for UI/analytics."""
        if (meta_patch_data or {}).get("endpoint_error"):
            return "llm_endpoint_error"
        if failure_stage == "novelty":
            return "novelty_rejected"
        if failure_stage == "evaluation_submit":
            return "evaluation_submit_failed"

        reason = (failure_reason or "").lower()
        error_attempt = str((meta_patch_data or {}).get("error_attempt") or "").lower()
        last_error_msg = str((meta_patch_data or {}).get("last_error_msg") or "").lower()
        combined = " ".join(
            part for part in [reason, error_attempt, last_error_msg] if part
        )

        if (
            "could not extract code" in combined
            or "llm response content was none" in combined
            or "no evolve-block regions found" in combined
        ):
            return "llm_output_invalid"
        if (
            "search text not found" in combined
            or "no changes applied" in combined
            or "editable regions" in combined
        ):
            return "patch_apply_failed"

        return "proposal_generation_failed"

    def _collect_failure_artifacts(
        self,
        *,
        exec_fname: str,
        meta_patch_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Collect the well-known artifact paths for a failed generation."""
        exec_path = Path(exec_fname)
        gen_dir = exec_path.parent
        artifacts: Dict[str, Any] = {
            "generation_dir": str(gen_dir),
            "generated_code_path": str(exec_path),
            "results_dir": str(gen_dir / "results"),
        }

        def add_if_exists(key: str, path: Path) -> None:
            if path.exists():
                artifacts[key] = str(path)

        add_if_exists("generation_diff_path", gen_dir / "edit.diff")
        add_if_exists("generation_search_replace_path", gen_dir / "search_replace.txt")
        add_if_exists("generation_rewrite_path", gen_dir / "rewrite.txt")
        add_if_exists("generation_original_path", gen_dir / f"original.{self.lang_ext}")

        if meta_patch_data:
            novelty_attempt = meta_patch_data.get("novelty_attempt")
            resample_attempt = meta_patch_data.get("resample_attempt")
            patch_attempt = meta_patch_data.get("patch_attempt")
            if all(
                value is not None
                for value in [novelty_attempt, resample_attempt, patch_attempt]
            ):
                attempt_dir = (
                    gen_dir
                    / "attempts"
                    / f"novelty_{novelty_attempt}"
                    / f"resample_{resample_attempt}"
                    / f"patch_{patch_attempt}"
                )
                artifacts["attempt_dir"] = str(attempt_dir)
                add_if_exists("attempt_metadata_path", attempt_dir / "metadata.json")
                add_if_exists("llm_response_path", attempt_dir / "llm_response.txt")
                add_if_exists("attempt_patch_path", attempt_dir / "patch.txt")

        return artifacts

    def _get_failure_language(self, exec_path: Path) -> str:
        """Infer the failed proposal language from config or the generated filename."""
        configured_language = getattr(self.evo_config, "language", None)
        if configured_language:
            return configured_language

        ext = exec_path.suffix.lstrip(".").lower()
        return {
            "py": "python",
            "js": "javascript",
            "ts": "typescript",
            "cpp": "cpp",
            "cc": "cpp",
            "cxx": "cpp",
            "cu": "cuda",
            "go": "go",
            "sv": "verilog",
            "f90": "fortran",
            "f95": "fortran",
            "f03": "fortran",
            "f08": "fortran",
        }.get(ext, ext or "python")

    async def _write_failure_artifact_async(
        self,
        *,
        generation: int,
        exec_fname: str,
        parent_program: Optional[Program],
        archive_programs: List[Program],
        top_k_programs: List[Program],
        meta_patch_data: Optional[Dict[str, Any]],
        embed_cost: float,
        novelty_cost: float,
        api_costs: float,
        failure_stage: str,
        failure_class: str,
        failure_reason: str,
        code_embedding: Optional[List[float]],
        proposal_started_at: float,
        sampling_worker_id: Optional[int],
        active_proposals_at_start: int,
    ) -> Tuple[str, Dict[str, Any]]:
        """Write the durable `failure.json` payload for a failed generation."""
        exec_path = Path(exec_fname)
        failure_path = exec_path.parent / "failure.json"
        artifacts = self._collect_failure_artifacts(
            exec_fname=exec_fname,
            meta_patch_data=meta_patch_data,
        )

        payload = {
            "generation": generation,
            "node_kind": "failed_proposal",
            "language": self._get_failure_language(exec_path),
            "failure_stage": failure_stage,
            "failure_class": failure_class,
            "failure_reason": failure_reason,
            "timestamp": datetime.now().isoformat(),
            "proposal_started_at": proposal_started_at,
            "sampling_worker_id": sampling_worker_id,
            "active_proposals_at_start": active_proposals_at_start,
            "downstream_eval_submitted": False,
            "generated_code_available": exec_path.exists(),
            "code_embedding_available": bool(code_embedding),
            "parent_id": parent_program.id if parent_program else None,
            "archive_inspiration_ids": [p.id for p in archive_programs],
            "top_k_inspiration_ids": [p.id for p in top_k_programs],
            "patch_type": (meta_patch_data or {}).get("patch_type"),
            "patch_name": (meta_patch_data or {}).get("patch_name"),
            "patch_description": (meta_patch_data or {}).get("patch_description"),
            "system_prompt_id": (meta_patch_data or {}).get("system_prompt_id"),
            "api_costs": api_costs,
            "embed_cost": embed_cost,
            "novelty_cost": novelty_cost,
            "novelty_checks_performed": (meta_patch_data or {}).get(
                "novelty_checks_performed", 0
            ),
            "novelty_explanation": (meta_patch_data or {}).get(
                "novelty_explanation", ""
            ),
            "max_similarity": (meta_patch_data or {}).get("max_similarity"),
            "attempts": {
                "novelty_attempt": (meta_patch_data or {}).get("novelty_attempt"),
                "resample_attempt": (meta_patch_data or {}).get("resample_attempt"),
                "patch_attempt": (meta_patch_data or {}).get("patch_attempt"),
            },
            "error_attempt": (meta_patch_data or {}).get("error_attempt"),
            "last_error_msg": (meta_patch_data or {}).get("last_error_msg"),
            "endpoint_error": (meta_patch_data or {}).get("endpoint_error"),
            "artifacts": artifacts,
            "failure_json_path": str(failure_path),
        }

        await write_file_async(
            str(failure_path),
            json.dumps(payload, indent=2, sort_keys=True),
        )
        return str(failure_path), payload

    async def _record_terminal_failed_proposal(
        self,
        *,
        generation: int,
        exec_fname: str,
        proposal_started_at: float,
        sampling_worker_id: Optional[int],
        active_proposals_at_start: int,
        parent_program: Optional[Program],
        archive_programs: List[Program],
        top_k_programs: List[Program],
        code_diff: Optional[str],
        meta_patch_data: Optional[Dict[str, Any]],
        code_embedding: Optional[List[float]],
        embed_cost: float,
        novelty_cost: float,
        api_costs: float,
        failure_stage: str,
        failure_reason: str,
    ) -> None:
        """Record one terminal pre-eval failure via attempt_log plus failure.json."""
        terminal_failure_cost = float(api_costs) + float(embed_cost) + float(
            novelty_cost
        )
        charge_id = (meta_patch_data or {}).get("api_charge_id")
        if charge_id is None:
            self._post_api_cost(terminal_failure_cost)
        if terminal_failure_cost > 0.0:
            self._update_avg_proposal_cost(terminal_failure_cost)
        failure_class = self._classify_failed_proposal(
            failure_stage=failure_stage,
            failure_reason=failure_reason,
            meta_patch_data=meta_patch_data,
        )
        failure_details = {
            "node_kind": "failed_proposal",
            "api_charge_id": charge_id,
            "api_costs": api_costs,
            "embed_cost": embed_cost,
            "novelty_cost": novelty_cost,
            "failure_reason": failure_reason,
            "failure_stage": failure_stage,
            "failure_class": failure_class,
        }
        if charge_id is not None:
            # Settle the handoff receipt before an artifact can be recovered
            # on resume as a separate charge.
            await finish_cost_recording(
                self._record_attempt_event(
                    generation, failure_stage, "failed", failure_details
                )
            )
        try:
            failure_json_path, failure_payload = await self._write_failure_artifact_async(
                generation=generation,
                exec_fname=exec_fname,
                parent_program=parent_program,
                archive_programs=archive_programs,
                top_k_programs=top_k_programs,
                meta_patch_data=meta_patch_data,
                embed_cost=embed_cost,
                novelty_cost=novelty_cost,
                api_costs=api_costs,
                failure_stage=failure_stage,
                failure_class=failure_class,
                failure_reason=failure_reason,
                code_embedding=code_embedding,
                proposal_started_at=proposal_started_at,
                sampling_worker_id=sampling_worker_id,
                active_proposals_at_start=active_proposals_at_start,
            )
        except (Exception, asyncio.CancelledError):
            await finish_cost_recording(
                self._record_attempt_event(
                    generation,
                    failure_stage,
                    "failed",
                    failure_details,
                )
            )
            raise
        terminal_failure_at = time.time()
        await finish_cost_recording(
            self._record_attempt_event(
                generation=generation,
                stage=failure_stage,
                status="failed",
                details={
                    **failure_details,
                    "language": failure_payload.get("language"),
                    "parent_id": parent_program.id if parent_program else None,
                    "archive_inspiration_ids": [p.id for p in archive_programs],
                    "top_k_inspiration_ids": [p.id for p in top_k_programs],
                    "code_diff_available": bool(code_diff),
                    "patch_type": (meta_patch_data or {}).get("patch_type"),
                    "patch_name": (meta_patch_data or {}).get("patch_name"),
                    "patch_description": (meta_patch_data or {}).get("patch_description"),
                    "system_prompt_id": (meta_patch_data or {}).get("system_prompt_id"),
                    "model_name": (meta_patch_data or {}).get("model_name"),
                    "novelty_attempt": (meta_patch_data or {}).get("novelty_attempt"),
                    "resample_attempt": (meta_patch_data or {}).get("resample_attempt"),
                    "patch_attempt": (meta_patch_data or {}).get("patch_attempt"),
                    "max_similarity": (meta_patch_data or {}).get("max_similarity"),
                    "failure_json_path": failure_json_path,
                    "pipeline_started_at": proposal_started_at,
                    "sampling_started_at": proposal_started_at,
                    "sampling_finished_at": terminal_failure_at,
                    "evaluation_started_at": terminal_failure_at,
                    "evaluation_finished_at": terminal_failure_at,
                    "postprocess_started_at": terminal_failure_at,
                    "postprocess_finished_at": terminal_failure_at,
                    "timeline_lane_mode": "pool_slots",
                    "sampling_worker_id": sampling_worker_id,
                    "evaluation_worker_id": None,
                    "postprocess_worker_id": None,
                    "sampling_worker_capacity": self.max_proposal_jobs,
                    "evaluation_worker_capacity": self.max_evaluation_jobs,
                    "postprocess_worker_capacity": self.max_db_workers,
                    "generated_code_available": failure_payload.get(
                        "generated_code_available", False
                    ),
                    "downstream_eval_submitted": False,
                },
            )
        )

    async def _run_fix_patch_async(
        self,
        incorrect_program: Program,
        ancestor_inspirations: List[Program],
        generation: int,
        novelty_attempt: int = 1,
        resample_attempt: int = 1,
        model_sample_probs: Optional[List[float]] = None,
        model_posterior: Optional[List[float]] = None,
    ) -> Optional[Tuple[Optional[str], Dict[str, Any], bool]]:
        """
        Run async fix patch generation for an incorrect program.

        This is used when no correct programs exist in the database.

        Args:
            incorrect_program: The incorrect program to fix
            ancestor_inspirations: Ancestors of the program (from sample_with_fix_mode)
            generation: Current generation number
            meta_recs: Meta recommendations
            novelty_attempt: Current novelty attempt number
            resample_attempt: Current resample attempt number
            model_sample_probs: Model sampling probabilities
            model_posterior: Model posterior probabilities
        """
        output_limit_error = None
        total_costs = 0.0
        llm_kwargs: Dict[str, Any] = {}
        try:
            # Generate fix prompt with ancestor inspirations
            patch_sys, patch_msg, patch_type = self.prompt_sampler.sample_fix(
                incorrect_program=incorrect_program,
                ancestor_inspirations=ancestor_inspirations,
            )

            patch_type = str(patch_type)

            if self.verbose:
                logger.info(f"Generated FIX patch type: {patch_type}")

            msg_history = []
            patch_name = None
            patch_description = None

            llm_kwargs = self.llm.get_kwargs(model_sample_probs=model_sample_probs)

            if self.llm_selection is not None:
                model_name = llm_kwargs.get("model_name", "unknown")
                self.llm_selection.update_submitted(model_name)

            for patch_attempt in range(self.evo_config.max_patch_attempts):
                response = await self.llm.query(
                    msg=patch_msg,
                    system_msg=patch_sys,
                    msg_history=msg_history,
                    llm_kwargs=llm_kwargs,
                    model_sample_probs=model_sample_probs,
                    model_posterior=model_posterior,
                )
                # A reply without content can still be billed.
                if response is not None:
                    total_costs += response.cost or 0.0

                if getattr(response, "incomplete_reason", None) == APIBudgetExceeded.incomplete_reason:
                    raise APIBudgetExceeded()
                output_limit_error = _output_limit_error(response)
                if not response or not response.content:
                    error_str = output_limit_error or "LLM response content was None."

                    await self._save_patch_attempt_async(
                        generation=generation,
                        novelty_attempt=novelty_attempt,
                        resample_attempt=resample_attempt,
                        patch_attempt=patch_attempt + 1,
                        response=response,
                        error_msg=error_str,
                        patch_text=None,
                        num_applied=0,
                        patch_name=None,
                        patch_description=None,
                        success=False,
                    )

                    if output_limit_error:
                        break
                    if patch_attempt < self.evo_config.max_patch_attempts - 1:
                        patch_msg = "The previous fix attempt failed. Try again."
                        continue
                    else:
                        break

                patch_name = extract_between(
                    response.content, "<NAME>", "</NAME>", False
                )
                patch_description = extract_between(
                    response.content, "<DESCRIPTION>", "</DESCRIPTION>", False
                )

                patch_dir = f"{self.results_dir}/{FOLDER_PREFIX}_{generation}"
                language_str = str(self.evo_config.language)

                # Fix patches always use full rewrite
                result = await apply_patch_async(
                    original_str=incorrect_program.code,
                    patch_str=response.content,
                    patch_dir=patch_dir,
                    language=language_str,
                    patch_type="full",  # Fix always uses full rewrite
                    verbose=False,
                )

                (
                    modified_code,
                    num_applied,
                    output_path,
                    error_msg,
                    patch_txt,
                    patch_path,
                ) = result

                if error_msg is None and num_applied > 0:
                    diff_summary = {}
                    if patch_path:
                        diff_summary = summarize_diff(str(patch_path))
                        if f"original.{self.lang_ext}" in diff_summary:
                            diff_summary = diff_summary[f"original.{self.lang_ext}"]

                    await self._save_patch_attempt_async(
                        generation=generation,
                        novelty_attempt=novelty_attempt,
                        resample_attempt=resample_attempt,
                        patch_attempt=patch_attempt + 1,
                        response=response,
                        error_msg=None,
                        patch_text=patch_txt,
                        num_applied=num_applied,
                        patch_name=patch_name,
                        patch_description=patch_description,
                        success=True,
                    )

                    meta_patch_data = {
                        "api_costs": total_costs,
                        "patch_type": patch_type,
                        "patch_name": patch_name,
                        "patch_description": patch_description,
                        "num_applied": num_applied,
                        "error_attempt": None,
                        "diff_summary": diff_summary,
                        "novelty_attempt": novelty_attempt,
                        "resample_attempt": resample_attempt,
                        "patch_attempt": patch_attempt + 1,
                        **llm_kwargs,  # Spread llm_kwargs like _run_patch_async
                        "llm_result": response.to_dict() if response else None,
                    }

                    if self.verbose:
                        logger.info(
                            f"  FIX ATTEMPT {patch_attempt + 1}/"
                            f"{self.evo_config.max_patch_attempts} SUCCESS"
                        )
                        self._print_metadata_table(meta_patch_data, generation)

                    # Update LLM selection: cost and outcome. Noted last, so a
                    # proposal that breaks above does not count as delivered.
                    if self.llm_selection is not None:
                        self.llm_selection.update_cost(arm=model_name, cost=total_costs)
                        self._proposal_delivered(model_name)
                    return patch_txt, meta_patch_data, True

                # Patch application failed
                error_str = str(error_msg) if error_msg else "No changes applied."

                await self._save_patch_attempt_async(
                    generation=generation,
                    novelty_attempt=novelty_attempt,
                    resample_attempt=resample_attempt,
                    patch_attempt=patch_attempt + 1,
                    response=response,
                    error_msg=error_str,
                    patch_text=patch_txt,
                    num_applied=num_applied,
                    patch_name=patch_name,
                    patch_description=patch_description,
                    success=False,
                )

                if self.verbose:
                    logger.info(
                        f"  FIX ATTEMPT {patch_attempt + 1}/"
                        f"{self.evo_config.max_patch_attempts} FAILURE: {error_str}"
                    )

                if patch_attempt < self.evo_config.max_patch_attempts - 1:
                    patch_msg = (
                        f"The previous fix attempt failed. Error: {error_str}. "
                        f"Try again with a different approach."
                    )
                    msg_history = response.new_msg_history if response else []

            # All attempts failed
            meta_patch_data = {
                "api_costs": total_costs,
                "patch_type": patch_type,
                "patch_name": patch_name,
                "patch_description": patch_description,
                "num_applied": 0,
                "error_attempt": "Max fix attempts reached without success.",
                "last_error_msg": error_str if "error_str" in locals() else None,
                "novelty_attempt": novelty_attempt,
                "resample_attempt": resample_attempt,
                "patch_attempt": patch_attempt + 1,
                **llm_kwargs,  # Spread llm_kwargs like _run_patch_async
                "llm_result": response.to_dict() if response else None,
                "non_retryable": bool(output_limit_error),
            }

            # No usable patch: a failed proposal for the LLM selection. Its
            # bill is no cost observation, so update_cost is not called.
            if self.llm_selection is not None:
                self._proposal_failed(model_name, total_costs)
            return None, meta_patch_data, False

        except asyncio.CancelledError as exc:
            if total_costs > 0:
                raise cancellation_with_cost(exc, total_costs) from exc
            raise

        except APIBudgetExceeded as exc:
            exc.cost += total_costs
            raise

        except LLMEndpointError as exc:
            if self.llm_selection is not None and "model_name" in llm_kwargs:
                self._proposal_failed(
                    llm_kwargs["model_name"], total_costs + exc.cost
                )
            metadata = {
                "api_costs": total_costs + exc.cost,
                "error_attempt": str(exc),
                "non_retryable": True,
                "endpoint_error": {"status_code": exc.status_code, "code": exc.code},
                "model_name": llm_kwargs.get("model_name"),
            }
            return None, metadata, False

        except Exception as e:
            logger.error(f"Error in fix patch async: {e}")
            if self._model_refused_request(e, llm_kwargs):
                self._proposal_failed(llm_kwargs["model_name"], total_costs)
            return None, {
                "api_costs": total_costs if "total_costs" in locals() else 0.0,
                "error_attempt": f"{output_limit_error} ({e})" if output_limit_error else str(e),
                "non_retryable": bool(output_limit_error),
                "patch_attempt": patch_attempt + 1 if "patch_attempt" in locals() else 0,
            }, False

    async def _run_patch_async(
        self,
        parent_program: Program,
        archive_programs: List[Program],
        top_k_programs: List[Program],
        generation: int,
        meta_recs: Optional[str] = None,
        novelty_attempt: int = 1,
        resample_attempt: int = 1,
        model_sample_probs: Optional[List[float]] = None,
        model_posterior: Optional[List[float]] = None,
    ) -> Optional[Tuple[Optional[str], Dict[str, Any], bool]]:
        """Run async patch generation."""
        # Initialize prompt-related variables outside try block for exception handling
        current_prompt_id: Optional[str] = None
        original_task_sys_msg = self.prompt_sampler.task_sys_msg
        output_limit_error = None
        total_costs = 0.0
        llm_kwargs: Dict[str, Any] = {}

        try:
            # Get system prompt (potentially evolved)
            current_sys_prompt, current_prompt_id = self._get_current_system_prompt()

            # Temporarily update prompt_sampler with evolved prompt
            if current_sys_prompt:
                self.prompt_sampler.task_sys_msg = current_sys_prompt

            # Generate patch prompt
            patch_sys, patch_msg, patch_type = self.prompt_sampler.sample(
                parent=parent_program,
                archive_inspirations=archive_programs,
                top_k_inspirations=top_k_programs,
                meta_recommendations=meta_recs,
            )

            # Restore original task_sys_msg
            self.prompt_sampler.task_sys_msg = original_task_sys_msg

            # Convert numpy string to regular Python string
            patch_type = str(patch_type)

            if self.verbose:
                logger.info(f"Generated patch type: {patch_type}")
                if current_prompt_id:
                    logger.info(f"Using evolved prompt: {current_prompt_id[:8]}...")

            msg_history = []

            # Use provided model_sample_probs (selected once before all loops)
            llm_kwargs = self.llm.get_kwargs(model_sample_probs=model_sample_probs)

            # Update LLM selection with submission
            if self.llm_selection is not None:
                model_name = llm_kwargs.get("model_name", "unknown")
                self.llm_selection.update_submitted(model_name)

            answer_rejected = False
            for patch_attempt in range(self.evo_config.max_patch_attempts):
                # Query LLM for patch
                response = await self.llm.query(
                    msg=patch_msg,
                    system_msg=patch_sys,
                    msg_history=msg_history,
                    llm_kwargs=llm_kwargs,
                    model_sample_probs=model_sample_probs,
                    model_posterior=model_posterior,
                )
                # A reply without content can still be billed.
                if response is not None:
                    total_costs += response.cost or 0.0

                if getattr(response, "incomplete_reason", None) == APIBudgetExceeded.incomplete_reason:
                    raise APIBudgetExceeded()
                output_limit_error = _output_limit_error(response)
                if not response or not response.content:
                    error_str = output_limit_error or "LLM response content was None."

                    # Save failed attempt data
                    await self._save_patch_attempt_async(
                        generation=generation,
                        novelty_attempt=novelty_attempt,
                        resample_attempt=resample_attempt,
                        patch_attempt=patch_attempt + 1,
                        response=response,
                        error_msg=error_str,
                        patch_text=None,
                        num_applied=0,
                        patch_name=None,
                        patch_description=None,
                        success=False,
                    )

                    if output_limit_error:
                        break
                    if patch_attempt < self.evo_config.max_patch_attempts - 1:
                        patch_msg = "The previous attempt failed. Try again."
                        continue
                    else:
                        break

                # Extract patch name and description from LLM response
                patch_name = extract_between(
                    response.content, "<NAME>", "</NAME>", False
                )
                patch_description = extract_between(
                    response.content, "<DESCRIPTION>", "</DESCRIPTION>", False
                )

                # Apply patch asynchronously
                patch_dir = f"{self.results_dir}/{FOLDER_PREFIX}_{generation}"

                if self.verbose:
                    logger.info(
                        f"Applying patch with language: {self.evo_config.language}"
                    )
                    logger.info(f"Patch type for application: {patch_type}")

                # Ensure language is a string
                language_str = str(self.evo_config.language)

                result = await apply_patch_async(
                    original_str=parent_program.code,
                    patch_str=response.content,
                    patch_dir=patch_dir,
                    language=language_str,
                    patch_type=patch_type,
                    verbose=False,
                )

                (
                    modified_code,
                    num_applied,
                    output_path,
                    error_msg,
                    patch_txt,
                    patch_path,
                ) = result

                if error_msg is None and num_applied > 0:
                    # Success - generate diff summary
                    diff_summary = {}
                    if patch_path:
                        diff_summary = summarize_diff(str(patch_path))
                        original_filename = f"original.{self.lang_ext}"
                        if original_filename in diff_summary:
                            diff_summary = diff_summary[original_filename]

                    # Save successful attempt data
                    await self._save_patch_attempt_async(
                        generation=generation,
                        novelty_attempt=novelty_attempt,
                        resample_attempt=resample_attempt,
                        patch_attempt=patch_attempt + 1,
                        response=response,
                        error_msg=None,
                        patch_text=patch_txt,
                        num_applied=num_applied,
                        patch_name=patch_name,
                        patch_description=patch_description,
                        success=True,
                    )

                    meta_patch_data = {
                        "api_costs": total_costs,
                        "patch_type": patch_type,
                        "patch_name": patch_name,
                        "patch_description": patch_description,
                        "num_applied": num_applied,
                        "error_attempt": None,
                        "diff_summary": diff_summary,
                        "novelty_attempt": novelty_attempt,
                        "resample_attempt": resample_attempt,
                        "patch_attempt": patch_attempt + 1,
                        "system_prompt_id": current_prompt_id,  # Track evolved prompt
                        **llm_kwargs,
                        "llm_result": response.to_dict() if response else None,
                    }

                    # Print metadata table for successful patches
                    if self.verbose:
                        self._print_metadata_table(meta_patch_data, generation)

                    # Update LLM selection: cost and outcome. Noted last, so a
                    # proposal that breaks above does not count as delivered.
                    if self.llm_selection is not None:
                        self.llm_selection.update_cost(arm=model_name, cost=total_costs)
                        self._proposal_delivered(model_name)
                    return patch_txt, meta_patch_data, True
                else:
                    # Failure, try again
                    error_str = error_msg or "No changes applied"
                    # modified_code is None when no patch function gave a
                    # verdict on the answer (see apply_patch_async). A parent
                    # without an editable region fails every patch, whatever
                    # the answer says.
                    if modified_code is not None and has_editable_region(
                        parent_program.code
                    ):
                        answer_rejected = True

                    # Save failed attempt data
                    await self._save_patch_attempt_async(
                        generation=generation,
                        novelty_attempt=novelty_attempt,
                        resample_attempt=resample_attempt,
                        patch_attempt=patch_attempt + 1,
                        response=response,
                        error_msg=error_str,
                        patch_text=patch_txt,
                        num_applied=num_applied,
                        patch_name=patch_name,
                        patch_description=patch_description,
                        success=False,
                    )

                    patch_msg = f"The previous edit was not successful. Error: {error_str}\n\nTry again."
                    msg_history = (
                        response.new_msg_history
                        if hasattr(response, "new_msg_history")
                        else []
                    )

            # All attempts failed
            meta_patch_data = {
                "api_costs": total_costs,
                "patch_type": patch_type,
                "patch_name": patch_name if "patch_name" in locals() else None,
                "patch_description": patch_description
                if "patch_description" in locals()
                else None,
                "error_attempt": "Max attempts reached without successful patch",
                "last_error_msg": error_str if "error_str" in locals() else None,
                "novelty_attempt": novelty_attempt,
                "resample_attempt": resample_attempt,
                "patch_attempt": patch_attempt + 1,
                "system_prompt_id": current_prompt_id,  # Track evolved prompt
                **llm_kwargs,
                "llm_result": response.to_dict() if "response" in locals() and response else None,
                "non_retryable": bool(output_limit_error),
                # Whether a patch function turned an answer of this request
                # down, and the parent had a region to edit: the answer is why
                # there is no program. False for a request nothing answered
                # and for a patch step that failed on its own.
                "answer_rejected": answer_rejected,
            }

            # No usable patch: a failed proposal for the LLM selection. Its
            # bill is no cost observation, so update_cost is not called.
            if self.llm_selection is not None:
                self._proposal_failed(model_name, total_costs)
            return None, meta_patch_data, False

        except asyncio.CancelledError as exc:
            self.prompt_sampler.task_sys_msg = original_task_sys_msg
            if total_costs > 0:
                raise cancellation_with_cost(exc, total_costs) from exc
            raise

        except APIBudgetExceeded as exc:
            self.prompt_sampler.task_sys_msg = original_task_sys_msg
            exc.cost += total_costs
            raise

        except LLMEndpointError as exc:
            self.prompt_sampler.task_sys_msg = original_task_sys_msg
            if self.llm_selection is not None and "model_name" in llm_kwargs:
                self._proposal_failed(
                    llm_kwargs["model_name"], total_costs + exc.cost
                )
            metadata = {
                "api_costs": total_costs + exc.cost,
                "error_attempt": str(exc),
                "non_retryable": True,
                "endpoint_error": {"status_code": exc.status_code, "code": exc.code},
                "model_name": llm_kwargs.get("model_name"),
            }
            return None, metadata, False

        except Exception as e:
            logger.error(f"Error in async patch generation: {e}")
            # Restore original task_sys_msg in case of exception
            self.prompt_sampler.task_sys_msg = original_task_sys_msg
            if self._model_refused_request(e, llm_kwargs):
                self._proposal_failed(llm_kwargs["model_name"], total_costs)
            return (
                None,
                {
                    "api_costs": total_costs if "total_costs" in locals() else 0.0,
                    "error_attempt": f"{output_limit_error} ({e})" if output_limit_error else str(e),
                    "non_retryable": bool(output_limit_error),
                    "patch_attempt": patch_attempt + 1 if "patch_attempt" in locals() else 0,
                    "system_prompt_id": current_prompt_id,
                },
                False,
            )

    async def _get_code_embedding_async(
        self, exec_fname: str
    ) -> Tuple[Optional[List[float]], float]:
        """Get code embedding asynchronously."""
        if not self.embedding_client:
            return None, 0.0

        return await get_code_embedding_async(exec_fname, self.embedding_client)

    async def _persist_program_metadata_async(self, program: Program) -> None:
        """Persist updated program metadata using a thread-local DB handle."""
        if not program.metadata:
            return

        for key in tuple(getattr(self, "_pending_cost_reconciliations", ())):
            if key[:2] == ("meta", program.id):
                await finish_cost_recording(self._reconcile_pending_cost(key))

        if hasattr(self.async_db, "update_program_metadata_async"):
            await self.async_db.update_program_metadata_async(
                program.id, dict(program.metadata)
            )
            return

        def update_metadata():
            from shinka.database import ProgramDatabase

            thread_db = ProgramDatabase(self.db.config)
            try:
                metadata_json = json.dumps(program.metadata)
                thread_db.cursor.execute(
                    "UPDATE programs SET metadata = ? WHERE id = ?",
                    (metadata_json, program.id),
                )
                thread_db.conn.commit()
            finally:
                thread_db.close()

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, update_metadata)

    def _queue_failed_db_job(
        self, job: AsyncRunningJob, *, log_prefix: str, error_message: str
    ) -> None:
        """Queue a completed job for DB retry bookkeeping."""
        job.db_retry_count += 1
        job.last_persist_error = error_message
        logger.error(
            "%s %s (retry %s/%s)",
            log_prefix,
            error_message,
            job.db_retry_count,
            self.MAX_DB_RETRY_ATTEMPTS,
        )

        if job.db_retry_count < self.MAX_DB_RETRY_ATTEMPTS:
            self.failed_jobs_for_retry[self._retry_queue_key(job)] = job
            logger.info(
                "🔄 RETRY QUEUED: Job %s (gen %s) added to retry queue",
                job.job_id,
                job.generation,
            )
            return

        # The job stays queued, and so counted as in flight, until
        # _process_single_job_safely has written its last row.
        logger.error(
            "❌ RETRY EXHAUSTED: Job %s (gen %s) exceeded max retry attempts (%s).",
            job.job_id,
            job.generation,
            self.MAX_DB_RETRY_ATTEMPTS,
        )

    @staticmethod
    def _retry_queue_key(job: AsyncRunningJob) -> str:
        """Key that keeps jobs sharing a scheduler handle apart in the retry queue."""
        return ShinkaEvolveRunner._source_job_key(job)

    async def _record_job_out_of_retries(self, job: AsyncRunningJob) -> bool:
        """Store a failed row for a job that no retry could persist.

        Returns whether this recorded the generation. A job that already has a
        row keeps it: only its maintenance is missing, which a resume applies.
        """
        diagnostic = (
            "Program evaluation failed: the finished job could not be stored after "
            f"{job.db_retry_count} attempts ({job.last_persist_error})"
        )
        try:
            try:
                code = await self._read_file_async(job.exec_fname) or ""
            except Exception:
                code = ""
            now = time.time()
            evaluation_started_at = (
                job.evaluation_started_at or job.evaluation_submitted_at
            )
            program = Program(
                id=str(uuid.uuid4()),
                code=code,
                language=self._program_language(),
                generation=job.generation,
                correct=False,
                combined_score=0.0,
                text_feedback=diagnostic,
                timestamp=datetime.now().timestamp(),
                parent_id=job.parent_id,
                archive_inspiration_ids=job.archive_insp_ids,
                top_k_inspiration_ids=job.top_k_insp_ids,
                code_diff=job.code_diff,
                embedding=job.code_embedding or [],
                system_prompt_id=(job.meta_patch_data or {}).get("system_prompt_id"),
                metadata=with_pipeline_timing(
                    {
                        **(job.meta_patch_data or {}),
                        "embed_cost": job.embed_cost,
                        "novelty_cost": job.novelty_cost,
                        "stdout_log": "",
                        "stderr_log": diagnostic,
                        "results_missing": True,
                        "evaluation_failed": True,
                        "safe_processing": False,
                        "source_job_id": self._source_job_key(job),
                        "source_generation": job.generation,
                    },
                    pipeline_started_at=job.proposal_started_at,
                    sampling_started_at=job.proposal_started_at,
                    sampling_finished_at=evaluation_started_at,
                    evaluation_started_at=evaluation_started_at,
                    evaluation_finished_at=job.results_retrieved_at or now,
                    postprocess_started_at=now,
                    postprocess_finished_at=now,
                ),
            )
            recorded = await asyncio.wait_for(
                self.async_db.add_program_async(
                    program,
                    parent_id=job.parent_id,
                    archive_insp_ids=job.archive_insp_ids,
                    top_k_insp_ids=job.top_k_insp_ids,
                    code_diff=job.code_diff,
                    meta_patch_data=job.meta_patch_data,
                    code_embedding=job.code_embedding,
                    embed_cost=job.embed_cost,
                    verbose=self.verbose,
                    defer_maintenance=True,
                ),
                timeout=90.0,
            )
        except Exception as e:
            logger.error(
                "❌ JOB LOST: Job %s (gen %s) could not be recorded as failed: %s",
                job.job_id,
                job.generation,
                e,
            )
            return False
        if recorded:
            logger.error(
                "Recorded job %s (gen %s) as failed program %s",
                job.job_id,
                job.generation,
                program.id,
            )
        else:
            logger.error(
                "Job %s (gen %s) is already stored; leaving its row as it is",
                job.job_id,
                job.generation,
            )
        return recorded

    async def _persist_failed_generation(
        self,
        *,
        generation: int,
        exec_fname: str,
        proposal_started_at: float,
        sampling_worker_id: Optional[int],
        active_proposals_at_start: int,
        parent_program: Optional[Program],
        archive_programs: List[Program],
        top_k_programs: List[Program],
        code_diff: Optional[str],
        meta_patch_data: Optional[Dict[str, Any]],
        code_embedding: Optional[List[float]],
        embed_cost: float,
        novelty_cost: float,
        api_costs: float,
        failure_stage: str,
        failure_reason: str,
    ) -> Optional[Program]:
        """Persist a pre-evaluation failure as an incorrect program row."""
        sampling_finished_at = time.time()
        postprocess_started_at = sampling_finished_at
        postprocess_finished_at = postprocess_started_at
        source_job_id = f"failed:{failure_stage}:{generation}"
        try:
            exec_path = Path(exec_fname)
            code = ""
            if exec_path.exists():
                code = await self._read_file_async(exec_fname) or ""
            failure_class = self._classify_failed_proposal(
                failure_stage=failure_stage,
                failure_reason=failure_reason,
                meta_patch_data=meta_patch_data,
            )
            failure_json_path, failure_payload = await self._write_failure_artifact_async(
                generation=generation,
                exec_fname=exec_fname,
                parent_program=parent_program,
                archive_programs=archive_programs,
                top_k_programs=top_k_programs,
                meta_patch_data=meta_patch_data,
                embed_cost=embed_cost,
                novelty_cost=novelty_cost,
                api_costs=api_costs,
                failure_stage=failure_stage,
                failure_class=failure_class,
                failure_reason=failure_reason,
                code_embedding=code_embedding,
                proposal_started_at=proposal_started_at,
                sampling_worker_id=sampling_worker_id,
                active_proposals_at_start=active_proposals_at_start,
            )
            metadata = with_pipeline_timing(
                {
                    **(meta_patch_data or {}),
                    "node_kind": "failed_proposal",
                    "api_costs": api_costs,
                    "embed_cost": embed_cost,
                    "novelty_cost": novelty_cost,
                    "failure_stage": failure_stage,
                    "failure_class": failure_class,
                    "failure_reason": failure_reason,
                    "failure_persisted": True,
                    "results_missing": True,
                    "safe_processing": False,
                    "downstream_eval_submitted": False,
                    "failure_json_path": failure_json_path,
                    "generated_code_available": bool(code.strip()),
                    "failure_artifacts": failure_payload.get("artifacts", {}),
                    "source_job_id": source_job_id,
                    "source_generation": generation,
                    "stdout_log": "",
                    "stderr_log": failure_reason,
                    "sampling_worker_id": sampling_worker_id,
                    "evaluation_worker_id": None,
                    "postprocess_worker_id": None,
                    "active_proposals_at_start": active_proposals_at_start,
                    "running_eval_jobs_at_submit": 0,
                    "timeline_lane_mode": "pool_slots",
                    "sampling_worker_capacity": self.max_proposal_jobs,
                    "evaluation_worker_capacity": self.max_evaluation_jobs,
                    "postprocess_worker_capacity": self.max_db_workers,
                },
                pipeline_started_at=proposal_started_at,
                sampling_started_at=proposal_started_at,
                sampling_finished_at=sampling_finished_at,
                evaluation_started_at=sampling_finished_at,
                evaluation_finished_at=sampling_finished_at,
                postprocess_started_at=postprocess_started_at,
                postprocess_finished_at=postprocess_finished_at,
            )
            program = Program(
                id=str(uuid.uuid4()),
                code=code,
                language=self._program_language(),
                generation=generation,
                correct=False,
                combined_score=0.0,
                public_metrics={},
                private_metrics={},
                text_feedback=failure_reason,
                timestamp=datetime.now().timestamp(),
                parent_id=parent_program.id if parent_program else None,
                archive_inspiration_ids=[p.id for p in archive_programs],
                top_k_inspiration_ids=[p.id for p in top_k_programs],
                code_diff=code_diff,
                embedding=code_embedding or [],
                system_prompt_id=(meta_patch_data or {}).get("system_prompt_id"),
                metadata=metadata,
            )

            await self.async_db.add_program_async(
                program,
                parent_id=program.parent_id,
                archive_insp_ids=program.archive_inspiration_ids,
                top_k_insp_ids=program.top_k_inspiration_ids,
                code_diff=program.code_diff,
                meta_patch_data=meta_patch_data,
                code_embedding=program.embedding,
                embed_cost=embed_cost,
                verbose=self.verbose,
                defer_maintenance=True,
            )

            await self._update_completed_generations()
            self._log_wandb_population_progress()
            self._record_progress()
            self.slot_available.set()
            self._log_program_to_wandb(program)
            logger.info(
                "Persisted failed generation %s as incorrect program %s (%s)",
                generation,
                program.id,
                failure_stage,
            )
            return program
        except Exception as e:
            logger.error(
                "Failed to persist failed generation %s (%s): %r",
                generation,
                failure_stage,
                e,
            )
            return None

    def _program_language(self) -> str:
        """Language stored on program rows, which selects their complexity analysis."""
        evo_config = getattr(self, "evo_config", None)
        return str(getattr(evo_config, "language", None) or "python")

    @staticmethod
    def _source_job_key(job: AsyncRunningJob) -> str:
        """Identify one submitted job across sessions and across its own retries.

        A scheduler handle alone repeats: a local job is named by its PID, which a
        later session can be handed again.
        """
        return (
            f"{job.job_id}|gen={job.generation}"
            f"|submitted={job.evaluation_submitted_at!r}"
        )

    @staticmethod
    def _evaluator_exit_status(job: AsyncRunningJob) -> Optional[int]:
        """Exit status of a finished local evaluator. Slurm handles carry none."""
        exit_status = getattr(job.job_id, "returncode", None)
        return exit_status if type(exit_status) is int else None

    def _runner_stop_note(
        self, job: AsyncRunningJob, exit_status: Optional[int]
    ) -> str:
        """Say when the runner, not the evaluator, ended a local evaluation.

        The time limit and hung-job detection both kill the evaluator, so it
        was the runner if a signal ended a job that had outrun its limit.
        """
        if exit_status is None or exit_status >= 0:
            return ""
        limit = self._get_evaluation_runtime_limit_seconds()
        started_at = (
            job.evaluation_started_at or job.evaluation_submitted_at or job.start_time
        )
        runtime = (job.completion_detected_at or time.time()) - started_at
        if limit is None or runtime <= limit:
            return ""
        return (
            f" (the runner stopped the evaluator after {runtime:.0f}s; "
            f"its runtime limit is {limit:g}s)"
        )

    _RESULTS_READ_TIMEOUT_SECONDS = 30.0

    def _result_read(self, job: AsyncRunningJob, source_job_id: str) -> asyncio.Future:
        """Return the job's results read, starting it on first use.

        A read that outlasts its timeout keeps its scheduler thread, so a retry
        waits on the same read instead of occupying another thread.
        """
        reads = getattr(self, "_result_reads", None)
        if reads is None:
            reads = self._result_reads = {}
        if source_job_id not in reads:
            reads[source_job_id] = asyncio.ensure_future(
                self.scheduler.get_job_results_async(job.job_id, job.results_dir)
            )
        return reads[source_job_id]

    def _is_waiting_for_results(self, job: AsyncRunningJob) -> bool:
        """Whether the job's results read is still running and still given time."""
        read = getattr(self, "_result_reads", {}).get(self._source_job_key(job))
        return (
            read is not None
            and not read.done()
            and job.results_wait_deadline is not None
            and time.monotonic() < job.results_wait_deadline
        )

    async def _persist_completed_job(
        self, job: AsyncRunningJob
    ) -> CompletedJobPersistResult:
        """Persist a completed evaluation job without blocking on slower side effects."""
        postprocess_worker_id = None
        source_job_id = self._source_job_key(job)
        try:
            logger.info(
                f"🔄 SAFE PROCESSING: Starting job {job.job_id} (gen {job.generation})"
            )

            if job.discard_if_completed:
                logger.info(
                    f"⏭️  DISCARD SURPLUS: Skipping persistence for {job.job_id} "
                    f"(gen {job.generation}) after target was already reached"
                )
                return CompletedJobPersistResult(job=job, success=True)

            # The evaluation ended when it was first seen finished, however long
            # reading and storing its results goes on to take.
            if job.completion_detected_at is None:
                job.completion_detected_at = time.time()

            # Get job results with timeout to prevent hanging. Only the pass
            # that starts a read waits for it: a read that outlasts the wait
            # keeps running and later passes look in on it, so one stuck read
            # cannot hold up the monitor again.
            results = None
            retrieval_failure = None
            starts_read = source_job_id not in getattr(self, "_result_reads", ())
            read = self._result_read(job, source_job_id)
            read_timeout = self._RESULTS_READ_TIMEOUT_SECONDS
            read_patience = read_timeout * self.MAX_DB_RETRY_ATTEMPTS
            if starts_read:
                job.results_wait_deadline = time.monotonic() + read_patience
            try:
                results = await asyncio.wait_for(
                    asyncio.shield(read), timeout=read_timeout if starts_read else 0
                )
                logger.info(
                    f"📂 RESULTS: Got results for {job.job_id}: {results is not None}"
                )
            except Exception as exc:
                # The evaluation itself may be fine, so give the read another
                # chance first. After that the generation is recorded as failed.
                if read.done() and read.exception() is None:
                    results = read.result()  # It finished as the wait ran out.
                elif read.done():
                    retrieval_failure = f"failed ({type(exc).__name__}): {exc}"
                    self._queue_failed_db_job(
                        job,
                        log_prefix="❌ RESULTS ERROR:",
                        error_message=(
                            f"Getting results for {job.job_id} {retrieval_failure}"
                        ),
                    )
                    if job.db_retry_count < self.MAX_DB_RETRY_ATTEMPTS:
                        # The next attempt starts the read afresh.
                        self._result_reads.pop(source_job_id, None)
                        return CompletedJobPersistResult(job=job, success=False)
                elif self._is_waiting_for_results(job):
                    if starts_read:
                        logger.error(
                            f"❌ RESULTS ERROR: No results for {job.job_id} (gen "
                            f"{job.generation}) after {read_timeout:g}s; waiting "
                            f"up to {read_patience:g}s in all"
                        )
                        await self._record_generation_event(
                            generation=job.generation,
                            status="results_timeout",
                            source_job_id=job.job_id,
                        )
                    self.failed_jobs_for_retry[self._retry_queue_key(job)] = job
                    return CompletedJobPersistResult(job=job, success=False)
                else:
                    retrieval_failure = f"timed out after {read_patience:g}s"
                    logger.error(
                        f"❌ RESULTS ERROR: Getting results for {job.job_id} (gen "
                        f"{job.generation}) {retrieval_failure}; giving up"
                    )
                    read.cancel()
            self._result_reads.pop(source_job_id, None)
            if job.results_retrieved_at is None:
                job.results_retrieved_at = time.time()
                # Storing the row gets its own attempts, whatever the read took.
                job.db_retry_count = 0
            evaluation_finished_at = (
                job.completion_detected_at or job.results_retrieved_at
            )
            await self._release_evaluation_slot_once(job)
            postprocess_worker_id = await self.postprocess_slot_pool.acquire()
            db_workers_in_use_at_postprocess_start = self.postprocess_slot_pool.in_use
            postprocess_started_at = time.time()

            # Always create a program entry, even if results are missing
            rejected_results = None
            if results:
                exit_status = self._evaluator_exit_status(job)
                try:
                    evaluation = validate_evaluation_results(
                        results, exit_status=exit_status
                    )
                except ValueError as exc:
                    evaluation = failed_evaluation(
                        f"Program evaluation failed: {exc}"
                        + self._runner_stop_note(job, exit_status),
                        results,
                    )
                    # Kept so a rejected verdict can be looked up and restored.
                    rejected_results = {
                        "correct": results.get("correct"),
                        "metrics": results.get("metrics"),
                        "exit_status": exit_status,
                    }
                stdout_log = truncate_log_tail(
                    results.get("stdout_log", ""),
                    self.db_config.max_stdout_log_chars,
                )
                stderr_log = results.get("stderr_log", "")
            else:
                # Handle missing results - don't lose the job!
                evaluation = failed_evaluation(
                    "Program evaluation failed: results could not be retrieved"
                    + (f" (reading them {retrieval_failure})" if retrieval_failure else "")
                )
                stdout_log = ""
                stderr_log = ""

            if evaluation.diagnostic is not None:
                logger.warning(
                    "⚠️  %s (gen %s): %s",
                    job.job_id,
                    job.generation,
                    evaluation.diagnostic,
                )
                stderr_log = "\n".join(
                    filter(None, (stderr_log.rstrip(), evaluation.diagnostic))
                )
            logger.info(
                f"📊 RESULTS: {job.job_id} correct={evaluation.correct}, "
                f"score={evaluation.combined_score}"
            )

            # Extract system_prompt_id from meta_patch_data
            system_prompt_id = None
            if job.meta_patch_data:
                system_prompt_id = job.meta_patch_data.get("system_prompt_id")

            # Create program from results (or defaults if results missing)
            evaluation_started_at = (
                job.evaluation_started_at or job.evaluation_submitted_at
            )
            program = Program(
                id=str(uuid.uuid4()),
                code=await self._read_file_async(job.exec_fname) or "",
                language=self._program_language(),
                generation=job.generation,
                correct=evaluation.correct,
                combined_score=evaluation.combined_score,
                public_metrics=evaluation.public_metrics,
                private_metrics=evaluation.private_metrics,
                text_feedback=evaluation.text_feedback,
                timestamp=datetime.now().timestamp(),
                parent_id=job.parent_id,
                archive_inspiration_ids=job.archive_insp_ids,
                top_k_inspiration_ids=job.top_k_insp_ids,
                code_diff=job.code_diff,
                embedding=job.code_embedding or [],
                system_prompt_id=system_prompt_id,  # Track evolved prompt
                metadata=with_pipeline_timing(
                    {
                        **(job.meta_patch_data or {}),
                        "embed_cost": job.embed_cost,
                        "novelty_cost": job.novelty_cost,
                        "stdout_log": stdout_log,
                        "stderr_log": stderr_log,
                        "results_missing": not results,
                        **({"evaluation_failed": True} if evaluation.failed else {}),
                        **(
                            {"rejected_evaluation": rejected_results}
                            if rejected_results
                            else {}
                        ),
                        "safe_processing": True,
                        "postprocess_db_maintenance_applied": False,
                        "source_job_id": source_job_id,
                        "source_generation": job.generation,
                        "timeline_lane_mode": "pool_slots",
                        "sampling_worker_id": job.sampling_worker_id,
                        "evaluation_worker_id": job.evaluation_worker_id,
                        "postprocess_worker_id": postprocess_worker_id,
                        "active_proposals_at_start": job.active_proposals_at_start,
                        "running_eval_jobs_at_submit": job.running_eval_jobs_at_submit,
                        "db_workers_in_use_at_postprocess_start": db_workers_in_use_at_postprocess_start,
                        "sampling_worker_capacity": self.max_proposal_jobs,
                        "evaluation_worker_capacity": self.max_evaluation_jobs,
                        "postprocess_worker_capacity": self.max_db_workers,
                    },
                    pipeline_started_at=job.proposal_started_at,
                    sampling_started_at=job.proposal_started_at,
                    sampling_finished_at=evaluation_started_at,
                    evaluation_started_at=evaluation_started_at,
                    evaluation_finished_at=evaluation_finished_at,
                    postprocess_started_at=postprocess_started_at,
                    postprocess_finished_at=postprocess_started_at,
                ),
            )

            # Add to database with timeout protection
            logger.info(
                f"💾 DB ADD: Adding program to database for {job.job_id} (gen {job.generation})..."
            )

            try:
                added = await asyncio.wait_for(
                    self.async_db.add_program_async(
                        program,
                        parent_id=job.parent_id,
                        archive_insp_ids=job.archive_insp_ids,
                        top_k_insp_ids=job.top_k_insp_ids,
                        code_diff=job.code_diff,
                        meta_patch_data=job.meta_patch_data,
                        code_embedding=job.code_embedding,
                        embed_cost=job.embed_cost,
                        verbose=self.verbose,
                        defer_maintenance=True,
                    ),
                    timeout=90.0,  # 90 second timeout for DB operations
                )
                if added:
                    logger.info(
                        f"✅ DB SUCCESS: Program {program.id} successfully added to database for {job.job_id} (gen {job.generation})"
                    )
                else:
                    existing_program = None
                    if hasattr(self.async_db, "get_program_by_source_job_id_async"):
                        existing_program = (
                            await self.async_db.get_program_by_source_job_id_async(
                                source_job_id
                            )
                        )
                    if (
                        existing_program is not None
                        and existing_program.generation != job.generation
                    ):
                        # Never let another generation's row stand in for this job.
                        logger.error(
                            "Ignoring program %s (gen %s) as the persisted row of "
                            "job %s (gen %s)",
                            existing_program.id,
                            existing_program.generation,
                            job.job_id,
                            job.generation,
                        )
                        existing_program = None

                    if existing_program is None:
                        self._queue_failed_db_job(
                            job,
                            log_prefix="⏳ DB STILL IN FLIGHT:",
                            error_message=(
                                "Program insert is still in flight for "
                                f"{job.job_id}; will retry side effects"
                            ),
                        )
                        return CompletedJobPersistResult(job=job, success=False)

                    postprocess_finished_at = time.time()
                    existing_metadata = existing_program.metadata or {}
                    existing_program.metadata = with_pipeline_timing(
                        existing_metadata,
                        pipeline_started_at=float(
                            existing_metadata.get(
                                "pipeline_started_at", job.proposal_started_at
                            )
                        ),
                        sampling_started_at=float(
                            existing_metadata.get(
                                "sampling_started_at", job.proposal_started_at
                            )
                        ),
                        sampling_finished_at=float(
                            existing_metadata.get(
                                "sampling_finished_at", evaluation_started_at
                            )
                        ),
                        evaluation_started_at=float(
                            existing_metadata.get(
                                "evaluation_started_at", evaluation_started_at
                            )
                        ),
                        evaluation_finished_at=float(
                            existing_metadata.get(
                                "evaluation_finished_at", evaluation_finished_at
                            )
                        ),
                        postprocess_started_at=float(
                            existing_metadata.get(
                                "postprocess_started_at", postprocess_started_at
                            )
                        ),
                        postprocess_finished_at=max(
                            float(
                                existing_metadata.get(
                                    "postprocess_finished_at", postprocess_started_at
                                )
                            ),
                            postprocess_finished_at,
                        ),
                    )
                    self._record_oversubscription_timing_sample(
                        existing_program.metadata or {}
                    )

                    if (existing_program.metadata or {}).get(
                        "postprocess_side_effects_applied"
                    ):
                        logger.info(
                            "⏭️  SKIP DUPLICATE SIDE EFFECTS: Job %s already fully processed",
                            job.job_id,
                        )
                        return CompletedJobPersistResult(job=job, success=True)

                    logger.info(
                        "♻️  REUSE DUPLICATE ROW: Job %s already persisted as program %s",
                        job.job_id,
                        existing_program.id,
                    )
                    return CompletedJobPersistResult(
                        job=job,
                        success=True,
                        persisted_event=self._make_persisted_event(
                            job=job,
                            program=existing_program,
                            evaluation_finished_at=float(
                                (existing_program.metadata or {}).get(
                                    "evaluation_finished_at", evaluation_finished_at
                                )
                            ),
                            postprocess_started_at=float(
                                (existing_program.metadata or {}).get(
                                    "postprocess_started_at", postprocess_started_at
                                )
                            ),
                            postprocess_finished_at=float(
                                (existing_program.metadata or {}).get(
                                    "postprocess_finished_at",
                                    postprocess_finished_at,
                                )
                            ),
                        ),
                    )

            except asyncio.TimeoutError:
                self._queue_failed_db_job(
                    job,
                    log_prefix="❌ DB TIMEOUT:",
                    error_message=(
                        f"Adding program to database for {job.job_id} timed out"
                    ),
                )
                return CompletedJobPersistResult(job=job, success=False)
            except Exception as e:
                self._queue_failed_db_job(
                    job,
                    log_prefix="❌ DB ERROR:",
                    error_message=(
                        f"Failed to add program to database for {job.job_id}: {e}"
                    ),
                )
                return CompletedJobPersistResult(job=job, success=False)

            postprocess_finished_at = time.time()
            program.metadata = with_pipeline_timing(
                program.metadata,
                pipeline_started_at=job.proposal_started_at,
                sampling_started_at=job.proposal_started_at,
                sampling_finished_at=evaluation_started_at,
                evaluation_started_at=evaluation_started_at,
                evaluation_finished_at=evaluation_finished_at,
                postprocess_started_at=postprocess_started_at,
                postprocess_finished_at=postprocess_finished_at,
            )
            self._record_oversubscription_timing_sample(program.metadata or {})

            return CompletedJobPersistResult(
                job=job,
                success=True,
                persisted_event=self._make_persisted_event(
                    job=job,
                    program=program,
                    evaluation_finished_at=evaluation_finished_at,
                    postprocess_started_at=postprocess_started_at,
                    postprocess_finished_at=postprocess_finished_at,
                ),
            )

        except Exception as e:
            logger.error(
                f"❌ CRITICAL: Exception in safe processing for job {job.job_id} (gen {job.generation}): {e}"
            )
            logger.error(
                f"   Job details: exec_fname={job.exec_fname}, results_dir={job.results_dir}"
            )
            # A retry reuses the row if the insert already happened.
            self._queue_failed_db_job(
                job,
                log_prefix="❌ PERSIST ERROR:",
                error_message=f"Persisting {job.job_id} failed: {e}",
            )
            return CompletedJobPersistResult(job=job, success=False)
        finally:
            await self._release_evaluation_slot_once(job)
            await self.postprocess_slot_pool.release(postprocess_worker_id)

    async def _apply_persisted_program_side_effects(
        self, persisted_event: PersistedProgramEvent
    ) -> None:
        """Apply slower post-persistence side effects for one completed program."""
        job = persisted_event.job
        program = persisted_event.program
        apply_started_at = time.time()
        metadata_persist_needed = False
        side_effects_completed = False

        try:
            if hasattr(self.async_db, "run_program_maintenance_async"):
                await self.async_db.run_program_maintenance_async(
                    program,
                    verbose=self.verbose,
                )

            system_prompt_id = None
            if job.meta_patch_data:
                system_prompt_id = job.meta_patch_data.get("system_prompt_id")

            # Update prompt fitness if prompt evolution is enabled
            if system_prompt_id and self.evo_config.evolve_prompts:
                prompt_lock = getattr(self, "_prompt_side_effect_lock", None)
                if prompt_lock is None:
                    prompt_lock = asyncio.Lock()
                    self._prompt_side_effect_lock = prompt_lock
                async with prompt_lock:
                    parent_score = 0.0
                    if job.parent_id:
                        parent_program = await self.async_db.get_async(job.parent_id)
                        if parent_program:
                            parent_score = parent_program.combined_score or 0.0

                    program_score = program.combined_score or 0.0
                    improvement = program_score - parent_score
                    await self._update_prompt_fitness(
                        system_prompt_id,
                        program.id,
                        program_score=program_score,
                        improvement=improvement,
                        correct=program.correct,
                    )
                    await self._maybe_evolve_prompt()

            if self.meta_summarizer:
                try:
                    meta_lock = getattr(self, "_meta_side_effect_lock", None)
                    if meta_lock is None:
                        meta_lock = asyncio.Lock()
                        self._meta_side_effect_lock = meta_lock
                    async with meta_lock:
                        self.meta_summarizer.add_evaluated_program(program)

                        if self.meta_summarizer.should_update_meta(
                            self.evo_config.meta_rec_interval
                        ):
                            logger.info("Updating meta memory...")
                            best_program = await self.async_db.get_best_program_async()
                            # Use async meta summarizer for non-blocking meta analysis
                            (
                                updated_recs,
                                meta_cost,
                            ) = await self._update_meta_memory(program, best_program)
                            if meta_cost > 0:
                                metadata_persist_needed = True
                            if updated_recs:
                                await self.meta_summarizer.write_meta_output_async(
                                    str(self.results_dir)
                                )
                except Exception as e:
                    logger.warning(f"Meta summarizer error for {job.job_id}: {e}")
                    # Don't fail the whole job for meta summarizer issues

            # Update LLM selection
            if self.llm_selection is not None and "model_name" in (
                program.metadata or {}
            ):
                try:
                    parent = None
                    if program.parent_id:
                        parent = await self.async_db.get_async(program.parent_id)
                    baseline = parent.combined_score if parent else None
                    reward = program.combined_score if program.correct else None
                    model_name = program.metadata["model_name"]
                    self.llm_selection.update(
                        arm=model_name, reward=reward, baseline=baseline
                    )
                    if self.verbose:
                        self.llm_selection.print_summary(console=self.console)
                except Exception as e:
                    logger.warning(f"LLM selection update error for {job.job_id}: {e}")
                    # Don't fail the whole job for LLM selection issues

            # Update best solution
            try:
                await self._update_best_solution_async()
            except Exception as e:
                logger.warning(f"Best solution update error for {job.job_id}: {e}")
                # Don't fail the whole job for best solution update issues

            side_effects_completed = True

        finally:
            if side_effects_completed:
                base_metadata = program.metadata or {}
                program.metadata = with_pipeline_timing(
                    base_metadata,
                    pipeline_started_at=float(
                        base_metadata.get("pipeline_started_at", job.proposal_started_at)
                    ),
                    sampling_started_at=float(
                        base_metadata.get("sampling_started_at", job.proposal_started_at)
                    ),
                    sampling_finished_at=float(
                        base_metadata.get(
                            "sampling_finished_at",
                            job.evaluation_started_at
                            or job.evaluation_submitted_at
                            or job.proposal_started_at,
                        )
                    ),
                    evaluation_started_at=float(
                        base_metadata.get(
                            "evaluation_started_at",
                            job.evaluation_started_at
                            or job.evaluation_submitted_at
                            or job.proposal_started_at,
                        )
                    ),
                    evaluation_finished_at=float(
                        base_metadata.get(
                            "evaluation_finished_at",
                            persisted_event.evaluation_finished_at,
                        )
                    ),
                    postprocess_started_at=float(
                        base_metadata.get(
                            "postprocess_started_at",
                            persisted_event.postprocess_started_at,
                        )
                    ),
                    postprocess_finished_at=max(
                        float(
                            base_metadata.get(
                                "postprocess_finished_at",
                                persisted_event.postprocess_finished_at,
                            )
                        ),
                        float(persisted_event.postprocess_finished_at),
                    ),
                )
                program.metadata = with_side_effect_timing(
                    program.metadata,
                    apply_started_at=apply_started_at,
                    apply_finished_at=time.time(),
                )
                program.metadata["postprocess_side_effects_applied"] = True
                metadata_persist_needed = True
            if metadata_persist_needed:
                try:
                    await self._persist_program_metadata_async(program)
                except Exception as e:
                    logger.warning(
                        f"Apply-stage metadata persistence error for {job.job_id}: {e}"
                    )

        self._log_program_to_wandb(program)
        logger.info(
            "✅ JOB COMPLETE: Finished processing %s - program %s added (gen %s)",
            job.job_id,
            program.id,
            job.generation,
        )

    def _make_persisted_event(
        self,
        job: AsyncRunningJob,
        program: Program,
        evaluation_finished_at: float,
        postprocess_started_at: float,
        postprocess_finished_at: float,
    ) -> PersistedProgramEvent:
        """Construct a persisted-program event for follow-up side effects."""
        return PersistedProgramEvent(
            job=job,
            program=program,
            evaluation_finished_at=evaluation_finished_at,
            postprocess_started_at=postprocess_started_at,
            postprocess_finished_at=postprocess_finished_at,
        )

    async def _mark_completed_jobs_detected(
        self, completed_jobs: List[AsyncRunningJob]
    ) -> None:
        """Stamp completion time and free eval slots before slower persistence."""
        detected_at = time.time()
        for job in completed_jobs:
            if job.completion_detected_at is None:
                job.completion_detected_at = detected_at
            await self._release_evaluation_slot_once(job)
        self.slot_available.set()

    def _get_completed_job_work_count(self) -> int:
        """Return queued completed-job persistence work plus the active batch."""
        pending = int(getattr(self, "_completed_jobs_pending", 0) or 0)
        if pending > 0:
            return pending
        return int(hasattr(self, "processing_lock") and self.processing_lock.locked())

    def _schedule_completed_jobs_for_processing(
        self, completed_jobs: List[AsyncRunningJob]
    ) -> None:
        """Persist completed jobs in the background without blocking monitoring."""
        if not completed_jobs:
            return

        self._completed_jobs_pending = int(
            getattr(self, "_completed_jobs_pending", 0)
        ) + len(completed_jobs)
        if getattr(self, "_completed_job_batch_tasks", None) is None:
            self._completed_job_batch_tasks = set()
        task = asyncio.create_task(
            self._process_completed_job_batch(completed_jobs),
            name=(
                "completed_job_batch_"
                + "_".join(str(job.generation) for job in completed_jobs[:3])
            ),
        )
        self._completed_job_batch_tasks.add(task)

        def _cleanup(finished_task: asyncio.Task) -> None:
            self._completed_job_batch_tasks.discard(finished_task)
            try:
                exc = finished_task.exception()
            except asyncio.CancelledError:
                return
            if exc is not None:
                logger.error("Completed-job batch task failed: %s", exc)

        task.add_done_callback(_cleanup)

    async def _process_completed_job_batch(
        self, completed_jobs: List[AsyncRunningJob]
    ) -> None:
        """Serialize batch persistence while allowing the monitor to keep polling."""
        old_retry_count = len(self.failed_jobs_for_retry)
        old_completed = self.completed_generations
        try:
            async with self.processing_lock:
                self._mark_surplus_completed_jobs_for_discard(completed_jobs)
                await self._process_completed_jobs_safely(completed_jobs)
                await self._update_completed_generations()
                self._log_wandb_population_progress()
                self.slot_available.set()
        finally:
            self._completed_jobs_pending = max(
                0,
                int(getattr(self, "_completed_jobs_pending", 0))
                - len(completed_jobs),
            )

        self._record_progress()

        if not self.verbose:
            return

        if self.completed_generations != old_completed:
            if self.evo_config.max_api_costs is not None:
                cost_str = (
                    f"${self.total_api_cost:.4f}/"
                    f"${self.evo_config.max_api_costs:.2f}"
                )
                cost_pct = (
                    self.total_api_cost / self.evo_config.max_api_costs
                ) * 100
                cost_info = f" (cost: {cost_str}, {cost_pct:.1f}%)"
            else:
                cost_info = f" (cost: ${self.total_api_cost:.4f})"

            logger.info(
                f"✅ Completed generations updated: "
                f"{old_completed} -> {self.completed_generations}{cost_info}"
            )
            return

        retry_count = len(self.failed_jobs_for_retry)
        new_retries = retry_count - old_retry_count
        running_count = len(self.running_jobs)
        at_target = self.completed_generations >= self.evo_config.num_generations

        if at_target:
            logger.debug(
                f"📊 Completed generations at target: {self.completed_generations}"
            )
        elif new_retries > 0:
            if self.evo_config.max_api_costs is not None:
                cost_str = (
                    f"${self.total_api_cost:.4f}/"
                    f"${self.evo_config.max_api_costs:.2f}"
                )
                cost_pct = (
                    self.total_api_cost / self.evo_config.max_api_costs
                ) * 100
                cost_info = f", cost: {cost_str} ({cost_pct:.1f}%)"
            else:
                cost_info = f", cost: ${self.total_api_cost:.4f}"

            logger.info(
                f"📊 Completed generations: "
                f"{self.completed_generations} "
                f"({new_retries} new jobs in retry queue, "
                f"{retry_count} total pending retry{cost_info})"
            )
        elif retry_count > 0 or running_count > 0:
            logger.debug(
                f"📊 Completed generations: "
                f"{self.completed_generations} "
                f"(running={running_count}, retry={retry_count})"
            )
        else:
            logger.warning(
                f"⚠️  Completed generations unchanged after processing jobs: "
                f"{self.completed_generations}"
            )

    async def _wait_for_completed_job_batches(self) -> None:
        """Wait until all queued completed-job persistence batches have drained."""
        while getattr(self, "_completed_job_batch_tasks", set()):
            tasks = list(self._completed_job_batch_tasks)
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _cancel_completed_job_batches(self) -> None:
        """Cancel background completed-job persistence during exceptional shutdown."""
        tasks = list(getattr(self, "_completed_job_batch_tasks", set()))
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._completed_job_batch_tasks.clear()
        self._completed_jobs_pending = 0

    async def _ensure_background_side_effect_worker(self) -> None:
        """Start the background side-effect worker pool if needed."""
        tasks = {
            task
            for task in getattr(self, "_background_side_effect_tasks", set())
            if not task.done()
        }
        self._background_side_effect_tasks = tasks

        if getattr(self, "side_effect_event_queue", None) is None:
            self.side_effect_event_queue = asyncio.Queue()

        target_workers = max(1, int(getattr(self, "max_db_workers", 1) or 1))
        while len(tasks) < target_workers:
            task = asyncio.create_task(
                self._background_side_effect_worker_loop(),
                name=f"background_side_effects_{len(tasks) + 1}",
            )
            tasks.add(task)

        self._background_side_effect_task = next(iter(tasks), None)

    def _get_background_side_effect_work_count(self) -> int:
        """Return queued side effects plus the currently running one."""
        pending = int(getattr(self, "_background_side_effects_pending", 0) or 0)
        busy = int(getattr(self, "_background_side_effects_busy_count", 0) or 0)
        if busy == 0:
            busy = int(bool(getattr(self, "_background_side_effects_busy", False)))
        return max(pending, busy)

    async def _enqueue_background_side_effects(
        self, persisted_events: List[PersistedProgramEvent]
    ) -> None:
        """Queue persisted events so slow side effects do not block persistence."""
        if not persisted_events:
            return

        await self._ensure_background_side_effect_worker()
        self._background_side_effects_pending = int(
            getattr(self, "_background_side_effects_pending", 0)
        )

        for persisted_event in persisted_events:
            self._background_side_effects_pending += 1
            await self.side_effect_event_queue.put(persisted_event)

        logger.debug(
            "Queued %s persisted side-effect event(s); backlog=%s",
            len(persisted_events),
            self._background_side_effects_pending,
        )

    async def _background_side_effect_worker_loop(self) -> None:
        """Drain side effects in generation order without blocking completions."""
        while True:
            persisted_event = await self.side_effect_event_queue.get()
            if persisted_event is None:
                self.side_effect_event_queue.task_done()
                break

            self._background_side_effects_busy_count = (
                int(getattr(self, "_background_side_effects_busy_count", 0)) + 1
            )
            self._background_side_effects_busy = True
            try:
                await self._apply_persisted_program_side_effects(persisted_event)
                self._record_progress()
            except Exception as e:
                logger.error(
                    "❌ APPLY ERROR: Side effects failed for job %s (gen %s): %s",
                    persisted_event.job.job_id,
                    persisted_event.job.generation,
                    e,
                )
            finally:
                self._background_side_effects_busy_count = max(
                    0,
                    int(getattr(self, "_background_side_effects_busy_count", 0)) - 1,
                )
                self._background_side_effects_busy = (
                    self._background_side_effects_busy_count > 0
                )
                self._background_side_effects_pending = max(
                    0,
                    int(getattr(self, "_background_side_effects_pending", 0)) - 1,
                )
                self.side_effect_event_queue.task_done()

    async def _wait_for_background_side_effects(self) -> None:
        """Wait until the background side-effect backlog has drained."""
        queue = getattr(self, "side_effect_event_queue", None)
        if queue is None:
            return
        await queue.join()

    async def _shutdown_background_side_effect_worker(self) -> None:
        """Gracefully stop the background side-effect worker pool after draining."""
        tasks = {
            task
            for task in getattr(self, "_background_side_effect_tasks", set())
            if not task.done()
        }
        if not tasks:
            return

        await self._wait_for_background_side_effects()
        for _ in tasks:
            await self.side_effect_event_queue.put(None)
        await asyncio.gather(*tasks, return_exceptions=True)
        self._background_side_effect_tasks.clear()
        self._background_side_effect_task = None

    async def _cancel_background_side_effect_worker(self) -> None:
        """Cancel the background side-effect worker pool during exceptional shutdown."""
        tasks = list(getattr(self, "_background_side_effect_tasks", set()))
        if not tasks:
            return
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._background_side_effect_tasks.clear()
        self._background_side_effect_task = None

    async def _process_completed_jobs_safely(
        self, completed_jobs: List[AsyncRunningJob]
    ):
        """Process completed jobs inline, closer to the amd_shinka execution model."""
        successfully_processed: List[AsyncRunningJob] = []

        # The whole batch was found finished now: a job must not be charged for
        # the time the jobs ahead of it take to process.
        detected_at = time.time()
        for job in completed_jobs:
            if job.completion_detected_at is None:
                job.completion_detected_at = detected_at

        for job in completed_jobs:
            try:
                success = await self._process_single_job_safely(job)
                if success:
                    successfully_processed.append(job)
                    if str(job.job_id) in self.submitted_jobs:
                        del self.submitted_jobs[str(job.job_id)]
                else:
                    logger.error(
                        f"❌ CRITICAL: Failed to process job {job.job_id} (gen {job.generation})"
                    )
            except Exception as e:
                self._queue_failed_db_job(
                    job,
                    log_prefix="❌ CRITICAL:",
                    error_message=(
                        f"Exception processing job {job.job_id} "
                        f"(gen {job.generation}): {e}"
                    ),
                )

        logger.info(
            f"✅ Successfully processed {len(successfully_processed)}/{len(completed_jobs)} jobs"
        )

        if len(successfully_processed) < len(completed_jobs):
            failed_jobs = [
                job for job in completed_jobs if job not in successfully_processed
            ]
            queued_jobs = list(self.failed_jobs_for_retry.values())
            retrying_gens = [
                job.generation for job in failed_jobs if job in queued_jobs
            ]
            dropped_gens = [
                job.generation for job in failed_jobs if job not in queued_jobs
            ]
            logger.error(
                f"❌ FAILED JOBS: {len(failed_jobs)} jobs failed processing: "
                f"gens {retrying_gens} queued for retry, "
                f"gens {dropped_gens} out of retries"
            )

    async def _process_single_job_safely(self, job: AsyncRunningJob) -> bool:
        """Process a single job with comprehensive error handling. Returns True on success."""
        processed = await self._persist_job_and_apply_side_effects(job)
        if not processed:
            if job.db_retry_count < self.MAX_DB_RETRY_ATTEMPTS:
                return False  # Queued for another attempt.
            processed = await self._record_job_out_of_retries(job)
        self.failed_jobs_for_retry.pop(self._retry_queue_key(job), None)
        return processed

    async def _persist_job_and_apply_side_effects(self, job: AsyncRunningJob) -> bool:
        persist_result = await self._persist_completed_job(job)
        if not persist_result.success:
            return False

        if persist_result.persisted_event is None:
            return True

        persisted_event = persist_result.persisted_event
        try:
            await self._apply_persisted_program_side_effects(persisted_event)
        except Exception as e:
            metadata = persisted_event.program.metadata or {}
            if metadata.get("postprocess_db_maintenance_applied") is True:
                # The row is stored and maintained. Replaying the remaining side
                # effects would count the program twice, so only report them.
                logger.error(
                    f"❌ SIDE EFFECTS ERROR: Side effects for {job.job_id} "
                    f"(gen {job.generation}) are incomplete: {e}"
                )
                return True
            # The row is stored, but it is not in the archive or on its islands
            # until maintenance runs. A retry finds the row and applies it.
            self._queue_failed_db_job(
                job,
                log_prefix="❌ SIDE EFFECTS ERROR:",
                error_message=(
                    f"Maintenance for {job.job_id} (gen {job.generation}) "
                    f"failed: {e}"
                ),
            )
            return False
        return True

    async def _process_completed_jobs(self, completed_jobs: List[AsyncRunningJob]):
        """Legacy method - now redirects to safe processing."""
        await self._process_completed_jobs_safely(completed_jobs)

    async def _retry_failed_db_jobs(self):
        """Retry jobs that failed to write to the database.

        This method attempts to re-process jobs that completed evaluation
        successfully but failed to write to the database due to timeouts
        or errors.
        """
        # Take a snapshot of jobs to retry (avoid modification during iter). A
        # job whose results read is still running has nothing to retry yet.
        jobs_to_retry = [
            (queue_key, job)
            for queue_key, job in self.failed_jobs_for_retry.items()
            if not self._is_waiting_for_results(job)
        ]
        if not jobs_to_retry:
            return

        logger.info(
            f"🔄 RETRY: Attempting to retry {len(jobs_to_retry)} failed DB jobs"
        )

        successfully_retried = []

        for queue_key, job in jobs_to_retry:
            try:
                logger.info(
                    f"🔄 RETRY ATTEMPT: Retrying job {job.job_id} "
                    f"(gen {job.generation}) - "
                    f"attempt {job.db_retry_count + 1}/"
                    f"{self.MAX_DB_RETRY_ATTEMPTS}"
                )

                success = await self._process_single_job_safely(job)

                if success:
                    successfully_retried.append(job)
                    self.failed_jobs_for_retry.pop(queue_key, None)
                    # Also remove from submitted_jobs
                    if str(job.job_id) in self.submitted_jobs:
                        del self.submitted_jobs[str(job.job_id)]
                    await self._update_completed_generations()
                    self._log_wandb_population_progress()
                    self._record_progress()
                    self.slot_available.set()
                    logger.info(
                        f"✅ RETRY SUCCESS: Job {job.job_id} "
                        f"(gen {job.generation}) "
                        f"successfully retried and added to database"
                    )
                else:
                    # Job will either be re-queued (if retries remain)
                    # or marked as lost
                    # This is handled in _process_single_job_safely
                    pass

            except Exception as e:
                logger.error(
                    f"❌ RETRY ERROR: Exception retrying job "
                    f"{job.job_id} (gen {job.generation}): {e}"
                )
                # Keep job in retry queue for next attempt

        if successfully_retried:
            logger.info(
                f"✅ RETRY COMPLETE: Successfully retried "
                f"{len(successfully_retried)}/{len(jobs_to_retry)} jobs"
            )

        # Log remaining failed jobs
        if self.failed_jobs_for_retry:
            logger.warning(
                f"⚠️  RETRY PENDING: {len(self.failed_jobs_for_retry)} "
                f"jobs still in retry queue"
            )

    async def _count_completed_generations_from_db(self) -> int:
        """Count persisted completed generations, excluding island copies."""
        read_updates = self.async_db.get_generation_updates_async
        try:
            rowid, generation_origins = await read_updates(self._confirmed_program_rowid)
        except Exception:
            # A transient read must not leave the final completion count stale.
            logger.warning("Retrying generation progress read", exc_info=True)
            rowid, generation_origins = await read_updates(self._confirmed_program_rowid)
        budget = range(self.evo_config.num_generations)
        self._confirmed_generation_ids.update(
            gen
            for gen, original in generation_origins.items()
            if original and gen in budget
        )
        self._confirmed_program_rowid = max(self._confirmed_program_rowid, rowid)
        return len(self._confirmed_generation_ids)

    async def _get_missing_persisted_generations(self) -> List[int]:
        """Return budgeted generations without an original program row."""
        try:
            generation_origins = (
                await self.async_db.get_persisted_generation_origins_async()
            )
        except Exception:
            return []  # Diagnostic only. The budget stop must still proceed.
        return [
            gen
            for gen in range(self.evo_config.num_generations)
            if not generation_origins.get(gen)
        ]

    def _restore_resume_progress(
        self, persisted_generations: set[int], terminal_failures: set[int]
    ) -> None:
        """Restore completed work and reserve every previously settled slot."""
        budget = range(self.evo_config.num_generations)
        self._confirmed_generation_ids = {
            gen for gen in persisted_generations if gen in budget
        }
        self.completed_generations = len(self._confirmed_generation_ids)
        settled_generations = persisted_generations.union(terminal_failures)
        self._settled_resume_generations = deque(
            sorted(gen for gen in settled_generations if gen > 0 and gen in budget)
        )
        self.next_generation_to_submit = 1
        self._skip_settled_resume_generations()

    def _skip_settled_resume_generations(self) -> None:
        while (
            self._settled_resume_generations
            and self._settled_resume_generations[0] == self.next_generation_to_submit
        ):
            self._settled_resume_generations.popleft()
            self.next_generation_to_submit += 1

    def _generation_artifact_paths(self) -> Iterable[Tuple[int, Path]]:
        prefix = f"{FOLDER_PREFIX}_"
        for path in Path(self.results_dir).glob(f"{prefix}*"):
            suffix = path.name.removeprefix(prefix)
            if not suffix.isdecimal():
                continue
            generation = int(suffix)
            if suffix == str(generation) and generation < 2**63:
                yield generation, path

    def _archive_interrupted_generations(
        self, settled_generations: set[int], seed_path: Optional[Path] = None
    ) -> None:
        """Move orphan artifacts aside before the seed or proposals are restarted."""
        for generation, path in self._generation_artifact_paths():
            if (
                generation >= self.evo_config.num_generations
                or generation in settled_generations
            ):
                continue
            if path.is_symlink() or not path.is_dir():
                raise ValueError(f"Expected a generation directory at {path}")
            if seed_path is not None and seed_path.is_file() and (
                Path(os.path.abspath(seed_path)).is_relative_to(os.path.abspath(path))
                or seed_path.resolve().is_relative_to(path.resolve())
            ):
                self._save_seed_source(seed_path)

            archive = Path(mkdtemp(prefix=f".interrupted-{path.name}-", dir=path.parent))
            destination = path.rename(archive / path.name)
            logger.info(
                "Preserved interrupted generation %d at %s", generation, destination
            )

    def _saved_seed_path(self, seed_path: Path) -> Path:
        key = hashlib.sha256(os.fsencode(os.path.abspath(seed_path))).hexdigest()
        return Path(self.results_dir) / f".resume-seed-{key}"

    def _find_saved_seed(self, seed_path: Optional[Path]) -> Optional[Path]:
        if seed_path is None:
            return None
        saved_path = self._saved_seed_path(seed_path)
        if saved_path.is_file():
            return saved_path
        return seed_path if seed_path.exists() else None

    def _save_seed_source(self, seed_path: Path) -> None:
        saved_path = self._saved_seed_path(seed_path)
        if saved_path.is_file():
            return
        temporary_path = None
        try:
            with NamedTemporaryFile(dir=saved_path.parent, delete=False) as staged:
                temporary_path = Path(staged.name)
                with seed_path.open("rb") as source:
                    shutil.copyfileobj(source, staged)
                staged.flush()
                os.fsync(staged.fileno())
            temporary_path.replace(saved_path)
            if os.name != "nt":
                directory_fd = os.open(saved_path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _get_in_flight_work_count(self) -> int:
        """Return work that is expected to complete without new proposals."""
        return (
            len(self.running_jobs)
            + len(self.active_proposal_tasks)
            + len(self.failed_jobs_for_retry)
            + self._get_completed_job_work_count()
        )

    def _has_background_side_effect_work(self) -> bool:
        """Return whether background side effects are still queued or running."""
        return self._get_background_side_effect_work_count() > 0

    def _has_persistence_work_in_progress(self) -> bool:
        """Return whether persistence or retry bookkeeping is still active."""
        return self._get_in_flight_work_count() > 0

    def _get_remaining_completed_work(self) -> int:
        """Return how many completed generations are still needed."""
        return max(
            0,
            self.evo_config.num_generations
            - self.completed_generations
            - self._get_in_flight_work_count(),
        )

    def _get_remaining_generation_slots(self) -> int:
        """Return how many proposal generations can still be assigned."""
        return max(
            0,
            self.evo_config.num_generations
            - self.next_generation_to_submit
            - len(self._settled_resume_generations),
        )

    def _mark_surplus_completed_jobs_for_discard(
        self, completed_jobs: List[AsyncRunningJob]
    ) -> None:
        """Mark completed jobs beyond the target budget so they are not persisted."""
        remaining_slots = max(
            0, self.evo_config.num_generations - self.completed_generations
        )
        if remaining_slots >= len(completed_jobs):
            return

        keep_job_ids = {
            id(job)
            for job in sorted(completed_jobs, key=lambda job: job.generation)[
                :remaining_slots
            ]
        }
        discarded_generations = []
        for job in completed_jobs:
            should_discard = id(job) not in keep_job_ids
            job.discard_if_completed = should_discard
            if should_discard:
                discarded_generations.append(job.generation)

        if discarded_generations:
            logger.info(
                f"🧹 Discarding {len(discarded_generations)} completed surplus "
                f"job(s) from the current batch after reaching target: "
                f"gens {sorted(discarded_generations)}"
            )

    async def _cleanup_proposal_task_state(
        self,
        generation: int,
        task_id: str,
        sampling_worker_id: Optional[int],
    ) -> None:
        """Release proposal bookkeeping after a proposal attempt finishes."""
        self.assigned_generations.discard(generation)
        if task_id in self.active_proposal_tasks:
            del self.active_proposal_tasks[task_id]

    async def _release_evaluation_slot_once(self, job: AsyncRunningJob) -> None:
        """Release an evaluation slot at most once per job."""
        if job.evaluation_slot_released:
            return
        await self.evaluation_slot_pool.release(job.evaluation_worker_id)
        job.evaluation_slot_released = True

    async def _submit_evaluation_job_with_slot(
        self,
        exec_fname: str,
        results_dir: str,
        sampling_worker_id: Optional[int],
    ) -> tuple[Union[str, Any], int, float, float, int]:
        """Reserve an evaluation slot before submitting the evaluation job."""
        if sampling_worker_id is not None:
            await self.sampling_slot_pool.release(sampling_worker_id)

        evaluation_worker_id = await self.evaluation_slot_pool.acquire()
        submission = asyncio.ensure_future(
            self.scheduler.submit_async_nonblocking(exec_fname, results_dir)
        )
        try:
            job_id = await asyncio.shield(submission)
        except asyncio.CancelledError:
            await self._abandon_cancelled_submission(submission, evaluation_worker_id)
            raise
        except Exception:
            await self.evaluation_slot_pool.release(evaluation_worker_id)
            raise

        evaluation_submitted_at = time.time()
        evaluation_started_at = evaluation_submitted_at
        running_eval_jobs_at_submit = self.evaluation_slot_pool.in_use
        return (
            job_id,
            evaluation_worker_id,
            evaluation_submitted_at,
            evaluation_started_at,
            running_eval_jobs_at_submit,
        )

    async def _abandon_cancelled_submission(
        self, submission: "asyncio.Future[Any]", evaluation_worker_id: int
    ) -> None:
        """Cancel the job of a submission whose proposal was cancelled.

        The worker thread running ``sbatch``/``Popen`` cannot be interrupted, so
        it may still launch a job that no caller is left to track.
        """
        cancellation = asyncio.ensure_future(
            self._cancel_job_once_submitted(submission)
        )
        try:
            # Shutdown cancels a proposal more than once. The job has to be
            # cancelled all the same, or it would outlive the run untracked.
            while not cancellation.done():
                try:
                    await asyncio.shield(cancellation)
                except asyncio.CancelledError:
                    continue
        finally:
            await self.evaluation_slot_pool.release(evaluation_worker_id)

    async def _cancel_job_once_submitted(
        self, submission: "asyncio.Future[Any]"
    ) -> None:
        try:
            job_id = await submission
        except Exception:
            return  # Nothing was launched.
        try:
            cancelled = await self.scheduler.cancel_job_async(job_id)
        except Exception as e:
            logger.warning(f"Error cancelling evaluation job {job_id}: {e}")
            cancelled = False
        if not cancelled:
            logger.warning(
                f"Could not cancel evaluation job {job_id}, submitted while its "
                "proposal was being cancelled; it may keep running untracked"
            )

    def _get_evaluation_runtime_limit_seconds(self) -> Optional[float]:
        """Return the runner's wall-clock limit for a single evaluation job."""
        if str(getattr(self.scheduler, "job_type", "")).startswith("slurm"):
            # Slurm enforces `time` from the moment a job starts running. The
            # runner only knows when it was submitted, so a limit here would
            # count the queue wait against the evaluation.
            return None

        job_timeout = getattr(self.job_config, "time", None)
        if job_timeout:
            return float(parse_time_to_seconds(job_timeout))

        # Without a configured limit, allow a multiple of the longest evaluation
        # that succeeded. Crashes finish early and must not shrink the limit.
        longest = getattr(self.scheduler, "longest_successful_runtime", None)
        if longest is not None:
            limit = _adaptive_hang_limit_seconds(longest)
            self._report_hang_limit(
                limit,
                logging.INFO,
                f"(5 x {longest:.1f}s + 60s, longest successful evaluation)",
            )
            return limit

        # Until one succeeds, go by the longest evaluation that has ended at
        # all, so that a candidate that never returns cannot hold its slot for
        # the rest of the run. Evaluations this limit killed count too: a limit
        # learned from an early crash then grows instead of killing every
        # slower candidate.
        longest = getattr(self.scheduler, "longest_finished_runtime", None)
        if longest is None:
            return None
        uncapped = _adaptive_hang_limit_seconds(longest)
        if uncapped <= _PROVISIONAL_HANG_LIMIT_CAP_SECONDS:
            self._report_hang_limit(
                uncapped,
                logging.INFO,
                f"(5 x {longest:.1f}s + 60s, longest evaluation so far; "
                "no evaluation has succeeded yet)",
            )
            return uncapped
        self._report_hang_limit(
            _PROVISIONAL_HANG_LIMIT_CAP_SECONDS,
            logging.WARNING,
            "and no higher until an evaluation succeeds (the longest so far "
            f"took {longest:.0f}s). Evaluations that run longer are killed; "
            "set `time` in the job config if yours need more",
        )
        return _PROVISIONAL_HANG_LIMIT_CAP_SECONDS

    def _report_hang_limit(self, limit: float, level: int, basis: str) -> None:
        """Log the hang limit in use, once per value."""
        if limit == getattr(self, "_reported_hang_limit", None):
            return
        self._reported_hang_limit = limit
        logger.log(level, f"Hang limit for local evaluations: {limit:.0f}s {basis}")

    def _is_job_hung(self, job: AsyncRunningJob, now: Optional[float] = None) -> bool:
        """Detect a single evaluation job that has exceeded its runtime budget."""
        try:
            runtime_limit = self._get_evaluation_runtime_limit_seconds()
        except ValueError as e:
            # Job configs validate `time` on construction; a value that still
            # fails to parse must not stop the monitor that tracks every job.
            if not getattr(self, "_invalid_job_time_reported", False):
                self._invalid_job_time_reported = True
                logger.error(f"Hung-job detection disabled: {e}")
            return False
        if runtime_limit is None:
            return False

        started_at = (
            job.evaluation_started_at or job.evaluation_submitted_at or job.start_time
        )
        if started_at is None:
            return False

        current_time = time.time() if now is None else now
        return (current_time - started_at) > runtime_limit

    async def _restore_hang_limit_from_history(self) -> None:
        """Give a resumed run the hang limit its earlier evaluations earned.

        The scheduler learns how long a healthy evaluation takes from the seed
        and from each success, and a resumed run evaluates no seed.
        """
        note_runtime = getattr(self.scheduler, "note_successful_runtime", None)
        if (
            note_runtime is None
            or getattr(self.scheduler, "job_type", None) not in LOCAL_JOB_TYPES
            or getattr(self.job_config, "time", None)
        ):
            return
        try:
            best_program = await self.async_db.get_best_program_async()
        except Exception as e:
            logger.debug(f"Could not read an earlier evaluation runtime: {e}")
            return
        if best_program is None or not best_program.correct:
            return
        seconds = (best_program.metadata or {}).get("evaluation_seconds")
        if isinstance(seconds, (int, float)) and seconds > 0:
            note_runtime(float(seconds))

    async def _update_completed_generations(self):
        """Update completed generations count for async evolution.

        Successful and persisted-failed generations both count as completed work,
        including generations that complete out of order.
        """
        try:
            calculated_completed = await self._count_completed_generations_from_db()

            # Debug logging when count doesn't change
            if (
                self.verbose
                and hasattr(self, "completed_generations")
                and calculated_completed == self.completed_generations
            ):
                logger.debug(
                    f"📊 Completion calc: persisted={calculated_completed}, "
                    f"inflight={self._get_in_flight_work_count()}"
                )

            self.completed_generations = calculated_completed

            # Periodically save bandit state (every 5 generations)
            if self.completed_generations % 5 == 0 and self.completed_generations > 0:
                self._save_bandit_state()

        except Exception as e:
            logger.warning("Could not refresh confirmed generation count: %s", e)

    async def _cleanup_completed_proposal_tasks(self):
        """Clean up completed proposal tasks."""
        completed_tasks = []
        for task_id, task in self.active_proposal_tasks.items():
            if task.done():
                completed_tasks.append(task_id)

        for task_id in completed_tasks:
            del self.active_proposal_tasks[task_id]

    async def _cancel_surplus_inflight_work(self) -> None:
        """Cancel or discard work that is no longer needed after hitting target."""
        if self.failed_jobs_for_retry:
            dropped_retry_gens = [
                job.generation for job in self.failed_jobs_for_retry.values()
            ]
            logger.info(
                f"🧹 Dropping {len(dropped_retry_gens)} retry-queued jobs after "
                f"reaching target: gens {dropped_retry_gens}"
            )
            pending_reads = getattr(self, "_result_reads", {})
            for job in self.failed_jobs_for_retry.values():
                job.discard_if_completed = True
                self.submitted_jobs.pop(str(job.job_id), None)
                read = pending_reads.pop(self._source_job_key(job), None)
                if read is not None:
                    read.cancel()
            self.failed_jobs_for_retry.clear()

        if self.active_proposal_tasks:
            logger.info(
                f"🛑 Cancelling {len(self.active_proposal_tasks)} surplus proposal "
                "task(s) after reaching target generations"
            )
            proposal_tasks = list(self.active_proposal_tasks.values())
            for task in proposal_tasks:
                task.cancel()
            await asyncio.gather(*proposal_tasks, return_exceptions=True)
            await self._cleanup_completed_proposal_tasks()

        if self.running_jobs:
            cancelled_jobs: List[AsyncRunningJob] = []
            surviving_jobs: List[AsyncRunningJob] = []

            for job in list(self.running_jobs):
                job.discard_if_completed = True
                try:
                    cancelled = await self.scheduler.cancel_job_async(job.job_id)
                except Exception as e:
                    logger.warning(
                        f"Failed to cancel surplus job {job.job_id} "
                        f"(gen {job.generation}): {e}"
                    )
                    cancelled = False

                if cancelled:
                    cancelled_jobs.append(job)
                    self.submitted_jobs.pop(str(job.job_id), None)
                    await self._release_evaluation_slot_once(job)
                else:
                    surviving_jobs.append(job)

            self.running_jobs = surviving_jobs

            if cancelled_jobs:
                cancelled_gens = [job.generation for job in cancelled_jobs]
                logger.info(
                    f"🧹 Cancelled {len(cancelled_jobs)} surplus evaluation job(s): "
                    f"gens {cancelled_gens}"
                )

        remaining_task_generations = {
            int(task.get_name().split("_", 1)[1])
            for task in self.active_proposal_tasks.values()
            if task.get_name().startswith("proposal_")
            and task.get_name().split("_", 1)[1].isdigit()
        }
        self.assigned_generations = {
            job.generation for job in self.running_jobs
        } | remaining_task_generations
        self.slot_available.set()

    def _is_system_stuck(self) -> bool:
        """
        Detect if the system is stuck with no progress.

        Returns True if:
        - No running evaluation jobs AND
        - No running proposal jobs AND
        - Not signaled to stop AND
        - Not waiting for cost-limited jobs to complete AND
        - Still have uncompleted work (completed < target)
        """
        running_eval_jobs = len(self.running_jobs)
        running_proposal_jobs = len(self.active_proposal_tasks)
        should_stop = self.should_stop.is_set()
        # Check based on actual completed work, not submitted generations
        # This properly handles failures/rejections in async evolution
        completed_target = self.completed_generations >= self.evo_config.num_generations

        # Don't consider system stuck if we're waiting for cost-limited jobs
        if self.cost_limit_reached and running_eval_jobs > 0:
            return False

        if self._has_persistence_work_in_progress():
            return False

        if self._has_background_side_effect_work():
            return False

        # System is stuck if all conditions are met
        is_stuck = (
            running_eval_jobs == 0
            and running_proposal_jobs == 0
            and not should_stop
            and not completed_target
        )

        return is_stuck

    async def _handle_stuck_system(self) -> bool:
        """
        Handle a stuck system by attempting recovery.

        Returns True if recovery was attempted, False if system should stop.
        """
        current_time = time.time()

        # Initialize progress tracking
        if self.last_progress_time is None:
            self.last_progress_time = current_time
            return True

        # Check if we've been stuck for too long
        time_since_progress = current_time - self.last_progress_time

        if time_since_progress > self.stuck_detection_timeout:
            self.stuck_detection_count += 1

            pending_work = self._get_remaining_completed_work()
            logger.warning(
                f"🚨 STUCK SYSTEM DETECTED (#{self.stuck_detection_count}/{self.max_stuck_detections}): "
                f"No progress for {time_since_progress:.1f}s. "
                f"running_eval_jobs=0, running_proposal_jobs=0, should_stop=False, "
                f"pending_work={pending_work} (target={self.evo_config.num_generations}, completed={self.completed_generations})"
            )

            # If we've exceeded max stuck detections, stop the system
            if self.stuck_detection_count >= self.max_stuck_detections:
                logger.error(
                    f"❌ SYSTEM PERMANENTLY STUCK: Exceeded max stuck detections "
                    f"({self.max_stuck_detections}). Stopping evolution to prevent infinite loop."
                )
                logger.error(
                    f"   Final state: completed_gens={self.completed_generations}, "
                    f"target_gens={self.evo_config.num_generations}, "
                    f"next_to_submit={self.next_generation_to_submit}"
                )
                self.should_stop.set()
                self.finalization_complete.set()
                return False

            # Attempt recovery by forcing proposal generation
            logger.info("🔧 ATTEMPTING RECOVERY: Force-starting proposal generation...")

            try:
                # Force start at least one proposal if we have uncompleted work
                # Use completed_generations to determine pending work, not next_generation_to_submit
                pending_work = self._get_remaining_completed_work()
                if pending_work > 0:
                    proposals_to_start = min(1, pending_work, self.max_proposal_jobs)
                    await self._start_proposals(proposals_to_start)
                    logger.info(
                        f"✅ Recovery attempt: Started {proposals_to_start} proposal(s)"
                    )
                else:
                    logger.warning(
                        "⚠️  No pending work to complete - system may be complete"
                    )
                    # Double-check completion status
                    await self._update_completed_generations()
                    if self.completed_generations >= self.evo_config.num_generations:
                        logger.info("✅ System is actually complete, stopping")
                        self.should_stop.set()
                        self.finalization_complete.set()
                        return False

            except Exception as e:
                logger.error(f"❌ Recovery attempt failed: {e}")

            # Reset progress timer after recovery attempt
            self.last_progress_time = current_time

        return True

    def _record_progress(self):
        """Record that progress has been made (jobs completed, proposals started, etc.)."""
        self.last_progress_time = time.time()
        # Reset stuck detection count on successful progress
        if self.stuck_detection_count > 0:
            logger.info(
                f"✅ Progress detected, resetting stuck detection count (was {self.stuck_detection_count})"
            )
            self.stuck_detection_count = 0

    async def _meta_summarizer_task(self):
        """Background task for meta summarization."""
        if not self.meta_summarizer:
            return

        logger.info("🔄 Meta summarizer task started")

        while not self.should_stop.is_set():
            try:
                # Debug: Check evolution state including stuck detection info
                running_eval_jobs = len(self.running_jobs)
                running_proposal_jobs = len(self.active_proposal_tasks)
                is_stuck = self._is_system_stuck()
                time_since_progress = None
                if self.last_progress_time:
                    time_since_progress = time.time() - self.last_progress_time

                time_since_str = (
                    f"{time_since_progress:.1f}s" if time_since_progress else "None"
                )
                pending_work = (
                    self.evo_config.num_generations - self.completed_generations
                )

                # Format API cost info
                if self.evo_config.max_api_costs is not None:
                    cost_str = f"${self.total_api_cost:.4f}/${self.evo_config.max_api_costs:.2f}"
                    cost_pct = (
                        self.total_api_cost / self.evo_config.max_api_costs
                    ) * 100
                    cost_info = f"api_costs={cost_str} ({cost_pct:.1f}%), "
                else:
                    cost_info = f"api_costs=${self.total_api_cost:.4f}, "

                # Determine if we should log at INFO level (meaningful change) or DEBUG
                current_state = {
                    "completed_generations": self.completed_generations,
                    "is_stuck": is_stuck,
                    "stuck_count": self.stuck_detection_count,
                }
                current_time = time.time()

                # Log at INFO if: state changed, or it's been 5+ minutes since last INFO log
                should_log_info = False
                if self._last_meta_log_state is None:
                    should_log_info = True  # First log
                elif current_state != self._last_meta_log_state:
                    should_log_info = True  # State changed
                elif (
                    self._last_meta_log_info_time is None
                    or current_time - self._last_meta_log_info_time >= 300
                ):
                    should_log_info = True  # 5 minutes since last INFO log

                log_msg = (
                    f"🔍 Meta task check: completed_gens={self.completed_generations}, target={self.evo_config.num_generations}, pending_work={pending_work}, "
                    f"running_eval_jobs={running_eval_jobs}, running_proposal_jobs={running_proposal_jobs}, "
                    f"{cost_info}"
                    f"should_stop={self.should_stop.is_set()}, is_stuck={is_stuck}, "
                    f"stuck_count={self.stuck_detection_count}, time_since_progress={time_since_str}"
                )

                if should_log_info:
                    logger.info(log_msg)
                    self._last_meta_log_state = current_state
                    self._last_meta_log_info_time = current_time
                else:
                    logger.debug(log_msg)

                # Check if we should exit (same logic as job monitor)
                if (
                    self.completed_generations >= self.evo_config.num_generations
                    and len(self.running_jobs) == 0
                ):
                    logger.info("Meta summarizer task detected completion, exiting")
                    break

                # Update meta summarizer periodically
                if self.completed_generations > 0:
                    best_program = await self.async_db.get_best_program_async()
                    if best_program:
                        # This would need to be made async in MetaSummarizer
                        pass  # Placeholder for now

                await asyncio.sleep(30)  # Update every 30 seconds

            except Exception as e:
                logger.error(f"Error in meta summarizer task: {e}")
                await asyncio.sleep(5)

        logger.info("Meta summarizer task exited")

    async def _cancel_running_evaluations(self) -> None:
        """Cancel evaluations that nobody will collect once the run stops."""
        jobs = list(getattr(self, "running_jobs", ()))
        if not jobs:
            return
        logger.info(
            f"🛑 Cancelling {len(jobs)} running evaluation job(s) before shutdown"
        )
        outcomes = await asyncio.gather(
            *(self.scheduler.cancel_job_async(job.job_id) for job in jobs),
            return_exceptions=True,
        )
        left_running = [
            str(job.job_id)
            for job, cancelled in zip(jobs, outcomes)
            if cancelled is not True
        ]
        if left_running:
            logger.warning(
                f"Could not cancel {len(left_running)} evaluation job(s); they "
                f"may still be running: {left_running}"
            )

    async def _cleanup_async(self):
        """Cleanup async resources."""
        try:
            # Cancel remaining proposal tasks
            for task in self.active_proposal_tasks.values():
                if not task.done():
                    task.cancel()

            # Wait for tasks to finish
            if self.active_proposal_tasks:
                await asyncio.gather(
                    *self.active_proposal_tasks.values(), return_exceptions=True
                )

            # Final recomputation of prompt percentiles to ensure fitness is accurate
            if self.prompt_db is not None and self.db is not None:
                try:
                    # Get all correct program scores from main database
                    all_programs = self.db.get_all_programs()
                    all_correct_scores = [
                        p.combined_score
                        for p in all_programs
                        if p.correct and p.combined_score is not None
                    ]
                    # Build mapping from program_id to current score
                    program_id_to_score = {
                        p.id: p.combined_score
                        for p in all_programs
                        if p.correct and p.combined_score is not None
                    }
                    self.prompt_db.recompute_all_percentiles(
                        all_correct_scores, program_id_to_score
                    )
                    logger.info(
                        f"Final recomputation of prompt fitness percentiles complete "
                        f"(using {len(all_correct_scores)} correct program scores)"
                    )
                except Exception as e:
                    logger.warning(f"Failed to recompute prompt percentiles: {e}")

            # Cleanup database
            try:
                await self._flush_unwritten_charges()
                await self._finish_wandb_logging()
            finally:
                await self.async_db.close_async()
                # Charges and the database are safe first: cancelling can take
                # minutes on a slow controller, and a second interrupt may cut
                # it short.
                try:
                    await self._cancel_running_evaluations()
                finally:
                    self.scheduler.shutdown()

        except BillingPersistenceError:
            raise
        except Exception as e:
            logger.error(f"Error in async cleanup: {e}")

    def _log_program_to_wandb(self, program: Program) -> None:
        wandb_logger = getattr(self, "wandb_logger", None)
        if (
            wandb_logger is not None
            and getattr(wandb_logger, "active", True)
            and not is_island_copy(program)
            and hasattr(wandb_logger, "log_program_payload")
        ):
            self._enqueue_wandb_candidate(
                wandb_logger.log_program_payload,
                program.id,
                build_program_log_payload(program),
            )

    def _log_wandb_population_progress(self) -> None:
        wandb_logger = getattr(self, "wandb_logger", None)
        db = getattr(self, "db", None)
        if (
            wandb_logger is None
            or db is None
            or getattr(wandb_logger, "active", True) is False
        ):
            return

        snapshot_task = getattr(self, "_wandb_population_task", None)
        delay_task = getattr(self, "_wandb_population_delay_task", None)
        snapshot_running = snapshot_task is not None and not snapshot_task.done()
        delay_running = delay_task is not None and not delay_task.done()
        if snapshot_running or delay_running:
            self._wandb_population_pending = True
            return

        loop = asyncio.get_running_loop()
        last_snapshot_at = getattr(
            self, "_wandb_last_population_snapshot_at", None
        )
        interval = getattr(
            self,
            "_wandb_population_interval_seconds",
            _WANDB_POPULATION_INTERVAL_SECONDS,
        )
        delay = (
            0.0
            if last_snapshot_at is None
            else max(0.0, interval - (loop.time() - last_snapshot_at))
        )
        if delay:
            self._wandb_population_pending = True
            self._wandb_population_delay_task = asyncio.create_task(
                self._run_delayed_wandb_population_snapshot(delay),
                name="wandb_population_delay",
            )
            return
        self._start_wandb_population_snapshot(wandb_logger, db)

    def _start_wandb_population_snapshot(
        self, wandb_logger: Any, db: ProgramDatabase
    ) -> None:
        try:
            population_snapshot = self._capture_wandb_population_snapshot(db)
        except Exception as exc:
            logger.warning(
                "Failed to query in-memory W&B population snapshot: %s", exc
            )
            return
        if population_snapshot is None:
            if not hasattr(wandb_logger, "log_population_progress"):
                return
        elif not hasattr(wandb_logger, "log_population_snapshot"):
            return
        else:
            self._wandb_last_population_snapshot_at = (
                asyncio.get_running_loop().time()
            )

        self._wandb_population_pending = False
        self._wandb_population_task = asyncio.create_task(
            self._run_wandb_population_snapshot(
                wandb_logger, db, population_snapshot
            ),
            name="wandb_population_snapshot",
        )

    async def _run_delayed_wandb_population_snapshot(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        finally:
            self._wandb_population_delay_task = None
        wandb_logger = getattr(self, "wandb_logger", None)
        db = getattr(self, "db", None)
        if (
            wandb_logger is not None
            and db is not None
            and getattr(wandb_logger, "active", True)
        ):
            self._start_wandb_population_snapshot(wandb_logger, db)

    async def _run_wandb_population_snapshot(
        self,
        wandb_logger: Any,
        db: ProgramDatabase,
        population_snapshot: Optional[List[Dict[str, Any]]],
    ) -> None:
        try:
            if population_snapshot is None:
                await self._run_wandb_operation(
                    self._log_wandb_population_snapshot,
                    wandb_logger,
                    db,
                )
            else:
                await self._run_wandb_operation(
                    wandb_logger.log_population_snapshot,
                    population_snapshot,
                )
        except Exception as exc:
            logger.warning("Failed to run background W&B snapshot: %s", exc)
        finally:
            if population_snapshot is None:
                self._wandb_last_population_snapshot_at = (
                    asyncio.get_running_loop().time()
                )
            self._wandb_population_task = None
        if self._wandb_population_pending:
            self._wandb_population_pending = False
            self._log_wandb_population_progress()

    async def _wait_for_wandb_population_progress(self) -> None:
        while (
            task := getattr(self, "_wandb_population_task", None)
            or getattr(self, "_wandb_population_delay_task", None)
        ) is not None:
            await asyncio.shield(task)

    async def _skip_delayed_wandb_population_progress(self) -> None:
        delay_task = getattr(self, "_wandb_population_delay_task", None)
        if delay_task is not None:
            delay_task.cancel()
            try:
                await delay_task
            except asyncio.CancelledError:
                pass
            self._wandb_population_delay_task = None
        self._wandb_population_pending = False
        while (task := getattr(self, "_wandb_population_task", None)) is not None:
            await asyncio.shield(task)

    @staticmethod
    def _capture_wandb_population_snapshot(
        db: ProgramDatabase,
    ) -> Optional[List[Dict[str, Any]]]:
        config = getattr(db, "config", None)
        if config is None or getattr(config, "db_path", None):
            return None
        return db.get_population_telemetry()

    @staticmethod
    def _wandb_snapshot_db(db: ProgramDatabase) -> Tuple[ProgramDatabase, bool]:
        config = getattr(db, "config", None)
        db_path = getattr(config, "db_path", None)
        if not db_path:
            return db, False
        return ProgramDatabase(config, read_only=True), True

    @classmethod
    def _log_wandb_population_snapshot(
        cls, wandb_logger: Any, db: ProgramDatabase
    ) -> None:
        snapshot_db, should_close = cls._wandb_snapshot_db(db)
        try:
            wandb_logger.log_population_progress(db=snapshot_db)
        finally:
            if should_close:
                snapshot_db.close()

    @classmethod
    def _log_final_wandb_snapshot(
        cls,
        wandb_logger: Any,
        db: ProgramDatabase,
        total_proposals_generated: Optional[int],
        total_cost: Optional[float],
    ) -> None:
        snapshot_db, should_close = cls._wandb_snapshot_db(db)
        try:
            wandb_logger.log_final(
                db=snapshot_db,
                total_proposals_generated=total_proposals_generated,
                total_api_cost=total_cost,
                total_cost=total_cost,
            )
        finally:
            if should_close:
                snapshot_db.close()

    async def _finish_wandb_logging(self) -> None:
        wandb_logger = getattr(self, "wandb_logger", None)
        if wandb_logger is None:
            return
        await self._skip_delayed_wandb_population_progress()
        await self._drain_wandb_candidate_queue()
        total_cost = getattr(self, "total_api_cost", None)
        db = getattr(self, "db", None)
        if db is not None:
            try:
                config = getattr(db, "config", None)
                if config is not None and not getattr(config, "db_path", None):
                    programs = db.get_all_programs()
                    await self._run_wandb_operation(
                        wandb_logger.log_final_programs,
                        programs,
                        total_proposals_generated=getattr(
                            self, "total_proposals_generated", None
                        ),
                        total_api_cost=total_cost,
                        total_cost=total_cost,
                    )
                else:
                    await self._run_wandb_operation(
                        self._log_final_wandb_snapshot,
                        wandb_logger,
                        db,
                        getattr(self, "total_proposals_generated", None),
                        total_cost,
                    )
            except Exception as exc:
                logger.warning("Failed to run final W&B snapshot: %s", exc)
        try:
            await self._run_wandb_operation(wandb_logger.finish)
        finally:
            await self._stop_wandb_candidate_worker()
            await self._shutdown_wandb_executor()

    def _wandb_thread_pool(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_wandb_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="shinka-wandb",
            )
            self._wandb_executor = executor
        return executor

    async def _run_wandb_operation(
        self, callback: Any, *args: Any, **kwargs: Any
    ) -> Any:
        loop = asyncio.get_running_loop()
        operation = partial(callback, *args, **kwargs)
        return await loop.run_in_executor(self._wandb_thread_pool(), operation)

    def _wandb_candidate_event_queue(self) -> asyncio.Queue:
        queue = getattr(self, "_wandb_candidate_queue", None)
        if queue is None:
            queue = asyncio.Queue(
                maxsize=getattr(
                    self,
                    "_wandb_candidate_queue_size",
                    _WANDB_CANDIDATE_QUEUE_SIZE,
                )
            )
            self._wandb_candidate_queue = queue
        return queue

    def _enqueue_wandb_candidate(
        self, callback: Any, program_id: str, payload: Dict[str, Any]
    ) -> None:
        queue = self._wandb_candidate_event_queue()
        if queue.full():
            self._wandb_dropped_candidate_events = (
                getattr(self, "_wandb_dropped_candidate_events", 0) + 1
            )
            now = time.monotonic()
            last_warning = getattr(self, "_wandb_last_drop_warning_at", None)
            if (
                last_warning is None
                or now - last_warning >= _WANDB_DROP_WARNING_INTERVAL_SECONDS
            ):
                logger.warning(
                    "W&B candidate queue full; dropping newest candidate event. "
                    "Population and final snapshots remain authoritative."
                )
                self._wandb_last_drop_warning_at = now
            return
        queue.put_nowait((callback, program_id, payload))
        worker = getattr(self, "_wandb_candidate_worker_task", None)
        if worker is None or worker.done():
            self._wandb_candidate_worker_task = asyncio.create_task(
                self._run_wandb_candidate_worker(),
                name="wandb_candidate_worker",
            )

    async def _run_wandb_candidate_worker(self) -> None:
        queue = self._wandb_candidate_event_queue()
        while True:
            operation = await queue.get()
            try:
                if operation is _WANDB_CANDIDATE_STOP:
                    return
                callback, program_id, payload = operation
                try:
                    await self._run_wandb_operation(
                        callback, program_id, payload
                    )
                except Exception as exc:
                    logger.warning("Failed W&B candidate operation: %s", exc)
            finally:
                queue.task_done()

    async def _drain_wandb_candidate_queue(self) -> None:
        queue = getattr(self, "_wandb_candidate_queue", None)
        if queue is not None:
            await queue.join()

    async def _stop_wandb_candidate_worker(self) -> None:
        worker = getattr(self, "_wandb_candidate_worker_task", None)
        if worker is None:
            return
        queue = self._wandb_candidate_event_queue()
        queue.put_nowait(_WANDB_CANDIDATE_STOP)
        await worker
        self._wandb_candidate_worker_task = None

    async def _shutdown_wandb_executor(self) -> None:
        executor = getattr(self, "_wandb_executor", None)
        if executor is None:
            return
        self._wandb_executor = None
        await asyncio.to_thread(executor.shutdown, True)

    async def _print_final_summary(self):
        """Print final evolution summary and record whether evolution produced a program."""
        evolved_programs = [
            p for p in self.db.get_all_programs()
            if p.generation > 0 and not is_island_copy(p)
            and (p.metadata or {}).get("node_kind") != "failed_proposal"
        ] if self.db else []
        self.evolution_failed = self._endpoint_stop is not None or (
            self.evo_config.num_generations > 1 and not evolved_programs
        )
        if self._endpoint_stop is not None:
            logger.error(
                "ASYNC EVOLUTION STOPPED: no LLM endpoint was reachable (HTTP %s, %s). "
                "Resume the run once the endpoint works again.",
                self._endpoint_stop.get("status_code"),
                self._endpoint_stop.get("code"),
            )
        elif self.evolution_failed:
            logger.error(
                "ASYNC EVOLUTION FAILED: no evolved program was produced; "
                "seed programs do not count as evolution success"
            )
        if not self.verbose:
            return

        end_time = time.time()
        total_time = end_time - (self.start_time or end_time)
        missing_generations = (
            self._get_generations_without_program_due_to_proposal_failure()
        )

        logger.info("=" * 80)
        logger.info(
            "ASYNC EVOLUTION FAILED" if self.evolution_failed
            else "ASYNC EVOLUTION COMPLETED"
        )
        logger.info("=" * 80)
        logger.info(f"Target generations: {self.evo_config.num_generations}")
        logger.info(
            f"Generations with a program: {self.completed_generations} "
            f"of {self.evo_config.num_generations}"
        )
        logger.info(
            "Failed generations (no program; not proposed again, also not on "
            "resume): %s%s",
            len(missing_generations),
            f" {missing_generations}" if missing_generations else "",
        )
        logger.info(f"Total proposals generated: {self.total_proposals_generated}")
        logger.info(f"Total API cost: ${self.total_api_cost:.4f}")

        # Log cost budget usage if max_api_costs was set
        if self.evo_config.max_api_costs is not None:
            percentage = (self.total_api_cost / self.evo_config.max_api_costs) * 100
            logger.info(
                f"API cost budget usage: {percentage:.1f}% "
                f"(${self.total_api_cost:.4f} / "
                f"${self.evo_config.max_api_costs:.2f})"
            )

        logger.info(f"Total runtime: {total_time:.2f} seconds")

        if self.total_proposals_generated > 0:
            avg_time_per_proposal = total_time / self.total_proposals_generated
            logger.info(
                f"Average time per proposal: {avg_time_per_proposal:.2f} seconds"
            )

        # Report final operations status
        logger.info("-" * 40)
        logger.info("FINAL OPERATIONS STATUS:")
        if self.embedding_client:
            logger.info("PCA/Embedding recomputation: COMPLETED")
        else:
            logger.info("PCA/Embedding recomputation: SKIPPED (no embedding client)")

        if self.meta_summarizer:
            logger.info("Meta summary generation: COMPLETED")
        else:
            logger.info("Meta summary generation: SKIPPED (no meta summarizer)")

        # Print database summary
        if self.db:
            logger.info("-" * 40)
            self._log_timing_bottleneck_summary()
            self.db.print_summary(
                console=self.console,
                total_program_target=self.evo_config.num_generations,
            )

    def _log_timing_bottleneck_summary(self) -> None:
        """Print aggregate timing stats to identify queueing bottlenecks."""
        if not self.db:
            return

        try:
            programs = [
                program
                for program in self.db.get_all_programs()
                if program.generation > 0 and isinstance(program.metadata, dict)
            ]
            if not programs:
                return

            metadata_rows = [program.metadata or {} for program in programs]
            metrics = [
                "sampling_seconds",
                "evaluation_seconds",
                "post_eval_queue_wait_seconds",
                "postprocess_seconds",
                "postprocess_apply_wait_seconds",
                "postprocess_apply_seconds",
                "pipeline_unaccounted_seconds",
                "end_to_end_with_side_effects_seconds",
            ]
            summary = summarize_timing_metadata(metadata_rows, metrics)
            if not summary:
                return

            label_map = {
                "sampling_seconds": "Sampling",
                "evaluation_seconds": "Evaluation",
                "post_eval_queue_wait_seconds": "Eval->Postprocess Wait",
                "postprocess_seconds": "Postprocess Hot Path",
                "postprocess_apply_wait_seconds": "Postprocess->Apply Wait",
                "postprocess_apply_seconds": "Side-Effect Apply",
                "pipeline_unaccounted_seconds": "Pipeline Unaccounted",
                "end_to_end_with_side_effects_seconds": "End-to-End w/ Side Effects",
            }

            logger.info("-" * 40)
            logger.info("TIMING BOTTLENECK SUMMARY:")
            logger.info(
                "Programs analyzed: %s (generation > 0 with persisted metadata)",
                len(programs),
            )
            for metric in metrics:
                stats = summary.get(metric)
                if not stats:
                    continue
                logger.info(
                    "%s: mean=%.2fs median=%.2fs p90=%.2fs max=%.2fs (n=%d)",
                    label_map[metric],
                    stats["mean"],
                    stats["median"],
                    stats["p90"],
                    stats["max"],
                    int(stats["count"]),
                )

            for metric, label in [
                ("post_eval_queue_wait_seconds", "Top Eval->Postprocess Waits"),
                ("postprocess_apply_wait_seconds", "Top Postprocess->Apply Waits"),
                ("postprocess_apply_seconds", "Top Side-Effect Apply Durations"),
            ]:
                ranked = []
                for program in programs:
                    value = (program.metadata or {}).get(metric)
                    if isinstance(value, (int, float)) and value > 0:
                        ranked.append((float(value), program.generation))
                if not ranked:
                    continue
                top_rows = ", ".join(
                    f"gen {generation}={value:.1f}s"
                    for value, generation in sorted(ranked, reverse=True)[:5]
                )
                logger.info("%s: %s", label, top_rows)
        except Exception as e:
            logger.warning(f"Failed to compute timing bottleneck summary: {e}")

    def _get_generations_without_program_due_to_proposal_failure(self) -> List[int]:
        """Return terminal proposal failures that produced no program row."""
        try:
            terminal_failures = self._get_terminal_proposal_failure_generations()
            if not terminal_failures:
                return []
            self.db.cursor.execute("SELECT DISTINCT generation FROM programs")
            persisted_generations = {row[0] for row in self.db.cursor.fetchall()}
            return [
                gen
                for gen in terminal_failures
                if gen < self.evo_config.num_generations
                and gen not in persisted_generations
            ]
        except Exception as e:
            logger.warning(
                "Failed to load proposal-failure generations without program rows: %s",
                e,
            )
            return []

    def _get_terminal_proposal_failure_generations(self) -> List[int]:
        """Return generation IDs with exhausted proposal retries."""
        if not self.db or not getattr(self.db, "cursor", None):
            return []

        self.db.cursor.execute(
            """
            SELECT generation, details
            FROM attempt_log
            WHERE status = 'failed' AND generation >= 0
            """
        )
        return sorted(failed_proposal_generations(self.db.cursor.fetchall()))

    def _recover_terminal_proposal_failures(
        self, persisted_generations: set[int]
    ) -> set[int]:
        terminal_generations = set(self._get_terminal_proposal_failure_generations())
        settled_generations = persisted_generations | terminal_generations
        for generation, path in self._generation_artifact_paths():
            if generation == 0 or generation in settled_generations or path.is_symlink():
                continue
            failure_path = path / "failure.json"
            details = self._load_terminal_failure_artifact(failure_path, generation)
            if details is None:
                continue
            # The recovered file can contain paths from another results root.
            # Journal its bill and diagnosis without publishing artifact links.
            details = {
                key: details[key]
                for key in (
                    "node_kind",
                    "failure_stage",
                    "failure_class",
                    "failure_reason",
                    "api_costs",
                    "embed_cost",
                    "novelty_cost",
                )
            }
            details["recovered_failure_json_path"] = str(failure_path)
            self.db.record_attempt_event(
                generation, details["failure_stage"], "failed", details
            )
            terminal_generations.add(generation)
        return terminal_generations

    @staticmethod
    def _load_terminal_failure_artifact(path: Path, generation: int) -> Optional[dict]:
        if path.is_symlink() or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict)
                or type(data.get("generation")) is not int
                or data["generation"] != generation
                or data.get("node_kind") != "failed_proposal"
                or data.get("downstream_eval_submitted") is not False
                or data.get("failure_stage")
                not in ("proposal", "novelty", "evaluation_submit")
                or not isinstance(data.get("failure_reason"), str)
                or not isinstance(data.get("failure_class"), str)
            ):
                return None
            costs = [data.get(key) for key in ("api_costs", "embed_cost", "novelty_cost")]
            if any(type(cost) not in (int, float) or cost < 0 for cost in costs):
                return None
            return data if math.isfinite(sum(costs)) else None
        except (OSError, ValueError, OverflowError):
            return None

    def _print_metadata_table(self, meta_data: dict, generation: int = None):
        """Display metadata in a formatted rich table."""
        # Create title with generation and attempt information
        title_parts = ["[bold magenta]Patch Metadata"]

        # Add generation if present
        if generation is not None:
            # Check if we have attempt information in meta_data
            if all(
                key in meta_data
                for key in ["novelty_attempt", "resample_attempt", "patch_attempt"]
            ):
                title_parts.append(
                    f" - Gen {generation}/{self.evo_config.num_generations} - "
                    f"Novelty: {meta_data['novelty_attempt']}/{self.evo_config.max_novelty_attempts} - "
                    f"Resample: {meta_data['resample_attempt']}/{self.evo_config.max_patch_resamples} - "
                    f"Patch: {meta_data['patch_attempt']}/{self.evo_config.max_patch_attempts}"
                )
            else:
                title_parts.append(
                    f" - Gen {generation}/{self.evo_config.num_generations}"
                )

        title_parts.append("[/bold magenta]")
        table = Table(
            title="".join(title_parts),
            show_header=True,
            header_style="bold cyan",
            border_style="magenta",
            box=rich.box.ROUNDED,
            width=120,  # Match display.py table width
        )
        table.add_column("Field", style="cyan bold", no_wrap=True, width=25)
        table.add_column("Value", style="green", overflow="fold", width=90)

        # Define display order and formatting for specific fields
        display_order = [
            "patch_type",
            "patch_name",
            "patch_description",
            "num_applied",
            "api_costs",
            "error_attempt",
        ]

        # Add ordered fields first
        for field_name in display_order:
            if field_name in meta_data:
                value = meta_data[field_name]
                if value is None:
                    formatted_value = "[dim]None[/dim]"
                elif field_name == "api_costs":
                    formatted_value = f"${value:.4f}"
                elif field_name == "error_attempt" and value is None:
                    formatted_value = "[green]Success[/green]"
                elif field_name == "error_attempt":
                    formatted_value = (
                        f"[red]{str(value)[:100]}...[/red]"
                        if len(str(value)) > 100
                        else f"[red]{value}[/red]"
                    )
                else:
                    formatted_value = str(value)

                table.add_row(field_name, formatted_value)

        # Add remaining fields (excluding llm_result, diff_summary, and attempt info for brevity)
        skip_fields = set(
            display_order
            + [
                "llm_result",
                "diff_summary",
                "novelty_attempt",
                "resample_attempt",
                "patch_attempt",
            ]
        )
        for field_key, field_value in meta_data.items():
            if field_key not in skip_fields:
                if field_value is None:
                    formatted_value = "[dim]None[/dim]"
                else:
                    formatted_value = (
                        str(field_value)[:100] + "..."
                        if len(str(field_value)) > 100
                        else str(field_value)
                    )
                table.add_row(field_key, formatted_value)

        # Add diff summary if available
        if "diff_summary" in meta_data and meta_data["diff_summary"]:
            diff_summary = meta_data["diff_summary"]
            if isinstance(diff_summary, dict):
                summary_text = ""
                for k, v in diff_summary.items():
                    summary_text += f"{k}: {v}; "
                table.add_row("diff_summary", summary_text.strip())
            else:
                table.add_row("diff_summary", str(diff_summary)[:200])

        self.console.print(table)

    async def _update_best_solution_async(self):
        """Checks and updates the best program asynchronously."""
        if not self.async_db:
            return
        best_lock = getattr(self, "_best_solution_lock", None)
        if best_lock is None:
            best_lock = asyncio.Lock()
            self._best_solution_lock = best_lock

        async with best_lock:
            best_dir = Path(self.results_dir) / "best"
            winner = await self.async_db.get_best_export_program_ref_async()
            if winner is None:
                await asyncio.to_thread(self._retire_best_export, best_dir)
                self.best_program_id = None
                return

            best_id, generation = winner
            if best_id == self.best_program_id:
                return

            generation_programs = await self.async_db.get_programs_by_generation_async(
                generation
            )
            best_program = next(
                (p for p in generation_programs if p.id == best_id and p.correct), None
            )
            if best_program is None:
                raise RuntimeError(
                    f"Could not read correct best program {best_id} for export"
                )
            await asyncio.to_thread(
                self._export_best_solution, best_program, generation_programs, best_dir
            )
            self.best_program_id = best_program.id

            if self.verbose:
                logger.info(
                    f"New best program found: gen {best_program.generation}, "
                    f"id {best_program.id[:6]}... "
                    f"Copied to {best_dir}"
                )

    @staticmethod
    def _retire_best_export(best_dir: Path) -> None:
        if not best_dir.exists() and not best_dir.is_symlink():
            return

        archive = Path(mkdtemp(prefix=".retired-best-", dir=best_dir.parent))
        try:
            destination = best_dir.rename(archive / best_dir.name)
        except OSError:
            with contextlib.suppress(OSError):
                archive.rmdir()
            raise
        logger.info("Archived previous best export at %s", destination)

    def _export_best_solution(
        self, program: Program, generation_programs: List[Program], best_dir: Path
    ) -> None:
        source_dir = best_dir.parent / f"{FOLDER_PREFIX}_{program.generation}"
        source_file = source_dir / f"main.{self.lang_ext}"
        has_matching_artifacts = (
            self._uses_generation_artifacts(program, generation_programs)
            and source_file.is_file()
            and source_file.read_text(encoding="utf-8", errors="replace") == program.code
        )

        staging_dir = Path(mkdtemp(prefix=".best-", dir=best_dir.parent))
        replacement = staging_dir / "replacement"
        previous = staging_dir / "previous"
        try:
            if has_matching_artifacts:
                # Not the raw output of an evaluation container: what it
                # wrote that is safe to read is in the results directory.
                shutil.copytree(
                    source_dir, replacement, ignore=raw_container_output(source_dir)
                )
            else:
                replacement.mkdir()
                (replacement / source_file.name).write_text(program.code, encoding="utf-8")

            if best_dir.exists() or best_dir.is_symlink():
                best_dir.rename(previous)
            try:
                replacement.rename(best_dir)
            except OSError:
                if previous.exists() or previous.is_symlink():
                    previous.rename(best_dir)
                raise
        except BaseException:
            if not previous.exists() and not previous.is_symlink():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        shutil.rmtree(staging_dir, ignore_errors=True)

    @staticmethod
    def _uses_generation_artifacts(
        program: Program, generation_programs: List[Program]
    ) -> bool:
        originals = [p.id for p in generation_programs if not is_island_copy(p)]
        if len(originals) != 1:
            return False
        candidates = {p.id: p for p in generation_programs}
        source_id = program.id
        while source_id in candidates:
            if source_id == originals[0]:
                return True
            metadata = candidates.pop(source_id).metadata or {}
            source_id = metadata.get("_spawned_from_program_id") or metadata.get(
                "_original_program_id"
            )
            if not isinstance(source_id, str):
                break
        return False

    def _extract_code_from_response(self, response_content: str) -> Optional[str]:
        """Extract code from LLM response."""
        # Look for code blocks
        import re

        # Try to find code between triple backticks
        code_match = re.search(
            r"```(?:python|py)?\s*\n(.*?)\n```", response_content, re.DOTALL
        )
        if code_match:
            return code_match.group(1).strip()

        # If no code block found, return the whole response
        return response_content.strip()

    async def _read_file_async(self, file_path: str) -> Optional[str]:
        """Read file asynchronously."""
        try:

            def read_file():
                with open(file_path, "r", encoding="utf-8") as f:
                    return f.read()

            loop = asyncio.get_event_loop()
            content = await loop.run_in_executor(None, read_file)
            return content
        except Exception as e:
            logger.warning(f"Failed to read file {file_path}: {e}")
            return None
