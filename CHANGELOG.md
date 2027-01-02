# Changelog

All notable changes to `shinka-evolve` are documented in this file.

## TBD

### Added

- Add opt-in `parent_selection_strategy="pareto"` for island-local NSGA-II
  parent selection. Choose a crowded tournament or front-weighted sampling,
  with optional seeded draws and hypervolume logging. The default remains
  `weighted`.
- Add Claude Opus 5.6 (`claude-opus-5-6`) and Claude Sonnet 5.6
  (`claude-sonnet-5-6`) with bundled pricing, adaptive thinking support,
  Bedrock inference-profile routing, docs, and tests in PR #273. Thanks to
  @ukirose for adding the models and tests.
- Add `LocalContainerJobConfig` and `job_type="local_container"` (#259, PR
  #268): each local evaluation runs in its own Docker or Podman container, with
  a read-only root filesystem, no network unless `allow_network` is set, memory
  and process limits, and only the evaluator's directory, the candidate and
  `ro_mounts` mounted, read-only. The container writes to its own output
  directory; regular files from it reach the results directory after the
  container is gone. `runtime` and `image` are required; the image is never
  pulled, and Shinka stops at startup rather than run an evaluation outside a
  container. Use it from Python; `shinka_run` and the `eval_hydra.py` tasks of
  `shinka_launch` do not support it yet. See "Local evaluations in a
  container" in `docs/configuration.md`. Thanks to @Emanuxl19 for designing and
  implementing the container launcher.
- Add Gemini 4 Neon (`gemini-4-neon`) and Carbon (`gemini-4-carbon`) as
  opt-in models with bundled pricing and Gemini thinking-level support.
- Honor `DatabaseConfig.db_path` as the run database's file name inside
  `results_dir` (default `programs.sqlite`) in PR #227. The database presets
  carry `db_path: null`, so `db_config.db_path=<name>` works as a Hydra
  override, and `load_programs_to_df(results_dir)` and `code_path_anim.py` find
  a custom-named database.
- Added `--host` and repeatable `--allowed-host` options to `shinka_visualize`
  in PR #228. A server started with `--host` also answers to the machine's
  short, full and `.local` names, and start-up prints the accepted names.
- Added a weekly `Lockfile Refresh` workflow that upgrades `uv.lock` and opens a
  pull request once the checks pass in PR #224.

### Changed

- Cluster embeddings in the subspace they span via QR decomposition in
  `EmbeddingClient.get_embedding_clusters` when there are fewer programs than
  dimensions in PR #281, reducing peak memory and CPU time during plotting
  updates while preserving raw-space clustering. Thanks to @ukirose for the
  optimization, benchmarks, and tests.
- Lazily load runner and analysis dependencies (`openai`, `anthropic`,
  `google.genai`, `pandas`, `hydra`) via `shinka._lazy` in `shinka.core` and
  `shinka.utils` (and import `load_hydra_config` directly in
  `shinka.eval_hydra`) in PR #278 so evaluation processes using
  `run_shinka_eval` avoid runner startup overhead and memory usage. Thanks to
  @ukirose for the optimization and tests.
- Update the bundled Gemini 4 Argon pricing snapshot to standard rates ($4/$20
  per million input/output tokens). Saved runs retain their recorded rates.
- Start local evaluation processes without provider credentials in PR #254.
  An evaluator that needs a withheld variable (an LLM judge, `WANDB_API_KEY`,
  AWS keys for S3) fails until the run names it in
  `LocalJobConfig.eval_env_passthrough`, or in `local_eval_env_passthrough` for
  a Hydra task, as `novelty_generator` does for its Bedrock judge. The launcher
  logs once which variables it withholds. See the Security entry below.
- Speed up SEARCH-not-found hints in PR #244 by skipping candidate blocks
  that cannot beat the best match. Thanks to @ixchio for the optimization
  and regression tests.
- Refresh the locked dependency versions in `uv.lock` through the weekly
  `Lockfile Refresh` workflow in PRs #246 and #255. `httpx2` and `httpcore2`
  are locked at 2.18.1: 2.18.0 made OpenAI and Anthropic calls fail behind a
  legacy internal CA on Linux with Python 3.11 and 3.12.
- `shinka_visualize` listens on `127.0.0.1` by default in PR #228. Use `--host`
  to listen elsewhere; an SSH tunnel that reaches the server over the network
  (`-L 8888:compute-node:8888` through a login node) needs it. `--db` must name
  an existing file inside the root directory, symlinks that leave the root are
  not followed, and images in meta notes are no longer shown.
- Match SEARCH/REPLACE patches on whole lines in PR #227. Only a trailing
  comment may be left out of a SEARCH line. A SEARCH of nothing but the END
  marker appends to the editable region when the file has one region; other
  marker-only SEARCH blocks are rejected.
- Stop a run with an error when `results_dir` holds programs only in a database
  it is not configured for, instead of starting at generation 0 next to them,
  in PR #227. A damaged run database fails on open. Presets, examples and docs
  no longer set `db_path: evolution_db.sqlite`, and the `compute_time` metadata
  migration runs once per database.
- Save bandit state as JSON, still at `bandit_state.pkl`, in PR #224. Older
  Shinka versions cannot read it and start a fresh bandit.
- Require `openai>=2.34.0`, track `uv.lock` and install with `--locked` in CI
  in PR #224. Run `uv lock` after changing dependencies. Release and docs
  workflows pin actions by commit SHA.
- Shell-quote async Slurm evaluator commands like the seed command in PR #226:
  `$VAR` and `~` in `eval_program_path` and `extra_cmd_args` are passed
  literally. `slurm.monitor()` without `max_wait` raises after three
  consecutive failed status lookups, and `JobScheduler.run()` raises after
  `shutdown()`.
- Stop a run on SIGTERM and SIGHUP the way Ctrl-C does in PR #234. Evaluations
  are cancelled (`scancel` for Slurm jobs), charges are saved, and the database
  is closed with its write-ahead log folded into `programs.sqlite` before the
  process dies of the signal. Signals within a second of the first are the same
  request, and so is any later SIGHUP; a later SIGTERM ends the process at once
  and still kills local evaluators. As PID 1 of a container the process exits
  with 128 plus the signal's number. The hook moved to
  `shinka.launch.fatal_signals`.
- Reserve API cost for proposals in flight in PR #232. The cost cap reserves the
  most expensive of the last 50 proposals for each proposal in flight and for
  the one being admitted, so a run stops under its cap with up to one
  reservation unspent instead of over it. With a cap set and no cost known yet,
  one proposal is admitted first. The cap is not a hard limit; the configuration
  guide states what it guarantees. The closing table labels proposal spend
  `Total Proposal Cost`.
- Report proposal outcomes to the model-selection bandits in PR #233.
  `llm_dynamic_selection_kwargs` accepts `failure_memory` (10 by default for
  `ucb` and `thompson`, 0 for `fixed`; 0 disables the reliability weighting), so
  `fixed` keeps its split when a model fails unless it is set. The bandit state
  format is version 2 and stores the outcome counts; loading a state forgets
  half of each model's remembered failures. Earlier Shinka versions start a
  fresh bandit from a version 2 file. Custom `BanditBase` subclasses receive
  failed proposals through `update_failed(arm, cost)`, once per proposal task
  and model.
- Resolve the run database in the `shinka-inspect` skill through the shared
  resolver in PR #231, so custom and first-release names are found. The script
  no longer takes the first `*.sqlite` file in a directory.
- Limit each worker pool by what its workers cost in PR #235. Proposal jobs,
  which mostly wait on the LLM, are granted as requested instead of being cut
  to half the core count. Local evaluation jobs stay limited to one per core
  and two per GB of RAM, Slurm evaluation jobs are no longer limited by the
  submitting machine, and database workers stay capped at eight. Every
  reduction is logged at WARNING with the requested and granted numbers.
  Configurations the old rule cut now use more CPU and send more concurrent LLM
  requests. The async guide and README state measured scaling instead of a
  5-10x speedup.

### Deprecated

- Pickle bandit states from earlier versions are still read, without being
  unpickled, and rewritten as JSON on the next save in PR #224. Reading them
  will be removed in the second release after this one.
- Reasoning effort `auto` is treated as `disabled`, with a warning, in PR #224.

### Fixed

- Preserve the virtual-pull batch counter in `AsymmetricUCB._posterior_batch`
  when `cost_aware_coef > 0` in PR #285 by using a separate blend-weight
  variable instead of overwriting `k`, preventing cost-aware posterior batching
  from stopping after a single draw. Thanks to @KaelLee335 for the fix and
  regression test.
- Keep the documented `(programs_df, prompts_df)` tuple return shape in
  `load_programs_to_df(..., include_prompts=True)` across missing-database,
  ambiguous-directory, and empty-`programs` early exits in PR #283. Thanks to
  @KaelLee335 for the fix and regression tests.
- Stop proposal retries and preserve billed costs when Anthropic, Gemini,
  DeepSeek, or local OpenAI-compatible responses exhaust their output token
  limit without text in PR #280 (matching OpenAI handling from PR #211), and
  guard empty judge replies in `examples/novelty_generator/evaluate.py`. Thanks
  to @ukirose for the fix and tests.
- Reject the entire diff edit in `apply_search_replace` when any
  `SEARCH/REPLACE` block is truncated or missing its separator or closing
  marker in PR #279 (including an unseparated block swallowing a following
  block), preventing partial edits and marker leakage. Thanks to @ukirose for
  the fix and tests.
- Run task-directory `evaluate.py` in place in `shinka_run` so evaluators can
  import sibling modules and read files relative to `__file__` (while keeping
  the `results_dir/evaluate.py` copy as a record), and reject empty
  `evaluate.py` or `initial.<ext>` files before starting a run in PR #277.
  Thanks to @ukirose for the fix, docs, and tests.
- Embed all evolvable code extracted via `redact_immutable` for novelty checks
  in `get_code_embedding_async` in PR #276, chunking and unit-normalizing
  length-weighted averages for long evolvable regions while preserving billed
  cost on invalid provider responses. Thanks to @ukirose for the fix and tests.
- Draw the lineage tree on matplotlib 3.11 in PR #275 by replacing the removed
  `matplotlib.cm.get_cmap` call with `plt.get_cmap` in `plot_lineage_tree`.
  Thanks to @whoashish115 for the fix and regression test.
- Keep each island's best archived program protected during crowding eviction
  in `_update_archive_crowding` in PR #274, ensuring a strict island best
  always wins crowding and an island's best archived score cannot drop. Thanks
  to @ukirose for the fix and regression tests.
- Replace retired OpenAI models (`gpt-5-mini`, `o4-mini` -> `gpt-6.1-terra`;
  `gpt-5-nano`, `gpt-4.1-nano` -> `gpt-6-luna`) and `openrouter/deepseek/deepseek-r1`
  across defaults, presets, examples, skills, and docs in PR #272, and add
  offline and live `models.dev` checks against shipped retired models. Thanks
  to @ukirose for the updates and tests.
- Decode `metrics.json` and `correct.json` as UTF-8 (with UTF-8 BOM support and
  fallback to the host locale encoding) in `load_results` in PR #271, matching
  evaluator logs so non-ASCII custom evaluator output loads cleanly under
  non-UTF-8 Windows locales. Thanks to @whoashish115 for the fix and
  regression tests.
- Keep `WeightedIslandSampler` and `ProportionalIslandSampler` numerically
  stable on extreme finite scores in PR #264. `WeightedIslandSampler` now
  scales scores into `[0.5, 1.0]` / `[0.0, 1.0]` and multiplies by bounded
  inverse count ratios so extreme finite scores or steep weights do not
  overflow to a uniform fallback, while keeping exact differences when the
  score span is finite. `ProportionalIslandSampler` shifts by the maximum
  before temperature scaling and falls back to pre-division when
  `temperature > 1` and subtraction overflows. Thanks to @yjhannis for
  reporting #263.
- Make `SystemPromptDatabase` fitness updates atomic and idempotent per
  `program_id` in PR #265. `update_fitness`, `add`,
  `recompute_all_percentiles`, and stored-fitness migration now run inside a
  single SQLite write transaction with rollback-safe metadata caching so
  retries do not double-count trials; replaying an already-attributed
  `program_id` is a no-op; and `recompute_all_percentiles` deduplicates and
  heals legacy duplicate `program_ids`. Thanks to @yjhannis for the bug report
  and reproduction.
- Stop tracing a best path when no correct program has a score in PR #260.
  `get_path_to_best_node` now returns an empty `DataFrame` with a warning
  instead of raising `ValueError` or `KeyError: nan`, `store_best_path` skips
  creating an empty `best_path/` directory, and `shinka.plots.code_path_anim`
  exits with a message when there is no evolution path to animate. Thanks to
  @Sivadheeraj5356 for the fix and regression tests.
- Count failed trials in system prompt fitness in PR #253. A prompt's fitness
  is the sum of its correct programs' percentiles divided by all its trials,
  where it was the mean over correct programs only, so one early good program
  no longer outweighs any number of later failures. Stored fitness from an
  earlier database is rewritten when a run opens it, and the tracked best
  prompt gives way once its fitness drops below another's.
- Count a patch request whose answer gave no program as a failed trial of the
  system prompt it used in PR #253. A prompt whose patches never apply no
  longer keeps its cold-start bonus. A request nothing answered, an endpoint
  error, a novelty rejection and a parent without an editable region leave the
  prompt alone.
- Count failed program evaluations toward prompt exploration in PR #245. A
  system prompt whose programs all fail no longer keeps its cold-start bonus:
  the warm-up threshold and the UCB exploration bonus use the number of
  evaluated programs, not the number of correct ones. Prompts tied for the top
  score are chosen among uniformly. Thanks to @sunghunkwag for the fix and
  regression tests.
- Keep the code a full rewrite puts outside moved EVOLVE markers in PR #247.
  When a rewrite of a single-region program moves its markers below the
  imports or into a function body, `apply_full_patch` keeps the code above and
  below them, where it used to drop it and store a program that failed to
  import or parse. Thanks to @ixchio for the fix and regression tests.
- Guard `sine_approx_headless` candidates with an import allowlist in PR #249.
  The evaluator parses the candidate once and runs the tree it checked, hands
  out only non-trigonometric `math` names and common `typing` names, and
  stores a candidate that fails to load as incorrect. This closes the aliased
  import and `getattr` bypass of the old substring check. It is a guard-rail
  for the example, not a sandbox: candidates still run in the evaluator
  process. Thanks to @khoap1220-hue for the parsed-source check and tests.
- Reject zero and negative `num_runs` in `run_shinka_eval` with `ValueError`
  before loading the candidate or writing results in PR #243. Empty evaluations
  no longer record a successful correctness verdict. Thanks to @sunghunkwag
  for the fix and regression tests.
- Keep prompt archive membership intact when an archived prompt reports fitness
  in PR #242. Avoid duplicate inserts that evicted another member and triggered
  a blocking database retry. Thanks to @ixchio for the fix and regression test.
- Bound Slurm cancellation waits and retain evaluations submitted during a
  hung-job cancellation so their results persist and their slots are released
  in PR #219.
- Isolate seed attempts from stale artifacts, validate results, and enforce
  local deadlines from launch in PR #220. Verify the submitted Slurm job's
  identity and successful completion, including when accounting data is
  temporarily unavailable. Bound cold-cache Docker image preparation for
  synchronous Slurm submissions. Make seed result publishing safe under
  cancellation and isolate artifacts from requeued jobs.
- Serialize SQLite run-state updates and repair legacy run metadata in PR #221.
  Keep legacy state deferred across upgrades until maintenance completes.
  Preserve valid best-score watermarks and restore best-program selection with
  the normal ranking rules.
- Stop fresh paid requests and retries at the known budget in PR #222. Recover
  charges for partial and cancelled work once and retry failed accounting writes.
  Save the paid seed receipt before diagnostic writes so resume can reuse it.
  Resume deferred generations when budget is available and interrupt retry sleeps
  while draining active requests.
- Resume missing generations and preserve interrupted artifacts in PR #223.
  Repair legacy failed seeds and replay deferred seed and child maintenance.
  Recover terminal charges once and rebuild the selected best export while
  preserving a valid export if staging fails. If no correct winner exists,
  retain the invalid historical export outside the public best path.
- Stop retrying provider errors that cannot succeed in PR #224. 401/402/403/404
  and account-wide failures (`API_KEY_INVALID`, `invalid_api_key`,
  `insufficient_quota`, Anthropic's empty credit balance) raise
  `LLMEndpointError`; other 4xx except 408/409/425/429/499 raise
  `RequestRejectedError`; an OpenRouter 403 is a rejected request. A run whose
  endpoints cannot be reached tries another model of the pool, then stops and
  leaves the generation for resume instead of recording every remaining
  generation as failed. A batch keeps the samples that were answered.
- Make Claude models other than Opus 4.8 and the 5.x family callable again in
  PR #224 by no longer sending `temperature` to Anthropic or Bedrock. The
  `temperatures` setting does not apply to Claude models.
- Reload `pricing_snapshot.json` on resume when it holds embedding entries,
  accept `ANTHROPIC_AUTH_TOKEN`, `AWS_BEARER_TOKEN_BEDROCK` and `AWS_REGION` in
  startup validation and `shinka_models`, and validate and map
  `reasoning_efforts` for every model family in PR #224. `""`, `none`,
  `minimal` and `xhigh` no longer raise `KeyError` on budget-based models, and
  `none` disables thinking on DeepSeek. A NaN or infinite reward no longer
  breaks LLM selection, two `local/` endpoints in one pool keep separate cached
  clients, `from shinka.llm import *` works, and `temperatures: 0` is accepted.
- Validate child evaluations like the seed in PR #225. A non-boolean `correct`,
  a missing or unreadable result file, a non-numeric or non-finite score on a
  correct program, or a correct result from a local evaluator that exited
  non-zero is stored as an incorrect program with a diagnostic. The row keeps
  the evaluator's feedback and the reported result in
  `metadata.rejected_evaluation`. `run_shinka_eval` writes `metrics.json`
  before `correct.json`, atomically, and serializes NumPy metric values.
- Keep the results of completed jobs in PR #225. A local job whose PID was used
  before is no longer skipped or dropped, results that cannot be read or stored
  are retried and then recorded as a failed generation, and a results read that
  hangs no longer blocks the job monitor. Program rows record the configured
  language, and non-finite metadata values no longer hide a row from duplicate
  detection.
- Leave the time limit of Slurm evaluation jobs to Slurm in PR #226, so queue
  wait no longer counts against `time`. `time` accepts every `sbatch --time`
  format for local and Slurm jobs and is validated when the job config is
  created; such values previously ended the run after generation 0.
- Harden async Slurm status handling in PR #226. A purged job id counts as
  finished, `squeue` has a timeout, tracked jobs share one `squeue` call every
  5 s, jobs stay tracked through a status outage, a job that is held or has not
  been running for 30 minutes is reported in a warning, and
  `slurm.monitor(verbose=True)` no longer raises `TypeError`.
- Derive the local hang limit used when `time` is unset from the longest
  successful evaluation in PR #226, and before the first success from the
  longest evaluation that has ended, up to one hour. Local evaluators run in
  their own process group, so timeouts and cancellations also stop `conda run`
  children and worker pools. Stopping a run cancels evaluations that are still
  running, after charges are saved and the database is closed, and local
  evaluators are killed on SIGTERM/SIGHUP.
- Stop an incorrect seed from trapping the run in fixing the seed in PR #227.
  Once a correct program exists, parents are sampled from correct programs and
  islands without one are seeded from it. `weighted` and `proportional` island
  selection work with negative, mixed-sign and large scores.
- Keep SEARCH/REPLACE patches inside EVOLVE-BLOCK regions in PR #227. A SEARCH
  can no longer hit a fragment of a longer line, a match inside the region is
  found even when the same text appears earlier outside it, and text outside
  the regions is left byte for byte.
- Restore the meta-summarizer state (saved to `meta_memory.json`) and the
  bandit baseline on resume in PR #227, without overwriting earlier
  `meta/meta_<N>.txt` files. Databases created before `system_prompt_id`
  existed open again, a run directory of the first releases
  (`evolution_db.sqlite`) resumes in the database it has, and
  `code_path_anim.py` and the throughput plots read the files and columns the
  runner writes.
- Open databases written before `attempt_log` existed in the WebUI instead of
  returning HTTP 500 in PR #228. Failed proposals show their code when the UI
  is opened from a directory other than the one the run was started in, and
  `shinka_visualize` exits with an error when it cannot listen on the given
  address.
- Run the fatal-signal hook when another thread takes the signal in PR #230.
  On Linux, of two signals sent back to back the second could go to another
  thread, and the hook that kills local evaluators then ran only when the main
  thread's blocking call returned.
- Make the closing cost table match the run accounting in PR #232, with failed
  and interrupted work on its own line. A resume restores the cost history,
  including proposals that were in evaluation when the run stopped, null and
  non-finite stored costs no longer break the summary, and the closing summary
  states how many generations produced a program and how many failed.
- Stop the model-selection bandits from sending proposals to a model whose
  proposals fail in PR #233. `ucb` and `thompson` let a model keep only the
  reliable share of its selection probability and keep a small probe share so
  a model that works again gets its weight back. Cost-aware UCB no longer
  treats a model without a cost report as free, Thompson sampling no longer
  keeps drawing a model that never completes a proposal, and
  `llm_dynamic_selection: thompson` starts with the default kwargs.
  `bandit_state.pkl` is strict JSON, and files with bare `-Infinity` tokens
  still load.
- Fix a run with three or more `headless/*` proposals in flight hanging on
  Ctrl-C in PR #234. A cancelled call no longer keeps a thread waiting for the
  CLI lock.
- Bring the configuration guide in line with the merged behavior in PR #231:
  `time` formats, the local hang limit, async Slurm status handling,
  child-result validation and retries, the endpoint-failure stop, and the
  reasoning-effort mapping per model family.
- Apply SEARCH/REPLACE patches with an empty SEARCH or REPLACE section in
  PR #239. Empty SEARCH appends to the editable region and empty REPLACE
  deletes the matched text. Thanks @ixchio.
- Preserve nested code fences in full rewrites in PR #240. Read the fenced
  program from `<CODE>`, support CRLF and indented fences, and reject malformed
  sections so examples in the description cannot become the rewrite.
  Thanks @ixchio.
- Read async novelty-check candidates and capture local and Slurm Python
  evaluator logs as UTF-8 in PR #241. Logs with invalid UTF-8 fall back to the
  host locale. Thanks @xiao98.

### Security

- Keep provider credentials out of local evaluation processes in PR #254.
  Candidate code runs in the evaluation process, and what it prints is stored
  and shown to the models. The process no longer gets variables whose names end
  in `_API_KEY` or the AWS, Anthropic and OpenAI token variables, and it runs
  with `SHINKA_SKIP_DOTENV=1` so that importing `shinka` does not load `.env`
  again. This lowers accidental exposure; it is not a sandbox: candidates run
  as the same user and can still read `.env` files and, on Linux, the
  environment of the Shinka process. Slurm jobs, keys under other names and an
  `activate_script` login shell are not covered. Thanks to @khoap1220-hue for
  the report and for testing the change on Windows.
- Confine WebUI file access to the root directory after resolving symlinks in
  PR #228. `/plot_file` serves only images, only the UI's own assets are served
  statically, `Access-Control-Allow-Origin: *` is removed, and requests with a
  foreign `Host` header are refused.
- Escape run data such as patch names, descriptions and metric names in the
  WebUI in PR #228. Meta notes are sanitized with DOMPurify, CDN scripts are
  pinned with SRI hashes, request text can no longer inject response headers,
  and the meta PDF export renders a note as text and links only.

## 0.0.8 - 2026-11-13

### Added

- Added configurable tournament parent selection in PR #217, with
  `tournament_top_k=8` and `tournament_num_draws=3` defaults. Draw distinct
  contestants uniformly from the selected island's highest-scoring correct,
  finite-scored archive entries and mutate a highest scorer, breaking winner
  ties uniformly. Empty eligible archives fall back to the island's eligible
  population; pool and draw sizes shrink to available candidates. The default
  parent selection strategy remains `weighted`.
- Expanded the bundled model catalog with OpenAI GPT-6, Claude 5.5/Fable 5.1,
  Gemini 4 Argon, Gemini 3.5 Flash-Lite and 3.6–3.8 Flash, and DeepSeek V4 Flash
  and V4 Pro. Added provider-specific reasoning and thinking controls, refreshed
  pricing, and historical-price overlays for upstream-removed IDs in PR #214.
  Also added Claude Fable 5.2 ($8 input / $40 output per million tokens) and
  Gemini 4 Hydrogen ($1.50 / $7.50), with adaptive Claude thinking and Gemini
  thinking-level controls.
  Gemini 3.7 Flash and Gemini 4 Argon use introductory 2026 pricing. Existing
  default model pools remain unchanged. Thanks @anantgar for Gemini 3.6 support.
- Added optional Weights & Biases logging with resumable run IDs, per-individual
  scores, timing and cost metrics, and final run summaries in PR #149. PR #177
  adds monotonic population/island snapshots and a secured metadata boundary.
  Thanks @anantgar.
- Added Verilog/SystemVerilog as a first-class evolution target in PR #137,
  including `.sv` task detection, syntax validation, EVOLVE-BLOCK marker support,
  failure-artifact rendering, and a self-contained RTLLM example. Thanks @Tyronita.
- Added startup pricing refresh from models.dev with conditional HTTP caching,
  validated offline fallback, provider-qualified model discovery, and per-run
  pricing snapshots in PR #141. The tutorial now includes a no-cost catalog
  preflight. Thanks @rodmarkun.
- Added evaluation output controls: `JobConfig.eval_verbose` suppresses framework
  progress output, and `DatabaseConfig.max_stdout_log_chars` limits persisted
  `stdout_log` metadata to its tail while keeping full logs on disk. Quiet mode
  (`run_shinka_eval(..., verbose=False)`) also suppresses result-save framework
  output in PR #140. Thanks @marcopirazzini.
- Added SLURM support for `numeric_threads_per_job`, applying numeric-library
  thread caps consistently across local and SLURM evaluation jobs in PR #140.
  Thanks @marcopirazzini.

### Changed

- Reused provider SDK clients and their HTTP connection pools across compatible
  requests, with explicit credential/configuration isolation, process-safe sync
  caching, event-loop-scoped async caching, and cache shutdown helpers in
  PR #164.
- Bounded stalled OpenAI-compatible endpoints in PR #144 (issue #143): request
  timeout, retry count, and backoff budgets are configurable through
  `SHINKA_LLM_TIMEOUT`, `SHINKA_LLM_MAX_RETRIES`, and `SHINKA_LLM_BACKOFF_*`
  environment variables. OpenAI SDK retries now default to `0`
  (`SHINKA_OPENAI_MAX_RETRIES`) so they no longer stack under ShinkaEvolve's own
  retry layers. Thanks @dexhunter.
- Reduced Python complexity-analysis overhead by parsing each candidate AST once
  while preserving the existing metrics contract in PR #175. Thanks @dexhunter.
- Relaxed the exact HTTPX dependency pin to a `>=0.27` compatibility lower
  bound in PR #181 (issue #180). Thanks @htmai-880.
- Hardened the `@claude` agent workflow in PR #195: only owners, members, and
  collaborators can trigger it, checkout credentials are not persisted, web
  tools are denied, and actions are pinned to full commit SHAs.
  Thanks @kazuki-hanai.
- Removed the automatic Claude Code Review pull-request workflow.

### Fixed

- Fixed RTLLM equivalence labels in PR #218: the default 16-cycle SAT check
  reports `bounded`; opt-in `RTLLM_PROVE=1` requires induction proofs with shared
  and real clock semantics before reporting `formal`. Added solver-output
  spoofing protection and compatibility with older Yosys versions. Thanks @prath47.
- Fixed `AsymmetricUCB` and `ThompsonSampler` with `asymmetric_scaling=False`:
  `exponential_base` defaults to `1.0`, which initialised the reward accumulator
  in log-space while `update()` accumulated it linearly, so every arm stayed at
  `-inf`. For `AsymmetricUCB` model selection collapsed to uniform; for
  `ThompsonSampler` the posterior kept learning through `alpha`/`beta`, but the
  adaptive reward range collapsed after the first decay. Exponential scaling now
  only activates together with asymmetric scaling, and a `bandit_state.pkl`
  saved by an affected run is reset to the prior with a warning on load, since
  its reward history cannot be recovered, in PR #191. Thanks @yurekami.
- Fixed prompt evolution resume inserting another seed when only generation-zero
  prompts exist, retaining stored prompt IDs, fitness history, and costs, in
  PR #216.
- Fixed custom prompt-model sampler settings being forwarded as raw provider
  arguments, allowing configured token limits and reasoning settings to work
  for both diff and full prompt mutations, in PR #216.
- Fixed billed empty OpenAI replies being omitted from budgets across single,
  batch, proposal, novelty, prompt, and meta-analysis calls in PR #211
  (issue #210). Output exhaustion stops proposal retries; failed charges survive
  resume, and recovered replies retain complete billed usage. Thanks @prath47.
- Fixed sync and async meta-summary metadata alignment and generation ordering
  after failed batch responses in PR #208. Thanks @lll-hhh.
- Fixed duplicated API, embedding, novelty, and meta-analysis costs on initial
  and spawned island copies in PR #215, preserving original spend and cumulative
  cost plots. Thanks @guudewie.
- Fixed population selection: archive inspirations stay unique across fallback
  selection (PR #202), multi-criteria ranking ties cannot let worse newcomers
  displace better programs (PR #199), and island migration selects all migrants
  before moving programs to preserve quotas and elites (PR #200).
  Thanks @flyingdoubleG.
- Fixed chart-to-program selection and cumulative-max step timing in PR #201.
  Thanks @guudewie.
- Fixed proposal metadata and LLM request settings diverging by reusing each
  proposal's sampled kwargs in PR #213. Thanks @yuiandyuki.
- Fixed evaluated-program imports for dataclasses with postponed annotations
  and pickling program-defined result types in PR #212. Thanks @yuiandyuki.
- Fixed circle-packing validation and scoring: invalid packings retain raw data
  and diagnostics while receiving the correct score in PR #205 (issue #197),
  and the notebook validator rejects negative radii and non-finite values in
  PR #209 (issue #203). Thanks @Yushu-Li, @iamgahr, @lll-hhh, and @maximusrufus.
- Local OpenAI-compatible endpoints fail without proposal retries on HTTP
  401/403/404, with a typed endpoint failure preserved in `failure.json`, in
  PR #204 (issue #196). Thanks @ToolongTD and @iamgahr.
- Fixed run completion reporting: `shinka_run` exits 1 when evolution produces
  no evolved program; seed-only runs and partial runs with evaluated candidates
  retain exit 0. The final database summary separates generation progress, seeds,
  island copies, and evolved programs, and labels row correctness as including
  copies.
- Fixed evaluation timeouts to start when evaluation begins, so slow LLM proposals
  no longer consume `LocalJobConfig.time` and cause immediate candidate termination
  in PR #198. Thanks @fortunto2.
- Fixed patch application and code extraction: shifted SEARCH/REPLACE patches
  preserve relative indentation and dedents (PR #190; thanks @yurekami),
  `extract_between` matches fence tags literally to avoid corrupting C++ rewrites
  or raising `re.error` on Python 3.10 (PR #193; thanks @MaxFreedomPollard), and
  empty SEARCH insertions preserve line boundaries and EVOLVE-BLOCK-END markers
  for consecutive patches and block-comment languages such as Wolfram
  (PR #185, issue #183; thanks @Atharva-Kanherkar).
- Fixed `ThompsonSampler.decay()` to avoid invalid-value warnings while arms
  remain unsampled in PR #192. Thanks @yurekami.
- Fixed provider response parsing: Anthropic dispatches by content-block type to
  avoid crashes and truncation for redacted, thinking-only, and multi-block
  responses (PR #188; thanks @Atharva-Kanherkar). OpenAI Responses finds assistant
  text by content type without mistaking reasoning or tool text for an answer
  (PR #142).
- Fixed pricing and usage accounting: Anthropic and DeepSeek sync/async queries
  agree on token costs, separate thinking tokens, and safely fall back to zero
  cost for models missing from the catalog. Runtime models.dev refreshes preserve
  pinned embedding-price overrides, and CSV reasoning flags handle whitespace
  and mixed value types, in PR #166.
- Fixed Gemini retry handling so unsupported structured-output requests fail
  immediately, synchronous retries are paced, and sync/async calls share the
  same default thinking budget, in PR #163.
- Fixed beam-search parent sampling to stay within the selected island and
  retain its active parent across samples in PR #194. Preserved zero-score
  ranking, metric/timestamp tie-breaks, and stored program fields on beam
  rollover. Thanks @tmkz4.
- Fixed Rust candidate validation on stable toolchains by replacing the
  nightly-only parser flag with isolated, non-mutating `rustfmt` syntax checks
  in PR #179. Thanks @Atharva-Kanherkar.
- Fixed Azure OpenAI LLM client construction to use the v1 base URL contract,
  avoiding doubled `/openai/v1/openai` request paths and 404 responses reported
  in PR #148 (issue #147).
- Fixed OpenAI retry handling so ShinkaEvolve respects provider `retry_after`
  hints from transient Cloudflare/API 5xx responses in PR #142.
- Fixed provider request compatibility: omitted unsupported `temperature` for
  DeepSeek V4 thinking calls, Claude Opus 4.8 on Anthropic and Bedrock, and GPT-5
  reasoning models on the Responses API. DeepSeek V4 receives thinking-mode
  controls and `reasoning_effort`, and its retry logs include model kwargs.
- Fixed Google GenAI client setup to detect broken IPv6 connectivity to Google
  API hosts and prefer IPv4 when needed in PR #142.
- Fixed spelling and grammar errors in the bundled prompts in PR #138.
  Thanks @anantgar.

## 0.0.7 - 2026-06-02

### Added

- Added Gemini 3.5 Flash pricing to the Google LLM pricing catalog.
- Added Claude Opus 4.8 pricing entries for the Anthropic API and Amazon Bedrock (`us.anthropic.claude-opus-4-8`) in the LLM pricing catalog.
- Added Wolfram Language as a first-class evolution target: registry entries (`wolfram`, `wl`, `wls`, `mathematica`), code-fence and EVOLVE-BLOCK marker support, and end-to-end coverage in `apply_diff` / `apply_full`.
- Added EVOLVE-BLOCK marker validation in `shinka.edit.marker_validation`, catching the LLM failure mode where a block-comment-language marker is emitted without its closing delimiter (Wolfram, Markdown), which would silently trap the candidate body inside a comment.
- Added the `examples/wolfram_gcd_sum` task: deoptimized seed for `S(N) = sum_{i,j in 1..N} GCD(i,j)`. The evaluator calibrates the baseline on every run by timing the seed through the same `RepeatedTiming` harness as the candidate, and the Wolfram-side timeout is configurable via `WOLFRAM_GCD_MAX_SECONDS`.
- Added Go as a first-class evolution target with `go`/`golang` language registration, `.go` task detection, WebUI failure-artifact support, regression coverage, and the `examples/go_collatz_steps` task.

### Fixed

- Fixed the WebUI dashboard so runs that have completed only the initial generation remain visible instead of being filtered out as empty results.
- Fixed the WebUI Ensembling tab so single-model Headless runs render visible data points and keep the top y-axis tick labels in view.

## 0.0.6 - 2026-05-03

### Added

- Added Headless CLI-backed LLM provider support via `headless/<agent>` model strings, defaulting to `npx -y @roberttlange/headless` for subscription-backed Codex, Claude, and other local agent calls.
- Added Headless startup validation, prompt artifacts, usage/cost parsing, and a `examples/sine_approx_headless` task showing API-free mutation calls with embeddings disabled.
- Added Vertex AI authentication support for Gemini LLM and embedding clients in PR #125. Thanks @wu375.
- Added async-runner validation for configured LLM and embedding model environment access before run artifacts are created in PR #127. Thanks @RobertTLange.
- Added GPT-5.5 and GPT-5.5 Pro entries to the OpenAI LLM pricing catalog.
- Added Fortran evolution support, including language detection, patch application, validation, visualization metadata, and a compiled heat-diffusion example in PR #131.

### Fixed

- Fixed bandit sampler resume from legacy or changed `llm_models` state so saved per-arm arrays are resized, name-aligned when possible, and cost-aware UCB range state remains active after loading `bandit_state.pkl` in PR #130, addressing issue #129.
- Fixed the WebUI embedding similarity heatmap so hydrated programs with empty embeddings no longer leave the tab stuck on `Loading full embedding data...`, and stale cached full-program data is refetched after summary updates.

## 0.0.5 - 2026-04-22

### Added

- Added the GitHub Pages documentation website for `shinka-evolve`.
- Added interactive async-throughput and UCB bandit-selection demos to the documentation website.
- Added dashboard sorting controls to the local WebUI so result cards can be reordered by the active setting.
- Added a `Hide Plot` / `Show Plot` toggle for the WebUI Throughput tab runtime timeline while keeping the plot visible by default.
- Added Claude Opus 4.7 pricing entries for the Anthropic API and Amazon Bedrock (`anthropic.claude-opus-4-7`) in the LLM pricing catalog.

### Changed

- Changed `shinka_run` startup output to use a minimal `Shinka CLI` banner while other launch paths keep the full gradient banner.
- Changed `enable_controlled_oversubscription` to default to `false` across the shared `EvolutionConfig` baseline and packaged Hydra evolution presets.
- Changed the WebUI meta header to show the active results directory directly in the info panel.
- Changed the WebUI Throughput tab runtime timeline to scale its height with worker-lane count so each worker keeps a dedicated visible row.

### Fixed

- Fixed async run-time regressions from proposal-failure persistence by keeping terminal failed proposals in `attempt_log` plus `failure.json` artifacts instead of inserting them into the main `programs` table during evolution runs.
- Fixed the local WebUI to render failed proposal nodes from `attempt_log` plus `failure.json` so failure lineage remains visible without storing synthetic failed programs in the main results database.
- Fixed failed terminal proposal and prompt-evolution cost accounting so the runtime API budget counter now reflects those spend buckets, and added runtime-timeline metadata for failed proposal nodes rendered from `attempt_log`.
- Fixed bandit summary tables to preserve readable `local/<model>` and `openrouter/<model>` labels while stripping endpoint and API-key query details from local OpenAI-compatible model labels.
- Fixed the LLM bandit sampling summary to use the same 120-column table width as the program, patch, and other Rich summaries.
- Fixed the default `AsymmetricUCB` bandit summary to omit the `div` and `log mean` columns for a more compact Rich table.
- Fixed the compare view so negative best scores remain visible instead of being clamped away by the WebUI summary logic.
- Fixed documentation links and metadata URLs to use the deployed GitHub Pages path capitalization (`/ShinkaEvolve/`).
- Fixed oversubscription regression coverage and docs so adaptive proposal backlog behavior is now clearly opt-in instead of implied by defaults.
- Fixed Gemini client timeout handling so the shared second-based timeout is converted to the millisecond unit expected by `google-genai`, avoiding accidental `1.2s` read timeouts on long-running requests.
- Fixed async runtime regressions from sampling/evaluation worker-lane persistence by falling back to timestamp-based throughput lane inference instead of storing those lane IDs in program metadata.
- Fixed local WebUI cache staleness by disabling browser caching for the main HTML shells (`index.html`, `viz_tree.html`, `compare.html`) served by the local visualization server.
- Fixed WebUI Throughput tab hydration so `right_tab=throughput` restores reliably after data loads and the generation runtime timeline renders pool stages using timestamp-inferred sampling/evaluation lanes on the current Plotly build.

## 0.0.4 - 2026-04-06

### Added

- Added a new `shinka_models` CLI that inspects the current environment plus discovered `.env` files and reports which priced LLM and embedding models are available to use.
- Added per-model `api_key_env` support for local OpenAI-compatible LLM and embedding backends, allowing credentials to be selected inline via `local/<model>@http(s)://...?...api_key_env=ENV_VAR`.

### Changed

- Changed `shinka_models` default output to a compact JSON object with separate `embedding` and `llm` model lists, while `--verbose` now emits provider-level availability details with the same top-level lists.
- Updated the `shinka-run` skill so run planning must validate mutation, meta-recommendation, prompt-evolution, and embedding models against `shinka_models` before launching evolution.
- Improved local async runtime scaling by launching evaluation subprocesses with the active project interpreter, capping per-process numeric-library thread fan-out, and reducing local monitor polling latency.
- Moved prompt-fitness percentile recomputation off the prompt side-effect hot path and onto a debounced background task using fresh read-only database connections.
- Updated the circle-packing scaling presets to run for `100` generations and reduced `max_patch_resamples` to `1` for the small / medium / large benchmark configs.

### Fixed

- Fixed adaptive proposal targeting so invalid `proposal_target_hard_cap` values below evaluation capacity no longer silently disable oversubscription.
- Fixed prompt-percentile background refresh to avoid SQLite thread-affinity failures when recomputing prompt fitness during async runs.
- Fixed Windows Unicode handling for async candidate-file I/O, diff summaries, and best-path exports by forcing UTF-8 reads and writes on LLM-generated artifacts.

## 0.0.3 - 2026-04-04

### Added

- Added local OpenAI-compatible embedding endpoint support via `evo.embedding_model=local/<model>@http(s)://host[:port]/v1`.
- Added `CONTRIBUTING.md` plus GitHub issue and pull-request templates to document the contribution flow.
- Added Python throughput plotting utilities in `shinka.plots` for generation runtime timelines and normalized occupancy-over-time views.
- Added a durable SQLite `generation_event_log` journal for async generation lifecycle debugging, including stop and persistence-failure events.
- Added regression coverage for the new Python throughput plotting helpers, including pool-slot prep, occupancy math, and legend/layout behavior.
- Added regression coverage for concurrent async completed-job persistence so multi-worker postprocessing throughput stays exercised.
- Added regression coverage for lightweight program summaries and WebUI embed-tab hydration so similarity matrices only render from fully loaded embedding data.

### Changed

- Reworked async completion handling so completed scheduler jobs are detected immediately, evaluation slots are released before persistence finishes, and shutdown now waits for queued completed-job batches plus post-persistence side effects to drain.
- Moved database archive / best-program / island maintenance off the insert hot path via deferred replay hooks, while letting async writers use fresh worker-local connections and merge runtime metadata back into the shared DB state.
- Expanded pipeline timing metadata with post-evaluation queue wait, post-persistence side-effect timing, and summary statistics for end-to-end async throughput analysis.
- Tuned `examples/circle_packing/shinka_long.yaml` for a smaller long-run preset and ignored generated `results*` / `shinka_scale*` artifacts in the repo root.
- Renamed the local backend guide from `docs/support_local_llm.md` to `docs/support_local_models.md` and expanded it to cover local embedding backends alongside local LLMs.
- Refactored async code validation to use a shared subprocess helper across Python, Rust, Swift, JSON, and C++ validators without changing validation behavior.
- Updated `examples/circle_packing/load_results.ipynb` to include the new throughput plots at the bottom of the notebook.
- Updated `examples/circle_packing/load_results.ipynb` and `examples/circle_packing/shinka_long.yaml` for the latest large async circle-packing run analysis setup.
- Refined Python throughput plot legends to use compact centered panels below each subplot for cleaner notebook rendering.
- Reduced the async generation journal to high-signal failure/stop events only so persistence debugging does not add heavy hot-path overhead.

### Fixed

- Fixed completion-time accounting so retried or duplicate-persisted jobs keep the original scheduler completion timestamp instead of inflating evaluation duration.
- Fixed the async job monitor to finalize cleanly once the generation target is reached, even when no jobs remain active at the polling boundary.
- Fixed high-concurrency SQLite persistence regressions by covering deferred maintenance replay, multi-writer overlap, and shutdown drain behavior with new recovery and database tests.
- Fixed async proposal scheduling so `num_generations` is now a hard cap on assigned proposal generations instead of launching extra `gen_*` attempts to compensate for failed or discarded work.
- Fixed async evaluation slot lifecycle bugs so local evaluation concurrency no longer exceeds `max_evaluation_jobs` through stale double-release of reassigned worker slots.
- Fixed retry-time completion accounting so successful DB retries refresh async progress before the hard generation-budget stop condition is evaluated.
- Fixed async database retry races by treating in-flight `source_job_id` inserts as already claimed, preventing duplicate persisted programs while timed-out writes are still finishing in worker threads.
- Fixed async resume/recovery bookkeeping so restarted runs continue from the number of persisted completed programs instead of stopping early when failed proposals or hung local evals left gaps in generation IDs.
- Fixed WebUI meta-analysis labeling so `meta_*.txt` snapshots are presented as meta updates / processed-count checkpoints instead of misleading generation numbers.
- Fixed duplicate-retry recovery so already-persisted jobs replay post-persistence side effects exactly once, restoring missing meta-memory updates after DB timeouts.
- Fixed SQLite persistence stability by increasing busy timeouts and the outer async DB-add timeout for long high-concurrency runs.
- Fixed Python throughput plot preparation so frames without optional metadata columns like `is_island_copy`, `patch_name`, or `model_name` still render correctly.
- Fixed legacy throughput accounting in both the Python plotter and WebUI Throughput tab so reused worker lanes no longer show impossible peaks like `31/20`.
- Fixed the WebUI embed tab so summary-only loads or single lazily hydrated programs no longer produce a misleading 1x1 similarity matrix instead of the full run.

## 0.0.2 - 2026-03-22

### Added

- Added adaptive proposal oversubscription controls and documentation for bounded async proposal backlogs.
- Added a new `Throughput` tab in the WebUI with runtime timeline, worker occupancy, normalized occupancy, occupancy distribution, completion-rate, and utilization summaries.
- Added regression coverage for WebUI runtime timeline and Throughput-tab structure.

### Changed

- Improved async runtime accounting so evaluation timing starts at evaluation-slot acquisition instead of scheduler submission.
- Improved runtime timeline rendering in the WebUI, including better legend placement and spawned-island copy deduplication for resource-usage plots.
- Improved the embedding similarity matrix layout so large runs preserve cell size and scroll cleanly instead of collapsing visually.
- Expanded `docs/async_evolution.md` with detailed explanations of controlled oversubscription settings and tuning heuristics.

### Fixed

- Prevented duplicate async program persistence for the same completed scheduler job by treating `source_job_id` writes as idempotent.
- Fixed inflated runtime timeline peaks caused by counting spawned-island copies as separate runtime jobs.
- Fixed runtime timeline legend overlap and related layout issues in the WebUI.

## 0.0.1 - 2026-03-12

First PyPI release for `shinka-evolve`.

### Added

- Initial PyPI release for `shinka-evolve`.
- Trusted publishing workflow via GitHub Actions.
- Packaged Hydra presets and release artifact checks for PyPI builds.
- Added a full async pipeline via `ShinkaEvolveRunner` for concurrent proposal generation and evaluation.
- Added prompt co-evolution support, including a system-prompt archive, prompt mutation, and prompt fitness tracking.
- Added island sampling strategies via `shinka/database/island_sampler.py` (`uniform`, `equal`, `proportional`, `weighted`).
- Added fix-mode prompts for incorrect-only populations.
- Added new plotting modules:
  - `shinka/plots/plot_costs.py`
  - `shinka/plots/plot_evals.py`
  - `shinka/plots/plot_time.py`
  - `shinka/plots/plot_llm.py`
- Added new documentation:
  - `docs/async_evolution.md`
  - `docs/design/dynamic_evolve_markers.md`
  - `docs/design/evaluation_cascades.md`
- Added the `examples/game_2048` example.

### Changed

- Refactored the API around `ShinkaEvolveRunner` and the async evolution pipeline.
- Added prompt co-evolution, expanded island logic, provider-based LLM and embedding modules, and a major WebUI refresh.
- Preserved original shorthand launch syntax such as `variant=...`, `task=...`, `database=...`, and `cluster=...`.
- Expanded island and parent sampling logic, including dynamic island spawning on stagnation.
- Refactored the LLM and embedding stack into provider-based modules.
- `ShinkaEvolveRunner` gained stronger resume behavior, fix-mode sampling fallback, and richer metadata/cost accounting.
- Database model expanded with dynamic island spawning controls, island selection strategy config, and `system_prompt_id` lineage.
- `shinka/core/wrap_eval.py` gained per-run process parallelism, deterministic ordering, clearer worker error surfacing, early stopping, optional plot artifacts, and NaN/Inf score guards.
- WebUI backend/frontend expanded with summary/count/details/prompts/stats/plots endpoints plus dashboard and compare views.
- README and install docs were updated to prefer PyPI install and document `--config-dir` for user-defined presets.
- `pyproject.toml` packaging/dependency updates:
  - `google-generativeai` -> `google-genai`
  - added `psutil`
  - pinned `httpx==0.27`
  - updated setuptools packaging config

### Cost Budgeting

- `max_api_costs` became a first-class runtime budget guard in evolution runners.
- Budget checks use committed cost:
  - realized DB costs (`api_costs`, `embed_cost`, `novelty_cost`, `meta_cost`)
  - plus estimated cost of in-flight work
- Once the budget is reached, new proposals stop and the runner drains ongoing jobs.
- If `num_generations` is omitted, `max_api_costs` is required to bound the run.
