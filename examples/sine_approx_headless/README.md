# Headless Math Approximation Example

This task uses a subscription-backed Headless CLI agent for Shinka mutations.
The evolved program approximates `sin(x)` on `[-pi, pi]` without calling a standard sine implementation. The evaluator reports bounded approximation metrics and disables embeddings, so no provider API key is needed for mutation calls.

```bash
shinka_run \
  --task-dir examples/sine_approx_headless \
  --results_dir results/sine_approx_headless \
  --num_generations 5 \
  --max-evaluation-jobs 1 \
  --max-proposal-jobs 1 \
  --set evo.llm_models='["headless/codex@gpt-5.5?effort=high"]' \
  --set evo.embedding_model=null \
  --set evo.patch_types='["full", "diff"]' \
  --set evo.patch_type_probs='[0.5, 0.5]'
```

Before the run starts, Shinka executes the configured Headless command with
`--check`. Each mutation prompt is saved under the run directory in
`headless_prompts/` and copied into the matching `gen_*/attempts/...` folder.

The Python runner variant uses both Codex and Claude through Headless, runs for
10 target generations, and uses concurrency of 2:

```bash
python examples/sine_approx_headless/run_evo.py
```

## What the evaluator allows

`evaluate.py` keeps mutation models off the shortcut of calling a library sine:

- Imports are limited to `__future__`, a short list of `math` names
  (constants, rounding, `sqrt`; nothing trigonometric or exponential) and
  common `typing` names. `ALLOWED_IMPORTS` in `evaluate.py` holds the list.
- `compile`, `eval`, `exec`, `getattr` and `vars` raise, and dunder attribute
  access such as `obj.__class__` is rejected.

A candidate that breaks a rule is stored as incorrect, with the reason as its
feedback.

This is a guard-rail, not a sandbox. Candidates run inside the evaluator
process with its environment and file access (a local evaluation starts
without the provider API keys, see `docs/configuration.md`), and the checks do
not catch every indirect route to a library sine (a complex power such as
`(-1.0) ** (x / pi)`, for example).
