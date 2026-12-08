"""The web UI's live prompt fitness follows the stored rule: a mean over all trials."""

import json
import re
import subprocess
from pathlib import Path
from typing import List, Optional

import pytest

VIZ_TREE_HTML = (
    Path(__file__).resolve().parents[1] / "shinka" / "webui" / "viz_tree.html"
)


def _js_function(name: str) -> str:
    html = VIZ_TREE_HTML.read_text(encoding="utf-8")
    match = re.search(rf"function {name}\([^)]*\)\s*\{{", html)
    assert match, f"{name} is not in viz_tree.html"
    depth = 0
    for index in range(html.find("{", match.start()), len(html)):
        depth += {"{": 1, "}": -1}.get(html[index], 0)
        if depth == 0:
            return html[match.start() : index + 1]
    raise AssertionError(f"{name} has no end")


def _live_fitness(trial_count: Optional[int], beat_percents: Optional[List[float]]):
    script = (
        f"{_js_function('livePromptFitness')}\n"
        f"const result = livePromptFitness({json.dumps(trial_count)}, "
        f"{json.dumps(beat_percents)});\n"
        "console.log(JSON.stringify(result));"
    )
    done = subprocess.run(
        ["node", "-e", script], check=True, capture_output=True, text=True
    )
    return json.loads(done.stdout)


def test_trials_without_a_program_give_zero_not_unknown():
    """A prompt whose requests all gave no program has no program ids to load."""
    assert _live_fitness(4, []) == 0


def test_failed_trials_lower_the_live_fitness():
    assert _live_fitness(4, [90.0, 50.0]) == pytest.approx(0.35)


def test_prompt_without_a_trial_has_no_live_fitness():
    assert _live_fitness(0, []) is None
    assert _live_fitness(None, []) is None


def test_programs_that_are_not_loaded_leave_the_live_fitness_unknown():
    assert _live_fitness(4, None) is None


def test_trial_count_below_the_loaded_programs_is_not_trusted():
    assert _live_fitness(1, [80.0, 40.0]) == pytest.approx(0.6)


def test_prompt_panel_asks_for_zero_when_the_prompt_has_no_programs():
    panel = _js_function("selectPromptNode")
    assert re.search(
        r"let liveFitness = programIds\.length === 0\s*"
        r"\? livePromptFitness\(promptData\.program_count, \[\]\)\s*: null;",
        panel,
    )
    assert (
        "liveFitness = livePromptFitness(promptData.program_count, beatPercents);"
        in panel
    )
