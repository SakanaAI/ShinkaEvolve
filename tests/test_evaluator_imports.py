import json
import subprocess
import sys

import pytest

RUNNER_DEPENDENCIES = ["anthropic", "google.genai", "openai", "pandas"]


def _run_in_new_process(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize(
    ("evaluator_import", "unused"),
    [
        ("from shinka.core import run_shinka_eval", [*RUNNER_DEPENDENCIES, "hydra"]),
        ("import shinka.eval_hydra", RUNNER_DEPENDENCIES),
    ],
    ids=["run_shinka_eval", "eval_hydra"],
)
def test_evaluators_do_not_load_the_runner_dependencies(
    evaluator_import: str, unused: list[str]
) -> None:
    loaded = _run_in_new_process(
        "import json, sys\n"
        f"{evaluator_import}\n"
        "import shinka.core\n"
        # To pickle a SciPy function, pickle asks every loaded module for its name.
        "assert not hasattr(shinka.core, 'expit')\n"
        f"print(json.dumps([m for m in {unused} if m in sys.modules]))"
    )

    assert json.loads(loaded) == []


def test_packages_still_offer_their_submodules_and_names() -> None:
    _run_in_new_process(
        "import shinka.core, shinka.utils\n"
        "for package in (shinka.core, shinka.utils):\n"
        "    assert set(package.__all__) <= set(dir(package))\n"
        "shinka.core.billing, shinka.utils.load_df\n"
        "for package in (shinka.core, shinka.utils):\n"
        "    assert all(hasattr(package, name) for name in package.__all__)"
    )


def test_a_failed_import_of_the_runner_shows_the_cause() -> None:
    # An empty module stands in for a release without a name that Shinka needs.
    message = _run_in_new_process(
        "import sys, types\n"
        "sys.modules['backoff'] = types.ModuleType('backoff')\n"
        "try:\n"
        "    from shinka.core import ShinkaEvolveRunner\n"
        "except Exception as error:\n"
        "    print(error)"
    )

    assert "module 'backoff' has no attribute 'on_exception'" in message
