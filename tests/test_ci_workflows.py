import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text()


def test_public_ci_excludes_secret_backed_tests() -> None:
    workflow = _read(".github/workflows/ci.yml")

    assert 'pytest -q -m "not requires_secrets and not models_dev_live"' in workflow


def test_public_ci_tests_the_oldest_supported_python() -> None:
    """`requires-python` promises a version that only a CI run keeps working."""
    oldest = re.search(r'requires-python = ">=(\d+\.\d+)"', _read("pyproject.toml"))
    assert oldest is not None
    workflow = _read(".github/workflows/ci.yml")

    versions = re.search(r"python-version: \[([^\]]*)\]", workflow)
    assert versions is not None
    assert f'"{oldest.group(1)}"' in versions.group(1)
    assert "python-version: ${{ matrix.python-version }}" in workflow


def test_public_ci_installs_stable_rustfmt() -> None:
    workflow = _read(".github/workflows/ci.yml")

    assert (
        "rustup toolchain install stable --profile minimal --component rustfmt"
        in workflow
    )
    assert "rustup default stable" in workflow
    assert "rustfmt --version" in workflow


def test_integration_workflow_exists_for_secret_backed_tests() -> None:
    workflow = _read(".github/workflows/integration.yml")

    assert "workflow_dispatch:" in workflow
    assert "schedule:" in workflow
    assert "push:" in workflow
    assert 'pytest -q -m "requires_secrets"' in workflow
    assert 'pytest -q -m "models_dev_live"' in workflow
    assert "OPENAI_API_KEY" in workflow


def test_pytest_markers_are_registered() -> None:
    pyproject = _read("pyproject.toml")

    assert 'addopts = "--strict-markers"' in pyproject
    assert "integration: live external/provider integration coverage" in pyproject
    assert "models_dev_live: live models.dev catalog contract coverage" in pyproject
    assert (
        "requires_secrets: tests that need CI secrets or private credentials"
        in pyproject
    )
