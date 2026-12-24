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


def test_container_launcher_runs_live_against_docker_and_podman() -> None:
    """The live tests skip without an image, so the job must name one."""
    workflow = _read(".github/workflows/ci.yml")
    job = workflow.split("  container-launcher:", 1)[1]

    assert "permissions:\n      contents: read" in job
    assert 'runtime: ["docker", "podman"]' in job
    assert "SHINKA_CONTAINER_LIVE_RUNTIME: ${{ matrix.runtime }}" in job
    assert "mirror.gcr.io/library/python:3.12-slim" in job
    assert "public.ecr.aws/docker/library/python:3.12-slim" in job
    assert "docker.io/library/python:3.12-slim" in job
    assert 'echo "SHINKA_CONTAINER_LIVE_IMAGE=$PULLED_IMAGE" >> "$GITHUB_ENV"' in job
    assert "SHINKA_CONTAINER_LIVE_TASK_IMAGE: localhost/shinka-task:ci" in job
    assert "uv export --locked --no-dev --no-emit-project --no-hashes" in job
    assert "--no-deps /src" in job
    assert '${{ matrix.runtime }} pull "$candidate"' in job
    assert '${{ matrix.runtime }} build -t "$SHINKA_CONTAINER_LIVE_TASK_IMAGE"' in job
    assert "uv run pytest -q -rA -s tests/test_local_container_live.py" in job
