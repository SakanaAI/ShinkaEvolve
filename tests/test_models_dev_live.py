from __future__ import annotations

import re
from pathlib import Path

import pytest

from shinka.defaults import default_llm_models
from shinka.pricing.catalog import (
    PricingConfig,
    PricingMode,
    catalog_from_models_dev_payload,
    refresh_model_catalog,
)
from shinka.tools.pricing.generate_csvs import (
    MODELS_DEV_API_URL,
    load_models_dev_payload,
)

ROOT = Path(__file__).resolve().parents[1]
COPIED_BY_USERS = (
    "README.md",
    "docs",
    "examples",
    "shinka/cli",
    "shinka/configs",
    "skills",
)
INLINE_OR_YAML_LIST = re.compile(
    r"llm_models[^\w\[\n]*(?:\[([^\]]*)\]|\n((?:\s*- [\"\w./:@?=-]+\n)+))"
)
MODEL_NAME = re.compile(r"[a-z][\w./:@?=-]+")


def _shipped_models() -> set[str]:
    models = set(default_llm_models())
    for name in COPIED_BY_USERS:
        root = ROOT / name
        for path in [root] if root.is_file() else root.rglob("*"):
            if name == "examples" and any(
                part.startswith("results") for part in path.relative_to(root).parts
            ):
                continue
            if path.is_file() and path.suffix in {".ipynb", ".md", ".py", ".yaml"}:
                text = path.read_text(encoding="utf-8")
                for inline, items in INLINE_OR_YAML_LIST.findall(text):
                    block = re.sub(r"#.*", "", inline + items)
                    models.update(MODEL_NAME.findall(block))
    return models


@pytest.mark.models_dev_live
def test_shipped_models_are_still_offered() -> None:
    live_catalog = catalog_from_models_dev_payload(
        load_models_dev_payload(MODELS_DEV_API_URL), include_bundled=False
    )
    offered = {
        entry.model_name for entry in live_catalog.entries if entry.kind == "llm"
    }
    hosted = {
        model
        for model in _shipped_models()
        if not model.startswith(("azure-", "headless/", "local/"))
    }

    assert hosted - offered == set()


@pytest.mark.models_dev_live
def test_live_models_dev_catalog_prices_representative_models(tmp_path: Path) -> None:
    snapshot = refresh_model_catalog(
        PricingConfig(mode=PricingMode.REQUIRED, cache_dir=tmp_path)
    )

    assert snapshot.source == "live"
    for model_name in (
        "gpt-6.1-terra",
        "gemini-3-flash-preview",
        "claude-sonnet-4-6",
        "deepseek-chat",
        "openrouter/qwen/qwen3-coder",
        "us.anthropic.claude-sonnet-4-6-v1:0",
    ):
        price = snapshot.catalog.get_by_name(model_name)
        assert price.input_price >= 0
        assert price.output_price is not None and price.output_price >= 0

    embedding = snapshot.catalog.get_by_name("text-embedding-3-small", kind="embedding")
    assert embedding.input_price > 0

    pinned_embedding_prices = {
        "gemini-embedding-exp-03-07": 0.0,
        "gemini-embedding-2-preview": 0.2 / 1_000_000,
    }
    for model_name, expected_price in pinned_embedding_prices.items():
        embedding = snapshot.catalog.get_by_name(model_name, kind="embedding")
        assert embedding.input_price == pytest.approx(expected_price)
