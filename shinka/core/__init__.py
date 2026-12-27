from typing import TYPE_CHECKING

from shinka._lazy import make_lazy_exports

from .wrap_eval import run_shinka_eval

if TYPE_CHECKING:
    from .config import EvolutionConfig
    from .async_runner import ShinkaEvolveRunner
    from .sampler import PromptSampler
    from .summarizer import MetaSummarizer
    from .novelty_judge import NoveltyJudge
    from .async_novelty_judge import AsyncNoveltyJudge
    from .prompt_evolver import (
        SystemPromptEvolver,
        SystemPromptSampler,
        AsyncSystemPromptEvolver,
    )
else:
    __getattr__, __dir__ = make_lazy_exports(
        __name__,
        "config",
        "async_runner",
        "sampler",
        "summarizer",
        "novelty_judge",
        "async_novelty_judge",
        "prompt_evolver",
    )

__all__ = [
    "PromptSampler",
    "MetaSummarizer",
    "NoveltyJudge",
    "AsyncNoveltyJudge",
    "ShinkaEvolveRunner",
    "EvolutionConfig",
    "run_shinka_eval",
    "SystemPromptEvolver",
    "SystemPromptSampler",
    "AsyncSystemPromptEvolver",
]
