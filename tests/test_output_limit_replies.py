"""A reply that hits the output limit before any text is sent and billed only once."""

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from anthropic.types import Message
from google.genai.types import GenerateContentResponse
from openai.types.chat import ChatCompletion

import shinka.llm.query as query_module
from shinka.core import EvolutionConfig, ShinkaEvolveRunner
from shinka.core.novelty_judge import NoveltyJudge
from shinka.database import DatabaseConfig, Program
from shinka.launch import LocalJobConfig
from shinka.llm.llm import AsyncLLMClient, LLMClient
from shinka.llm.providers.pricing import calculate_cost

INPUT_TOKENS, OUTPUT_TOKENS = 1000, 16384
EVALUATE = """import json, sys
results = sys.argv[sys.argv.index("--results_dir") + 1]
json.dump({"combined_score": 1.0}, open(results + "/metrics.json", "w"))
json.dump({"correct": True, "error": None}, open(results + "/correct.json", "w"))
"""


def _anthropic_reply(text, stop):
    content = [{"type": "thinking", "thinking": "Hm", "signature": "s"}]
    if text is not None:
        content.append({"type": "text", "text": text})
    return Message.model_validate(
        {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "model": "claude",
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {
                "input_tokens": INPUT_TOKENS,
                "output_tokens": OUTPUT_TOKENS,
                "output_tokens_details": {"thinking_tokens": OUTPUT_TOKENS},
            },
        }
    )


def _gemini_reply(text, stop):
    parts = [{"text": "Hm", "thought": True}]
    if text is not None:
        parts.append({"text": text})
    return GenerateContentResponse.model_validate(
        {
            "candidates": [{"content": {"parts": parts}, "finish_reason": stop}],
            "usage_metadata": {
                "prompt_token_count": INPUT_TOKENS,
                "thoughts_token_count": OUTPUT_TOKENS,
            },
        }
    )


def _chat_reply(text, stop):
    message = {"role": "assistant", "content": text, "reasoning_content": "Hm"}
    return ChatCompletion.model_validate(
        {
            "id": "chat",
            "object": "chat.completion",
            "created": 0,
            "model": "chat",
            "choices": [{"index": 0, "finish_reason": stop, "message": message}],
            "usage": {
                "prompt_tokens": INPUT_TOKENS,
                "completion_tokens": OUTPUT_TOKENS,
                "total_tokens": INPUT_TOKENS + OUTPUT_TOKENS,
                "completion_tokens_details": {"reasoning_tokens": OUTPUT_TOKENS},
            },
        }
    )


# provider: (model, reply builder, stop at the output limit, another stop without text)
PROVIDERS = {
    "anthropic": ("claude-opus-5-5", _anthropic_reply, "max_tokens", "refusal"),
    "google": ("gemini-3.8-flash", _gemini_reply, "MAX_TOKENS", "SAFETY"),
    "deepseek": ("deepseek-v4-pro", _chat_reply, "length", "content_filter"),
    # A priced name, so that the test can see the cost of a local reply.
    "local_openai": ("gpt-5-mini", _chat_reply, "length", "content_filter"),
}
every_provider = pytest.mark.parametrize("provider", PROVIDERS)
sync_and_async = pytest.mark.parametrize("mode", ["sync", "async"])


def _price_of_one_reply(model):
    return pytest.approx(sum(calculate_cost(model, INPUT_TOKENS, OUTPUT_TOKENS)))


def _connect(monkeypatch, provider, mode, reply):
    """Let a provider always give this reply. Returns its model and the requests."""
    model = PROVIDERS[provider][0]
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return reply

    async def create_async(**kwargs):
        return create(**kwargs)

    send = create if mode == "sync" else create_async
    endpoint = SimpleNamespace(create=send, generate_content=send)
    client = SimpleNamespace(
        messages=endpoint, models=endpoint, chat=SimpleNamespace(completions=endpoint)
    )
    client.aio = client
    client.with_options = lambda **options: client
    getter = "get_client_llm" if mode == "sync" else "get_async_client_llm"
    monkeypatch.setattr(
        query_module,
        getter,
        lambda name, structured_output=False: (client, model, provider),
    )
    return model, requests


def _ask(monkeypatch, provider, mode, reply):
    model, requests = _connect(monkeypatch, provider, mode, reply)

    async def no_sleep(seconds):
        pass

    monkeypatch.setattr("time.sleep", lambda seconds: None)
    monkeypatch.setattr(asyncio, "sleep", no_sleep)

    client_type = LLMClient if mode == "sync" else AsyncLLMClient
    result = client_type(model_names=model, verbose=False).query(
        "msg", "sys", llm_kwargs={"model_name": model, "max_tokens": OUTPUT_TOKENS}
    )
    if mode == "async":
        result = asyncio.run(result)
    assert result.cost == _price_of_one_reply(model)
    return result, len(requests)


@every_provider
@sync_and_async
@pytest.mark.parametrize("text", [None, "\n\n"])
def test_reply_without_text_at_the_limit_is_billed_and_not_sent_again(
    monkeypatch, provider, mode, text
):
    _, build, limit, _ = PROVIDERS[provider]

    result, requests = _ask(monkeypatch, provider, mode, build(text, limit))

    assert requests == 1
    assert result.content is None
    assert result.incomplete_reason == "max_output_tokens"
    tokens = (result.input_tokens, result.output_tokens, result.thinking_tokens)
    assert tokens == (INPUT_TOKENS, 0, OUTPUT_TOKENS)


@every_provider
@sync_and_async
def test_text_that_was_cut_off_at_the_limit_is_still_used(monkeypatch, provider, mode):
    _, build, limit, _ = PROVIDERS[provider]

    result, requests = _ask(monkeypatch, provider, mode, build("A = 2.0 +", limit))

    assert requests == 1
    assert result.content == "A = 2.0 +"
    assert result.incomplete_reason is None


@every_provider
@sync_and_async
def test_other_stops_without_text_are_not_output_limits(monkeypatch, provider, mode):
    _, build, _, other_stop = PROVIDERS[provider]

    result, requests = _ask(monkeypatch, provider, mode, build(None, other_stop))

    assert requests == 1
    assert not result.content
    assert result.incomplete_reason is None


@sync_and_async
def test_blocked_gemini_prompt_without_candidates_is_not_an_output_limit(
    monkeypatch, mode
):
    reply = _gemini_reply(None, "SAFETY")
    reply.candidates = None

    result, requests = _ask(monkeypatch, "google", mode, reply)

    assert requests == 1
    assert result.content == ""
    assert result.incomplete_reason is None


def test_local_reply_with_more_thinking_than_output_has_no_negative_tokens(monkeypatch):
    reply = _chat_reply("A = 2", "stop")
    reply.usage.completion_tokens_details.reasoning_tokens = OUTPUT_TOKENS + 1

    result, _ = _ask(monkeypatch, "local_openai", "sync", reply)

    assert result.output_tokens == 0


def test_runner_sends_one_request_and_keeps_its_cost_on_resume(monkeypatch, tmp_path):
    reply = _anthropic_reply(None, "max_tokens")
    model, requests = _connect(monkeypatch, "anthropic", "async", reply)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "invented")
    (tmp_path / "initial.py").write_text("A = 1\n")
    (tmp_path / "evaluate.py").write_text(EVALUATE)

    def run():
        runner = ShinkaEvolveRunner(
            EvolutionConfig(
                num_generations=2,
                max_patch_attempts=2,
                llm_models=[model],
                embedding_model=None,
                init_program_path=str(tmp_path / "initial.py"),
                results_dir=str(tmp_path / "results"),
            ),
            LocalJobConfig(eval_program_path=str(tmp_path / "evaluate.py")),
            DatabaseConfig(num_islands=1),
            verbose=False,
        )
        runner.run()
        return runner.total_api_cost

    assert run() == _price_of_one_reply(model)
    assert run() == _price_of_one_reply(model)
    assert len(requests) == 1


def test_novelty_judge_without_a_verdict_accepts_and_is_billed(monkeypatch):
    reply = _anthropic_reply(None, "max_tokens")
    model, _ = _connect(monkeypatch, "anthropic", "sync", reply)
    judge = NoveltyJudge(novelty_llm_client=LLMClient(model_names=model, verbose=False))

    is_novel, _, cost = judge.check_llm_novelty(
        "A = 2", Program(id="old", code="A = 1")
    )

    assert is_novel  # Like a judge from OpenAI.
    assert cost == _price_of_one_reply(model)


def test_novelty_example_counts_a_judge_reply_without_text(monkeypatch, tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples" / "novelty_generator"
    monkeypatch.syspath_prepend(str(example))
    spec = importlib.util.spec_from_file_location(
        "novelty_evaluate", example / "evaluate.py"
    )
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)
    judge = SimpleNamespace(
        get_kwargs=dict,
        query=lambda **kwargs: SimpleNamespace(content=None, cost=0.25),
    )
    monkeypatch.setattr(evaluate, "LLMClient", lambda **kwargs: judge)
    program = tmp_path / "main.py"
    program.write_text(
        "def run_experiment(seeds):\n    return ['output'] * len(seeds)\n"
    )

    metrics = evaluate.evaluate_with_lm_judge(str(program), str(tmp_path))

    assert metrics["combined_score"] == 0
    assert metrics["private"] == {"evaluation_cost": pytest.approx(0.75)}
