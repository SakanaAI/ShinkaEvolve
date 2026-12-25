import backoff
import logging
import openai
from shinka.api_budget import check_provider_attempt, mark_provider_retry_wait
from shinka.llm.constants import BACKOFF_MAX_TIME, BACKOFF_MAX_TRIES, BACKOFF_MAX_VALUE

from .errors import raise_if_output_limit_left_no_text
from .pricing import calculate_cost, model_exists
from .result import QueryResult
from .retry import fail_fast_on_permanent_status

logger = logging.getLogger(__name__)

MAX_TRIES = BACKOFF_MAX_TRIES
MAX_VALUE = BACKOFF_MAX_VALUE
MAX_TIME = BACKOFF_MAX_TIME


def backoff_handler(details):
    exc = details.get("exception")
    if exc:
        logger.warning(
            f"Local OpenAI - Retry {details['tries']} due to error: {exc}. Waiting {details['wait']:0.1f}s..."
        )


def _extract_costs(
    model: str, in_tokens: int, all_out_tokens: int
) -> tuple[float, float]:
    if model_exists(model):
        return calculate_cost(model, in_tokens, all_out_tokens)
    return 0.0, 0.0


def _extract_usage(response) -> tuple[int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0
    in_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    all_out_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    completion_details = getattr(usage, "completion_tokens_details", None)
    thinking_tokens = 0
    if completion_details is not None:
        thinking_tokens = int(getattr(completion_details, "reasoning_tokens", 0) or 0)
    return in_tokens, all_out_tokens, thinking_tokens


def get_local_openai_costs(response, model) -> dict:
    in_tokens, all_out_tokens, thinking_tokens = _extract_usage(response)
    input_cost, output_cost = _extract_costs(model, in_tokens, all_out_tokens)
    return {
        "input_tokens": in_tokens,
        "output_tokens": max(all_out_tokens - thinking_tokens, 0),
        "thinking_tokens": thinking_tokens,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "cost": input_cost + output_cost,
    }


@backoff.on_exception(
    backoff.expo,
    (
        openai.APIConnectionError,
        openai.APIStatusError,
        openai.RateLimitError,
        openai.APITimeoutError,
    ),
    max_tries=MAX_TRIES,
    max_value=MAX_VALUE,
    max_time=MAX_TIME,
    on_backoff=backoff_handler,
)
@fail_fast_on_permanent_status("Local OpenAI", openai.APIStatusError)
def query_local_openai(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    **kwargs,
) -> QueryResult:
    if output_model is not None:
        raise NotImplementedError(
            "Structured output is not supported for local OpenAI-compatible backends."
        )

    new_msg_history = msg_history + [{"role": "user", "content": msg}]
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_msg}, *new_msg_history],
        **kwargs,
        n=1,
    )
    content = response.choices[0].message.content or ""
    thought = getattr(response.choices[0].message, "reasoning_content", "") or ""
    new_msg_history.append({"role": "assistant", "content": content})

    cost_results = get_local_openai_costs(response, model)
    hit_limit = getattr(response.choices[0], "finish_reason", None) == "length"
    raise_if_output_limit_left_no_text("Local OpenAI", content, hit_limit, cost_results)

    return QueryResult(
        content=content,
        msg=msg,
        system_msg=system_msg,
        new_msg_history=new_msg_history,
        model_name=model,
        kwargs=kwargs,
        **cost_results,
        thought=thought,
        model_posteriors=model_posteriors,
    )


@backoff.on_exception(
    backoff.expo,
    (
        openai.APIConnectionError,
        openai.APIStatusError,
        openai.RateLimitError,
        openai.APITimeoutError,
    ),
    max_tries=MAX_TRIES,
    max_value=MAX_VALUE,
    max_time=MAX_TIME,
    on_backoff=[mark_provider_retry_wait, backoff_handler],
)
@fail_fast_on_permanent_status("Local OpenAI", openai.APIStatusError)
async def query_local_openai_async(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    **kwargs,
) -> QueryResult:
    if output_model is not None:
        raise NotImplementedError(
            "Structured output is not supported for local OpenAI-compatible backends."
        )

    if check_provider_attempt():
        client = client.with_options(max_retries=0)
    new_msg_history = msg_history + [{"role": "user", "content": msg}]
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_msg}, *new_msg_history],
        **kwargs,
        n=1,
    )
    content = response.choices[0].message.content or ""
    thought = getattr(response.choices[0].message, "reasoning_content", "") or ""
    new_msg_history.append({"role": "assistant", "content": content})

    cost_results = get_local_openai_costs(response, model)
    hit_limit = getattr(response.choices[0], "finish_reason", None) == "length"
    raise_if_output_limit_left_no_text("Local OpenAI", content, hit_limit, cost_results)

    return QueryResult(
        content=content,
        msg=msg,
        system_msg=system_msg,
        new_msg_history=new_msg_history,
        model_name=model,
        kwargs=kwargs,
        **cost_results,
        thought=thought,
        model_posteriors=model_posteriors,
    )
