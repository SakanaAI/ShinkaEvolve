import backoff
import openai
from shinka.api_budget import check_provider_attempt, mark_provider_retry_wait
from shinka.llm.constants import BACKOFF_MAX_TIME, BACKOFF_MAX_TRIES, BACKOFF_MAX_VALUE
from .errors import raise_if_output_limit_left_no_text
from .pricing import calculate_cost, model_exists
from .result import QueryResult
from .retry import fail_fast_on_permanent_status
import logging

logger = logging.getLogger(__name__)


MAX_TRIES = BACKOFF_MAX_TRIES
MAX_VALUE = BACKOFF_MAX_VALUE
MAX_TIME = BACKOFF_MAX_TIME


def backoff_handler(details):
    exc = details.get("exception")
    if exc:
        logger.info(
            f"DeepSeek - Retry {details['tries']} due to error: {exc}. Waiting {details['wait']:0.1f}s..."
        )


def get_deepseek_costs(response, model):
    """Token counts and costs for a DeepSeek response.

    Reasoning ("thinking") tokens are billed within ``completion_tokens`` but
    must be reported separately, so ``output_tokens`` excludes them. Cost is
    still computed on the full completion count. An unknown model falls back to
    a zero cost with a warning instead of raising, mirroring
    ``openai.get_openai_costs`` / ``local_openai._extract_costs`` so a
    pricing-catalog miss never aborts a completed generation.
    """
    in_tokens = response.usage.prompt_tokens
    all_out_tokens = response.usage.completion_tokens
    completion_details = getattr(response.usage, "completion_tokens_details", None)
    reported_thinking = getattr(completion_details, "reasoning_tokens", 0) or 0
    thinking_tokens = min(max(int(reported_thinking), 0), all_out_tokens)
    out_tokens = all_out_tokens - thinking_tokens

    if model_exists(model):
        input_cost, output_cost = calculate_cost(model, in_tokens, all_out_tokens)
    else:
        logger.warning(
            "Model '%s' has no pricing entry; defaulting query cost to 0.", model
        )
        input_cost, output_cost = 0.0, 0.0

    return {
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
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
@fail_fast_on_permanent_status("DeepSeek", openai.APIStatusError)
def query_deepseek(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    **kwargs,
) -> QueryResult:
    """Query DeepSeek model."""
    if output_model is not None:
        raise NotImplementedError("Structured output not supported for DeepSeek.")
    new_msg_history = msg_history + [{"role": "user", "content": msg}]
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            *new_msg_history,
        ],
        **kwargs,
        n=1,
        stop=None,
    )
    content = response.choices[0].message.content
    try:
        thought = response.choices[0].message.reasoning_content
    except Exception:
        thought = ""
    new_msg_history.append({"role": "assistant", "content": content})

    # Get token counts and costs
    cost_results = get_deepseek_costs(response, model)
    hit_limit = getattr(response.choices[0], "finish_reason", None) == "length"
    raise_if_output_limit_left_no_text("DeepSeek", content, hit_limit, cost_results)

    # Collect all results
    result = QueryResult(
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
    return result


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
@fail_fast_on_permanent_status("DeepSeek", openai.APIStatusError)
async def query_deepseek_async(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    **kwargs,
) -> QueryResult:
    """Query DeepSeek model asynchronously."""
    if output_model is not None:
        raise NotImplementedError("Structured output not supported for DeepSeek.")
    if check_provider_attempt():
        client = client.with_options(max_retries=0)
    new_msg_history = msg_history + [{"role": "user", "content": msg}]
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            *new_msg_history,
        ],
        **kwargs,
        n=1,
        stop=None,
    )
    content = response.choices[0].message.content
    try:
        thought = response.choices[0].message.reasoning_content
    except Exception:
        thought = ""
    new_msg_history.append({"role": "assistant", "content": content})

    # Get token counts and costs (parity with the sync path: reasoning tokens
    # are subtracted from output and reported via thinking_tokens).
    cost_results = get_deepseek_costs(response, model)
    hit_limit = getattr(response.choices[0], "finish_reason", None) == "length"
    raise_if_output_limit_left_no_text("DeepSeek", content, hit_limit, cost_results)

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
