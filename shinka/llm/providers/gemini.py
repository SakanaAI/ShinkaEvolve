import backoff
import logging
from typing import Any, cast
from google.genai import errors as genai_errors
from google.genai import types
from shinka.api_budget import APIBudgetExceeded, check_provider_attempt, mark_provider_retry_wait
from shinka.llm.constants import (
    BACKOFF_MAX_TIME,
    BACKOFF_MAX_TRIES,
    BACKOFF_MAX_VALUE,
    GEMINI_THINKING_LEVEL_MODELS,
)
from .errors import (
    EmptyResponseError,
    NonRetryableLLMError,
    StructuredOutputNotSupportedError,
    raise_if_output_limit_left_no_text,
)
from .pricing import calculate_cost
from .result import QueryResult
from .retry import fail_fast_on_permanent_status

logger = logging.getLogger(__name__)


MAX_TRIES = BACKOFF_MAX_TRIES
MAX_VALUE = BACKOFF_MAX_VALUE
MAX_TIME = BACKOFF_MAX_TIME
DEFAULT_THINKING_BUDGET = 1024


GeminiStructuredOutputError = StructuredOutputNotSupportedError


def _giveup_gemini(exc: Exception) -> bool:
    # The LLM client counts a billed empty reply and decides whether to send it again.
    return isinstance(
        exc, (NonRetryableLLMError, APIBudgetExceeded, EmptyResponseError)
    )


def build_gemini_thinking_config(thinking_budget: int):
    """Build Gemini ThinkingConfig across SDK versions.

    Newer google-genai versions only expose include_thoughts/includeThoughts.
    Older versions also support thinking_budget/thinkingBudget.
    """
    model_fields = getattr(types.ThinkingConfig, "model_fields", {})
    config_kwargs: dict[str, object] = {"include_thoughts": True}

    if "thinking_budget" in model_fields:
        config_kwargs["thinking_budget"] = int(thinking_budget)
    elif "thinkingBudget" in model_fields:
        config_kwargs["thinkingBudget"] = int(thinking_budget)

    thinking_config_cls = cast(Any, types.ThinkingConfig)
    return thinking_config_cls(**config_kwargs)


def build_gemini_thinking_level_config(thinking_level: str | None):
    """Build level-based thinking config for current Gemini models."""
    config_kwargs: dict[str, object] = {"include_thoughts": True}
    if thinking_level is not None:
        valid_levels = {
            "MINIMAL": types.ThinkingLevel.MINIMAL,
            "LOW": types.ThinkingLevel.LOW,
            "MEDIUM": types.ThinkingLevel.MEDIUM,
            "HIGH": types.ThinkingLevel.HIGH,
        }
        try:
            config_kwargs["thinking_level"] = valid_levels[thinking_level.upper()]
        except KeyError as exc:
            raise NonRetryableLLMError(
                f"Unsupported Gemini thinking level: {thinking_level}"
            ) from exc

    thinking_config_cls = cast(Any, types.ThinkingConfig)
    return thinking_config_cls(**config_kwargs)


def build_gemini_afc_config():
    """Build Gemini automatic function-calling config without SDK warnings."""
    model_fields = getattr(types.AutomaticFunctionCallingConfig, "model_fields", {})
    config_kwargs: dict[str, object] = {"disable": True}

    # Avoid warning about disable=True with default positive remote call budget.
    if "maximum_remote_calls" in model_fields:
        config_kwargs["maximum_remote_calls"] = None
    elif "maximumRemoteCalls" in model_fields:
        config_kwargs["maximumRemoteCalls"] = None

    afc_config_cls = cast(Any, types.AutomaticFunctionCallingConfig)
    return afc_config_cls(**config_kwargs)


def build_gemini_generation_config(
    *,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    system_instruction: str | None,
    thinking_budget: int,
    thinking_level: str | None,
):
    """Build a model-compatible config for sync and async requests."""
    if (
        model in GEMINI_THINKING_LEVEL_MODELS
        and model not in {"gemini-3.6-flash", "gemini-3.5-flash-lite"}
        and thinking_level is not None
        and thinking_level.upper() == "MINIMAL"
    ):
        raise NonRetryableLLMError(
            f"MINIMAL thinking level is not supported by {model}; use LOW, MEDIUM, or HIGH."
        )
    config_kwargs: dict[str, object] = {
        "max_output_tokens": int(max_tokens),
        "system_instruction": system_instruction,
        "automatic_function_calling": build_gemini_afc_config(),
    }
    if model in GEMINI_THINKING_LEVEL_MODELS:
        config_kwargs["thinking_config"] = build_gemini_thinking_level_config(
            thinking_level
        )
    else:
        config_kwargs.update(
            temperature=float(temperature),
            top_p=float(top_p),
            thinking_config=build_gemini_thinking_config(thinking_budget),
        )

    generation_config_cls = cast(Any, types.GenerateContentConfig)
    return generation_config_cls(**config_kwargs)


def get_gemini_costs(response, model):
    """Get the costs for the given response and model."""
    usage_metadata = getattr(response, "usage_metadata", None)
    if usage_metadata:
        in_tokens = getattr(usage_metadata, "prompt_token_count", 0) or 0
        candidates_tokens = getattr(usage_metadata, "candidates_token_count", 0) or 0
        thoughts_tokens = getattr(usage_metadata, "thoughts_token_count", 0) or 0
    else:
        in_tokens = 0
        candidates_tokens = 0
        thoughts_tokens = 0

    out_tokens = candidates_tokens
    thinking_tokens = thoughts_tokens

    input_cost, output_cost = calculate_cost(
        model, in_tokens, out_tokens + thinking_tokens
    )
    return {
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "thinking_tokens": thinking_tokens,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "cost": input_cost + output_cost,
    }


def backoff_handler(details):
    exc = details.get("exception")
    if exc:
        logger.info(
            f"Gemini - Retry {details['tries']} due to error: {exc}. "
            f"Waiting {details['wait']:0.1f}s..."
        )


def gemini_build_contents(msg_history, msg):
    """Build structured contents from message history and current message.

    Based on: https://ai.google.dev/gemini-api/docs/text-generation
    """
    contents = []
    # Add message history in structured format
    for hist_msg in msg_history:
        role = hist_msg["role"]
        content = hist_msg["content"]

        # Map role names to Gemini's expected format
        gemini_role = "model" if role == "assistant" else role

        contents.append({"role": gemini_role, "parts": [{"text": content}]})
    # Add current user message
    contents.append({"role": "user", "parts": [{"text": msg}]})
    return contents


def gemini_extract_thoughts_and_content(response):
    """Extract thoughts and content from response parts.

    Based on: https://ai.google.dev/gemini-api/docs/thinking
    """
    thoughts = []
    content_parts = []

    # Access the first candidate's content parts
    candidates = getattr(response, "candidates", None)
    if candidates:
        parts = getattr(getattr(candidates[0], "content", None), "parts", None)
        for part in parts or ():
            part_text = getattr(part, "text", "")
            if not part_text:
                continue
            if getattr(part, "thought", False):
                thoughts.append(part_text)
            else:
                content_parts.append(part_text)

    # Combine thoughts and content
    thought = "\n".join(thoughts) if thoughts else ""
    content = "\n".join(content_parts) if content_parts else ""

    # Fallback to response.text if no parts found
    if not content and hasattr(response, "text"):
        content = response.text or ""

    return thought, content


def _hit_output_limit(response) -> bool:
    candidates = getattr(response, "candidates", None)
    if not candidates:  # A blocked prompt has none.
        return False
    finish_reason = getattr(candidates[0], "finish_reason", None)
    return finish_reason == types.FinishReason.MAX_TOKENS


@backoff.on_exception(
    backoff.expo,
    (Exception,),  # Catch all exceptions for Gemini API errors
    max_tries=MAX_TRIES,
    max_value=MAX_VALUE,
    max_time=MAX_TIME,
    on_backoff=backoff_handler,
    giveup=_giveup_gemini,
)
@fail_fast_on_permanent_status("Gemini", genai_errors.APIError)
def query_gemini(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    **kwargs,
) -> QueryResult:
    """Query Gemini model.

    Based on: https://ai.google.dev/gemini-api/docs/text-generation
    """
    if output_model is not None:
        raise GeminiStructuredOutputError("Gemini does not support structured output.")

    # Build structured contents
    contents = gemini_build_contents(msg_history, msg)

    # Extract kwargs for generation config
    temperature = kwargs.get("temperature", 0.8)
    top_p = kwargs.get("top_p", 1.0)
    max_tokens = kwargs.get("max_tokens", 2048)
    thinking_budget = kwargs.get("thinking_budget", DEFAULT_THINKING_BUDGET)

    generation_config = build_gemini_generation_config(
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        system_instruction=system_msg if system_msg else None,
        thinking_budget=thinking_budget,
        thinking_level=kwargs.get("thinking_level"),
    )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=generation_config,
    )

    # Extract thoughts and content from response parts
    thought, content = gemini_extract_thoughts_and_content(response)

    # Use content (without thoughts) for message history
    new_msg_history = msg_history + [
        {"role": "user", "content": msg},
        {"role": "assistant", "content": content},
    ]

    # Get token counts and costs
    cost_results = get_gemini_costs(response, model)
    raise_if_output_limit_left_no_text(
        "Gemini", content, _hit_output_limit(response), cost_results
    )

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
    (Exception,),  # Catch all exceptions for Gemini API errors
    max_tries=MAX_TRIES,
    max_value=MAX_VALUE,
    max_time=MAX_TIME,
    on_backoff=[mark_provider_retry_wait, backoff_handler],
    giveup=_giveup_gemini,
)
@fail_fast_on_permanent_status("Gemini", genai_errors.APIError)
async def query_gemini_async(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    **kwargs,
) -> QueryResult:
    """Query Gemini model asynchronously.

    Based on: https://ai.google.dev/gemini-api/docs/text-generation
    """
    if output_model is not None:
        raise GeminiStructuredOutputError("Gemini does not support structured output.")

    # Build structured contents
    contents = gemini_build_contents(msg_history, msg)

    # Extract kwargs for generation config
    temperature = kwargs.get("temperature", 0.8)
    top_p = kwargs.get("top_p", 1.0)
    max_tokens = kwargs.get("max_tokens", 2048)
    thinking_budget = kwargs.get("thinking_budget", DEFAULT_THINKING_BUDGET)

    generation_config = build_gemini_generation_config(
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        system_instruction=system_msg if system_msg else None,
        thinking_budget=thinking_budget,
        thinking_level=kwargs.get("thinking_level"),
    )

    if check_provider_attempt():
        generation_config.http_options = types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        )
    response = await client.aio.models.generate_content(
        model=model,
        contents=contents,
        config=generation_config,
    )

    # Extract thoughts and content from response parts
    thought, content = gemini_extract_thoughts_and_content(response)

    # Use content (without thoughts) for message history
    new_msg_history = msg_history + [
        {"role": "user", "content": msg},
        {"role": "assistant", "content": content},
    ]

    # Get token counts and costs
    cost_results = get_gemini_costs(response, model)
    raise_if_output_limit_left_no_text(
        "Gemini", content, _hit_output_limit(response), cost_results
    )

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
