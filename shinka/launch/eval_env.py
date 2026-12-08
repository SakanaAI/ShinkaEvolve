"""The environment an evaluation process starts with.

An evaluation process runs candidate code, and its output is stored and shown
to the models. It therefore starts without the provider credentials of the
process that launched it, and does not load them again from a dotenv file.

This lowers what a candidate sees by accident. It is not a sandbox: candidate
code runs as the same user and can still read files that hold credentials.
"""

import os
from typing import Collection, Dict, List, Mapping

from shinka.env import SKIP_DOTENV_ENV

# Windows treats environment variable names as case-insensitive.
_NAMES_IGNORE_CASE = os.name == "nt"

# Credentials the LLM clients read whose names do not end in a suffix below.
PROVIDER_CREDENTIAL_ENV_VARS = frozenset(
    {
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_CUSTOM_HEADERS",
        "ANTHROPIC_WEBHOOK_SIGNING_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "OPENAI_ADMIN_KEY",
        "OPENAI_CUSTOM_HEADERS",
        "OPENAI_WEBHOOK_SECRET",
    }
)
# Covers the key of every provider. A local endpoint whose `api_key_env` names a
# variable without this suffix keeps that variable in evaluations.
CREDENTIAL_ENV_SUFFIXES = ("_API_KEY",)


def is_provider_credential(name: str) -> bool:
    """Whether an environment variable of this name is kept from evaluations."""
    upper_name = name.upper()
    return upper_name in PROVIDER_CREDENTIAL_ENV_VARS or upper_name.endswith(
        CREDENTIAL_ENV_SUFFIXES
    )


def _comparable(name: str) -> str:
    return name.upper() if _NAMES_IGNORE_CASE else name


def withheld_variables(
    launcher_env: Mapping[str, str], passthrough: Collection[str]
) -> List[str]:
    """Names of the launcher's variables an evaluation starts without, sorted."""
    kept = {_comparable(name) for name in passthrough}
    return sorted(
        name
        for name in launcher_env
        if is_provider_credential(name) and _comparable(name) not in kept
    )


def unset_passthrough(
    launcher_env: Mapping[str, str], passthrough: Collection[str]
) -> List[str]:
    """Passthrough names the launcher's environment does not hold.

    Such a name passes nothing on: it is misspelled, differs in case where
    names are case-sensitive, or the variable is simply not set.
    """
    present = {_comparable(name) for name in launcher_env}
    unset = [name for name in passthrough if _comparable(name) not in present]
    return list(dict.fromkeys(unset))


def evaluation_env(
    launcher_env: Mapping[str, str], passthrough: Collection[str]
) -> Dict[str, str]:
    """The launcher's environment without provider credentials.

    Variables named in ``passthrough`` are kept, for an evaluator that calls a
    model itself.
    """
    withheld = set(withheld_variables(launcher_env, passthrough))
    # The launcher's own setting goes too, under any case where names ignore
    # it: a second spelling must not stand beside the one set below.
    skip_dotenv = _comparable(SKIP_DOTENV_ENV)
    env = {
        name: value
        for name, value in launcher_env.items()
        if name not in withheld and _comparable(name) != skip_dotenv
    }
    env[SKIP_DOTENV_ENV] = "1"
    return env
