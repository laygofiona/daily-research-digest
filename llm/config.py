"""Resolve which LLM ("provider:model") the agents should use."""

import json
import logging
import os

from dotenv import load_dotenv

from pipeline.logging_config import describe_error


def get_model():
    """Return the "provider:model" string for the LLM agents.

    Uses llm_provider/llm_model from config.json when both are set, otherwise
    DEFAULT_LLM_PROVIDER/DEFAULT_LLM_MODEL from .env. Returns None if neither is set.
    """
    try:
        # Load llm_model and llm_provider from config.json
        with open("config.json", "r", encoding="utf-8") as f:
            config = json.load(f)
        model_from_config = config.get("llm_model")
        provider_from_config = config.get("llm_provider")
        if model_from_config and provider_from_config:
            return f"{provider_from_config}:{model_from_config}"
        logging.info(
            "LLM model or provider not set in config.json. Using default model from .env."
        )
    except (OSError, json.JSONDecodeError) as e:
        logging.error("Error loading preferences: %s", describe_error(e))

    # If not set in config.json, check .env for default model and provider
    try:
        load_dotenv()  # Load environment variables from .env file
    except OSError as e:
        logging.error("Error loading .env: %s", describe_error(e))

    llm_model = os.getenv("DEFAULT_LLM_MODEL")
    llm_provider = os.getenv("DEFAULT_LLM_PROVIDER")
    if llm_model and llm_provider:
        return f"{llm_provider}:{llm_model}"

    logging.error(
        "No LLM model configured: set llm_provider/llm_model in config.json or "
        "DEFAULT_LLM_PROVIDER/DEFAULT_LLM_MODEL in .env."
    )
    return None
