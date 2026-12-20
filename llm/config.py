
import json
import logging
from dotenv import load_dotenv
import os

def get_model():
    """
    Returns the model from preferences or config.json. If not set, defaults to default model in .env.
    """
    try:
        # Load llm_model and llm_provider from config.json
        with open("config.json", "r") as f:
            config = json.load(f)
            model_from_config = config.get("llm_model")
            provider_from_config = config.get("llm_provider")
            if model_from_config and provider_from_config:
                return f"{provider_from_config}:{model_from_config}"
            else:
                logging.info("LLM model or provider not set in config.json. Using default model.")
        
    except Exception as e:
        logging.error(f"Error loading preferences: {e}")

    # If not set in config.json, check .env for default model and provider
    try:

        load_dotenv()  # Load environment variables from .env file
        llm_model = os.getenv("DEFAULT_LLM_MODEL")
        llm_provider = os.getenv("DEFAULT_LLM_PROVIDER")
        if llm_model and llm_provider:
            return f"{llm_provider}:{llm_model}"
        else:
            logging.info("DEFAULT_LLM_MODEL or DEFAULT_LLM_PROVIDER not set in .env. Using default model.")
    except Exception as e:
        logging.error(f"Error loading .env: {e}")
