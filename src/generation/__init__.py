"""Generation utilities: multimodal/graph prompts, LLM clients, resilience, and callbacks."""

from .llm_client import (
    CallbackManager,
    CircuitBreaker,
    MetricsCallback,
    ProcessingCallback,
    ProcessingEvent,
    async_retry,
    build_models,
    check_ollama_reachable,
    retry,
)
from .prompts import (
    PROMPTS,
    PROMPTS_ZH,
    get_available_languages,
    get_prompt_language,
    register_prompt_language,
    reset_prompts,
    set_prompt_language,
)

__all__ = [
    "PROMPTS",
    "PROMPTS_ZH",
    "set_prompt_language",
    "get_prompt_language",
    "reset_prompts",
    "register_prompt_language",
    "get_available_languages",
    "retry",
    "async_retry",
    "CircuitBreaker",
    "ProcessingEvent",
    "ProcessingCallback",
    "MetricsCallback",
    "CallbackManager",
    "check_ollama_reachable",
    "build_models",
]
