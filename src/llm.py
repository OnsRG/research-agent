"""
One place to create the LLMs. Change provider/model in .env, not in code.

.env (global default):
    LLM_PROVIDER=groq
    LLM_MODEL=openai/gpt-oss-120b

Moonshot example:
    LLM_PROVIDER=moonshot
    LLM_MODEL=kimi-k3
    MOONSHOT_API_KEY=...

Optional per-ROLE overrides, to spread free-tier quota (each model/provider has its own limits):
    roles: PLANNER, WORKER, SYNTHESIZER, VERIFIER, JUDGE
    LLM_JUDGE_PROVIDER=google
    LLM_JUDGE_MODEL=gemini-3.7-flash
"""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

# LangSmith without a valid key prints a 401 error on every call. Switch tracing off unless a key exists.
if not (os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")):
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

DEFAULT_MODELS = {
    # Check the current names: https://console.groq.com/docs/models
    "groq": "openai/gpt-oss-120b",
    # Check the current names: https://ai.google.dev/gemini-api/docs/models
    "google": "gemini-3.7-flash",
    "moonshot": "kimi-k3",
}


def llm_info(role: str = "default") -> tuple[str, str]:
    """(provider, model) for a role, read from .env."""
    base_provider = os.getenv("LLM_PROVIDER", "groq").lower()
    key = role.upper()
    provider = (os.getenv(f"LLM_{key}_PROVIDER") or base_provider).lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown LLM provider '{provider}'. Use 'groq', 'google', or 'moonshot'.")
    model = os.getenv(f"LLM_{key}_MODEL")
    if not model and provider == base_provider:
        model = os.getenv("LLM_MODEL")                     # the global model only fits the global provider
    return provider, model or DEFAULT_MODELS[provider]


@lru_cache(maxsize=16)
def _build(provider: str, model: str, temperature: float):
    # max_retries=1: our own wrapper (src/resilience.py) handles waiting and retrying
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=temperature, max_retries=1)
    if provider == "moonshot":
        # Preserve reasoning_content across tool turns as required by Kimi K3.
        from langchain_moonshot import ChatMoonshot
        return ChatMoonshot(model=model, temperature=temperature or None, max_retries=1)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model, temperature=temperature, max_retries=1)


def get_llm(role: str = "default", temperature: float = 0.0):
    provider, model = llm_info(role)
    return _build(provider, model, temperature)
