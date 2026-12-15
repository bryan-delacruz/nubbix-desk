"""Modelo de chat de OpenAI para el grafo (LangChain). Langfuse lo traza vía callbacks."""

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from src.domain.models import Usage

OPENAI_API_URL = "https://api.openai.com/v1"


def build_chat_model(api_key: str | None, model: str, reasoning_effort: str, max_tokens: int | None = None) -> BaseChatModel:
    if not api_key:
        raise ValueError("Falta OPENAI_API_KEY en el archivo .env")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=OPENAI_API_URL,  # fija: una OPENAI_BASE_URL del entorno no desvía las llamadas
        use_responses_api=True,
        reasoning={"effort": reasoning_effort},
        store=False,  # las consultas de empleados no quedan guardadas en OpenAI
        timeout=30,
        max_retries=2,
        max_tokens=max_tokens,
    )


def usage_of(message, model: str) -> Usage:
    """Tokens de un AIMessage de LangChain."""
    meta = getattr(message, "usage_metadata", None) or {}
    return Usage(model, meta.get("input_tokens", 0), meta.get("output_tokens", 0))
