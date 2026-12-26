"""Orquestador: clasifica la intención y elige los dominios, con salida validada.

El modelo devuelve JSON con esquema (structured output) y Pydantic lo valida: un dominio que
no existe o una ruta incoherente no llegan al grafo. Si la salida es inválida se reintenta
una vez; si vuelve a fallar, la consulta se corta con stop_reason "error". Una credencial
inválida no se reintenta.
"""

import logging
from dataclasses import dataclass

import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.domain.models import Prompt, RouteDecision, Usage
from src.infrastructure.chat_model import usage_of

MAX_ATTEMPTS = 2
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouterResult:
    decision: RouteDecision | None
    usages: list[Usage]


class Router:
    def __init__(self, llm: BaseChatModel, model_name: str, prompt: Prompt):
        self.llm = llm.with_structured_output(RouteDecision, method="json_schema", include_raw=True)
        self.model_name = model_name
        self.prompt = prompt

    async def classify(self, query: str, history: str = "", config=None, max_steps: int = MAX_ATTEMPTS) -> RouterResult:
        messages = [SystemMessage(self.prompt.system), HumanMessage(self.prompt.user.format(query=query, history=history))]
        usages = []
        for attempt in range(min(MAX_ATTEMPTS, max_steps)):  # el reintento también cuenta para el presupuesto
            try:
                result = await self.llm.ainvoke(messages, config)
                raw = result["raw"]
            except Exception as error:  # noqa: BLE001 - error de API o de validación: se reintenta una vez
                logger.warning("Router attempt %d failed: %s", attempt + 1, type(error).__name__)
                if isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)):
                    logger.warning("OpenAI rechazó la credencial: revisa OPENAI_API_KEY en .env")
                    break
                continue
            usages.append(usage_of(raw, self.model_name))
            if isinstance(result.get("parsed"), RouteDecision):
                return RouterResult(result["parsed"], usages)
        return RouterResult(None, usages)
