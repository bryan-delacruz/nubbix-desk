"""Stopping rules y triage de errores: los define el código, no el modelo.

Las comparten el agente escrito a mano (agents/handwritten_agent.py) y el grafo de LangGraph
(agents/graph.py), así los dos cortan por las mismas reglas y se pueden comparar en los evals.
"""

import json
from dataclasses import dataclass
from enum import StrEnum

from src.domain.errors import LLMError, TicketServiceError, ToolInputError


class StopReason(StrEnum):
    ANSWER = "respuesta"
    MAX_STEPS = "max_pasos"
    BUDGET = "presupuesto"
    TIMEOUT = "tiempo"
    REPEATED_CALL = "llamada_repetida"
    OUT_OF_SCOPE = "fuera_de_alcance"
    CANCELLED = "cancelado_por_usuario"
    ERROR = "error"


# Cortes que dejan una respuesta útil al empleado: cuentan como éxito si la respuesta es correcta.
SUCCESS_STOPS = {StopReason.ANSWER, StopReason.OUT_OF_SCOPE, StopReason.CANCELLED}


@dataclass(frozen=True)
class Budget:
    """Presupuesto de una consulta completa."""

    max_steps: int = 8  # llamadas al LLM (router + especialistas)
    max_cost_usd: float = 0.02
    max_seconds: float = 90.0
    max_tool_retries: int = 1  # reintentos de una herramienta que falló por un error transitorio

    def __post_init__(self):
        if self.max_steps < 1 or self.max_cost_usd <= 0 or self.max_seconds <= 0 or self.max_tool_retries < 0:
            raise ValueError(f"Presupuesto inválido: {self}")


def limit_reached(steps: int, cost_usd: float, elapsed_s: float, budget: Budget) -> StopReason | None:
    """Devuelve el motivo de corte si se agotó algún límite; None si se puede seguir."""
    if steps >= budget.max_steps:
        return StopReason.MAX_STEPS
    if cost_usd >= budget.max_cost_usd:
        return StopReason.BUDGET
    if elapsed_s >= budget.max_seconds:
        return StopReason.TIMEOUT
    return None


def call_signature(name: str, arguments: dict) -> str:
    """Firma estable de una llamada a herramienta, para detectar repeticiones exactas."""
    normalized = {key: value.strip().lower() if isinstance(value, str) else value for key, value in arguments.items()}
    return f"{name}:{json.dumps(normalized, sort_keys=True, ensure_ascii=False)}"


class ErrorAction(StrEnum):
    RETRY = "reintentar"  # transitorio: se repite la misma llamada (acotado por max_tool_retries)
    FEEDBACK = "devolver_al_modelo"  # el modelo se equivocó: recibe el error y puede corregir
    ABORT = "abortar"  # no tiene arreglo dentro de esta consulta


def triage(error: Exception) -> ErrorAction:
    """Clasifica un error para decidir qué hace el loop."""
    if isinstance(error, ToolInputError):
        return ErrorAction.FEEDBACK
    if isinstance(error, TicketServiceError):
        if error.code in ("INVALID_ARGUMENT", "NOT_FOUND"):
            return ErrorAction.FEEDBACK
        return ErrorAction.RETRY if error.code == "UNAVAILABLE" else ErrorAction.ABORT
    if isinstance(error, LLMError):
        return ErrorAction.RETRY if error.transient else ErrorAction.ABORT
    if isinstance(error, (TimeoutError, ConnectionError)):
        return ErrorAction.RETRY
    return ErrorAction.ABORT
