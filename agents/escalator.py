"""Cuarto agente (extra credit): detecta cuándo derivar a un humano y arma el resumen del caso.

Cuándo deriva (regla en el código, no en el modelo):
- la consulta terminó por un corte (pasos, presupuesto, tiempo, llamada repetida, error), o
- ningún especialista encontró la respuesta en la documentación.

Qué hace: un LLM escribe el resumen del caso (equipo, prioridad, qué se intentó) con salida
validada. Si no queda presupuesto o el LLM falla, arma un resumen de plantilla: derivar nunca
depende de que el modelo responda.
"""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from src.domain.models import Prompt, SpecialistResult, Usage
from src.domain.stopping import StopReason
from src.infrastructure.chat_model import usage_of

NOT_FOUND_MARK = "no encontré esa información"
CUT_STOPS = {StopReason.MAX_STEPS, StopReason.BUDGET, StopReason.TIMEOUT, StopReason.REPEATED_CALL, StopReason.ERROR}


class Escalation(BaseModel):
    """Lo que escribe el LLM. El equipo NO lo elige el modelo: lo fija el código (team_for)."""

    model_config = ConfigDict(extra="forbid")

    priority: Literal["baja", "media", "alta"]
    reason: str = Field(max_length=200)
    summary: str = Field(max_length=800)


def escalation_reason(stop_reason: str, results: list[SpecialistResult]) -> str | None:
    """Por qué hay que derivar, o None si la consulta quedó resuelta."""
    if stop_reason in {reason.value for reason in CUT_STOPS}:
        return f"corte: {stop_reason}"
    if results and all(unanswered(result) for result in results):
        return "sin respuesta en la documentación"
    return None


def unanswered(result: SpecialistResult) -> bool:
    """La respuesta principal del especialista es "no encontré esa información".

    Se mira el comienzo: "No encontré X. Lo relacionado que sí dice es…" es una consulta sin
    resolver; "Los accesos se cortan en 24 h […]. No encontré lo del sueldo" sí respondió su parte
    (la otra parte la resuelve otro especialista).
    """
    return result.answer.strip().lower().startswith(NOT_FOUND_MARK)


def team_for(results: list[SpecialistResult]) -> str:
    """El equipo del primer dominio que eligió el router; sin ruta, la mesa de ayuda general."""
    return results[0].domain.value if results else "Mesa de ayuda"


def fallback(query: str, reason: str, results: list[SpecialistResult]) -> Escalation:
    tried = ", ".join(f"{r.domain.value} ({r.stop_reason})" for r in results) or "ningún especialista"
    return Escalation(priority="media", reason=reason[:200], summary=f"Consulta: {query[:500]} | Intentaron: {tried}."[:800])


class Escalator:
    def __init__(self, llm: BaseChatModel, model_name: str, prompt: Prompt):
        self.llm = llm.with_structured_output(Escalation, method="json_schema", include_raw=True)
        self.model_name = model_name
        self.prompt = prompt

    async def summarize(self, query: str, reason: str, results: list[SpecialistResult], can_spend: bool,
                        config=None) -> tuple[dict, list[Usage]]:
        """Devuelve el caso para la persona ({team, priority, reason, summary}) y los tokens usados."""
        case, usages = await self._write(query, reason, results, can_spend, config)
        return {"team": team_for(results), **case.model_dump()}, usages

    async def _write(self, query, reason, results, can_spend, config) -> tuple[Escalation, list[Usage]]:
        if not can_spend:
            return fallback(query, reason, results), []
        attempts = "\n".join(f"- {r.domain.value} ({r.stop_reason}): {r.answer[:400]}" for r in results) or "- ninguno"
        user = self.prompt.user.format(query=query, reason=reason, attempts=attempts)
        try:
            result = await self.llm.ainvoke([SystemMessage(self.prompt.system), HumanMessage(user)], config)
        except Exception:  # noqa: BLE001 - derivar no puede depender del LLM
            return fallback(query, reason, results), []
        usages = [usage_of(result["raw"], self.model_name)]
        parsed = result.get("parsed")
        return (parsed if isinstance(parsed, Escalation) else fallback(query, reason, results)), usages
