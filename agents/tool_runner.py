"""Ejecución de una herramienta con triage de errores y reintento acotado.

La comparten el agente escrito a mano y los especialistas del grafo: una sola política de
errores para los dos (reintentar, devolver al modelo o abortar).
"""

import inspect
import logging
from collections.abc import Callable
from typing import Any

from src.domain.errors import DeskError
from src.domain.stopping import ErrorAction, triage

logger = logging.getLogger(__name__)


async def run_tool(call: Callable[[], Any], max_retries: int) -> tuple[Any, bool]:
    """Devuelve (resultado o "ERROR: ..." para el modelo, abortar)."""
    for attempt in range(max_retries + 1):
        try:
            result = call()
            return (await result if inspect.isawaitable(result) else result), False
        except Exception as error:  # noqa: BLE001 - el triage decide qué hacer con cada tipo
            action = triage(error)
            if action == ErrorAction.RETRY and attempt < max_retries:
                continue
            if action == ErrorAction.ABORT:
                # El empleado ve un mensaje genérico; la causa queda en el log (p. ej. falta correr la ingesta).
                # Los mensajes de DeskError son nuestros; de otros errores solo se registra el tipo.
                logger.warning("Herramienta abortada: %s", error if isinstance(error, DeskError) else type(error).__name__)
                return None, True
            return f"ERROR: {error}", False
    return "ERROR: la herramienta no respondió", False
