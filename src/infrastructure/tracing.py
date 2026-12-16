"""Trazabilidad con Langfuse. Sin credenciales, NoopTracer: el sistema funciona igual sin trazas."""

import re
from contextlib import contextmanager
from typing import Any

from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

EMAIL = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)+")


def redact(data: Any, **_: Any) -> Any:
    """Saca los emails de todo lo que se envía a Langfuse (entradas, salidas, metadata)."""
    if isinstance(data, str):
        return EMAIL.sub("<email>", data)
    if isinstance(data, dict):
        return {key: redact(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [redact(value) for value in data]
    if data is None or isinstance(data, (bool, int, float)):
        return data
    # Cualquier otro objeto (p. ej. un Send de LangGraph con el estado adentro) se envía como texto enmascarado.
    return redact(repr(data))


class _NoopObservation:
    def update(self, **_: Any) -> None:
        pass


class NoopTracer:
    def new_trace_id(self) -> str | None:
        return None

    @contextmanager
    def observation(self, trace_id, name, kind="span", **fields):
        yield _NoopObservation()

    def callbacks(self, trace_id: str | None) -> list:
        return []

    def score(self, trace_id, name, value, comment=None) -> None:
        pass

    def flush(self) -> None:
        pass


class LangfuseTracer:
    def __init__(self, public_key: str, secret_key: str, host: str):
        self.client = Langfuse(public_key=public_key, secret_key=secret_key, base_url=host, mask=redact)

    def new_trace_id(self) -> str:
        return self.client.create_trace_id()

    @contextmanager
    def observation(self, trace_id, name, kind="span", **fields):
        """Span de Langfuse para código sin LangChain (el agente a mano). Anida los que se abran adentro."""
        context = {"trace_id": trace_id} if trace_id else None
        with self.client.start_as_current_observation(trace_context=context, name=name, as_type=kind, **fields) as span:
            yield span

    def callbacks(self, trace_id: str | None) -> list:
        return [CallbackHandler(trace_context={"trace_id": trace_id} if trace_id else None)]

    def score(self, trace_id, name, value, comment=None) -> None:
        if trace_id:
            self.client.create_score(trace_id=trace_id, name=name, value=value, comment=comment)

    def flush(self) -> None:
        self.client.flush()
