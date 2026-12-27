"""API HTTP de Nubbix Desk: el mismo grafo que la CLI, con la aprobación humana en un request aparte.

Uso:
    API_TOKEN=... uvicorn --factory src.interfaces.api:create_app

POST /v1/ask responde 200 con la respuesta, o 202 con un `approval_id` si hay un ticket por confirmar.
POST /v1/approvals/{approval_id} lo aprueba o lo rechaza, una sola vez.

La identidad del empleado sale de la configuración del servidor, nunca del request: un cliente no puede
pedir tickets de otra persona. Con SSO, saldría del JWT.
"""

import hmac
import logging
import os
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from agents.desk import MAX_QUERY_CHARS, NubbixDesk, PendingApproval
from ingest.ingest import load_corpus
from mcp_server.validation import clean_email
from src.domain.errors import DeskError
from src.domain.models import DeskResponse
from src.interfaces.container import Container

log = logging.getLogger("nubbix.api")
MIN_TOKEN_CHARS = 24
MAX_PENDING = 100
bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class ApiSettings:
    token: str
    employee_email: str
    rate_limit_per_minute: int = 20
    daily_cost_usd: float = 0.50
    approval_ttl_s: float = 900.0
    ingest_on_start: bool = False

    def __post_init__(self):
        # Falla al arrancar: una API sin token gastaría créditos de cualquiera que la encuentre.
        if len(self.token) < MIN_TOKEN_CHARS:
            raise ValueError(f"API_TOKEN es obligatorio y debe tener al menos {MIN_TOKEN_CHARS} caracteres")
        clean_email(self.employee_email)

    @classmethod
    def from_env(cls) -> "ApiSettings":
        return cls(
            token=os.getenv("API_TOKEN", ""),
            employee_email=os.getenv("API_EMPLOYEE_EMAIL", "ana.perez@nubbix.com"),
            rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE") or 20),
            daily_cost_usd=float(os.getenv("DAILY_COST_USD") or 0.50),
            approval_ttl_s=float(os.getenv("APPROVAL_TTL_SECONDS") or 900),
            ingest_on_start=os.getenv("INGEST_ON_START", "false").strip().lower() in ("1", "true", "yes"),
        )


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    thread_id: str | None = Field(None, pattern=r"^[A-Za-z0-9-]{8,64}$", description="Mismo valor = conversación con memoria")


class ApprovalRequest(BaseModel):
    approve: bool


class PendingResponse(BaseModel):
    approval_id: str
    question: str
    tickets: list[dict]
    expires_in_s: int


@dataclass
class ApiState:
    """Límites y aprobaciones en memoria: valen para una sola instancia y se pierden al reiniciar."""

    settings: ApiSettings
    clock: Callable[[], float] = time.monotonic
    today: Callable[[], date] = lambda: datetime.now(UTC).date()
    desk: NubbixDesk | None = None
    ready: Callable[[], bool] = lambda: False
    pending: dict[str, tuple[PendingApproval, float]] = field(default_factory=dict)
    requests: deque = field(default_factory=deque)
    spent_usd: float = 0.0
    spent_on: date | None = None

    def check_rate(self) -> None:
        now = self.clock()
        while self.requests and now - self.requests[0] >= 60:
            self.requests.popleft()
        if len(self.requests) >= self.settings.rate_limit_per_minute:
            raise HTTPException(429, "Demasiados requests: espera un minuto", headers={"Retry-After": "60"})
        self.requests.append(now)

    def check_budget(self) -> None:
        if self.spent_on != self.today():
            self.spent_on, self.spent_usd = self.today(), 0.0
        if self.spent_usd >= self.settings.daily_cost_usd:
            raise HTTPException(503, "Se alcanzó el presupuesto diario")

    def drop_expired(self) -> None:
        now = self.clock()
        self.pending = {key: item for key, item in self.pending.items() if item[1] > now}

    def hold(self, pending: PendingApproval) -> PendingResponse:
        approval_id = str(uuid.uuid4())
        self.pending[approval_id] = (pending, self.clock() + self.settings.approval_ttl_s)
        return PendingResponse(approval_id=approval_id, question=pending.payload["question"], tickets=pending.payload["tickets"],
                               expires_in_s=int(self.settings.approval_ttl_s))

    def thread_is_waiting(self, thread_id: str) -> bool:
        return any(item.config["configurable"]["thread_id"].endswith(f":{thread_id}") for item, _ in self.pending.values())


def get_state(request: Request) -> ApiState:
    return request.app.state.api


State = Annotated[ApiState, Depends(get_state)]


def authorize(state: State, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> None:
    given = credentials.credentials if credentials else ""
    if not hmac.compare_digest(given.encode(), state.settings.token.encode()):
        raise HTTPException(401, "Token ausente o incorrecto", headers={"WWW-Authenticate": "Bearer"})
    state.check_rate()


async def guarded(call) -> DeskResponse | PendingApproval:
    """Los errores del dominio pueden traer detalles internos: van al log, no al cliente."""
    try:
        return await call
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except DeskError as error:
        log.error("consulta fallida: %s", type(error).__name__, exc_info=error)
        raise HTTPException(503, "El servicio no está disponible en este momento") from error


def deliver(state: ApiState, result: DeskResponse | PendingApproval, response: Response,
            already_charged: float = 0.0) -> DeskResponse | PendingResponse:
    """Suma el costo nuevo al gasto del día. Al retomar, el grafo informa el acumulado: se descuenta lo ya cobrado."""
    if isinstance(result, PendingApproval):
        state.spent_usd += result.state.get("cost_usd", 0.0) - already_charged
        response.status_code = 202
        return state.hold(result)
    state.spent_usd += result.cost_usd - already_charged
    return result


def create_app(state: ApiState | None = None) -> FastAPI:
    """Sin argumentos arma todo desde el entorno. Los tests pasan un `ApiState` con un desk falso."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if state is not None:
            app.state.api = state
            yield
            return
        settings = ApiSettings.from_env()
        container = Container()
        knowledge = container.knowledge()
        if settings.ingest_on_start and not knowledge.is_ready():
            knowledge.ingest(load_corpus())
        async with container.tickets() as tickets:
            # hitl=True fijo: por HTTP ningún ticket se crea sin aprobación, diga lo que diga el entorno.
            app.state.api = ApiState(settings, desk=container.desk(tickets, hitl=True, tags=["api"]), ready=knowledge.is_ready)
            yield

    app = FastAPI(title="Nubbix Desk", description="Mesa de ayuda multi-agente con aprobación humana.", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        """El proceso responde. No consulta dependencias."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready(api: State) -> dict:
        """Puede atender consultas: los índices existen."""
        if not api.ready():
            raise HTTPException(503, "Faltan los índices")
        return {"status": "ready"}

    @app.post("/v1/ask", dependencies=[Depends(authorize)], responses={202: {"model": PendingResponse}})
    async def ask(body: AskRequest, response: Response, api: State) -> DeskResponse | PendingResponse:
        api.check_budget()
        api.drop_expired()
        if len(api.pending) >= MAX_PENDING:
            raise HTTPException(503, "Hay demasiadas aprobaciones pendientes")
        if body.thread_id and api.thread_is_waiting(body.thread_id):
            raise HTTPException(409, "Esta conversación espera una aprobación")
        return deliver(api, await guarded(api.desk.start(body.query, api.settings.employee_email, body.thread_id)), response)

    @app.post("/v1/approvals/{approval_id}", dependencies=[Depends(authorize)], responses={202: {"model": PendingResponse}})
    async def decide(approval_id: str, body: ApprovalRequest, response: Response, api: State) -> DeskResponse | PendingResponse:
        api.drop_expired()
        # pop antes del await: dos aprobaciones simultáneas no pueden crear el ticket dos veces.
        item = api.pending.pop(approval_id, None)
        if item is None:
            raise HTTPException(404, "La aprobación no existe, venció o ya se usó")
        pending = item[0]
        result = await guarded(api.desk.resume(pending, "si" if body.approve else "no"))
        return deliver(api, result, response, already_charged=pending.state.get("cost_usd", 0.0))

    return app
