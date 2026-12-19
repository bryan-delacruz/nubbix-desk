"""Configuración desde variables de entorno (.env). Ninguna credencial vive en el código."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from src.domain.stopping import Budget

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    chat_model: str
    reasoning_effort: str
    embedding_model: str
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_host: str
    tickets_db_path: Path
    chroma_dir: Path
    budget: Budget
    hitl: bool

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw else default
    except ValueError as error:
        raise ValueError(f"{name}='{raw}' no es un entero") from error


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    try:
        return float(raw) if raw else default
    except ValueError as error:
        raise ValueError(f"{name}='{raw}' no es un número") from error


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        chat_model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "none").strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY") or None,
        langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY") or None,
        langfuse_host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        tickets_db_path=Path(os.getenv("TICKETS_DB_PATH", ROOT / "data" / "tickets.db")),
        chroma_dir=Path(os.getenv("CHROMA_DIR", ROOT / "data" / "chroma")),
        budget=Budget(
            max_steps=_int("MAX_STEPS", 8),
            max_cost_usd=_float("MAX_COST_USD", 0.02),
            max_seconds=_float("MAX_SECONDS", 90),
        ),
        hitl=os.getenv("HITL", "true").strip().lower() in ("1", "true", "yes"),
    )
