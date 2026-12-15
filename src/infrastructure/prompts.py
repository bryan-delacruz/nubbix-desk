"""Prompts versionados en prompts/*.yaml."""

from pathlib import Path

import yaml

from src.domain.models import Prompt
from src.infrastructure.config import ROOT

PROMPTS_DIR = ROOT / "prompts"


def load_prompt(name: str, prompts_dir: Path | None = None) -> Prompt:
    """Lee prompts/<name>.yaml. Solo acepta nombres simples: nada de rutas."""
    folder = prompts_dir or PROMPTS_DIR
    if not name.isidentifier():
        raise ValueError(f"Nombre de prompt inválido: {name!r}")
    path = folder / f"{name}.yaml"
    if not path.is_file():
        raise ValueError(f"No existe el prompt '{name}' en {folder}")
    return Prompt.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
