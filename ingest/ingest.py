"""Indexa el corpus: un índice por dominio (HR, IT, Finance) en data/chroma/.

Uso: python -m ingest.ingest
Cada corrida borra y recrea las colecciones: el resultado es siempre el mismo.
"""

from pathlib import Path

from src.infrastructure.config import ROOT, load_settings
from src.infrastructure.knowledge_base import HybridKnowledgeBase, OpenAIEmbedder

CORPUS_DIR = ROOT / "data" / "corpus"


def load_corpus(folder: Path = CORPUS_DIR) -> dict[str, str]:
    files = sorted(folder.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No hay documentos .md en {folder}")
    return {path.name: path.read_text(encoding="utf-8").strip() for path in files}


def main() -> None:
    settings = load_settings()
    knowledge = HybridKnowledgeBase(OpenAIEmbedder(settings.openai_api_key, settings.embedding_model), settings.chroma_dir)
    for domain, count in knowledge.ingest(load_corpus()).items():
        print(f"{domain.value}: {count} chunks")
    print(f"Índices en {settings.chroma_dir} (modelo {settings.embedding_model})")


if __name__ == "__main__":
    main()
