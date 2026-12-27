"""Base de conocimiento de los especialistas: el RAG de M2, con un índice por dominio.

Cada dominio tiene su colección en Chroma (búsqueda vectorial) y su índice BM25 en memoria
(búsqueda léxica). Se fusionan con Reciprocal Rank Fusion, como en M2. Un especialista solo
puede consultar la colección de su dominio: el permiso está en el código, no en el prompt.
"""

import re
import unicodedata
from pathlib import Path

import chromadb
import openai
from rank_bm25 import BM25Okapi

from src.domain.errors import IndexNotFoundError, LLMError
from src.domain.models import DOMAINS, Chunk, Domain, ScoredChunk, SearchResult

RRF_K = 60  # valor del paper original de RRF
LEXICAL_WEIGHT = 0.5  # peso elegido con los evals de M2
OPENAI_API_URL = "https://api.openai.com/v1"
SECTION = re.compile(r"^## (.+)$", re.MULTILINE)
STOPWORDS = frozenset({
    "a", "al", "algo", "como", "con", "cual", "cuales", "cuando", "cuanto", "cuanta", "cuantos", "cuantas",
    "de", "del", "donde", "el", "ella", "en", "es", "esta", "este", "hay", "la", "las", "le", "lo", "los",
    "me", "mi", "mis", "o", "para", "pero", "por", "puedo", "que", "se", "si", "sin", "sobre", "su", "sus",
    "te", "tengo", "tiene", "tu", "un", "una", "uno", "y", "ya", "yo", "nubbix",
})
TOKEN = re.compile(r"#?[a-z0-9]+(?:[-.,@][a-z0-9]+)*")


def collection_name(domain: Domain) -> str:
    return f"desk_{domain.value.lower()}"


def chunk_by_headings(source: str, text: str) -> list[Chunk]:
    """Un chunk por sección "##" (la estrategia ganadora de M2), con el título del documento."""
    lines = text.splitlines()
    if not lines:
        return []
    title = lines[0].lstrip("# ").strip()
    matches = list(SECTION.finditer(text))
    chunks = []
    for n, match in enumerate(matches):
        end = matches[n + 1].start() if n + 1 < len(matches) else len(text)
        chunks.append(Chunk(f"{source}_{n}", source, match.group(1).strip(), f"# {title}\n{text[match.start():end].strip()}"))
    return chunks


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return [token for token in TOKEN.findall(text) if token not in STOPWORDS]


def rrf(rankings: list[list[str]], weights: list[float]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for position, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (RRF_K + position)
    return scores


class OpenAIEmbedder:
    def __init__(self, api_key: str | None, model: str):
        if not api_key:
            raise ValueError("Falta OPENAI_API_KEY en el archivo .env")
        self.model = model
        self.client = openai.OpenAI(api_key=api_key, base_url=OPENAI_API_URL, timeout=30.0, max_retries=2)

    def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        try:
            response = self.client.embeddings.create(model=self.model, input=texts)
        except openai.APIStatusError as error:
            raise LLMError(f"Embeddings: HTTP {error.status_code}", transient=error.status_code in (408, 429) or error.status_code >= 500) from error
        except openai.APIConnectionError as error:
            raise LLMError("Embeddings: no se pudo conectar con la API", transient=True) from error
        vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
        return vectors, response.usage.prompt_tokens if response.usage else 0


class HybridKnowledgeBase:
    """Implementa el puerto KnowledgeBase."""

    def __init__(self, embedder: OpenAIEmbedder, chroma_dir: Path):
        self.embedder = embedder
        self.db = chromadb.PersistentClient(path=str(chroma_dir))
        self._indexes: dict[Domain, tuple] = {}

    def ingest(self, corpus: dict[str, str]) -> dict[Domain, int]:
        """Borra y recrea la colección de cada dominio. Devuelve los chunks indexados por dominio."""
        report = {}
        for domain, spec in DOMAINS.items():
            chunks = chunk_by_headings(spec.source, corpus[spec.source])
            vectors, _ = self.embedder.embed([chunk.content for chunk in chunks])
            name = collection_name(domain)
            if name in [collection.name for collection in self.db.list_collections()]:
                self.db.delete_collection(name)
            collection = self.db.create_collection(
                name=name, embedding_function=None,
                metadata={"hnsw:space": "cosine", "embedding_model": self.embedder.model},
            )
            collection.add(
                ids=[chunk.chunk_id for chunk in chunks], embeddings=vectors, documents=[chunk.content for chunk in chunks],
                metadatas=[{"source": chunk.source, "section": chunk.section} for chunk in chunks],
            )
            report[domain] = collection.count()
        self._indexes.clear()
        return report

    def is_ready(self) -> bool:
        """True si el índice de cada dominio existe y corresponde al modelo de embeddings actual."""
        try:
            return all(self._index(domain)[1] for domain in DOMAINS)
        except IndexNotFoundError:
            return False

    def search(self, domain: Domain, query: str, top_k: int = 4) -> SearchResult:
        collection, chunks, bm25 = self._index(domain)
        if not chunks or bm25 is None:
            return SearchResult([], 0)
        vectors, tokens = self.embedder.embed([query])
        found = collection.query(query_embeddings=vectors, n_results=len(chunks))
        vector_ranking = found["ids"][0]
        lexical_scores = bm25.get_scores(tokenize(query))
        lexical_ranking = [chunk_id for chunk_id, score in sorted(zip(chunks, lexical_scores, strict=True), key=lambda pair: -pair[1]) if score > 0]
        fused = sorted(rrf([vector_ranking, lexical_ranking], [1.0, LEXICAL_WEIGHT]).items(), key=lambda pair: -pair[1])
        return SearchResult([ScoredChunk(chunks[chunk_id], round(score, 4)) for chunk_id, score in fused[:top_k]], tokens)

    def _index(self, domain: Domain):
        if domain not in self._indexes:
            name = collection_name(domain)
            if name not in [collection.name for collection in self.db.list_collections()]:
                raise IndexNotFoundError(f"No existe el índice de {domain.value}. Corre primero: python -m ingest.ingest")
            collection = self.db.get_collection(name, embedding_function=None)
            model = (collection.metadata or {}).get("embedding_model")
            if model and model != self.embedder.model:
                raise IndexNotFoundError(f"El índice de {domain.value} se creó con {model}. Vuelve a correr la ingesta")
            data = collection.get(include=["documents", "metadatas"])
            chunks = {
                chunk_id: Chunk(chunk_id, meta["source"], meta["section"], text)
                for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"], strict=True)
            }
            bm25 = BM25Okapi([tokenize(chunk.content) for chunk in chunks.values()]) if chunks else None
            self._indexes[domain] = (collection, chunks, bm25)
        collection, chunks, bm25 = self._indexes[domain]
        return collection, chunks, bm25
