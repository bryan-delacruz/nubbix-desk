import pytest

from ingest.ingest import load_corpus
from src.domain.errors import IndexNotFoundError
from src.domain.models import Domain, Usage
from src.infrastructure.config import load_settings
from src.infrastructure.knowledge_base import (
    HybridKnowledgeBase,
    chunk_by_headings,
    rrf,
    tokenize,
)
from src.infrastructure.pricing import cost_of
from src.infrastructure.prompts import load_prompt
from src.infrastructure.tracing import NoopTracer

VOCAB = ["vacaciones", "vpn", "expensehub", "casamiento", "notebook", "sueldo"]


class FakeEmbedder:
    """Vector = conteo de palabras clave: suficiente para probar el ranking sin red."""

    model = "fake-embedding"

    def embed(self, texts):
        return [[float(text.lower().count(word)) + 0.01 for word in VOCAB] for text in texts], 5


def test_chunk_by_headings_keeps_title_and_sections():
    chunks = chunk_by_headings("doc.md", "# Título\n\n## Uno\nA\n\n## Dos\nB")
    assert [c.section for c in chunks] == ["Uno", "Dos"] and chunks[1].content.startswith("# Título\n## Dos")


def test_tokenize_and_rrf():
    assert tokenize("¿Cuántas VACACIONES en #people-avisos?") == ["vacaciones", "#people-avisos"]
    assert rrf([["a", "b"], ["b"]], [1.0, 0.5])["b"] > rrf([["a", "b"], ["b"]], [1.0, 0.5])["a"]


def test_knowledge_base_searches_only_the_domain_index(tmp_path):
    knowledge = HybridKnowledgeBase(FakeEmbedder(), tmp_path)
    report = knowledge.ingest(load_corpus())
    assert set(report) == set(Domain) and all(count > 0 for count in report.values())
    result = knowledge.search(Domain.IT, "me robaron la notebook", top_k=2)
    assert len(result.chunks) == 2 and all(item.chunk.source == "it_manual.md" for item in result.chunks)
    assert result.embedding_tokens == 5


def test_missing_index_explains_how_to_fix(tmp_path):
    with pytest.raises(IndexNotFoundError, match="ingest"):
        HybridKnowledgeBase(FakeEmbedder(), tmp_path).search(Domain.HR, "x")


def test_index_built_with_other_embedding_model_is_rejected(tmp_path):
    HybridKnowledgeBase(FakeEmbedder(), tmp_path).ingest(load_corpus())
    other = FakeEmbedder()
    other.model = "otro"
    with pytest.raises(IndexNotFoundError, match="otro|fake"):
        HybridKnowledgeBase(other, tmp_path).search(Domain.HR, "x")


@pytest.mark.parametrize("name", ["router", "specialist", "handwritten_agent"])
def test_prompts_load_and_format(name):
    prompt = load_prompt(name)
    prompt.system.format(domain="IT", employee_email="a@nubbix.com", scope="x")
    assert "{query}" in prompt.user


@pytest.mark.parametrize("name", ["../secrets", "nope"])
def test_prompt_names_are_restricted(name):
    with pytest.raises(ValueError):
        load_prompt(name)


def test_cost_of():
    assert cost_of(Usage("gpt-6-luna", 1_000_000, 1_000_000)) == pytest.approx(0.6)
    assert cost_of(Usage("desconocido", 10, 10)) == 0


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("MAX_STEPS", "5")
    monkeypatch.setenv("HITL", "false")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    settings = load_settings()
    assert settings.budget.max_steps == 5 and settings.hitl is False and settings.tracing_enabled is False
    monkeypatch.setenv("MAX_COST_USD", "caro")
    with pytest.raises(ValueError):
        load_settings()


def test_noop_tracer():
    tracer = NoopTracer()
    assert tracer.new_trace_id() is None and tracer.callbacks(None) == []
    tracer.score(None, "x", 1)
    tracer.flush()


def test_redact_masks_emails_inside_arbitrary_objects():
    from langgraph.types import Send

    from src.infrastructure.tracing import redact

    masked = redact([Send("specialist", {"employee_email": "ana.perez@nubbix.com"})])
    assert "nubbix.com" not in str(masked)
    assert redact(3) == 3 and redact(None) is None


def test_knowledge_base_is_ready_only_after_ingest(tmp_path):
    knowledge = HybridKnowledgeBase(FakeEmbedder(), tmp_path)
    assert not knowledge.is_ready()
    knowledge.ingest(load_corpus())
    assert knowledge.is_ready()
