"""Testlər üçün ümumi köməkçilər — şəbəkəsiz və deterministik.

Pipeline-ın bütün qatları (qapı, sitat yoxlanışı, grounding, regenerasiya)
saxta model və saxta vektor bazası ilə yoxlanılır: nə API açarı, nə şəbəkə, nə
də xərc lazımdır.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from rag.config import Settings
from rag.store import RetrievedChunk


def make_settings(**overrides) -> Settings:
    base = dict(
        openai_api_key="sk-test", llm_model="m", embedding_model="e",
        chunk_size=800, chunk_overlap=200, top_k=4, relevance_threshold=0.42,
        persist_dir=Path("storage/test"), collection_name="test_collection",
    )
    base.update(overrides)
    return Settings(**base)


def make_chunk(label=1, text="mətn", source="a.md", page=0, chunk_index=0,
               score=0.60, lexical_score=0.0, chunk_id=None) -> RetrievedChunk:
    return RetrievedChunk(
        label=label, text=text, source=source, page=page, chunk_index=chunk_index,
        score=score, lexical_score=lexical_score,
        chunk_id=chunk_id or f"id{label}",
    )


class FakeLLM:
    """Əvvəlcədən verilmiş cavabları sıra ilə qaytaran model.

    `calls` siyahısı sayəsində testlər prompt-un içinə də baxa bilir.
    """

    def __init__(self, *responses: str):
        self.responses = list(responses) or [""]
        self.calls: list[list[dict]] = []

    def invoke(self, messages):
        self.calls.append(messages)
        response = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        return SimpleNamespace(content=response)

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def last_user_message(self) -> str:
        return self.calls[-1][-1]["content"]


class FakeStore:
    """Sabit chunk dəsti qaytaran vektor bazası əvəzləyicisi."""

    def __init__(self, chunks: list[RetrievedChunk]):
        self._chunks = chunks
        self.queries: list[str] = []

    def count(self) -> int:
        return len(self._chunks)

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        self.queries.append(query)
        return list(self._chunks[:k])

    def hybrid_search(self, query: str, k: int) -> list[RetrievedChunk]:
        return self.search(query, k)


@pytest.fixture
def settings_factory():
    return make_settings


@pytest.fixture
def chunk_factory():
    return make_chunk
