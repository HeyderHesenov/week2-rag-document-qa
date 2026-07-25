"""Vektor saxlama və oxşarlıq axtarışı (CP2 + CP3).

Chroma seçilib: lokal işləyir, disk üzərində persist olunur, pulsuzdur və
əlavə server tələb etmir — təcrübə tapşırığı üçün lazım olan hər şey var.

Məsafə metrikası açıq şəkildə **cosine** təyin edilib. Səbəb: Chroma-nın
defolt metrikası L2-dir və onun "relevantlıq" balı intuitiv deyil. Cosine
məsafəsi ilə `oxşarlıq = 1 - məsafə` düsturu birbaşa kosinus oxşarlığını verir,
yəni RELEVANCE_THRESHOLD izah edilə bilən bir kəmiyyətdir (defolt dəyər və onun
necə kalibrləndiyi README-də göstərilib).
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .config import ConfigError, Settings, build_embeddings

# Chroma-ya bir dəfəyə göndərilən sənəd sayı.
_ADD_BATCH_SIZE = 200


@dataclass
class RetrievedChunk:
    """Sual üçün çəkilmiş bir chunk — sitat üçün lazım olan hər şeylə birlikdə."""

    label: int  # prompt-dakı [1], [2] ... nömrəsi
    text: str
    source: str
    page: int
    chunk_index: int
    score: float  # kosinus oxşarlığı, 0.0 - 1.0

    def citation(self) -> str:
        """İnsan üçün oxunaqlı mənbə sətri."""
        location = f"səhifə {self.page}" if self.page else "mətn faylı"
        return (
            f"[{self.label}] {self.source} — {location}, "
            f"chunk #{self.chunk_index} (oxşarlıq: {self.score:.2f})"
        )

    def header(self) -> str:
        """Prompt-dakı kontekst blokunun başlığı."""
        page_part = f" | səhifə: {self.page}" if self.page else ""
        return f"[{self.label}] (mənbə: {self.source}{page_part} | chunk: #{self.chunk_index})"


class VectorStore:
    """Chroma kolleksiyası üzərində nazik bir örtük."""

    def __init__(self, settings: Settings):
        self.settings = settings
        settings.persist_dir.mkdir(parents=True, exist_ok=True)
        self._store = Chroma(
            collection_name=settings.collection_name,
            embedding_function=build_embeddings(settings),
            persist_directory=str(settings.persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._verify_cosine_space()

    def _verify_cosine_space(self) -> None:
        """Kolleksiyanın həqiqətən cosine metrikası ilə yaradıldığını yoxlayır.

        Chroma mövcud kolleksiya üçün `collection_metadata`-nı SƏSSİZCƏ nəzərə
        almır. Əvvəllər L2 ilə yaradılmış kolleksiya açılarsa, `search()`-dəki
        `1 - məsafə` düsturu tamam başqa şkalada bal verər (real oxşarlıq 0.64
        olduğu halda 0.28) və sistem HƏR suala "sənədlərdə tapılmadı" cavabı
        qaytarar. Səssiz uğursuzluq əvəzinə dərhal aydın xəta veririk.
        """
        config = getattr(self._store._collection, "configuration_json", None) or {}
        space = (config.get("hnsw") or {}).get("space")
        if space and space != "cosine":
            raise ConfigError(
                f"'{self.settings.collection_name}' kolleksiyası '{space}' "
                "metrikası ilə yaradılıb, lakin bu layihə 'cosine' gözləyir.\n"
                "Oxşarlıq balları yanlış şkalada olardı. Həlli:\n"
                "  python -m rag.cli ingest --path data/ --reset"
            )

    def count(self) -> int:
        """Kolleksiyadakı chunk sayı."""
        # `_collection` LangChain örtüyünün altındakı chromadb obyektidir;
        # `count()` isə chromadb-nin stabil publik API-sidir.
        return self._store._collection.count()

    def existing_ids(self, ids: list[str]) -> set[str]:
        """Verilmiş ID-lərdən bazada artıq olanları qaytarır."""
        if not ids:
            return set()
        # include=[] — yalnız ID-lər lazımdır, mətn və metadata yox.
        found = self._store.get(ids=ids, include=[])
        return set(found.get("ids", []))

    def add(self, chunks: list[Document]) -> tuple[int, int]:
        """Yalnız YENİ chunk-ları embed edib yazır.

        `chunk_id` məzmundan hesablandığı üçün dəyişməyən mətn təkrar ingest
        zamanı yenidən embed edilmir — həm vaxt, həm API xərci qənaəti.

        Qaytarır: (əlavə olunan, atlanan)
        """
        if not chunks:
            return 0, 0

        by_id: dict[str, Document] = {}
        for chunk in chunks:
            # setdefault: eyni mətn iki dəfə rast gəlsə İLK nüsxə saxlanılır,
            # yəni sitatda göstərilən chunk_index mətnin ilk yerini göstərir.
            by_id.setdefault(chunk.metadata["chunk_id"], chunk)
        duplicates_in_batch = len(chunks) - len(by_id)

        already = self.existing_ids(list(by_id))
        pending = [(cid, doc) for cid, doc in by_id.items() if cid not in already]

        for start in range(0, len(pending), _ADD_BATCH_SIZE):
            batch = pending[start : start + _ADD_BATCH_SIZE]
            self._store.add_documents(
                documents=[doc for _, doc in batch],
                ids=[cid for cid, _ in batch],
            )

        return len(pending), len(already) + duplicates_in_batch

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        """Ən oxşar `k` chunk-ı oxşarlıq balı ilə birlikdə qaytarır.

        Bal mütləq lazımdır: anti-hallüsinasiya qapısı (`pipeline.py`) məhz bu
        bala baxaraq LLM-i ümumiyyətlə çağırıb-çağırmamağa qərar verir.
        """
        raw = self._store.similarity_search_with_score(query, k=k)

        results: list[RetrievedChunk] = []
        for position, (doc, distance) in enumerate(raw, start=1):
            # cosine məsafəsi ∈ [0, 2] → oxşarlıq = 1 - məsafə ∈ [-1, 1].
            # Mənfi dəyər "tamamilə əlaqəsiz" deməkdir, 0-a yuvarlaqlaşdırırıq.
            similarity = max(0.0, 1.0 - float(distance))
            results.append(
                RetrievedChunk(
                    label=position,
                    text=doc.page_content,
                    source=str(doc.metadata.get("source", "namelum")),
                    page=int(doc.metadata.get("page", 0) or 0),
                    chunk_index=int(doc.metadata.get("chunk_index", 0) or 0),
                    score=round(similarity, 4),
                )
            )
        return results

    def drop(self) -> None:
        """Kolleksiyanı silir və yenidən yaratmır (müvəqqəti A/B indeksləri üçün)."""
        self._store.delete_collection()

    def reset(self) -> None:
        """Kolleksiyanı tamamilə silib yenidən yaradır."""
        self._store.delete_collection()
        self._store = Chroma(
            collection_name=self.settings.collection_name,
            embedding_function=build_embeddings(self.settings),
            persist_directory=str(self.settings.persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._verify_cosine_space()
