"""Vektor saxlama, oxşarlıq axtarışı və hibrid retrieval (CP2 + CP3 + CP6).

Chroma seçilib: lokal işləyir, disk üzərində persist olunur, pulsuzdur və
əlavə server tələb etmir — təcrübə tapşırığı üçün lazım olan hər şey var.

**Məsafə → oxşarlıq.** Metrika açıq şəkildə `cosine` təyin edilib və
`distance_to_similarity()` çevrilməsi yalnız sənədləşdirilməyib, həm də məlum
vektorlarla YOXLANILIB (`verify_similarity_scale()` və
`tests/test_similarity_scale.py`). Bu vacibdir, çünki `RELEVANCE_THRESHOLD`
məhz həmin şkalada oxunur.

**Etibarlılıq.** Embedding tələb edən hər əməliyyat (`add`, `search`) açıq
təkrar cəhd siyasəti ilə örtülüb (`rag/retry.py`).

**Hibrid retrieval.** `hybrid_search()` dense nəticələri BM25 ilə birləşdirir
(Reciprocal Rank Fusion) və hər chunk üçün leksik dəstək balını qaytarır —
`pipeline.py` bunu yalançı-mənfi imtinaları azaltmaq üçün istifadə edir.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .config import ConfigError, Settings, build_embeddings
from .lexical import BM25Index
from .retry import with_retries

# Reciprocal Rank Fusion sabiti — ədəbiyyatda standart dəyər (Cormack et al.).
# Böyük olduğu üçün ilk yerlərdəki fərqi yumşaldır, quyruqdakı səs-küyü azaldır.
_RRF_K = 60


def distance_to_similarity(distance: float) -> float:
    """Chroma cosine məsafəsini kosinus oxşarlığına çevirir.

    Chroma `hnsw:space="cosine"` üçün məsafəni belə hesablayır:

        distance = 1 − cos(q, d),   cos ∈ [−1, 1]  ⟹  distance ∈ [0, 2]

    Deməli tərs çevrilmə birbaşadır:

        oxşarlıq = 1 − distance = cos(q, d)

    | cos(q, d) | məna | distance | oxşarlıq |
    |---|---|---|---|
    | 1.0 | eyni istiqamət | 0.0 | 1.00 |
    | 0.7071 | 45° | 0.2929 | 0.71 |
    | 0.0 | ortoqonal (əlaqəsiz) | 1.0 | 0.00 |
    | −1.0 | əks istiqamət | 2.0 | 0.00 (sıxılır) |

    Mənfi oxşarlıq "əlaqəsizdən də uzaq" deməkdir və astana müqayisəsinə heç nə
    əlavə etmir — 0-a sıxılır ki, bal şkalası [0, 1] qalsın və
    `RELEVANCE_THRESHOLD` birmənalı oxunsun.

    Eyni düstur LangChain-in öz `Chroma._cosine_relevance_score_fn`-ində də
    istifadə olunur; burada gizli qalmasın deyə açıq yazılıb və
    `verify_similarity_scale()` ilə məlum vektorlar üzərində yoxlanılır.
    """
    return max(0.0, 1.0 - float(distance))


@dataclass
class RetrievedChunk:
    """Sual üçün çəkilmiş bir chunk — sitat üçün lazım olan hər şeylə birlikdə."""

    label: int  # prompt-dakı [1], [2] ... nömrəsi
    text: str
    source: str
    page: int
    chunk_index: int
    score: float  # kosinus oxşarlığı, 0.0 - 1.0
    lexical_score: float = 0.0  # BM25 IDF örtüyü, 0.0 - 1.0
    chunk_id: str = ""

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


@dataclass
class SimilarityCheck:
    """`verify_similarity_scale()` nəticəsinin bir sətri."""

    name: str
    expected_cosine: float
    distance: float
    similarity: float

    @property
    def expected_similarity(self) -> float:
        return max(0.0, self.expected_cosine)

    @property
    def delta(self) -> float:
        return abs(self.similarity - self.expected_similarity)

    @property
    def ok(self) -> bool:
        return self.delta < 1e-6


class _FixedVectorEmbeddings:
    """Testlər üçün deterministik "embedding" — mətni əvvəlcədən verilmiş vektora çevirir.

    Şəbəkəyə çıxmır, API açarı tələb etmir: oxşarlıq şkalasını yoxlamaq üçün
    modelin nə düşündüyü yox, Chroma-nın məsafəni necə hesabladığı vacibdir.
    """

    def __init__(self, vectors: dict[str, list[float]]):
        self._vectors = vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vectors[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vectors[text]


# Yoxlama üçün məlum vektorlar. Sorğu vektoru [1, 0, 0, 0]-dır; hər sənədin
# onunla kosinusu analitik olaraq bilinir.
_KNOWN_VECTORS: dict[str, tuple[list[float], float]] = {
    "eyni istiqamət": ([1.0, 0.0, 0.0, 0.0], 1.0),
    "45 dərəcə": ([1.0, 1.0, 0.0, 0.0], 0.7071067811865476),
    "60 dərəcə": ([1.0, 1.7320508075688772, 0.0, 0.0], 0.5),
    "ortoqonal": ([0.0, 1.0, 0.0, 0.0], 0.0),
    "əks istiqamət": ([-1.0, 0.0, 0.0, 0.0], -1.0),
}
_PROBE_QUERY = "sorğu"


def verify_similarity_scale(persist_dir: Path | None = None) -> list[SimilarityCheck]:
    """`1 − distance` çevrilməsini məlum vektorlarla yoxlayır (CP3).

    Müvəqqəti kolleksiya qurur, kosinusu əvvəlcədən bilinən beş vektor yazır və
    Chroma-nın qaytardığı məsafənin həqiqətən `1 − cos` olduğunu təsdiqləyir.
    Şəbəkə və API açarı tələb etmir.
    """
    vectors = {name: vector for name, (vector, _) in _KNOWN_VECTORS.items()}
    vectors[_PROBE_QUERY] = [1.0, 0.0, 0.0, 0.0]

    with tempfile.TemporaryDirectory() as tmp:
        directory = str(persist_dir) if persist_dir else tmp
        store = Chroma(
            collection_name="similarity_scale_check",
            embedding_function=_FixedVectorEmbeddings(vectors),
            persist_directory=directory,
            collection_metadata={"hnsw:space": "cosine"},
        )
        try:
            store.add_texts(list(_KNOWN_VECTORS))
            raw = store.similarity_search_with_score(_PROBE_QUERY, k=len(_KNOWN_VECTORS))
            by_name = {doc.page_content: distance for doc, distance in raw}
            return [
                SimilarityCheck(
                    name=name,
                    expected_cosine=expected,
                    distance=float(by_name[name]),
                    similarity=distance_to_similarity(by_name[name]),
                )
                for name, (_, expected) in _KNOWN_VECTORS.items()
            ]
        finally:
            store.delete_collection()


class VectorStore:
    """Chroma kolleksiyası üzərində nazik bir örtük."""

    def __init__(self, settings: Settings):
        self.settings = settings
        settings.persist_dir.mkdir(parents=True, exist_ok=True)
        self._store = self._build_store()
        self._verify_cosine_space()
        self._lexical: BM25Index | None = None
        self._lexical_payload: list[dict] = []
        self._lexical_count = -1

    def _build_store(self) -> Chroma:
        return Chroma(
            collection_name=self.settings.collection_name,
            embedding_function=build_embeddings(self.settings),
            persist_directory=str(self.settings.persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )

    def _verify_cosine_space(self) -> None:
        """Kolleksiyanın həqiqətən cosine metrikası ilə yaradıldığını yoxlayır.

        Chroma mövcud kolleksiya üçün `collection_metadata`-nı SƏSSİZCƏ nəzərə
        almır. Əvvəllər L2 ilə yaradılmış kolleksiya açılarsa, `1 - məsafə`
        düsturu tamam başqa şkalada bal verər (real oxşarlıq 0.64 olduğu halda
        0.28) və sistem HƏR suala "sənədlərdə tapılmadı" cavabı qaytarar.
        Səssiz uğursuzluq əvəzinə dərhal aydın xəta veririk.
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

    # ------------------------------------------------------------------
    # Təkrar cəhd örtüyü (CP2)
    # ------------------------------------------------------------------

    def _guarded(self, operation, describe: str):
        """Şəbəkə tələb edən əməliyyatı açıq retry siyasəti ilə örtür."""
        return with_retries(
            operation,
            attempts=self.settings.embed_max_retries,
            base_delay=self.settings.embed_retry_base_delay,
            describe=describe,
            on_retry=lambda attempt, delay, exc: print(
                f"  {describe}: {type(exc).__name__} — {delay:.1f} s sonra "
                f"təkrar cəhd ({attempt}/{self.settings.embed_max_retries - 1})..."
            ),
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

        Hər batch ayrıca təkrar cəhd örtüyü altındadır: batch ölçüsü embedding
        `chunk_size` ilə eyni saxlanılır ki, bir batch = bir HTTP sorğusu olsun
        və 429 alındıqda yalnız həmin sorğu təkrarlansın.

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

        batch_size = self.settings.embed_batch_size
        total_batches = (len(pending) + batch_size - 1) // batch_size
        for number, start in enumerate(range(0, len(pending), batch_size), start=1):
            batch = pending[start : start + batch_size]
            self._guarded(
                lambda batch=batch: self._store.add_documents(
                    documents=[doc for _, doc in batch],
                    ids=[cid for cid, _ in batch],
                ),
                f"embedding (batch {number}/{total_batches})",
            )

        if pending:
            self._invalidate_lexical()
        return len(pending), len(already) + duplicates_in_batch

    # ------------------------------------------------------------------
    # Axtarış
    # ------------------------------------------------------------------

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        """Ən oxşar `k` chunk-ı kosinus oxşarlığı ilə birlikdə qaytarır.

        Bal mütləq lazımdır: anti-hallüsinasiya qapısı (`pipeline.py`) məhz bu
        bala baxaraq LLM-i ümumiyyətlə çağırıb-çağırmamağa qərar verir.
        """
        raw = self._guarded(
            lambda: self._store.similarity_search_with_score(query, k=k),
            "sualın embedding-i",
        )

        results: list[RetrievedChunk] = []
        for position, (doc, distance) in enumerate(raw, start=1):
            results.append(
                RetrievedChunk(
                    label=position,
                    text=doc.page_content,
                    source=str(doc.metadata.get("source", "namelum")),
                    page=int(doc.metadata.get("page", 0) or 0),
                    chunk_index=int(doc.metadata.get("chunk_index", 0) or 0),
                    score=round(distance_to_similarity(distance), 4),
                    chunk_id=str(doc.metadata.get("chunk_id", "")),
                )
            )
        return results

    def hybrid_search(self, query: str, k: int) -> list[RetrievedChunk]:
        """Dense + BM25 nəticələrini birləşdirib ən yaxşı `k` chunk-ı qaytarır.

        Addımlar:
          1. dense namizəd hovuzu (k-dan geniş) çəkilir — yalnız sıralama üçün;
          2. eyni sual BM25 ilə axtarılır;
          3. iki sıralama Reciprocal Rank Fusion ilə birləşdirilir;
          4. hər chunk-a leksik dəstək balı (IDF örtüyü) yazılır.

        `score` sahəsi HƏMİŞƏ kosinus oxşarlığı olaraq qalır — astana
        semantikası dəyişmir, leksik bal isə ayrıca siqnaldır.
        """
        pool_size = max(k * 3, k + 8)
        dense = self.search(query, k=pool_size)
        if not dense:
            return []

        index, payload = self._lexical_index()
        lexical_rank: dict[str, int] = {}
        lexical_score: dict[str, float] = {}
        if index is not None:
            for rank, hit in enumerate(index.search(query, k=pool_size), start=1):
                chunk_id = payload[hit.position]["chunk_id"]
                lexical_rank[chunk_id] = rank
                lexical_score[chunk_id] = round(hit.coverage, 4)

        def fused(item: tuple[int, RetrievedChunk]) -> tuple[float, int]:
            dense_rank, chunk = item
            score = 1.0 / (_RRF_K + dense_rank)
            rank = lexical_rank.get(chunk.chunk_id)
            if rank is not None:
                score += 1.0 / (_RRF_K + rank)
            return (-score, dense_rank)

        ordered = sorted(enumerate(dense, start=1), key=fused)[:k]
        results = []
        for label, (_, chunk) in enumerate(ordered, start=1):
            chunk.label = label
            chunk.lexical_score = lexical_score.get(chunk.chunk_id, 0.0)
            results.append(chunk)
        return results

    # ------------------------------------------------------------------
    # Leksik indeks
    # ------------------------------------------------------------------

    def _invalidate_lexical(self) -> None:
        self._lexical = None
        self._lexical_count = -1

    def _lexical_index(self) -> tuple[BM25Index | None, list[dict]]:
        """BM25 indeksini qurur və chunk sayı dəyişənə qədər keşdə saxlayır."""
        current = self.count()
        if self._lexical is not None and self._lexical_count == current:
            return self._lexical, self._lexical_payload
        if current == 0:
            return None, []

        stored = self._store.get(include=["documents", "metadatas"])
        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        ids = stored.get("ids") or []

        payload = []
        for position, text in enumerate(documents):
            metadata = metadatas[position] if position < len(metadatas) else {}
            payload.append(
                {
                    "chunk_id": str((metadata or {}).get("chunk_id") or
                                    (ids[position] if position < len(ids) else position)),
                    "text": text,
                }
            )

        self._lexical = BM25Index([item["text"] for item in payload])
        self._lexical_payload = payload
        self._lexical_count = current
        return self._lexical, payload

    # ------------------------------------------------------------------
    # Kolleksiyanın idarəsi
    # ------------------------------------------------------------------

    def drop(self) -> None:
        """Kolleksiyanı silir və yenidən yaratmır (müvəqqəti A/B indeksləri üçün)."""
        self._store.delete_collection()
        self._invalidate_lexical()

    def reset(self) -> None:
        """Kolleksiyanı tamamilə silib yenidən yaradır."""
        self._store.delete_collection()
        self._store = self._build_store()
        self._verify_cosine_space()
        self._invalidate_lexical()
