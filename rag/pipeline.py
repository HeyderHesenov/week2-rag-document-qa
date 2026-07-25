"""RAG pipeline: retrieval → prompt → cavab → sitat yoxlanışı (CP4 + CP5 + CP6).

Prompt-da üç blok açıq şəkildə ayrılıb — TƏLİMAT (system mesajı), KONTEKST və
SUAL. Model üçün "nə etməli" ilə "nəyin üzərində etməli" qarışmır; bu, kontekst
sızmasının və təlimatın kontekst kimi qavranılmasının qarşısını alır.

Hallüsinasiyaya qarşı üç qat müdafiə qurulub:

    1. Retrieval qapısı  — ən yüksək oxşarlıq balı astanadan aşağıdırsa, LLM
                           ÜMUMİYYƏTLƏ çağırılmır. Model uydurmaq imkanı
                           tapmır və token xərci sıfır olur. Astana yalnız
                           birinci chunk-a deyil, konteksə düşən HƏR chunk-a
                           tətbiq olunur — aşağı ballı "səs-küy" chunk-lar
                           prompt-a heç düşmür, deməli onlara sitat da verilə
                           bilməz.
    2. Prompt qaydası    — kontekstdə cavab yoxdursa model dəqiq imtina
                           cümləsini qaytarmalıdır.
    3. Sitat yoxlanışı   — cavabda heç bir etibarlı [N] istinadı yoxdursa,
                           cavab "əsassız" sayılır və imtinaya çevrilir.
                           Kontekstdə olmayan nömrəyə istinad ayrıca
                           işarələnir (uydurulmuş sitat).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from .config import REFUSAL_MESSAGE, Settings, build_llm
from .store import RetrievedChunk, VectorStore

# Cavab mətnindəki [1], [3] tipli istinad markerləri.
# `(?!\()` markdown linklərini ("[1](http://...)") istisna edir.
_CITATION_PATTERN = re.compile(r"\[(\d{1,2})\](?!\()")

# Uydurulmuş sitat kimi bildiriləcək nömrə aralığı. Bundan kənar rəqəmlər
# (məs. kod nümunəsindəki `arr[0]`) sitat sayılmır və yalançı xəbərdarlıq
# yaratmır.
_MAX_PLAUSIBLE_LABEL = 20

# Prompt-un struktur ayırıcıları. Sənəd mətnində belə sətir olarsa, kontekst
# blokunu vaxtından əvvəl "bağlaya" və təlimat inyeksiyasına yol aça bilər —
# ona görə chunk mətnindən təmizlənir.
_PROMPT_DELIMITERS = ("=== KONTEKST BAŞLANĞICI ===", "=== KONTEKST SONU ===", "=== SUAL ===")

# Azərbaycan dilində böyük "I" hərfi kiçik "ı"-ya uyğun gəlir; Python-un
# casefold()-u onu Latın "i"-sinə çevirdiyi üçün müqayisə pozulur.
_AZ_FOLD = str.maketrans({"İ": "i", "I": "i", "ı": "i"})


def _fold(text: str) -> str:
    """Müqayisə üçün normallaşdırma: Azərbaycan hərfləri + boşluq + markdown."""
    cleaned = text.replace("*", "").translate(_AZ_FOLD).lower()
    return re.sub(r"\s+", " ", cleaned).strip().rstrip(".")

SYSTEM_INSTRUCTION = f"""Sən şirkət sənədləri üzərində işləyən sual-cavab köməkçisisən.

QAYDALAR:
1. Cavabı YALNIZ istifadəçi mesajındakı KONTEKST bölməsinə əsaslanaraq ver.
2. Öz ümumi biliyindən, təxminlərindən və ya kontekstdən kənar heç bir
   məlumatdan İSTİFADƏ ETMƏ. Kontekstdə olmayan rəqəm, tarix, ad uydurma.
3. İstifadə etdiyin hər fakt üçün müvafiq blokun nömrəsini kvadrat mötərizədə
   göstər. Nümunə: "İllik məzuniyyət 21 iş günüdür [2]."
4. Kontekstdəki bloklar bir-birini tamamlaya bilər. Cavabın bir hissəsi bir
   blokda, digər hissəsi başqa blokda ola bilər — belə halda blokları
   birləşdirib tam cavab qur və hər ikisinə istinad et.
5. Əgər kontekstdə suala tam və ya qismən cavab YOXDURSA, heç nə uydurma və
   yalnız bu cümləni yaz:
   {REFUSAL_MESSAGE}
6. Qismən əminlik kifayət deyil — məlumat kontekstdə açıq yazılmayıbsa, 5-ci
   qaydanı tətbiq et.
7. Cavabı sualın dilində, qısa və dəqiq yaz. Artıq giriş cümləsi yazma."""


@dataclass
class Answer:
    """Bir sualın tam nəticəsi — CLI, Streamlit və eval bunu istifadə edir."""

    question: str
    text: str
    refused: bool
    reason: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    cited_labels: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    top_score: float = 0.0
    threshold: float = 0.0
    retrieved_count: int = 0

    @property
    def cited_chunks(self) -> list[RetrievedChunk]:
        """Cavabda həqiqətən istinad edilmiş chunk-lar."""
        return [c for c in self.chunks if c.label in self.cited_labels]


# İmtina səbəbləri — log və eval üçün maşınla oxunaqlı kodlar.
REASON_ANSWERED = "answered"
REASON_EMPTY_INDEX = "empty_index"
REASON_LOW_RELEVANCE = "low_relevance"
REASON_MODEL_REFUSED = "model_refused"
REASON_NO_CITATION = "no_citation"
REASON_EMPTY_QUESTION = "empty_question"

REASON_LABELS = {
    REASON_ANSWERED: "Cavab verildi",
    REASON_EMPTY_INDEX: "İndeks boşdur — əvvəlcə `ingest` işlədin",
    REASON_LOW_RELEVANCE: "Oxşarlıq astanadan aşağı — LLM çağırılmadı",
    REASON_MODEL_REFUSED: "Model kontekstdə cavab tapmadı",
    REASON_NO_CITATION: "Cavabda etibarlı mənbə istinadı yoxdur",
    REASON_EMPTY_QUESTION: "Sual boşdur",
}


def sanitize_chunk_text(text: str) -> str:
    """Sənəd mətnindən prompt ayırıcılarını çıxarır (prompt injection müdafiəsi)."""
    for delimiter in _PROMPT_DELIMITERS:
        text = text.replace(delimiter, delimiter.replace("=", "-"))
    return text


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Nömrələnmiş kontekst blokları — hər birinin mənbəsi başlıqda görünür."""
    parts = [f"{chunk.header()}\n{sanitize_chunk_text(chunk.text)}" for chunk in chunks]
    return "\n\n---\n\n".join(parts)


def build_user_message(question: str, chunks: list[RetrievedChunk]) -> str:
    return (
        "=== KONTEKST BAŞLANĞICI ===\n"
        f"{build_context_block(chunks)}\n"
        "=== KONTEKST SONU ===\n\n"
        "=== SUAL ===\n"
        f"{question}"
    )


def extract_citations(text: str, valid_labels: set[int]) -> tuple[list[int], list[int]]:
    """Cavabdakı [N] markerlərini ayırır.

    Qaytarır: (etibarlı nömrələr, kontekstdə olmayan nömrələr).
    İkincisi boş deyilsə, model mövcud olmayan mənbəyə istinad edib.
    """
    found = [int(m) for m in _CITATION_PATTERN.findall(text)]
    valid, invalid = [], []
    for label in found:
        if label in valid_labels:
            target = valid
        elif 1 <= label <= _MAX_PLAUSIBLE_LABEL:
            target = invalid  # mövcud olmayan bloka istinad — uydurulmuş sitat
        else:
            continue  # sitat deyil (məs. kod nümunəsindəki arr[0])
        if label not in target:
            target.append(label)
    return sorted(valid), sorted(invalid)


def _is_refusal(text: str, has_citation: bool) -> bool:
    """Model imtina cümləsini qaytarıbmı.

    Sadə "substring var?" yoxlaması iki tərəfdən səhv verir:
      - Mənbə istinadlı düzgün cavab imtina cümləsini sadəcə xatırlada bilər
        (yalançı imtina). Ona görə sitat varsa, yalnız cümlə ilə BAŞLAYAN
        mətn imtina sayılır.
      - Böyük hərflə yazılmış cavab `casefold()` ilə uyğun gəlmir (Azərbaycan
        "I/ı" problemi). `_fold()` bunu həll edir.
    """
    normalized = _fold(text)
    marker = _fold(REFUSAL_MESSAGE)
    if normalized.startswith(marker):
        return True
    return marker in normalized and not has_citation


class RagPipeline:
    """Sual → mənbə istinadlı cavab."""

    def __init__(self, settings: Settings, store: VectorStore | None = None):
        self.settings = settings
        self.store = store or VectorStore(settings)
        self._llm = None  # LLM yalnız həqiqətən lazım olanda yaradılır

    @property
    def llm(self):
        if self._llm is None:
            self._llm = build_llm(self.settings)
        return self._llm

    def _answer(self, **kwargs) -> Answer:
        """Hər cavaba cari astana dəyərini əlavə edən köməkçi."""
        kwargs.setdefault("threshold", self.settings.relevance_threshold)
        return Answer(**kwargs)

    def ask(self, question: str, k: int | None = None) -> Answer:
        question = question.strip()
        if not question:
            return self._answer(
                question=question,
                text="Sual boş ola bilməz.",
                refused=True,
                reason=REASON_EMPTY_QUESTION,
            )

        if self.store.count() == 0:
            return self._answer(
                question=question,
                text=(
                    f"{REFUSAL_MESSAGE} (Vektor bazası boşdur — əvvəlcə "
                    "`python -m rag.cli ingest --path data/` işlədin.)"
                ),
                refused=True,
                reason=REASON_EMPTY_INDEX,
            )

        retrieved = self.store.search(question, k=k or self.settings.top_k)
        top_score = retrieved[0].score if retrieved else 0.0

        # --- 1-ci qat: retrieval qapısı (LLM çağırılmadan) ---
        if not retrieved or top_score < self.settings.relevance_threshold:
            return self._answer(
                question=question,
                text=self._refusal_with_hints(retrieved),
                refused=True,
                reason=REASON_LOW_RELEVANCE,
                chunks=retrieved,
                retrieved_count=len(retrieved),
                top_score=top_score,
            )

        # Astana YALNIZ birinci chunk-a deyil, hamısına tətbiq olunur.
        # Əks halda 3-cü və 4-cü chunk-lar (bal 0.28 ola bilər) prompt-a düşür
        # və model onlara "etibarlı" [N] istinadı verə bilir — sitat yoxlanışı
        # isə nömrənin mövcudluğuna baxdığı üçün bunu tuta bilmir.
        chunks = [
            replace(chunk, label=position)
            for position, chunk in enumerate(
                (c for c in retrieved if c.score >= self.settings.relevance_threshold),
                start=1,
            )
        ]

        response = self.llm.invoke(
            [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": build_user_message(question, chunks)},
            ]
        )
        text = str(response.content).strip()

        valid_labels = {c.label for c in chunks}
        cited, invalid = extract_citations(text, valid_labels)

        # --- 2-ci qat: modelin öz imtinası ---
        if _is_refusal(text, has_citation=bool(cited)):
            return self._answer(
                question=question,
                text=self._refusal_with_hints(chunks),
                refused=True,
                reason=REASON_MODEL_REFUSED,
                chunks=chunks,
                retrieved_count=len(retrieved),
                top_score=top_score,
            )

        # --- 3-cü qat: sitatsız cavab qəbul edilmir ---
        if not cited:
            return self._answer(
                question=question,
                text=(
                    f"{REFUSAL_MESSAGE}\n\n"
                    "(Model cavab qaytardı, lakin onu heç bir sənədə bağlaya "
                    "bilmədi — mənbəsiz cavab təqdim edilmir.)"
                ),
                refused=True,
                reason=REASON_NO_CITATION,
                chunks=chunks,
                retrieved_count=len(retrieved),
                invalid_citations=invalid,
                top_score=top_score,
            )

        return self._answer(
            question=question,
            text=text,
            refused=False,
            reason=REASON_ANSWERED,
            chunks=chunks,
            retrieved_count=len(retrieved),
            cited_labels=cited,
            invalid_citations=invalid,
            top_score=top_score,
        )

    def _refusal_with_hints(self, chunks: list[RetrievedChunk]) -> str:
        """İmtina, amma kor imtina deyil — ən yaxın sənədləri göstərir."""
        if not chunks:
            return REFUSAL_MESSAGE

        hints = "\n".join(
            f"  - {c.source}" + (f", səhifə {c.page}" if c.page else "")
            + f" (oxşarlıq: {c.score:.2f})"
            for c in chunks[:3]
        )
        return (
            f"{REFUSAL_MESSAGE}\n\n"
            f"Ən yaxın sənədlər (cavab üçün kifayət etmədi):\n{hints}"
        )


def format_answer(answer: Answer, show_chunks: bool = False) -> str:
    """Terminal üçün oxunaqlı çıxış."""
    lines = [f"\nSUAL: {answer.question}", "-" * 70, answer.text, ""]

    if answer.refused:
        lines.append(f"Status: İMTİNA — {REASON_LABELS.get(answer.reason, answer.reason)}")
    else:
        lines.append("MƏNBƏLƏR:")
        lines.extend(f"  {c.citation()}" for c in answer.cited_chunks)

    if answer.invalid_citations:
        lines.append(
            "  Xəbərdarlıq: model kontekstdə olmayan "
            f"{answer.invalid_citations} nömrəli mənbəyə istinad etdi."
        )

    if answer.chunks:
        dropped = answer.retrieved_count - len(answer.chunks)
        detail = f"\nÇəkilən chunk: {answer.retrieved_count}"
        if dropped > 0:
            detail += f" (astanadan aşağı {dropped}-i konteksdən çıxarıldı)"
        lines.append(
            f"{detail} | ən yüksək oxşarlıq: {answer.top_score:.2f} | "
            f"astana: {answer.threshold:.2f}"
        )

    if show_chunks and answer.chunks:
        lines.append("\nÇƏKİLƏN CHUNK-LAR:")
        for chunk in answer.chunks:
            lines.append(f"\n{chunk.citation()}")
            lines.append(f"  {chunk.text[:400]}{'...' if len(chunk.text) > 400 else ''}")

    return "\n".join(lines)
