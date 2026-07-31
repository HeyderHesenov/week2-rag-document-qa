"""Vahid testlər — şəbəkə çağırışı və API açarı OLMADAN işləyir.

    pytest -q

`evals/` qovluğundakı harness sistemin uçdan-uca davranışını ölçür və OpenAI
API-ni çağırır (yəni pul xərcləyir). Buradakı testlər isə saf funksiyaları
yoxlayır: chunking, səhifə uyğunlaşdırması, sitat çıxarışı, imtina aşkarlanması
və konfiqurasiya validasiyası.
"""

from pathlib import Path

import pytest

from rag.config import REFUSAL_MESSAGE, ConfigError, Settings
from rag.evaluate import EXPECT_ANSWER, EXPECT_REFUSAL, EvalCase, check
from rag.ingest import (
    SourceDocument,
    _chunk_id,
    chunk_documents,
    chunk_statistics,
    load_documents,
)
from rag.pipeline import (
    REASON_ANSWERED,
    REASON_LOW_RELEVANCE,
    Answer,
    _is_refusal,
    build_user_message,
    extract_citations,
    make_nonce,
)
from rag.store import RetrievedChunk

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def settings(**overrides) -> Settings:
    base = dict(
        openai_api_key="sk-test", llm_model="m", embedding_model="e",
        chunk_size=800, chunk_overlap=200, top_k=4, relevance_threshold=0.42,
        persist_dir=Path("storage/test"), collection_name="test_collection",
    )
    base.update(overrides)
    return Settings(**base)


# --------------------------------------------------------------------------
# Konfiqurasiya
# --------------------------------------------------------------------------

def test_api_key_is_not_exposed_in_repr():
    """Açar `print(settings)` və ya debugger dump-ında görünməməlidir."""
    text = repr(settings(openai_api_key="sk-super-secret-value"))
    assert "sk-super-secret-value" not in text


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ConfigError):
        settings(chunk_size=200, chunk_overlap=200).validate()


def test_collection_name_length_is_validated():
    with pytest.raises(ConfigError):
        settings(collection_name="ab").validate()


def test_missing_api_key_raises_helpful_error():
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        settings(openai_api_key="").require_api_key()


def test_placeholder_api_key_is_rejected():
    with pytest.raises(ConfigError):
        settings(openai_api_key="sk-buraya-oz-acarinizi-yazin").require_api_key()


# --------------------------------------------------------------------------
# Chunking və səhifə uyğunlaşdırması
# --------------------------------------------------------------------------

def test_chunk_id_is_deterministic_and_content_based():
    assert _chunk_id("a.pdf", "mətn") == _chunk_id("a.pdf", "mətn")
    assert _chunk_id("a.pdf", "mətn") != _chunk_id("a.pdf", "başqa mətn")
    assert _chunk_id("a.pdf", "mətn") != _chunk_id("b.pdf", "mətn")


def test_page_at_maps_offsets_to_page_numbers():
    doc = SourceDocument(
        source="x.pdf", text="a" * 300, page_starts=[0, 100, 200], page_numbers=[1, 2, 3]
    )
    assert doc.page_at(0) == 1
    assert doc.page_at(99) == 1
    assert doc.page_at(100) == 2
    assert doc.page_at(250) == 3


def test_overlap_carries_context_across_a_chunk_boundary():
    """Overlap-sız bölmədə itən kontekst overlap ilə bərpa olunmalıdır."""
    sentences = [f"Bu {i}-ci doldurucu cümlədir və kifayət qədər uzundur." for i in range(30)]
    text = " ".join(sentences)
    doc = SourceDocument(source="t.md", text=text, page_starts=[0], page_numbers=[0])

    without = chunk_documents([doc], settings(chunk_overlap=0))
    with_overlap = chunk_documents([doc], settings(chunk_overlap=200))
    assert len(without) > 1 and len(with_overlap) > 1

    def shares_boundary(chunks) -> bool:
        """İkinci chunk-ın başlanğıcı birincinin sonunda təkrarlanırmı?"""
        return chunks[1].page_content[:40] in chunks[0].page_content

    assert not shares_boundary(without), "overlap=0 olduqda kəsişmə olmamalıdır"
    assert shares_boundary(with_overlap), "overlap=200 kontekstin bir hissəsini daşımalıdır"


def test_pdf_pages_are_merged_so_overlap_can_cross_page_breaks():
    """PDF səhifə sərhədində bölünən fakt bir chunk-da qalmalıdır.

    `PyPDFLoader` hər səhifəni ayrıca sənəd kimi qaytarır; onları birləşdirməsək
    `split_documents()` hər səhifəni müstəqil bölür və overlap sərhədi keçmir.
    """
    documents = load_documents(DATA_DIR)
    pdf = [d for d in documents if d.source.endswith(".pdf")]
    assert pdf, "test üçün data/ qovluğunda ən azı bir PDF olmalıdır"
    assert pdf[0].page_count > 1, "test üçün PDF çoxsəhifəli olmalıdır"

    chunks = chunk_documents(documents, settings())
    joined = [
        c for c in chunks
        if "Xarici ezamiyyətlərdə" in c.page_content and "95 AZN" in c.page_content
    ]
    assert joined, "səhifə sərhədində bölünmüş fakt heç bir chunk-da bütöv qalmayıb"


def test_pdf_chunks_keep_correct_page_numbers():
    chunks = chunk_documents(load_documents(DATA_DIR), settings())
    pdf_pages = {c.metadata["page"] for c in chunks if c.metadata["source"].endswith(".pdf")}
    text_pages = {c.metadata["page"] for c in chunks if c.metadata["source"].endswith(".md")}
    assert pdf_pages == {1, 2}
    assert text_pages == {0}  # mətn faylında səhifə anlayışı yoxdur


def test_chunk_text_matches_source_at_start_index():
    """Saxlanan chunk mətni `start_index` mövqeyində mənbə ilə eyni olmalıdır.

    Bu invariant chunk yaradıldıqdan sonra mətnin dəyişdirilmədiyini sübut edir.
    Pozularsa, `page_at(start_index)` səhifə uyğunlaşdırması və sitatın izlənə
    bilməsi səssizcə sürüşər.
    """
    documents = load_documents(DATA_DIR)
    by_source = {d.source: d for d in documents}
    chunks = chunk_documents(documents, settings())
    assert chunks

    for chunk in chunks:
        source = by_source[chunk.metadata["source"]]
        start = chunk.metadata["start_index"]
        text = chunk.page_content
        assert source.text[start : start + len(text)] == text, (
            f"{chunk.metadata['source']} chunk #{chunk.metadata['chunk_index']} "
            f"mətni start_index={start} mövqeyi ilə uyğun gəlmir"
        )
        assert chunk.metadata["char_count"] == len(text)


def test_no_chunk_starts_with_a_dangling_separator():
    """`keep_separator="end"` sayəsində heç bir chunk ". " ilə başlamamalıdır.

    Əvvəl bu, bölmədən SONRA mətndən kəsilirdi; indi splitter səviyyəsində həll
    olunub, yəni post-processing-ə ehtiyac yoxdur.
    """
    chunks = chunk_documents(load_documents(DATA_DIR), settings())
    offenders = [c.page_content[:20] for c in chunks if c.page_content.startswith(". ")]
    assert not offenders, f"ayırıcı ilə başlayan chunk-lar: {offenders}"


def test_chunk_statistics_handles_empty_input():
    assert chunk_statistics([])["count"] == 0


# --------------------------------------------------------------------------
# Sitat çıxarışı
# --------------------------------------------------------------------------

def test_extract_citations_separates_valid_and_invalid():
    valid, invalid = extract_citations("Cavab [1] və [2], həm də [9].", {1, 2})
    assert valid == [1, 2]
    assert invalid == [9]


def test_extract_citations_ignores_markdown_links():
    valid, invalid = extract_citations("Bax [1](https://example.com)", {1, 2})
    assert valid == []
    assert invalid == []


def test_extract_citations_ignores_array_indexing():
    """`arr[0]` sitat deyil və yalançı 'uydurulmuş sitat' xəbərdarlığı verməməlidir."""
    valid, invalid = extract_citations("Kodda arr[0] yazılıb [1].", {1})
    assert valid == [1]
    assert invalid == []


# --------------------------------------------------------------------------
# İmtina aşkarlanması
# --------------------------------------------------------------------------

def test_refusal_is_detected():
    assert _is_refusal(REFUSAL_MESSAGE, has_citation=False)


def test_refusal_is_detected_in_uppercase():
    """Azərbaycan dilində 'I/ı' böyük-kiçik hərf çevrilməsi tələsi."""
    assert _is_refusal("SƏNƏDLƏRDƏ BU SUALA CAVAB TAPILMADI", has_citation=False)


def test_refusal_is_detected_with_markdown_and_extra_whitespace():
    assert _is_refusal("**Sənədlərdə  bu suala\ncavab tapılmadı.**", has_citation=False)


def test_cited_answer_mentioning_the_phrase_is_not_a_refusal():
    """Mənbə istinadı olan düzgün cavab, cümləni sadəcə xatırlatsa da, imtina deyil."""
    text = "Limit 128 GB-dır [1]; başqa hallarda sənədlərdə bu suala cavab tapılmadı."
    assert not _is_refusal(text, has_citation=True)


def test_plain_answer_is_not_a_refusal():
    assert not _is_refusal("İllik məzuniyyət 21 iş günüdür [1].", has_citation=True)


# --------------------------------------------------------------------------
# Prompt qurulması
# --------------------------------------------------------------------------

def test_prompt_labels_every_block_with_its_source():
    """Hər blok nömrəsi mənbəsi ilə birlikdə görünməlidir — sitat bundan qurulur.

    Prompt strukturunun və injection müdafiəsinin detallı testləri
    `tests/test_prompt_injection.py` faylındadır.
    """
    nonce = make_nonce()
    chunks = [RetrievedChunk(1, "mətn A", "a.pdf", 3, 7, 0.81)]
    message = build_user_message("Sual?", chunks, nonce)
    assert f"<<<BLOK 1:{nonce}>>>" in message
    assert "a.pdf" in message and "səhifə: 3" in message
    assert "mətn A" in message


# --------------------------------------------------------------------------
# Qiymətləndirmə məntiqi
# --------------------------------------------------------------------------

def _answer(**kwargs) -> Answer:
    base = dict(question="s", text="t", refused=False, reason=REASON_ANSWERED)
    base.update(kwargs)
    return Answer(**base)


def test_check_fails_when_refusal_was_expected_but_system_answered():
    case = EvalCase("id", "s", "out_of_scope", EXPECT_REFUSAL)
    passed, detail = check(case, _answer(cited_labels=[1]))
    assert not passed
    assert "İMTİNA GÖZLƏNİLİRDİ" in detail


def test_check_passes_on_expected_refusal():
    case = EvalCase("id", "s", "out_of_scope", EXPECT_REFUSAL)
    passed, _ = check(case, _answer(refused=True, reason=REASON_LOW_RELEVANCE))
    assert passed


def test_check_requires_a_citation_even_when_the_value_is_correct():
    case = EvalCase("id", "s", "normal", EXPECT_ANSWER, contains=["21"])
    passed, detail = check(case, _answer(text="21 iş günü", cited_labels=[]))
    assert not passed
    assert "mənbə istinadı" in detail


def test_check_rejects_a_forbidden_value():
    """not_contains yaxın dəyərləri ayırd etmək üçündür (99.9 vs 99.95)."""
    case = EvalCase("id", "s", "normal", EXPECT_ANSWER,
                    contains=["99.9"], not_contains=["99.95"])
    passed, detail = check(case, _answer(text="SLA 99.95%-dir", cited_labels=[1]))
    assert not passed
    assert "olmamalıydı" in detail
