"""Pipeline qatlarının uçdan-uca testləri (CP5 + CP6) — şəbəkəsiz.

Saxta model və saxta vektor bazası ilə bütün qərar yolları yoxlanılır:
hibrid qapı, sitat yoxlanışı, regenerasiya və imtina diaqnostikasının ayrılması.
"""

from conftest import FakeLLM, FakeStore, make_chunk, make_settings

from rag.pipeline import (
    REASON_ANSWERED,
    REASON_INVALID_CITATION,
    REASON_LOW_RELEVANCE,
    REASON_MODEL_REFUSED,
    REASON_NO_CITATION,
    REASON_UNGROUNDED,
    RagPipeline,
    format_answer,
)

FACT = "İllik ödənişli məzuniyyət 21 iş günüdür və növbə cədvəli yanvarda hazırlanır."


def build(chunks, *responses, **overrides):
    settings = make_settings(**overrides)
    llm = FakeLLM(*responses)
    return RagPipeline(settings, store=FakeStore(chunks), llm=llm), llm


# --------------------------------------------------------------------------
# 1-ci qat: hibrid qapı
# --------------------------------------------------------------------------

def test_high_similarity_chunk_passes_the_gate():
    pipeline, llm = build([make_chunk(text=FACT, score=0.61)], "Cavab: 21 iş günü [1].")
    answer = pipeline.ask("Məzuniyyət neçə gündür?")
    assert not answer.refused
    assert llm.call_count == 1


def test_low_similarity_without_lexical_support_is_refused_without_calling_the_model():
    pipeline, llm = build([make_chunk(text=FACT, score=0.20, lexical_score=0.05)], "istifadə edilmir")
    answer = pipeline.ask("Bakıda sabah hava necə olacaq?")
    assert answer.refused
    assert answer.reason == REASON_LOW_RELEVANCE
    assert llm.call_count == 0, "qapı LLM-i ümumiyyətlə çağırmamalıdır"


def test_borderline_similarity_is_rescued_by_strong_lexical_support():
    """Nadir terminli qısa sualda dense bal aşağı düşür — BM25 onu xilas edir (CP6)."""
    chunk = make_chunk(text=FACT, score=0.36, lexical_score=0.80)  # astana 0.42
    pipeline, llm = build([chunk], "Məzuniyyət 21 iş günüdür [1].")
    answer = pipeline.ask("məzuniyyət günləri")
    assert not answer.refused
    assert answer.rescued_labels == [1]
    assert llm.call_count == 1


def test_lexical_rescue_does_not_apply_below_the_soft_floor():
    """Leksik dəstək güclü olsa da, dense bal çox aşağıdırsa qapı bağlı qalır."""
    chunk = make_chunk(text=FACT, score=0.10, lexical_score=0.95)
    pipeline, _ = build([chunk], "istifadə edilmir")
    assert pipeline.ask("məzuniyyət").reason == REASON_LOW_RELEVANCE


def test_hybrid_can_be_disabled():
    chunk = make_chunk(text=FACT, score=0.36, lexical_score=0.90)
    pipeline, llm = build([chunk], "cavab [1]", hybrid_retrieval=False)
    assert pipeline.ask("məzuniyyət").reason == REASON_LOW_RELEVANCE
    assert llm.call_count == 0


def test_weak_chunks_are_dropped_from_the_context():
    """Astanadan aşağı chunk prompt-a düşməməlidir — ona sitat da verilə bilməz."""
    chunks = [
        make_chunk(label=1, text=FACT, score=0.61, chunk_id="a"),
        make_chunk(label=2, text="Əlaqəsiz mətn.", score=0.20, chunk_id="b"),
    ]
    pipeline, llm = build(chunks, "Məzuniyyət 21 iş günüdür [1].")
    answer = pipeline.ask("Məzuniyyət?")
    assert len(answer.chunks) == 1
    assert answer.retrieved_count == 2
    assert "Əlaqəsiz mətn" not in llm.last_user_message()


# --------------------------------------------------------------------------
# 2-ci və 3-cü qat: imtina və sitat
# --------------------------------------------------------------------------

def test_model_refusal_is_reported_as_refusal():
    pipeline, _ = build(
        [make_chunk(text=FACT, score=0.61)], "Sənədlərdə bu suala cavab tapılmadı."
    )
    assert pipeline.ask("GraphQL limiti?").reason == REASON_MODEL_REFUSED


def test_answer_without_any_citation_is_rejected():
    pipeline, _ = build([make_chunk(text=FACT, score=0.61)], "Məzuniyyət 21 iş günüdür.")
    answer = pipeline.ask("Məzuniyyət?")
    assert answer.refused
    assert answer.reason == REASON_NO_CITATION


def test_invalid_citation_triggers_one_regeneration_and_can_recover():
    """Mövcud olmayan [7] → düzəliş şansı → düzgün sitatla cavab qəbul edilir."""
    pipeline, llm = build(
        [make_chunk(text=FACT, score=0.61)],
        "Məzuniyyət 21 iş günüdür [7].",
        "Məzuniyyət 21 iş günüdür [1].",
    )
    answer = pipeline.ask("Məzuniyyət?")
    assert answer.reason == REASON_ANSWERED
    assert answer.regenerated
    assert answer.attempts == 2
    assert llm.call_count == 2


def test_repeated_invalid_citation_is_rejected():
    """Bir etibarlı sitat olsa belə, uydurulmuş sitat cavabı ETİBARSIZ edir (CP5)."""
    pipeline, llm = build(
        [make_chunk(text=FACT, score=0.61)],
        "Məzuniyyət 21 iş günüdür [1][9].",
        "Məzuniyyət 21 iş günüdür [1][9].",
    )
    answer = pipeline.ask("Məzuniyyət?")
    assert answer.refused
    assert answer.reason == REASON_INVALID_CITATION
    assert answer.invalid_citations == [9]
    assert llm.call_count == 2


# --------------------------------------------------------------------------
# 4-cü qat: grounding
# --------------------------------------------------------------------------

def test_correct_citation_with_a_fabricated_number_is_rejected():
    """Sitat mövcuddur, iddia isə blokla təsdiqlənmir — köhnə yoxlanış bunu buraxırdı."""
    pipeline, llm = build(
        [make_chunk(text=FACT, score=0.61)],
        "Məzuniyyət 31 iş günüdür [1].",
        "Məzuniyyət 31 iş günüdür [1].",
    )
    answer = pipeline.ask("Məzuniyyət?")
    assert answer.refused
    assert answer.reason == REASON_UNGROUNDED
    assert "31" in answer.unsupported_claims


def test_grounding_failure_can_be_fixed_by_regeneration():
    pipeline, llm = build(
        [make_chunk(text=FACT, score=0.61)],
        "Məzuniyyət 31 iş günüdür [1].",
        "Məzuniyyət 21 iş günüdür [1].",
    )
    answer = pipeline.ask("Məzuniyyət?")
    assert answer.reason == REASON_ANSWERED
    assert answer.attempts == 2


def test_grounding_can_be_switched_off():
    pipeline, _ = build(
        [make_chunk(text=FACT, score=0.61)],
        "Məzuniyyət 31 iş günüdür [1].",
        grounding_mode="off",
    )
    assert pipeline.ask("Məzuniyyət?").reason == REASON_ANSWERED


# --------------------------------------------------------------------------
# İmtina mətni ilə diaqnostikanın ayrılması (CP6)
# --------------------------------------------------------------------------

def test_refusal_text_does_not_leak_retrieval_diagnostics():
    chunk = make_chunk(text=FACT, source="sirket_qaydalari.pdf", page=2, score=0.20)
    pipeline, _ = build([chunk], "istifadə edilmir")
    answer = pipeline.ask("Hava necədir?")

    assert "sirket_qaydalari.pdf" not in answer.text
    assert "0.20" not in answer.text
    assert "oxşarlıq" not in answer.text
    # Diaqnostika itmir — ayrıca sahədə saxlanılır.
    assert answer.diagnostics and "sirket_qaydalari.pdf" in answer.diagnostics[0]


def test_format_answer_hides_diagnostics_by_default():
    chunk = make_chunk(text=FACT, source="sirket_qaydalari.pdf", score=0.20)
    pipeline, _ = build([chunk], "istifadə edilmir")
    answer = pipeline.ask("Hava necədir?")

    default_output = format_answer(answer)
    assert "sirket_qaydalari.pdf" not in default_output
    assert "DİAQNOSTİKA" not in default_output

    debug_output = format_answer(answer, show_diagnostics=True)
    assert "sirket_qaydalari.pdf" in debug_output
    assert "DİAQNOSTİKA" in debug_output


def test_empty_question_and_empty_index_are_handled():
    pipeline, llm = build([], "istifadə edilmir")
    assert pipeline.ask("   ").refused
    assert pipeline.ask("hər hansı sual").refused
    assert llm.call_count == 0
