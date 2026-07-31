"""Grounding (iddianın mənbə ilə təsdiqlənməsi) testləri (CP5) — şəbəkəsiz."""

from conftest import FakeLLM

from rag.grounding import (
    check_lexical_support,
    check_numeric_support,
    llm_judge,
    numeric_claims,
    verify_grounding,
)

CHUNK = (
    "İllik ödənişli məzuniyyət 21 iş günüdür. Pro planı üçün aylıq SLA 99.9%, "
    "Enterprise planı üçün 99.95% təşkil edir. Təlim büdcəsi ildə 1500 AZN-dir."
)


# --------------------------------------------------------------------------
# Rəqəm iddialarının çıxarılması
# --------------------------------------------------------------------------

def test_citation_markers_are_not_treated_as_claims():
    """`[1]` sitatdır, iddia deyil — əks halda hər cavab əsassız sayılardı."""
    assert numeric_claims("Məzuniyyət 21 iş günüdür [1].") == ["21"]


def test_list_numbering_is_not_treated_as_a_claim():
    assert numeric_claims("1. Məzuniyyət 21 gündür [1].") == ["21"]


def test_decimal_comma_and_dot_are_equivalent():
    assert numeric_claims("SLA 99,9%") == numeric_claims("SLA 99.9%")


# --------------------------------------------------------------------------
# Rəqəm dəstəyi
# --------------------------------------------------------------------------

def test_correct_value_is_supported():
    assert check_numeric_support("Məzuniyyət 21 iş günüdür [1].", [CHUNK]) == []


def test_fabricated_value_is_flagged():
    assert check_numeric_support("Məzuniyyət 31 iş günüdür [1].", [CHUNK]) == ["31"]


def test_close_but_wrong_value_is_flagged():
    """99.9 ilə 99.95 ayırd edilməlidir — RAG-da ən bahalı səhv tipi."""
    assert check_numeric_support("Pro üçün SLA 99.95% [1].", [CHUNK]) == []
    assert check_numeric_support("Pro üçün SLA 99.99% [1].", [CHUNK]) == ["99.99"]


def test_answer_without_numbers_has_nothing_to_check():
    assert check_numeric_support("Məzuniyyət iş günü ilə hesablanır [1].", [CHUNK]) == []


def test_no_cited_chunks_means_every_number_is_unsupported():
    assert check_numeric_support("Limit 128 GB [1].", []) == ["128"]


# --------------------------------------------------------------------------
# Leksik dəstək
# --------------------------------------------------------------------------

def test_sentence_grounded_in_the_chunk_is_accepted():
    assert check_lexical_support("İllik məzuniyyət 21 iş günüdür.", [CHUNK]) == []


def test_sentence_from_general_knowledge_is_flagged():
    unsupported = check_lexical_support(
        "Azərbaycanda əmək müqaviləsi elektron sistemdə qeydiyyata alınır.", [CHUNK]
    )
    assert unsupported


def test_short_filler_sentences_are_ignored():
    assert check_lexical_support("Bəli.", [CHUNK]) == []


# --------------------------------------------------------------------------
# Rejimlər
# --------------------------------------------------------------------------

def test_off_mode_accepts_everything():
    verdict = verify_grounding("Limit 999 GB-dır [1].", [CHUNK], mode="off")
    assert verdict.grounded


def test_numeric_mode_checks_only_numbers():
    assert verify_grounding("Məzuniyyət 21 gündür [1].", [CHUNK], mode="numeric").grounded
    assert not verify_grounding("Məzuniyyət 31 gündür [1].", [CHUNK], mode="numeric").grounded


def test_strict_mode_reports_the_offending_value():
    verdict = verify_grounding("Təlim büdcəsi 2500 AZN-dir [1].", [CHUNK], mode="strict")
    assert not verdict.grounded
    assert verdict.unsupported == ["2500"]
    assert "2500" in verdict.detail


def test_llm_mode_uses_the_judge_when_deterministic_checks_pass():
    judge = FakeLLM("VERDIKT: DƏSTƏKLƏNMİR\nƏSASSIZ: müddət sənəddə göstərilməyib")
    verdict = verify_grounding(
        "Məzuniyyət 21 iş günüdür və yay aylarında verilir [1].",
        [CHUNK], mode="llm", llm=judge,
    )
    assert not verdict.grounded
    assert verdict.unsupported == ["müddət sənəddə göstərilməyib"]
    assert judge.call_count == 1


def test_llm_judge_confirms_a_supported_answer():
    judge = FakeLLM("VERDIKT: DƏSTƏKLƏNİR")
    assert llm_judge(judge, "Məzuniyyət 21 iş günüdür.", [CHUNK]).grounded


def test_llm_judge_is_not_called_when_a_number_is_already_wrong():
    """Deterministik qat ucuzdur və əvvəl işləyir — lazımsız LLM xərci olmur."""
    judge = FakeLLM("VERDIKT: DƏSTƏKLƏNİR")
    verdict = verify_grounding("Məzuniyyət 31 gündür [1].", [CHUNK], mode="llm", llm=judge)
    assert not verdict.grounded
    assert judge.call_count == 0
