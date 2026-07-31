"""BM25 leksik indeksinin testləri (CP6) — şəbəkəsiz.

Hibrid qapı bu balın davranışına güvənir, ona görə sıralama və 0-1 örtük
ölçüsü burada kilidlənir.
"""

from rag.lexical import BM25Index, tokenize

CORPUS = [
    "İzolyasiya olunmuş kənar keş qovşağı atlas-cache-edge yalnız Enterprise "
    "planında ayrılır.",
    "Həmin limit 128 GB-dır və bu həddi artırmaq üçün müqaviləyə əlavə imzalanır.",
    "İllik ödənişli məzuniyyət 21 iş günüdür və növbə cədvəli hazırlanır.",
    "Monitorinq qatı Prometheus və Grafana üzərində qurulub, metrikalar toplanır.",
]


# --------------------------------------------------------------------------
# Tokenizasiya
# --------------------------------------------------------------------------

def test_tokenizer_folds_azerbaijani_uppercase_i():
    """`İLLİK` və `illik` eyni tokenə düşməlidir (Python-un lower()-ı bunu pozur)."""
    assert tokenize("İLLİK MƏZUNİYYƏT") == tokenize("illik məzuniyyət")


def test_tokenizer_drops_stopwords_and_single_characters():
    tokens = tokenize("bu və bir a limit")
    assert tokens == ["limit"]


def test_tokenizer_keeps_technical_terms():
    assert "atlas" in tokenize("atlas-cache-edge qovşağı")
    assert "128" in tokenize("limit 128 GB")


# --------------------------------------------------------------------------
# Sıralama
# --------------------------------------------------------------------------

def test_search_ranks_the_document_containing_the_rare_term_first():
    index = BM25Index(CORPUS)
    hits = index.search("atlas-cache-edge qovşağı", k=3)
    assert hits and hits[0].position == 0


def test_search_returns_nothing_when_no_term_matches():
    index = BM25Index(CORPUS)
    assert index.search("kriptovalyuta məzənnəsi", k=3) == []


def test_rare_terms_outweigh_common_ones():
    """`128` yalnız bir sənəddədir — IDF onu yuxarı qaldırmalıdır."""
    index = BM25Index(CORPUS)
    hits = index.search("128 GB limit", k=4)
    assert hits[0].position == 1


# --------------------------------------------------------------------------
# Örtük (coverage) — qapının istifadə etdiyi 0-1 ölçüsü
# --------------------------------------------------------------------------

def test_coverage_is_one_when_every_query_term_is_present():
    index = BM25Index(CORPUS)
    hits = index.search("illik ödənişli məzuniyyət 21 iş günüdür", k=1)
    assert hits[0].position == 2
    assert hits[0].coverage == 1.0


def test_coverage_is_partial_when_only_some_terms_are_present():
    index = BM25Index(CORPUS)
    hits = index.search("atlas-cache-edge yaddaş limiti", k=1)
    assert 0.0 < hits[0].coverage < 1.0


def test_coverage_stays_within_unit_range():
    index = BM25Index(CORPUS)
    for hit in index.search("keş qovşağı limit metrikalar məzuniyyət", k=4):
        assert 0.0 <= hit.coverage <= 1.0


def test_empty_index_is_safe():
    assert BM25Index([]).search("hər hansı sual", k=3) == []
