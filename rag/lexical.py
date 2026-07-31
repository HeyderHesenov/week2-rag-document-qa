"""Leksik (açar-söz) axtarış — BM25, əlavə asılılıq olmadan (CP6).

**Niyə lazımdır?** Yalnız dense (embedding) oxşarlığına baxan qapı iki tipik
halda yanılır:

  1. Nadir, xüsusi termin (`atlas-cache-edge`, `S1`, `LRU`) qısa sualda
     embedding üçün zəif siqnaldır — kosinus bal aşağı düşür və sual sənəddə
     cavabı OLDUĞU halda astanadan keçmir (yalançı-mənfi).
  2. Əksinə, mövzuya yaxın, amma cavabı olmayan sual yüksək dense bal ala bilir.

BM25 tam əks güclü/zəif tərəflərə malikdir: dəqiq söz uyğunluğunu ölçür, məna
yaxınlığını görmür. İkisini birləşdirmək (hibrid retrieval) hər iki xətanı
azaldır. Sıralama Reciprocal Rank Fusion ilə birləşdirilir (`store.py`), qapı
üçün isə burada 0-1 aralığında **izah edilə bilən** leksik dəstək ölçüsü
hesablanır: sualın IDF çəkisinin neçə faizi həmin chunk-da var.

Xarici kitabxana (rank_bm25 və s.) qəsdən əlavə edilməyib — cəmi ~60 sətir
məntiqdir, davranışı testlə kilidlənib (`tests/test_lexical.py`).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

# Azərbaycan dilində "İ/I/ı" böyük-kiçik hərf çevrilməsi Python-un standart
# lower()-ı ilə pozulur. Cədvəl burada saxlanılır və `pipeline.py`,
# `grounding.py` də onu import edir ki, bütün müqayisələr eyni qaydada olsun.
AZ_FOLD = str.maketrans({"İ": "i", "I": "i", "ı": "i"})

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)

# Çox tez-tez rast gəlinən və ayırd edici gücü olmayan sözlər. Siyahı qəsdən
# qısadır: aqressiv təmizləmə "SLA nədir" kimi qısa sualları boşaldar.
STOPWORDS = frozenset(
    """
    və ki bu bir üçün ilə də da nə necə neçə hansı olan olur olaraq
    var yox edir edilir kimi ən daha çox az ancaq amma ya yaxud
    the and for with are is of to in on a an what how which
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Mətni müqayisə üçün normallaşdırılmış tokenlərə bölür."""
    folded = text.translate(AZ_FOLD).lower()
    return [
        token
        for token in _TOKEN_PATTERN.findall(folded)
        if len(token) > 1 and token not in STOPWORDS
    ]


@dataclass
class LexicalHit:
    """Bir sənəd üçün leksik axtarış nəticəsi."""

    position: int  # indeksdəki sıra nömrəsi
    bm25: float  # xam BM25 balı — sıralama üçün
    coverage: float  # 0-1: sualın IDF çəkisinin neçə hissəsi bu sənəddədir


class BM25Index:
    """Sadə, deterministik BM25 (Okapi) indeksi.

    `k1=1.5`, `b=0.75` — ədəbiyyatda standart dəyərlər.
    """

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(t) for t in texts]
        self.lengths = [len(t) for t in self.tokens]
        self.frequencies = [Counter(t) for t in self.tokens]
        self.doc_count = len(texts)
        self.avg_length = (sum(self.lengths) / self.doc_count) if self.doc_count else 0.0

        document_frequency: Counter[str] = Counter()
        for tokens in self.tokens:
            document_frequency.update(set(tokens))
        self.document_frequency = document_frequency

    def idf(self, term: str) -> float:
        """Ters sənəd tezliyi (BM25+ variantı — həmişə müsbət)."""
        df = self.document_frequency.get(term, 0)
        return math.log(1 + (self.doc_count - df + 0.5) / (df + 0.5))

    def _bm25(self, query_tokens: list[str], position: int) -> float:
        frequencies = self.frequencies[position]
        length = self.lengths[position]
        norm = self.k1 * (1 - self.b + self.b * length / (self.avg_length or 1))
        total = 0.0
        for term in query_tokens:
            tf = frequencies.get(term, 0)
            if tf:
                total += self.idf(term) * (tf * (self.k1 + 1)) / (tf + norm)
        return total

    def _coverage(self, query_tokens: list[str], position: int) -> float:
        """Sualın IDF çəkisinin neçə hissəsi bu sənəddə var (0-1).

        Xam BM25 balı yuxarıdan məhdud olmadığı üçün astana ilə müqayisəyə
        yaramır. Bu ölçü isə izah edilə bilir: "sualın nadir sözlərinin
        70%-i həmin chunk-dadır" — deməli leksik dəstək güclüdür.
        """
        unique = set(query_tokens)
        if not unique:
            return 0.0
        weights = {term: self.idf(term) for term in unique}
        total = sum(weights.values())
        if total <= 0:
            return 0.0
        present = sum(w for term, w in weights.items() if self.frequencies[position].get(term))
        return present / total

    def search(self, query: str, k: int) -> list[LexicalHit]:
        """Ən uyğun `k` sənədi BM25 sırası ilə qaytarır."""
        query_tokens = tokenize(query)
        if not query_tokens or not self.doc_count:
            return []

        hits = [
            LexicalHit(
                position=position,
                bm25=self._bm25(query_tokens, position),
                coverage=self._coverage(query_tokens, position),
            )
            for position in range(self.doc_count)
        ]
        hits = [hit for hit in hits if hit.bm25 > 0]
        hits.sort(key=lambda hit: (-hit.bm25, hit.position))
        return hits[:k]
