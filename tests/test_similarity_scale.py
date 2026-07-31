"""Oxşarlıq şkalasının məlum vektorlarla validasiyası (CP3) — şəbəkəsiz.

`RELEVANCE_THRESHOLD` bütün anti-hallüsinasiya qapısının əsasıdır və o,
`oxşarlıq = 1 − distance` çevrilməsinin doğruluğuna söykənir. Bu testlər həmin
çevrilməni iddia kimi deyil, ölçmə kimi təsdiqləyir: kosinusu analitik bilinən
vektorlar Chroma-ya yazılır və qaytarılan məsafə yoxlanılır.

Chroma lokal işlədiyi üçün test API açarı və şəbəkə tələb etmir — embedding
funksiyası sabit vektorlar qaytaran stub-dır.
"""

import math

import pytest

from rag.store import distance_to_similarity, verify_similarity_scale


@pytest.fixture(scope="module")
def checks():
    return verify_similarity_scale()


def test_chroma_cosine_distance_is_one_minus_cosine(checks):
    """Hər məlum vektor üçün: distance == 1 − cos (fərq < 1e-6)."""
    for check in checks:
        assert math.isclose(check.distance, 1.0 - check.expected_cosine, abs_tol=1e-6), (
            f"{check.name}: gözlənilən distance {1.0 - check.expected_cosine:.6f}, "
            f"alınan {check.distance:.6f}"
        )


def test_converted_similarity_matches_the_analytic_cosine(checks):
    for check in checks:
        assert check.ok, (
            f"{check.name}: oxşarlıq {check.similarity:.6f}, "
            f"gözlənilən {check.expected_similarity:.6f}"
        )


def test_all_five_reference_vectors_are_measured(checks):
    assert {c.name for c in checks} == {
        "eyni istiqamət", "45 dərəcə", "60 dərəcə", "ortoqonal", "əks istiqamət",
    }


def test_orthogonal_vectors_land_exactly_on_zero(checks):
    ortogonal = next(c for c in checks if c.name == "ortoqonal")
    assert math.isclose(ortogonal.distance, 1.0, abs_tol=1e-6)
    assert math.isclose(ortogonal.similarity, 0.0, abs_tol=1e-6)


def test_negative_cosine_is_clamped_to_zero(checks):
    """Əks istiqamətli vektor: distance 2.0, oxşarlıq isə [0, 1] şkalasında 0."""
    opposite = next(c for c in checks if c.name == "əks istiqamət")
    assert math.isclose(opposite.distance, 2.0, abs_tol=1e-6)
    assert opposite.similarity == 0.0


def test_conversion_is_pure_and_monotonic():
    assert distance_to_similarity(0.0) == 1.0
    assert distance_to_similarity(0.5) == 0.5
    assert distance_to_similarity(1.0) == 0.0
    assert distance_to_similarity(2.0) == 0.0  # sıxılır
    # Məsafə artdıqca oxşarlıq azalır (monoton azalan).
    values = [distance_to_similarity(d / 10) for d in range(0, 11)]
    assert values == sorted(values, reverse=True)


def test_default_threshold_corresponds_to_a_known_distance():
    """Astana 0.42 → keçid nöqtəsi distance = 0.58. Şkala dəyişsə, bu test qırılır."""
    threshold = 0.42
    assert math.isclose(distance_to_similarity(0.58), threshold, abs_tol=1e-9)
    assert distance_to_similarity(0.5801) < threshold
    assert distance_to_similarity(0.5799) > threshold
