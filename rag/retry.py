"""OpenAI çağırışları üçün açıq, məhdud (bounded) təkrar cəhd siyasəti (CP2).

Embedding generasiyası şəbəkə üzərindən gedən əməliyyatdır: 429 (rate limit),
timeout, qırılan bağlantı və 5xx müvəqqəti xətalar normal haldır. Bu xətalar
idarə olunmasa, min chunk-lıq ingest ortada dayanır və istifadəçi anlaşılmaz
traceback görür.

**Niyə SDK-nın öz `max_retries`-i kifayət deyil?**
`openai` SDK-sı daxilində gizli təkrar cəhdlər edir, amma siyasət nə görünür,
nə konfiqurasiya olunur, nə də test edilə bilir — neçə cəhd edildiyi, nə qədər
gözlənildiyi və nəyə görə imtina edildiyi log-da qalmır. Ona görə burada SDK
səviyyəsindəki gizli təkrar SÖNDÜRÜLÜR (`max_retries=0`) və bütün təkrar
məntiqi bu modulda bir yerə toplanır:

    - hansı xətanın müvəqqəti sayıldığı açıq siyahıdır (`is_retryable`);
    - gözləmə müddəti eksponensialdır: base · 2^n (+ jitter), yuxarı həddlə;
    - server `Retry-After` başlığı göndəribsə, ona hörmət edilir;
    - bərpa oluna bilməyən xətalar (401, 400, 403) DƏRHAL qaldırılır — səhv
      açarla 5 dəfə cəhd etmək mənasızdır;
    - cəhdlər bitəndə istifadəçi nə baş verdiyini və nə edəcəyini oxuyur.

`sleep` və `jitter` inyeksiya oluna bilir ki, testlər real gözləmə etmədən
backoff cədvəlini yoxlaya bilsin (`tests/test_retry.py`).
"""

from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")

# Backoff üçün yuxarı hədd — 2^n sonsuz böyüməsin.
_MAX_DELAY_SECONDS = 30.0


class RemoteServiceError(RuntimeError):
    """OpenAI əməliyyatı bütün təkrar cəhdlərdən sonra da alınmadı."""


def is_retryable(exc: BaseException) -> bool:
    """Xəta müvəqqəti (təkrar cəhd etməyə dəyər) sayılırmı?

    Müvəqqəti: rate limit (429), timeout, bağlantı xətası, server tərəfi 5xx.
    Müvəqqəti DEYİL: autentifikasiya (401), icazə (403), yanlış sorğu (400),
    tapılmadı (404) — bunlar təkrar cəhdlə düzəlmir.
    """
    import openai

    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError,
                        openai.BadRequestError, openai.NotFoundError)):
        return False
    if isinstance(exc, (openai.RateLimitError, openai.APITimeoutError,
                        openai.APIConnectionError, openai.InternalServerError)):
        return True
    # Digər status xətaları: yalnız 5xx müvəqqəti sayılır.
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code >= 500
    return False


def _retry_after_seconds(exc: BaseException) -> float | None:
    """Server `Retry-After` başlığı göndəribsə, onu saniyə kimi qaytarır.

    Dəyər `_MAX_DELAY_SECONDS` ilə məhdudlaşdırılır: server `Retry-After: 600`
    göndərsə, CLI 10 dəqiqə donub qalmamalıdır. Tavana çatdıqda daha tez təkrar
    cəhd edilir — pis halda yenə 429 alınır və növbəti cəhdə keçilir, yəni
    davranış təhlükəsizdir, sadəcə cəhdlər daha sıxdır.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        return min(_MAX_DELAY_SECONDS, max(0.0, float(raw)))
    except (TypeError, ValueError):
        return None


def _default_jitter(delay: float) -> float:
    """Eyni anda uğursuz olan çoxlu sorğunun eyni anda təkrarlanmasının qarşısını alır."""
    return random.uniform(0.0, delay * 0.25)


def backoff_delays(attempts: int, base_delay: float) -> list[float]:
    """Jitter-siz gözləmə cədvəli — sənəd və testlər üçün (base · 2^n)."""
    return [min(base_delay * (2**n), _MAX_DELAY_SECONDS) for n in range(max(0, attempts - 1))]


def with_retries(
    operation: Callable[[], T],
    *,
    attempts: int,
    base_delay: float,
    describe: str,
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[float], float] = _default_jitter,
    retryable: Callable[[BaseException], bool] = is_retryable,
    on_retry: Callable[[int, float, BaseException], None] | None = None,
) -> T:
    """`operation`-u uğur qazanana qədər (maksimum `attempts` dəfə) çağırır.

    Args:
        attempts: ümumi cəhd sayı (1 = təkrar yoxdur).
        base_delay: birinci gözləmə; sonrakılar iki dəfə artır.
        describe: xəta mesajında görünən əməliyyat adı, məs. "embedding (batch 3/7)".

    Raises:
        RemoteServiceError: bütün cəhdlər müvəqqəti xəta ilə bitdikdə.
        Orijinal xəta: bərpa oluna bilməyən xəta baş verdikdə (dərhal, təkrarsız).
    """
    if attempts < 1:
        raise ValueError("attempts ən azı 1 olmalıdır")

    schedule = backoff_delays(attempts, base_delay)
    last_exc: BaseException | None = None
    waited = 0.0

    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except BaseException as exc:  # noqa: BLE001 — təsnifat aşağıda edilir
            if not retryable(exc):
                raise
            last_exc = exc
            if attempt == attempts:
                break
            delay = _retry_after_seconds(exc)
            if delay is None:
                planned = schedule[attempt - 1]
                # Jitter tavandan SONRA əlavə edilsəydi, faktiki gözləmə
                # `_MAX_DELAY_SECONDS`-i aşardı — ona görə cəm yenidən sıxılır.
                delay = min(_MAX_DELAY_SECONDS, planned + jitter(planned))
            waited += delay
            if on_retry is not None:
                on_retry(attempt, delay, exc)
            sleep(delay)

    raise RemoteServiceError(
        f"{describe} {attempts} cəhddən sonra da alınmadı "
        f"(cəmi ~{waited:.1f} saniyə gözlənildi).\n"
        f"Son xəta: {type(last_exc).__name__}: {last_exc}\n"
        "Mümkün səbəblər: OpenAI limiti/kvotası, şəbəkə problemi və ya "
        "servis kəsintisi.\n"
        "Həlli: bir qədər sonra təkrar cəhd edin, hesabın kvotasını yoxlayın "
        "və ya .env-də EMBED_MAX_RETRIES / EMBED_RETRY_BASE_DELAY dəyərlərini "
        "artırın. Yarımçıq qalmış ingest təhlükəsizdir: təkrar işlədildikdə "
        "artıq yazılmış chunk-lar atlanır."
    ) from last_exc
