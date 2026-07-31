"""Embedding təkrar cəhd siyasətinin testləri (CP2) — şəbəkəsiz.

Real `openai` xəta obyektləri qurulur (httpx cavabı ilə), yəni təsnifat
saxta siniflərlə deyil, SDK-nın həqiqi tipləri ilə yoxlanılır.
"""

import httpx
import openai
import pytest

from rag.retry import (
    RemoteServiceError,
    backoff_delays,
    is_retryable,
    with_retries,
)

_REQUEST = httpx.Request("POST", "https://api.openai.com/v1/embeddings")


def _status_error(cls, status: int, headers: dict | None = None):
    response = httpx.Response(status, request=_REQUEST, headers=headers or {})
    return cls("test", response=response, body=None)


def _rate_limit(headers: dict | None = None) -> openai.RateLimitError:
    return _status_error(openai.RateLimitError, 429, headers)


# --------------------------------------------------------------------------
# Xətaların təsnifatı
# --------------------------------------------------------------------------

def test_transient_errors_are_retryable():
    assert is_retryable(_rate_limit())
    assert is_retryable(_status_error(openai.InternalServerError, 500))
    assert is_retryable(openai.APITimeoutError(request=_REQUEST))
    assert is_retryable(openai.APIConnectionError(request=_REQUEST))


def test_permanent_errors_are_not_retryable():
    """Səhv açarla 5 dəfə cəhd etmək mənasızdır — dərhal xəta verilməlidir."""
    assert not is_retryable(_status_error(openai.AuthenticationError, 401))
    assert not is_retryable(_status_error(openai.PermissionDeniedError, 403))
    assert not is_retryable(_status_error(openai.BadRequestError, 400))
    assert not is_retryable(ValueError("kod xətası"))


# --------------------------------------------------------------------------
# Backoff davranışı
# --------------------------------------------------------------------------

def test_backoff_is_exponential_and_capped():
    assert backoff_delays(attempts=5, base_delay=1.0) == [1.0, 2.0, 4.0, 8.0]
    assert backoff_delays(attempts=10, base_delay=1.0)[-1] == 30.0  # yuxarı hədd


def test_retries_transient_failures_then_succeeds():
    calls = {"n": 0}
    slept: list[float] = []

    def operation():
        calls["n"] += 1
        if calls["n"] < 3:
            raise _rate_limit()
        return "nəticə"

    result = with_retries(
        operation,
        attempts=5,
        base_delay=1.0,
        describe="embedding",
        sleep=slept.append,
        jitter=lambda delay: 0.0,
    )

    assert result == "nəticə"
    assert calls["n"] == 3
    assert slept == [1.0, 2.0]  # eksponensial


def test_permanent_error_is_raised_immediately_without_retry():
    calls = {"n": 0}
    slept: list[float] = []

    def operation():
        calls["n"] += 1
        raise _status_error(openai.AuthenticationError, 401)

    with pytest.raises(openai.AuthenticationError):
        with_retries(
            operation, attempts=5, base_delay=1.0, describe="embedding",
            sleep=slept.append, jitter=lambda delay: 0.0,
        )

    assert calls["n"] == 1
    assert slept == []


def test_exhausted_retries_raise_a_clear_message():
    slept: list[float] = []

    def operation():
        raise _rate_limit()

    with pytest.raises(RemoteServiceError) as info:
        with_retries(
            operation, attempts=3, base_delay=1.0, describe="embedding (batch 2/7)",
            sleep=slept.append, jitter=lambda delay: 0.0,
        )

    message = str(info.value)
    assert "embedding (batch 2/7)" in message
    assert "3 cəhddən sonra" in message
    assert "RateLimitError" in message
    assert "EMBED_MAX_RETRIES" in message  # istifadəçiyə konkret həll yolu
    assert slept == [1.0, 2.0]


def test_retry_after_header_is_respected():
    """Server "nə vaxt təkrar cəhd et" deyirsə, öz cədvəlimizi deyil, onu dinləyirik."""
    calls = {"n": 0}
    slept: list[float] = []

    def operation():
        calls["n"] += 1
        if calls["n"] == 1:
            raise _rate_limit(headers={"retry-after": "7"})
        return "ok"

    with_retries(
        operation, attempts=3, base_delay=1.0, describe="embedding",
        sleep=slept.append, jitter=lambda delay: 0.0,
    )
    assert slept == [7.0]


def test_retry_after_is_capped_so_the_cli_never_freezes():
    """Server `Retry-After: 600` göndərsə də, 10 dəqiqə gözlənilmir."""
    calls = {"n": 0}
    slept: list[float] = []

    def operation():
        calls["n"] += 1
        if calls["n"] == 1:
            raise _rate_limit(headers={"retry-after": "600"})
        return "ok"

    with_retries(
        operation, attempts=3, base_delay=1.0, describe="embedding",
        sleep=slept.append, jitter=lambda delay: 0.0,
    )
    assert slept == [30.0]  # _MAX_DELAY_SECONDS


def test_jitter_never_pushes_the_wait_above_the_cap():
    """Jitter tavandan SONRA əlavə edilsəydi, gözləmə 30 s-i aşardı."""
    slept: list[float] = []

    def operation():
        raise _rate_limit()

    with pytest.raises(RemoteServiceError):
        with_retries(
            operation, attempts=8, base_delay=1.0, describe="embedding",
            sleep=slept.append,
            jitter=lambda delay: delay * 0.25,  # maksimum mümkün jitter
        )

    assert slept[-1] == 30.0
    assert all(delay <= 30.0 for delay in slept)


def test_single_attempt_means_no_retry():
    calls = {"n": 0}

    def operation():
        calls["n"] += 1
        raise _rate_limit()

    with pytest.raises(RemoteServiceError):
        with_retries(operation, attempts=1, base_delay=1.0, describe="embedding",
                     sleep=lambda _: None)
    assert calls["n"] == 1
