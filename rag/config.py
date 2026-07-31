"""Konfiqurasiya: .env oxunması, parametrlərin validasiyası, model fabrikləri.

Bütün tənzimləmələr bir yerdə saxlanılır ki, CLI, eval harness və Streamlit
interfeysi eyni davranışı paylaşsın. Hər parametr `.env` faylından oxunur,
lakin `Settings.load(...)` çağırışında override edilə bilər — bu, eval-dəki
A/B (overlap=0 vs overlap=200) müqayisəsi üçün lazımdır.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# .env layihə kökündən oxunur; mövcud mühit dəyişənləri üstün tutulur.
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Sistemin "bilmirəm" cavabı. Prompt, pipeline və eval harness eyni sətri
# istifadə edir ki, imtina halı bir yerdən idarə olunsun.
REFUSAL_MESSAGE = "Sənədlərdə bu suala cavab tapılmadı."

# .env.example-dəki nümunə dəyər. İstifadəçi onu dəyişməyi unudarsa, OpenAI-dan
# anlaşılmaz autentifikasiya xətası almaq əvəzinə aydın mesaj görməlidir.
_PLACEHOLDER_KEY = "sk-buraya-oz-acarinizi-yazin"


class ConfigError(RuntimeError):
    """Konfiqurasiya səhvləri üçün istifadəçiyə oxunaqlı xəta."""


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} tam ədəd olmalıdır, alındı: {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} ədəd olmalıdır, alındı: {raw!r}") from exc


_TRUE_VALUES = {"1", "true", "yes", "on", "bəli", "beli"}
_FALSE_VALUES = {"0", "false", "no", "off", "xeyr"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ConfigError(f"{name} 1/0 (true/false) olmalıdır, alındı: {raw!r}")


# Cavabın mənbələrlə həqiqətən təsdiqlənməsi rejimləri (bax rag/grounding.py).
GROUNDING_MODES = ("off", "numeric", "strict", "llm")


@dataclass(frozen=True)
class Settings:
    """Pipeline-ın bütün tənzimləmələri."""

    # repr=False KRİTİKDİR: `print(settings)` və ya debugger dump-ı açarı
    # açıq mətnlə çap edərdi və o, commit edilən log faylına düşə bilərdi.
    openai_api_key: str = field(repr=False)
    llm_model: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    relevance_threshold: float
    persist_dir: Path
    collection_name: str

    # --- Embedding etibarlılığı (CP2) ---
    # Defolt dəyərlərlə əlavə olunub ki, mövcud çağırışlar (və testlər)
    # dəyişmədən işləsin.
    embed_batch_size: int = 64
    embed_max_retries: int = 5
    embed_retry_base_delay: float = 1.0
    embed_timeout: float = 60.0

    # --- Cavabın mənbə ilə təsdiqlənməsi (CP5) ---
    grounding_mode: str = "strict"

    # --- Hibrid retrieval və yumşaq qapı (CP6) ---
    hybrid_retrieval: bool = True
    # Dense bal astanadan bu qədər aşağı ola bilər, əgər leksik dəstək güclüdürsə.
    soft_floor_margin: float = 0.10
    lexical_threshold: float = 0.35

    @property
    def soft_floor(self) -> float:
        """Leksik dəstəklə "xilas edilə" bilən ən aşağı dense bal."""
        return max(0.0, self.relevance_threshold - self.soft_floor_margin)

    @classmethod
    def load(cls, **overrides) -> "Settings":
        persist_dir = Path(os.getenv("PERSIST_DIR", "storage/chroma"))
        if not persist_dir.is_absolute():
            persist_dir = PROJECT_ROOT / persist_dir

        settings = cls(
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            chunk_size=_env_int("CHUNK_SIZE", 800),
            chunk_overlap=_env_int("CHUNK_OVERLAP", 200),
            top_k=_env_int("TOP_K", 4),
            relevance_threshold=_env_float("RELEVANCE_THRESHOLD", 0.42),
            persist_dir=persist_dir,
            collection_name=os.getenv("COLLECTION_NAME", "documents"),
            embed_batch_size=_env_int("EMBED_BATCH_SIZE", 64),
            embed_max_retries=_env_int("EMBED_MAX_RETRIES", 5),
            embed_retry_base_delay=_env_float("EMBED_RETRY_BASE_DELAY", 1.0),
            embed_timeout=_env_float("EMBED_TIMEOUT", 60.0),
            grounding_mode=os.getenv("GROUNDING_MODE", "strict").strip().lower(),
            hybrid_retrieval=_env_bool("HYBRID_RETRIEVAL", True),
            soft_floor_margin=_env_float("SOFT_FLOOR_MARGIN", 0.10),
            lexical_threshold=_env_float("LEXICAL_THRESHOLD", 0.35),
        )
        if overrides:
            settings = replace(settings, **overrides)
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.chunk_size <= 0:
            raise ConfigError("CHUNK_SIZE müsbət olmalıdır.")
        if self.chunk_overlap < 0:
            raise ConfigError("CHUNK_OVERLAP mənfi ola bilməz.")
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) CHUNK_SIZE-dan "
                f"({self.chunk_size}) kiçik olmalıdır, əks halda splitter "
                "sonsuz təkrarlanan chunk-lar yaradır."
            )
        if self.top_k <= 0:
            raise ConfigError("TOP_K müsbət olmalıdır.")
        if not 3 <= len(self.collection_name) <= 512:
            raise ConfigError(
                f"COLLECTION_NAME 3-512 simvol olmalıdır, alındı: "
                f"{self.collection_name!r} ({len(self.collection_name)} simvol)."
            )
        if self.embed_batch_size <= 0:
            raise ConfigError("EMBED_BATCH_SIZE müsbət olmalıdır.")
        if self.embed_max_retries < 1:
            raise ConfigError(
                "EMBED_MAX_RETRIES ən azı 1 olmalıdır (1 = təkrar cəhd yoxdur)."
            )
        if self.embed_retry_base_delay <= 0:
            raise ConfigError("EMBED_RETRY_BASE_DELAY müsbət olmalıdır.")
        if self.embed_timeout <= 0:
            raise ConfigError("EMBED_TIMEOUT müsbət olmalıdır.")
        if self.grounding_mode not in GROUNDING_MODES:
            raise ConfigError(
                f"GROUNDING_MODE {', '.join(GROUNDING_MODES)} dəyərlərindən biri "
                f"olmalıdır, alındı: {self.grounding_mode!r}."
            )
        if not 0.0 <= self.relevance_threshold <= 1.0:
            raise ConfigError(
                "RELEVANCE_THRESHOLD kosinus oxşarlığı şkalasındadır və "
                f"0.0-1.0 aralığında olmalıdır, alındı: {self.relevance_threshold}."
            )
        if self.soft_floor_margin < 0:
            raise ConfigError("SOFT_FLOOR_MARGIN mənfi ola bilməz.")
        if not 0.0 <= self.lexical_threshold <= 1.0:
            raise ConfigError("LEXICAL_THRESHOLD 0.0-1.0 aralığında olmalıdır.")

    def require_api_key(self) -> str:
        """Açarı qaytarır; yoxdursa və ya nümunə dəyər qalıbsa aydın xəta verir."""
        setup_help = (
            "Həlli:\n"
            "  1) cp .env.example .env\n"
            "  2) .env faylını açıb OPENAI_API_KEY dəyərini yazın\n"
            "Açarı buradan ala bilərsiniz: https://platform.openai.com/api-keys"
        )
        if not self.openai_api_key:
            raise ConfigError(f"OPENAI_API_KEY tapılmadı.\n{setup_help}")
        if self.openai_api_key == _PLACEHOLDER_KEY:
            raise ConfigError(
                "OPENAI_API_KEY hələ də .env.example-dəki nümunə dəyərdir.\n"
                f"{setup_help}"
            )
        return self.openai_api_key


def build_embeddings(settings: Settings):
    """Chunk-ları vektora çevirən embedding modeli.

    `text-embedding-3-small` seçilib: 1536 ölçü, çoxdilli mətndə (o cümlədən
    Azərbaycan dilində) yaxşı nəticə verir və `3-large`-dan ~6 dəfə ucuzdur.

    **Etibarlılıq (CP2).** SDK-nın gizli təkrar cəhdləri qəsdən söndürülüb
    (`max_retries=0`): təkrar siyasəti `rag/retry.py`-də bir yerdə, görünən və
    test edilə bilən şəkildə saxlanılır (`VectorStore.add()` və `search()`
    hər çağırışı həmin qatla örtür). İki səviyyədə təkrar olsaydı, cəhd sayı
    çarpazlaşar və `EMBED_MAX_RETRIES` həqiqi həddi göstərməzdi.
    """
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.require_api_key(),
        # Bir HTTP sorğusunda göndərilən mətn sayı — API çağırışlarını azaldır.
        chunk_size=settings.embed_batch_size,
        timeout=settings.embed_timeout,
        max_retries=0,
    )


def build_llm(settings: Settings):
    """Cavabı generasiya edən model.

    temperature=0 — RAG-da yaradıcılıq deyil, sədaqət (faithfulness) lazımdır.
    """
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.require_api_key(),
        temperature=0,
        timeout=60,
        max_retries=2,
    )
