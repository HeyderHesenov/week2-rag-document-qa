"""Sənədlərin yüklənməsi və chunk-lara bölünməsi (CP1).

Chunking strategiyası — `RecursiveCharacterTextSplitter`:

    separators = ["\\n\\n", "\\n", ". ", " ", ""]

Splitter əvvəlcə paraqraf sərhədində kəsməyə çalışır, alınmasa sətir, sonra
cümlə, ən sonda söz sərhədinə enir. Beləliklə chunk-lar semantik olaraq bütöv
qalır — sadə fixed-size bölmədən fərqli olaraq cümlə ortasından kəsilmir.

**Splitter çıxışı dəyişdirilmir.** Ayırıcının yerləşdirilməsi splitter-in öz
konfiqurasiyası ilə (`keep_separator="end"`) həll olunur, chunk yarandıqdan
sonra mətnə toxunulmur. Bu, `start_index` metadata-sının saxlanan mətnə tam
uyğun qalmasını təmin edir — həmin indeks həm səhifə nömrəsinin hesablanması,
həm də sitatların izlənə bilməsi üçün istifadə olunur.

`chunk_overlap` (default 200 simvol = chunk ölçüsünün 25%-i) qonşu chunk-ların
kəsişməsini təmin edir. Bu, "cavab iki chunk arasında bölünüb" problemini həll
edir: sərhəddə itən kontekst növbəti chunk-ın əvvəlində təkrarlanır.
Müqayisə `python -m rag.cli eval` ilə ölçülür.

**PDF səhifə sərhədi.** `PyPDFLoader` hər səhifə üçün ayrıca sənəd obyekti
qaytarır, `split_documents()` isə hər sənədi MÜSTƏQİL bölür — yəni overlap
səhifə sərhədini keçmir. Faktın subyekti bir səhifənin sonunda, dəyəri növbəti
səhifənin əvvəlində qalarsa, overlap konfiqurasiya edilsə belə heç bir chunk
hər ikisini saxlamır. Buna görə burada bir faylın bütün səhifələri əvvəlcə
BİRLƏŞDİRİLİR, bölmə isə bütöv mətn üzərində aparılır. Səhifə nömrəsi itmir:
hər chunk-ın mətndəki başlanğıc mövqeyi səhifə diapazonlarına uyğunlaşdırılır
və sitatlarda düzgün səhifə göstərilir.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import ConfigError, Settings

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}

# Cümlə sərhədi ". " siyahıya əlavə olunub: Azərbaycan dilində mətn üçün
# standart ["\n\n", "\n", " ", ""] dəstindən daha yaxşı bölmə verir.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# Səhifələr birləşdirilərkən aralarına qoyulan ayırıcı.
#
# Qəsdən TƏK sətir keçidi seçilib. "\n\n" istifadə etsək, səhifə sərhədi
# splitter üçün ən yüksək prioritetli ayırıcıya çevrilər və bölmə demək olar
# həmişə məhz orada baş verər — yəni səhifə sərhədində bölünən faktın
# ehtimalını AZALTMAQ əvəzinə artırardıq. Tək "\n" ilə səhifə keçidi adi sətir
# keçidi kimi qiymətləndirilir və mətn təbii axını ilə bölünür.
_PAGE_JOINER = "\n"


@dataclass
class SourceDocument:
    """Bir fayl — bütün səhifələri birləşdirilmiş halda.

    `page_starts` hər səhifənin birləşdirilmiş mətndəki başlanğıc mövqeyidir;
    `page_numbers` isə həmin mövqeyə uyğun səhifə nömrəsi (mətn faylları üçün 0).
    """

    source: str
    text: str
    page_starts: list[int] = field(default_factory=list)
    page_numbers: list[int] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.page_starts)

    def page_at(self, char_index: int) -> int:
        """Mətndəki mövqeyə uyğun səhifə nömrəsi."""
        if not self.page_starts:
            return 0
        position = bisect_right(self.page_starts, char_index) - 1
        return self.page_numbers[max(position, 0)]


@dataclass
class IngestReport:
    """`ingest` əməliyyatının nəticəsi — CLI və eval bunu çap edir."""

    files: int
    pages: int
    chunks: int
    added: int
    skipped: int


def discover_files(path: Path) -> list[Path]:
    """Verilmiş fayl və ya qovluqdan dəstəklənən sənədləri toplayır."""
    if not path.exists():
        raise ConfigError(f"Yol tapılmadı: {path}")

    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ConfigError(
                f"Dəstəklənməyən format: {path.suffix}. "
                f"Dəstəklənənlər: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
            )
        return [path]

    files = sorted(
        p
        for p in path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        raise ConfigError(
            f"{path} qovluğunda dəstəklənən sənəd tapılmadı "
            f"({', '.join(sorted(SUPPORTED_SUFFIXES))})."
        )
    return files


def _load_pdf(file_path: Path) -> SourceDocument:
    from langchain_community.document_loaders import PyPDFLoader

    pages = PyPDFLoader(str(file_path)).load()

    parts: list[str] = []
    page_starts: list[int] = []
    page_numbers: list[int] = []
    offset = 0

    for position, page in enumerate(pages):
        text = page.page_content.strip()
        if not text:
            continue
        # PyPDFLoader səhifəni 0-dan sayır — insanlar üçün 1-dən başladırıq.
        raw = page.metadata.get("page")
        number = int(raw) + 1 if isinstance(raw, int) else position + 1

        if parts:
            offset += len(_PAGE_JOINER)
        page_starts.append(offset)
        page_numbers.append(number)
        parts.append(text)
        offset += len(text)

    return SourceDocument(
        source=file_path.name,
        text=_PAGE_JOINER.join(parts),
        page_starts=page_starts,
        page_numbers=page_numbers,
    )


def _load_text(file_path: Path) -> SourceDocument:
    from langchain_community.document_loaders import TextLoader

    loaded = TextLoader(str(file_path), encoding="utf-8").load()
    text = "\n\n".join(doc.page_content.strip() for doc in loaded if doc.page_content.strip())
    # Mətn fayllarında səhifə anlayışı yoxdur — sitatda "mətn faylı" yazılır.
    return SourceDocument(source=file_path.name, text=text, page_starts=[0], page_numbers=[0])


def load_documents(path: Path) -> list[SourceDocument]:
    """Hər faylı bütöv bir mətn kimi yükləyir (səhifələr birləşdirilmiş halda)."""
    documents = []
    for file_path in discover_files(path):
        loader = _load_pdf if file_path.suffix.lower() == ".pdf" else _load_text
        try:
            document = loader(file_path)
        except Exception as exc:  # zədəli PDF, yanlış kodlaşdırma və s.
            raise ConfigError(
                f"'{file_path.name}' oxuna bilmədi: {type(exc).__name__}: {exc}\n"
                "Fayl zədəlidirsə onu data/ qovluğundan çıxarın; mətn faylı "
                "UTF-8 kodlaşdırmasında olmalıdır."
            ) from exc
        if document.text.strip():
            documents.append(document)
    return documents


def build_splitter(settings: Settings) -> RecursiveCharacterTextSplitter:
    """Splitter — çıxışı olduğu kimi saxlanılacaq şəkildə konfiqurasiya olunur.

    `keep_separator="end"` KRİTİKDİR. Defolt dəyər (`True` = "start") ayırıcını
    NÖVBƏTİ parçanın əvvəlinə qoyur, yəni ". " ilə bölünən chunk-lar ". " ilə
    başlayır. Əvvəllər bu, chunk yaradıldıqdan SONRA mətndən kəsilirdi —
    nəticədə saxlanan mətn ilə splitter-in verdiyi `start_index` arasında
    2 simvol sürüşmə yaranırdı və `page_at(start_index)` səhifə uyğunlaşdırması
    sərhəddə səhv sala bilirdi.

    "end" ilə ayırıcı ƏVVƏLKİ parçanın sonunda qalır: heç bir chunk ". " ilə
    başlamır, deməli sonradan təmizləməyə ehtiyac yoxdur və
    `mətn[start_index : start_index + len(chunk)] == chunk` invarianti pozulmur
    (bax `tests/test_rag.py::test_chunk_text_matches_source_at_start_index`).
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=SEPARATORS,
        length_function=len,
        add_start_index=True,
        keep_separator="end",
    )


def _chunk_id(source: str, text: str) -> str:
    """Məzmuna əsaslanan deterministik ID.

    Yalnız fayl adı və mətn iştirak edir — səhifə nömrəsi qəsdən daxil
    edilməyib. Əks halda sənədin əvvəlinə bir səhifə əlavə etmək bütün
    sonrakı chunk-ların ID-sini dəyişər və mətn eyni qalsa da hamısı yenidən
    embed edilərdi.
    """
    digest = hashlib.sha1(f"{source}|{text}".encode("utf-8"))
    return digest.hexdigest()[:16]


def chunk_documents(
    documents: list[SourceDocument], settings: Settings
) -> list[Document]:
    """Sənədləri chunk-lara bölür və sitat üçün lazım olan metadata əlavə edir.

    Splitter-in qaytardığı mətn HEÇ CÜR dəyişdirilmir (nə `strip`, nə prefiks
    kəsimi). Səbəb: `start_index` məhz həmin mətnin sənəddəki mövqeyidir; mətni
    sonradan dəyişsək, saxlanan chunk ilə `start_index` uyuşmaz və səhifə
    uyğunlaşdırması sərhəddə yanıla bilər. Ayırıcının chunk əvvəlinə düşməsi
    problemi `build_splitter()`-dəki `keep_separator="end"` ilə mənbədə həll
    olunub — burada təmizləməyə ehtiyac qalmır.
    """
    splitter = build_splitter(settings)
    enriched: list[Document] = []

    for document in documents:
        chunks = splitter.create_documents([document.text])

        index = 0
        for chunk in chunks:
            text = chunk.page_content
            if not text.strip():
                continue

            start = int(chunk.metadata.get("start_index", 0) or 0)
            enriched.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": document.source,
                        "page": document.page_at(start),
                        "chunk_index": index,
                        "start_index": start,
                        "char_count": len(text),
                        "chunk_id": _chunk_id(document.source, text),
                    },
                )
            )
            index += 1

    return enriched


def chunk_statistics(chunks: list[Document]) -> dict[str, float | int]:
    """Chunking keyfiyyətini göstərən sadə metrikalar (README/log üçün)."""
    if not chunks:
        return {"count": 0, "min": 0, "max": 0, "avg": 0}

    sizes = [len(c.page_content) for c in chunks]
    return {
        "count": len(sizes),
        "min": min(sizes),
        "max": max(sizes),
        "avg": round(sum(sizes) / len(sizes), 1),
    }
