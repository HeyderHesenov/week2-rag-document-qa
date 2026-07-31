"""Komanda sətri interfeysi.

    python -m rag.cli ingest --path data/ --reset
    python -m rag.cli ask "İllik məzuniyyət neçə gündür?"
    python -m rag.cli eval                    # davranış + retrieval + A/B
    python -m rag.cli eval --injection        # adversarial (prompt injection)
    python -m rag.cli calibrate               # astananın ölçmə ilə seçilməsi
    python -m rag.cli verify-similarity       # oxşarlıq şkalasının yoxlanışı
    python -m rag.cli stats
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

from .config import PROJECT_ROOT, ConfigError, Settings
from .ingest import chunk_documents, chunk_statistics, load_documents
from .pipeline import RagPipeline, format_answer
from .store import VectorStore


def _relative(path: Path) -> str:
    """Yolu layihə kökünə nisbətən göstərir — çıxış qısa və daşınabilən olur."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _settings_from_args(args: argparse.Namespace) -> Settings:
    overrides = {}
    if getattr(args, "chunk_size", None) is not None:
        overrides["chunk_size"] = args.chunk_size
    if getattr(args, "overlap", None) is not None:
        overrides["chunk_overlap"] = args.overlap
    if getattr(args, "collection", None):
        overrides["collection_name"] = args.collection
    if getattr(args, "threshold", None) is not None:
        overrides["relevance_threshold"] = args.threshold
    return Settings.load(**overrides)


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    path = Path(args.path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    print(f"Sənədlər yüklənir: {_relative(path)}")
    documents = load_documents(path)

    print(
        f"Chunking (ölçü={settings.chunk_size}, "
        f"overlap={settings.chunk_overlap})..."
    )
    chunks = chunk_documents(documents, settings)
    stats = chunk_statistics(chunks)

    store = VectorStore(settings)
    if args.reset:
        print("Mövcud kolleksiya silinir...")
        store.reset()

    print(f"Embedding modeli: {settings.embedding_model}")
    added, skipped = store.add(chunks)

    sources = sorted({c.metadata["source"] for c in chunks})
    total_pages = sum(d.page_count for d in documents)
    print("\n" + "=" * 60)
    print("INGEST TAMAMLANDI")
    print("=" * 60)
    print(f"Fayl sayı               : {len(sources)}")
    for name in sources:
        count = sum(1 for c in chunks if c.metadata["source"] == name)
        print(f"  - {name} ({count} chunk)")
    print(f"Yüklənən səhifə         : {total_pages}")
    print(f"Yaranan chunk           : {stats['count']}")
    print(f"Chunk ölçüsü (min/orta/maks): "
          f"{stats['min']} / {stats['avg']} / {stats['max']} simvol")
    print(f"Bazaya yazılan (yeni)   : {added}")
    print(f"Atlanan (artıq mövcud)  : {skipped}")
    print(f"Kolleksiyada cəmi       : {store.count()}")
    print(f"Saxlama yeri            : {_relative(settings.persist_dir)}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    pipeline = RagPipeline(settings)
    answer = pipeline.ask(args.question, k=args.k)
    # Retrieval diaqnostikası (ballar, namizəd sənədlər) istifadəçi cavabının
    # bir hissəsi deyil — yalnız açıq şəkildə istənildikdə göstərilir.
    diagnostics = args.diagnostics or args.show_chunks or bool(os.getenv("RAG_DEBUG"))
    print(format_answer(answer, show_chunks=args.show_chunks, show_diagnostics=diagnostics))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    store = VectorStore(settings)
    print(f"Kolleksiya         : {settings.collection_name}")
    print(f"Chunk sayı         : {store.count()}")
    print(f"Saxlama yeri       : {_relative(settings.persist_dir)}")
    print(f"Embedding modeli   : {settings.embedding_model}")
    print(f"LLM modeli         : {settings.llm_model}")
    print(f"top_k / astana     : {settings.top_k} / {settings.relevance_threshold}")
    print(f"chunk / overlap    : {settings.chunk_size} / {settings.chunk_overlap}")
    print(f"hibrid retrieval   : {'bəli' if settings.hybrid_retrieval else 'xeyr'} "
          f"(yumşaq hədd: {settings.soft_floor:.2f}, leksik: {settings.lexical_threshold})")
    print(f"grounding rejimi   : {settings.grounding_mode}")
    print(f"embedding retry    : {settings.embed_max_retries} cəhd, "
          f"başlanğıc gözləmə {settings.embed_retry_base_delay} s")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import run_evaluation, run_injection_suite

    if args.injection:
        results = run_injection_suite(
            questions_path=Path(args.questions) if args.questions else None,
            write_log=not args.no_log,
        )
        return 0 if all(r.passed for r in results) else 1

    report = run_evaluation(
        questions_path=Path(args.questions) if args.questions else None,
        run_ab=not args.no_ab,
        write_log=not args.no_log,
        run_retrieval=not args.no_retrieval,
    )
    return 0 if report.all_passed else 1


def cmd_calibrate(args: argparse.Namespace) -> int:
    from .calibrate import run_calibration

    run_calibration(
        queries_path=Path(args.queries) if args.queries else None,
        minimum=args.min,
        maximum=args.max,
        step=args.step,
        k=args.k,
        write_log=not args.no_log,
    )
    return 0


def cmd_verify_similarity(args: argparse.Namespace) -> int:
    """Məsafə → oxşarlıq çevrilməsini məlum vektorlarla yoxlayır (CP3)."""
    from .store import verify_similarity_scale

    checks = verify_similarity_scale()
    print("Chroma cosine məsafəsi → kosinus oxşarlığı çevrilməsinin yoxlanışı")
    print("(oxşarlıq = 1 − məsafə; mənfi dəyər 0-a sıxılır)\n")
    print(f"{'VEKTOR':<18}{'gözlənilən cos':>16}{'məsafə':>10}"
          f"{'oxşarlıq':>11}{'fərq':>10}  NƏTİCƏ")
    print("-" * 78)
    for check in checks:
        print(
            f"{check.name:<18}{check.expected_cosine:>16.4f}{check.distance:>10.4f}"
            f"{check.similarity:>11.4f}{check.delta:>10.2e}  "
            f"{'OK' if check.ok else 'XƏTA'}"
        )
    failed = [c for c in checks if not c.ok]
    print("-" * 78)
    if failed:
        print(f"{len(failed)} yoxlama uğursuz — oxşarlıq şkalası gözləniləndən fərqlidir.")
        return 1
    print("Bütün yoxlamalar uğurlu: RELEVANCE_THRESHOLD kosinus oxşarlığı şkalasındadır.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag",
        description="Sənədlərinlə danış — mənbə istinadlı RAG sual-cavab sistemi.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Sənədləri chunk-layıb vektor bazasına yaz")
    p_ingest.add_argument("--path", default="data", help="Fayl və ya qovluq (default: data)")
    p_ingest.add_argument("--chunk-size", type=int, dest="chunk_size")
    p_ingest.add_argument("--overlap", type=int, dest="overlap")
    p_ingest.add_argument("--collection", help="Alternativ kolleksiya adı")
    p_ingest.add_argument("--reset", action="store_true", help="Əvvəlcə kolleksiyanı sil")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Sənədlərə sual ver")
    p_ask.add_argument("question", help="Sual mətni")
    p_ask.add_argument("--k", type=int, help="Çəkiləcək chunk sayı")
    p_ask.add_argument("--threshold", type=float, help="Relevantlıq astanası")
    p_ask.add_argument("--collection", help="Alternativ kolleksiya adı")
    p_ask.add_argument("--show-chunks", action="store_true", help="Çəkilən chunk-ları göstər")
    p_ask.add_argument(
        "--diagnostics", action="store_true",
        help="Retrieval diaqnostikasını göstər (ballar, namizədlər; RAG_DEBUG=1 ilə eyni)",
    )
    p_ask.set_defaults(func=cmd_ask)

    p_stats = sub.add_parser("stats", help="İndeks və konfiqurasiya haqqında məlumat")
    p_stats.add_argument("--collection")
    p_stats.set_defaults(func=cmd_stats)

    p_eval = sub.add_parser("eval", help="Test dəstini işlət (sərhəd + hallüsinasiya testləri)")
    p_eval.add_argument("--questions", help="questions.yaml yolu")
    p_eval.add_argument("--no-ab", action="store_true", help="overlap A/B müqayisəsini atla")
    p_eval.add_argument("--no-retrieval", action="store_true",
                        help="Recall/MRR ölçməsini atla")
    p_eval.add_argument("--no-log", action="store_true", help="logs/ altına hesabat yazma")
    p_eval.add_argument("--injection", action="store_true",
                        help="Adversarial (prompt injection) test dəstini işlət")
    p_eval.set_defaults(func=cmd_eval)

    p_cal = sub.add_parser("calibrate", help="Relevantlıq astanasını etiketli dəstlə kalibrlə")
    p_cal.add_argument("--queries", help="threshold_queries.yaml yolu")
    p_cal.add_argument("--min", type=float, default=0.20, help="Süpürmənin başlanğıcı")
    p_cal.add_argument("--max", type=float, default=0.70, help="Süpürmənin sonu")
    p_cal.add_argument("--step", type=float, default=0.02, help="Süpürmə addımı")
    p_cal.add_argument("--k", type=int, help="Hər sorğu üçün çəkilən chunk sayı")
    p_cal.add_argument("--no-log", action="store_true",
                       help="logs/threshold_calibration.md yazma")
    p_cal.set_defaults(func=cmd_calibrate)

    p_sim = sub.add_parser(
        "verify-similarity",
        help="Məsafə → oxşarlıq çevrilməsini məlum vektorlarla yoxla (açar tələb etmir)",
    )
    p_sim.set_defaults(func=cmd_verify_similarity)

    return parser


def _openai_error_message(exc: Exception) -> str | None:
    """OpenAI SDK xətalarını istifadəçi dilinə çevirir."""
    import openai

    if isinstance(exc, openai.AuthenticationError):
        return (
            "OpenAI açarı qəbul edilmədi (401).\n"
            ".env faylındakı OPENAI_API_KEY dəyərini yoxlayın — açar səhv, "
            "ləğv edilmiş və ya başqa hesaba aid ola bilər."
        )
    if isinstance(exc, openai.RateLimitError):
        return (
            "OpenAI limiti aşıldı və ya balans bitib (429).\n"
            "Bir qədər gözləyib təkrar cəhd edin, yaxud hesabın kvotasını yoxlayın."
        )
    if isinstance(exc, openai.APIConnectionError):
        return (
            "OpenAI-a qoşulmaq mümkün olmadı.\n"
            "İnternet bağlantınızı yoxlayın və təkrar cəhd edin."
        )
    if isinstance(exc, openai.APIError):
        return f"OpenAI API xətası: {exc}"
    return None


def main(argv: list[str] | None = None) -> int:
    from .retry import RemoteServiceError

    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"\nKonfiqurasiya xətası:\n{exc}\n", file=sys.stderr)
        return 2
    except RemoteServiceError as exc:
        # Mesaj artıq istifadəçi üçün yazılıb (cəhd sayı, son xəta, həll yolu).
        print(f"\n{exc}\n", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("\nDayandırıldı.", file=sys.stderr)
        return 130
    except Exception as exc:
        # CLI istifadəçisi 20 sətirlik traceback görməməlidir. Tam izi görmək
        # üçün RAG_DEBUG=1 ilə işlətmək kifayətdir.
        message = _openai_error_message(exc) or f"Gözlənilməz xəta: {type(exc).__name__}: {exc}"
        print(f"\n{message}\n", file=sys.stderr)
        if os.getenv("RAG_DEBUG"):
            traceback.print_exc()
        else:
            print("Tam texniki detal üçün: RAG_DEBUG=1 ilə təkrar işlədin.\n", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
