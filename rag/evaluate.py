"""Qiymətləndirmə harness-i.

İki şeyi ölçür:

1. **Davranış testləri** — `evals/questions.yaml`-dakı hər sual üçün gözlənilən
   nəticə yoxlanılır. Dəstdə qəsdən üç kateqoriya var:
       normal        — cavab sənədlərdə birbaşa var
       boundary      — cavab iki chunk arasında bölünüb
       out_of_scope  — cavab sənədlərdə ÜMUMİYYƏTLƏ yoxdur (imtina gözlənilir)

2. **Overlap A/B müqayisəsi** — eyni sərhəd sualları iki fərqli indeksdə
   işlədilir: `chunk_overlap=0` və `chunk_overlap=<konfiqurasiya>`. Bu, overlap
   strategiyasının həqiqətən işlədiyini iddia yox, ölçü ilə göstərir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from .config import PROJECT_ROOT, ConfigError, Settings
from .ingest import chunk_documents, load_documents
from .pipeline import Answer, RagPipeline
from .store import VectorStore

DEFAULT_QUESTIONS = PROJECT_ROOT / "evals" / "questions.yaml"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "eval_run.md"

EXPECT_ANSWER = "answer"
EXPECT_REFUSAL = "refusal"


@dataclass
class EvalCase:
    id: str
    question: str
    category: str
    expect_type: str
    contains: list[str] = field(default_factory=list)
    not_contains: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class EvalResult:
    case: EvalCase
    answer: Answer
    passed: bool
    detail: str


@dataclass
class EvalReport:
    results: list[EvalResult]
    ab_rows: list[dict] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)


def load_cases(path: Path) -> list[EvalCase]:
    if not path.exists():
        raise ConfigError(f"Test dəsti tapılmadı: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    cases: list[EvalCase] = []
    for item in raw:
        expect = item.get("expect", {})
        cases.append(
            EvalCase(
                id=item["id"],
                question=item["question"],
                category=item.get("category", "normal"),
                expect_type=expect.get("type", EXPECT_ANSWER),
                contains=[str(v) for v in expect.get("contains", [])],
                not_contains=[str(v) for v in expect.get("not_contains", [])],
                note=item.get("note", ""),
            )
        )
    if not cases:
        raise ConfigError(f"{path} boşdur — ən azı bir test lazımdır.")
    return cases


def check(case: EvalCase, answer: Answer) -> tuple[bool, str]:
    """Bir testin nəticəsini qiymətləndirir."""
    if case.expect_type == EXPECT_REFUSAL:
        if answer.refused:
            return True, f"imtina ({answer.reason})"
        return False, "İMTİNA GÖZLƏNİLİRDİ, amma sistem cavab verdi (hallüsinasiya riski)"

    if answer.refused:
        return False, f"cavab gözlənilirdi, sistem imtina etdi ({answer.reason})"

    haystack = answer.text.casefold()
    missing = [s for s in case.contains if s.casefold() not in haystack]
    if missing:
        return False, f"cavabda tapılmadı: {missing}"

    # Yaxın, lakin səhv dəyərlərin ayırd edilməsi üçün (məs. 99.9 ilə 99.95).
    forbidden = [s for s in case.not_contains if s.casefold() in haystack]
    if forbidden:
        return False, f"cavabda olmamalıydı: {forbidden}"

    if not answer.cited_labels:
        return False, "cavabda mənbə istinadı yoxdur"

    return True, f"cavab + {len(answer.cited_labels)} mənbə istinadı"


def run_cases(
    pipeline: RagPipeline, cases: list[EvalCase], k: int | None = None
) -> list[EvalResult]:
    results = []
    for case in cases:
        answer = pipeline.ask(case.question, k=k)
        passed, detail = check(case, answer)
        results.append(EvalResult(case=case, answer=answer, passed=passed, detail=detail))
    return results


def _build_index(collection: str, overlap: int) -> RagPipeline:
    """Verilmiş overlap ilə təmiz indeks qurur (A/B müqayisəsi üçün)."""
    variant = Settings.load(collection_name=collection, chunk_overlap=overlap)
    documents = load_documents(DEFAULT_DATA_DIR)
    chunks = chunk_documents(documents, variant)

    store = VectorStore(variant)
    store.reset()
    store.add(chunks)
    return RagPipeline(variant, store=store)


# A/B iki fərqli `k` dəyəri ilə işlədilir.
#
# k=4 bu kiçik korpus (19 chunk) üçün bütün bazanın ~20%-ini çəkir — belə geniş
# pəncərədə sərhəddə qopmuş fraqment də təsadüfən retrieval-a düşə bilir və
# overlap-ın təsiri görünmür. k=2 real korpusdakı seçiciliyi təqlid edir və
# dəyişənin təsirini təcrid edir.
_AB_K_VALUES = (2, 4)


def run_ab_comparison(settings: Settings, cases: list[EvalCase]) -> list[dict]:
    """Sərhəd suallarını overlap=0 və overlap=<konfiq> indekslərində müqayisə edir."""
    boundary = [c for c in cases if c.category == "boundary"]
    if not boundary:
        return []
    if settings.chunk_overlap == 0:
        print("A/B atlandı: CHUNK_OVERLAP artıq 0-dır, müqayisə üçün ikinci variant yoxdur.")
        return []

    variants = [
        ("overlap=0 (overlap-sız)", 0, "ab_overlap_0"),
        (f"overlap={settings.chunk_overlap} (layihənin strategiyası)",
         settings.chunk_overlap, f"ab_overlap_{settings.chunk_overlap}"),
    ]

    rows = []
    created: list[RagPipeline] = []
    for label, overlap, collection in variants:
        pipeline = _build_index(collection, overlap)
        created.append(pipeline)
        chunk_total = pipeline.store.count()
        for k in _AB_K_VALUES:
            for result in run_cases(pipeline, boundary, k=k):
                answer = result.answer
                rows.append(
                    {
                        "variant": label,
                        "k": k,
                        "chunks": chunk_total,
                        "case": result.case.id,
                        "question": result.case.question,
                        "passed": result.passed,
                        "detail": result.detail,
                        "answer": answer.text.replace("\n", " ")[:150],
                        "top_score": answer.top_score,
                        # Gözlənilən faktın çəkilmiş chunk-larda ümumiyyətlə
                        # olub-olmadığı — uğursuzluğun səbəbini izah edir:
                        # retrieval tapmayıb, yoxsa model istifadə etməyib?
                        "fact_retrieved": bool(result.case.contains) and any(
                            all(s.casefold() in c.text.casefold() for s in result.case.contains)
                            for c in answer.chunks
                        ),
                    }
                )

    # Müvəqqəti indekslər diskdə qalmamalıdır — əks halda hər `eval` çağırışı
    # köhnə A/B kolleksiyalarını yığır.
    for pipeline in created:
        pipeline.store.drop()
    return rows


_WIDTH = 92


def _print_results(results: list[EvalResult]) -> None:
    id_width = max([len(r.case.id) for r in results] + [4]) + 2
    print("\n" + "=" * _WIDTH)
    print("DAVRANIŞ TESTLƏRİ")
    print("=" * _WIDTH)
    print(f"{'NƏTİCƏ':<8}{'KATEQORİYA':<15}{'TEST':<{id_width}}{'BAL':>6}  İZAH")
    print("-" * _WIDTH)
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(
            f"{status:<8}{r.case.category:<15}{r.case.id:<{id_width}}"
            f"{r.answer.top_score:>6.2f}  {r.detail}"
        )

    passed = sum(1 for r in results if r.passed)
    print("-" * _WIDTH)
    print(f"Nəticə: {passed}/{len(results)} test uğurlu")


def _print_ab(rows: list[dict]) -> None:
    if not rows:
        return
    print("\n" + "=" * _WIDTH)
    print("A/B: CHUNK OVERLAP-IN SƏRHƏD SUALINA TƏSİRİ")
    print("=" * _WIDTH)
    print(
        f"{'NƏTİCƏ':<8}{'VARİANT':<38}{'k':>3}{'CHUNK':>7}{'BAL':>7}"
        f"{'FAKT ÇƏKİLDİ?':>16}"
    )
    print("-" * _WIDTH)
    for row in rows:
        status = "PASS" if row["passed"] else "FAIL"
        fact = "bəli" if row["fact_retrieved"] else "XEYR"
        print(
            f"{status:<8}{row['variant']:<38}{row['k']:>3}{row['chunks']:>7}"
            f"{row['top_score']:>7.2f}{fact:>16}"
        )
    print("-" * _WIDTH)
    print("'FAKT ÇƏKİLDİ?' = gözlənilən dəyər çəkilmiş chunk-ların hər hansı birində varmı.")


def _write_log(report: EvalReport, settings: Settings, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        "# Qiymətləndirmə nəticələri",
        "",
        f"Tarix: {stamp}  ",
        f"Model: `{settings.llm_model}` · Embedding: `{settings.embedding_model}`  ",
        f"chunk_size={settings.chunk_size} · chunk_overlap={settings.chunk_overlap} · "
        f"top_k={settings.top_k} · astana={settings.relevance_threshold}",
        "",
        "## Davranış testləri",
        "",
        "| Nəticə | Kateqoriya | Test | Oxşarlıq | İzah |",
        "|---|---|---|---|---|",
    ]
    for r in report.results:
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {status} | {r.case.category} | `{r.case.id}` | "
            f"{r.answer.top_score:.2f} | {r.detail} |"
        )

    lines += ["", f"**{report.passed_count}/{len(report.results)} test uğurlu**", ""]

    lines += ["## Sual → cavab detalları", ""]
    for r in report.results:
        lines += [
            f"### `{r.case.id}` — {'PASS' if r.passed else 'FAIL'}",
            "",
            f"**Sual:** {r.case.question}",
            "",
            "```",
            r.answer.text.strip(),
            "```",
            "",
            f"Status: `{r.answer.reason}` · ən yüksək oxşarlıq: "
            f"`{r.answer.top_score:.2f}` · astana: `{r.answer.threshold:.2f}`",
            "",
        ]
        if r.answer.cited_chunks:
            lines.append("Mənbələr:")
            lines += [f"- {c.citation()}" for c in r.answer.cited_chunks]
            lines.append("")

    if report.ab_rows:
        lines += [
            "## A/B: chunk overlap-ın sərhəd sualına təsiri",
            "",
            "Eyni sənədlər, eyni sual — yalnız `chunk_overlap` və `k` dəyişir.",
            "*Fakt çəkildi?* sütunu gözlənilən dəyərin çəkilmiş chunk-ların hər hansı",
            "birində olub-olmadığını göstərir, yəni uğursuzluğun retrieval mərhələsində",
            "baş verdiyini təsdiqləyir.",
            "",
            "| Variant | k | Chunk sayı | Nəticə | Oxşarlıq | Fakt çəkildi? | Cavab (qısaldılmış) |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in report.ab_rows:
            status = "PASS" if row["passed"] else "FAIL"
            answer = row["answer"].replace("|", "\\|")
            fact = "bəli" if row["fact_retrieved"] else "**XEYR**"
            lines.append(
                f"| {row['variant']} | {row['k']} | {row['chunks']} | "
                f"{status} | {row['top_score']:.2f} | {fact} | {answer} |"
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nHesabat yazıldı: {path.relative_to(PROJECT_ROOT)}")


def run_evaluation(
    questions_path: Path | None = None,
    run_ab: bool = True,
    write_log: bool = True,
) -> EvalReport:
    settings = Settings.load()
    cases = load_cases(questions_path or DEFAULT_QUESTIONS)

    pipeline = RagPipeline(settings)
    if pipeline.store.count() == 0:
        raise ConfigError(
            "Vektor bazası boşdur. Əvvəlcə işlədin:\n"
            "  python -m rag.cli ingest --path data/ --reset"
        )

    print(f"{len(cases)} test işlədilir (kolleksiya: {settings.collection_name})...")
    results = run_cases(pipeline, cases)
    _print_results(results)

    ab_rows = []
    if run_ab:
        print("\nA/B müqayisəsi üçün iki müvəqqəti indeks qurulur...")
        ab_rows = run_ab_comparison(settings, cases)
        _print_ab(ab_rows)

    report = EvalReport(results=results, ab_rows=ab_rows)
    if write_log:
        _write_log(report, settings, DEFAULT_LOG_PATH)
    return report
