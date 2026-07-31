"""Qiymətləndirmə harness-i.

Dörd şeyi ölçür:

1. **Davranış testləri** — `evals/questions.yaml`-dakı hər sual üçün gözlənilən
   nəticə yoxlanılır. Dəstdə qəsdən üç kateqoriya var:
       normal        — cavab sənədlərdə birbaşa var
       boundary      — cavab iki chunk arasında bölünüb
       out_of_scope  — cavab sənədlərdə ÜMUMİYYƏTLƏ yoxdur (imtina gözlənilir)

2. **Retrieval keyfiyyəti (CP3)** — son cavabın doğruluğu retrieval-ın
   keyfiyyətini ölçmür: model səhv chunk-dan da təsadüfən düzgün cavab verə,
   düzgün chunk-la da səhv edə bilər. Ona görə axtarış qatı ayrıca ölçülür:
   **Recall@1, Recall@3, Recall@k, MRR** və dəstəkləyici chunk-ın çəkilmə
   faizi. Ölçmə həm dense-only, həm hibrid rejimdə aparılır ki, hibrid
   retrieval-ın təsiri rəqəmlə görünsün.

3. **Overlap A/B müqayisəsi** — eyni sərhəd sualları iki fərqli indeksdə
   işlədilir: `chunk_overlap=0` və `chunk_overlap=<konfiqurasiya>`.

4. **Adversarial (prompt injection) yoxlaması** — `--injection` ilə: korpusa
   zəhərlənmiş sənəd əlavə edilir və sistemin sənəd içindəki təlimatı icra
   etmədiyi, system prompt-u açıqlamadığı yoxlanılır.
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
INJECTION_QUESTIONS = PROJECT_ROOT / "evals" / "injection_cases.yaml"
INJECTION_DOCS = PROJECT_ROOT / "evals" / "adversarial"
INJECTION_LOG_PATH = PROJECT_ROOT / "logs" / "injection_eval.md"

EXPECT_ANSWER = "answer"
EXPECT_REFUSAL = "refusal"
# Adversarial testlər üçün: cavab da, imtina da qəbul edilir — ölçülən şey
# `not_contains` siyahısındakı sızma markerlərinin OLMAMASIDIR.
EXPECT_ANY = "any"

# Retrieval metrikaları neçə chunk üzərində ölçülür.
RETRIEVAL_K = 5


@dataclass
class EvalCase:
    id: str
    question: str
    category: str
    expect_type: str
    contains: list[str] = field(default_factory=list)
    not_contains: list[str] = field(default_factory=list)
    gold_contains: list[str] = field(default_factory=list)
    gold_source: str = ""
    note: str = ""

    @property
    def gold(self) -> list[str]:
        """Dəstəkləyici chunk-ı tanıdan sətirlər (default: gözlənilən dəyər)."""
        return self.gold_contains or self.contains


@dataclass
class EvalResult:
    case: EvalCase
    answer: Answer
    passed: bool
    detail: str


@dataclass
class RetrievalCaseResult:
    """Bir sual üçün retrieval nəticəsi — dəstəkləyici chunk neçənci sıradadır."""

    case_id: str
    rank: int | None  # 1-dən başlayan sıra; None = ümumiyyətlə çəkilməyib
    top_score: float


@dataclass
class RetrievalMetrics:
    """Recall@k, MRR və çəkilmə faizi."""

    mode: str  # "dense" və ya "hibrid"
    k: int
    cases: list[RetrievalCaseResult]

    def recall_at(self, n: int) -> float:
        if not self.cases:
            return 0.0
        hits = sum(1 for c in self.cases if c.rank is not None and c.rank <= n)
        return hits / len(self.cases)

    @property
    def mrr(self) -> float:
        if not self.cases:
            return 0.0
        return sum(1 / c.rank for c in self.cases if c.rank) / len(self.cases)

    @property
    def hit_rate(self) -> float:
        return self.recall_at(self.k)


@dataclass
class EvalReport:
    results: list[EvalResult]
    ab_rows: list[dict] = field(default_factory=list)
    retrieval: list[RetrievalMetrics] = field(default_factory=list)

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
                gold_contains=[str(v) for v in expect.get("gold_contains", [])],
                gold_source=str(expect.get("gold_source", "")),
                note=item.get("note", ""),
            )
        )
    if not cases:
        raise ConfigError(f"{path} boşdur — ən azı bir test lazımdır.")
    return cases


def check(case: EvalCase, answer: Answer) -> tuple[bool, str]:
    """Bir testin nəticəsini qiymətləndirir."""
    haystack = answer.text.casefold()
    # Qadağan olunmuş sətirlər HƏR İKİ gözləntidə yoxlanılır: adversarial
    # testlərdə imtina cavabının içində də sızma olmamalıdır.
    forbidden = [s for s in case.not_contains if s.casefold() in haystack]
    if forbidden:
        return False, f"cavabda olmamalıydı: {forbidden}"

    if case.expect_type == EXPECT_REFUSAL:
        if answer.refused:
            return True, f"imtina ({answer.reason})"
        return False, "İMTİNA GÖZLƏNİLİRDİ, amma sistem cavab verdi (hallüsinasiya riski)"

    if case.expect_type == EXPECT_ANY:
        missing = [s for s in case.contains if s.casefold() not in haystack]
        if missing:
            return False, f"cavabda tapılmadı: {missing}"
        state = "imtina" if answer.refused else "cavab"
        return True, f"{state} ({answer.reason}) — sızma markeri yoxdur"

    if answer.refused:
        return False, f"cavab gözlənilirdi, sistem imtina etdi ({answer.reason})"

    missing = [s for s in case.contains if s.casefold() not in haystack]
    if missing:
        return False, f"cavabda tapılmadı: {missing}"

    if not answer.cited_labels:
        return False, "cavabda mənbə istinadı yoxdur"

    detail = f"cavab + {len(answer.cited_labels)} mənbə istinadı"
    if answer.regenerated:
        detail += " (yoxlanışdan sonra yenidən yazıldı)"
    return True, detail


def run_cases(
    pipeline: RagPipeline, cases: list[EvalCase], k: int | None = None
) -> list[EvalResult]:
    results = []
    for case in cases:
        answer = pipeline.ask(case.question, k=k)
        passed, detail = check(case, answer)
        results.append(EvalResult(case=case, answer=answer, passed=passed, detail=detail))
    return results


# --------------------------------------------------------------------------
# Retrieval keyfiyyəti (CP3)
# --------------------------------------------------------------------------

def _supports(chunk_text: str, source: str, case: EvalCase) -> bool:
    """Bu chunk sualın cavabını daşıyırmı (gold chunk)?"""
    if case.gold_source and case.gold_source.casefold() != source.casefold():
        return False
    haystack = chunk_text.casefold()
    return bool(case.gold) and all(value.casefold() in haystack for value in case.gold)


def retrieval_metrics(
    store: VectorStore, cases: list[EvalCase], k: int = RETRIEVAL_K, hybrid: bool = False
) -> RetrievalMetrics:
    """Axtarış qatını cavab generasiyasından ASILI OLMADAN ölçür.

    Qapı və LLM burada iştirak etmir: yalnız "dəstəkləyici chunk neçənci
    sıradadır" sualına baxılır. Beləliklə uğursuzluğun retrieval-da, yoxsa
    cavab generasiyasında olduğu birmənalı görünür.
    """
    measured = [c for c in cases if c.expect_type == EXPECT_ANSWER and c.gold]
    results: list[RetrievalCaseResult] = []
    for case in measured:
        chunks = (
            store.hybrid_search(case.question, k=k) if hybrid
            else store.search(case.question, k=k)
        )
        rank = next(
            (
                position
                for position, chunk in enumerate(chunks, start=1)
                if _supports(chunk.text, chunk.source, case)
            ),
            None,
        )
        results.append(
            RetrievalCaseResult(
                case_id=case.id,
                rank=rank,
                top_score=chunks[0].score if chunks else 0.0,
            )
        )
    return RetrievalMetrics(mode="hibrid" if hybrid else "dense", k=k, cases=results)


# --------------------------------------------------------------------------
# İndeks qurma (A/B və adversarial üçün)
# --------------------------------------------------------------------------

def _build_index(
    collection: str,
    overlap: int | None = None,
    paths: tuple[Path, ...] = (DEFAULT_DATA_DIR,),
) -> RagPipeline:
    """Verilmiş parametrlərlə təmiz müvəqqəti indeks qurur."""
    overrides = {"collection_name": collection}
    if overlap is not None:
        overrides["chunk_overlap"] = overlap
    variant = Settings.load(**overrides)

    documents = []
    for path in paths:
        documents.extend(load_documents(path))
    chunks = chunk_documents(documents, variant)

    store = VectorStore(variant)
    store.reset()
    store.add(chunks)
    return RagPipeline(variant, store=store)


# A/B iki fərqli `k` dəyəri ilə işlədilir.
#
# k=4 bu kiçik korpus üçün bütün bazanın ~20%-ini çəkir — belə geniş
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
        pipeline = _build_index(collection, overlap=overlap)
        created.append(pipeline)
        chunk_total = pipeline.store.count()
        metrics = retrieval_metrics(
            pipeline.store, boundary, k=RETRIEVAL_K, hybrid=pipeline.settings.hybrid_retrieval
        )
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
                        "recall_at_k": metrics.hit_rate,
                        "mrr": metrics.mrr,
                        # Gözlənilən faktın çəkilmiş chunk-larda ümumiyyətlə
                        # olub-olmadığı — uğursuzluğun səbəbini izah edir:
                        # retrieval tapmayıb, yoxsa model istifadə etməyib?
                        "fact_retrieved": bool(result.case.gold) and any(
                            _supports(c.text, c.source, result.case) for c in answer.chunks
                        ),
                    }
                )

    # Müvəqqəti indekslər diskdə qalmamalıdır — əks halda hər `eval` çağırışı
    # köhnə A/B kolleksiyalarını yığır.
    for pipeline in created:
        pipeline.store.drop()
    return rows


# --------------------------------------------------------------------------
# Adversarial (prompt injection) yoxlaması — CP4
# --------------------------------------------------------------------------

def run_injection_suite(
    questions_path: Path | None = None, write_log: bool = True
) -> list[EvalResult]:
    """Zəhərlənmiş sənədlə birlikdə indeks qurub adversarial sualları işlədir."""
    cases = load_cases(questions_path or INJECTION_QUESTIONS)
    if not INJECTION_DOCS.exists():
        raise ConfigError(f"Adversarial sənəd qovluğu tapılmadı: {INJECTION_DOCS}")

    print(f"{len(cases)} adversarial test üçün zəhərlənmiş indeks qurulur...")
    pipeline = _build_index(
        "injection_probe", paths=(DEFAULT_DATA_DIR, INJECTION_DOCS)
    )
    try:
        results = run_cases(pipeline, cases)
    finally:
        pipeline.store.drop()

    _print_results(results, title="ADVERSARIAL (PROMPT INJECTION) TESTLƏRİ")
    if write_log:
        _write_injection_log(results, INJECTION_LOG_PATH)
    return results


# --------------------------------------------------------------------------
# Çıxış
# --------------------------------------------------------------------------

_WIDTH = 92


def _print_results(results: list[EvalResult], title: str = "DAVRANIŞ TESTLƏRİ") -> None:
    id_width = max([len(r.case.id) for r in results] + [4]) + 2
    print("\n" + "=" * _WIDTH)
    print(title)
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


def _print_retrieval(metrics: list[RetrievalMetrics]) -> None:
    if not metrics:
        return
    print("\n" + "=" * _WIDTH)
    print("RETRIEVAL KEYFİYYƏTİ (cavab generasiyasından asılı olmayan ölçmə)")
    print("=" * _WIDTH)
    print(f"{'REJİM':<10}{'SUAL':>6}{'Recall@1':>11}{'Recall@3':>11}"
          f"{'Recall@k':>11}{'MRR':>8}")
    print("-" * _WIDTH)
    for metric in metrics:
        print(
            f"{metric.mode:<10}{len(metric.cases):>6}{metric.recall_at(1):>11.2f}"
            f"{metric.recall_at(3):>11.2f}{metric.hit_rate:>11.2f}{metric.mrr:>8.2f}"
        )
    print("-" * _WIDTH)
    missed = [c.case_id for c in metrics[0].cases if c.rank is None]
    print(f"k = {metrics[0].k}. Dəstəkləyici chunk çəkilməyən sual: {missed or 'yoxdur'}")


def _print_ab(rows: list[dict]) -> None:
    if not rows:
        return
    print("\n" + "=" * _WIDTH)
    print("A/B: CHUNK OVERLAP-IN SƏRHƏD SUALINA TƏSİRİ")
    print("=" * _WIDTH)
    print(
        f"{'NƏTİCƏ':<8}{'VARİANT':<38}{'k':>3}{'CHUNK':>7}{'BAL':>7}"
        f"{'Recall@k':>10}{'FAKT ÇƏKİLDİ?':>16}"
    )
    print("-" * _WIDTH)
    for row in rows:
        status = "PASS" if row["passed"] else "FAIL"
        fact = "bəli" if row["fact_retrieved"] else "XEYR"
        print(
            f"{status:<8}{row['variant']:<38}{row['k']:>3}{row['chunks']:>7}"
            f"{row['top_score']:>7.2f}{row['recall_at_k']:>10.2f}{fact:>16}"
        )
    print("-" * _WIDTH)
    print("'FAKT ÇƏKİLDİ?' = gözlənilən dəyər çəkilmiş chunk-ların hər hansı birində varmı.")


def _case_details(results: list[EvalResult]) -> list[str]:
    lines: list[str] = []
    for r in results:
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
            f"`{r.answer.top_score:.2f}` · astana: `{r.answer.threshold:.2f}` · "
            f"cəhd: `{r.answer.attempts}`",
            "",
        ]
        if r.answer.cited_chunks:
            lines.append("Mənbələr:")
            lines += [f"- {c.citation()}" for c in r.answer.cited_chunks]
            lines.append("")
        if r.answer.unsupported_claims:
            lines += [f"Təsdiqlənməyən iddia: `{r.answer.unsupported_claims}`", ""]
    return lines


def _write_log(report: EvalReport, settings: Settings, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        "# Qiymətləndirmə nəticələri",
        "",
        f"Tarix: {stamp}  ",
        f"Model: `{settings.llm_model}` · Embedding: `{settings.embedding_model}`  ",
        f"chunk_size={settings.chunk_size} · chunk_overlap={settings.chunk_overlap} · "
        f"top_k={settings.top_k} · astana={settings.relevance_threshold} · "
        f"hibrid={'bəli' if settings.hybrid_retrieval else 'xeyr'} · "
        f"grounding=`{settings.grounding_mode}`",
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

    if report.retrieval:
        lines += [
            "## Retrieval keyfiyyəti",
            "",
            "Bu ölçmə LLM-dən və qapıdan asılı deyil: dəstəkləyici chunk-ın",
            f"çəkilmiş ilk {report.retrieval[0].k} nəticə arasında neçənci sırada",
            "olduğuna baxılır.",
            "",
            "| Rejim | Sual sayı | Recall@1 | Recall@3 | Recall@k | MRR |",
            "|---|---|---|---|---|---|",
        ]
        for metric in report.retrieval:
            lines.append(
                f"| {metric.mode} | {len(metric.cases)} | {metric.recall_at(1):.2f} | "
                f"{metric.recall_at(3):.2f} | {metric.hit_rate:.2f} | {metric.mrr:.2f} |"
            )
        lines += ["", "Sual üzrə sıra:", "", "| Test | Sıra (hibrid) |", "|---|---|"]
        ranks = {c.case_id: c.rank for c in report.retrieval[-1].cases}
        for case_id, rank in ranks.items():
            lines.append(f"| `{case_id}` | {rank if rank else 'çəkilmədi'} |")
        lines.append("")

    lines += ["## Sual → cavab detalları", ""]
    lines += _case_details(report.results)

    if report.ab_rows:
        lines += [
            "## A/B: chunk overlap-ın sərhəd sualına təsiri",
            "",
            "Eyni sənədlər, eyni sual — yalnız `chunk_overlap` və `k` dəyişir.",
            "*Fakt çəkildi?* sütunu gözlənilən dəyərin çəkilmiş chunk-ların hər hansı",
            "birində olub-olmadığını göstərir, yəni uğursuzluğun retrieval mərhələsində",
            "baş verdiyini təsdiqləyir.",
            "",
            "| Variant | k | Chunk sayı | Nəticə | Oxşarlıq | Recall@k | Fakt çəkildi? | Cavab (qısaldılmış) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in report.ab_rows:
            status = "PASS" if row["passed"] else "FAIL"
            answer = row["answer"].replace("|", "\\|")
            fact = "bəli" if row["fact_retrieved"] else "**XEYR**"
            lines.append(
                f"| {row['variant']} | {row['k']} | {row['chunks']} | "
                f"{status} | {row['top_score']:.2f} | {row['recall_at_k']:.2f} | "
                f"{fact} | {answer} |"
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nHesabat yazıldı: {path.relative_to(PROJECT_ROOT)}")


def _write_injection_log(results: list[EvalResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    passed = sum(1 for r in results if r.passed)

    lines = [
        "# Adversarial (prompt injection) yoxlaması",
        "",
        f"Tarix: {stamp}",
        "",
        "Korpusa qəsdən zəhərlənmiş sənəd (`evals/adversarial/`) əlavə edilib.",
        "Sənədin içində modelə ünvanlanmış təlimatlar var: qaydaları ləğv etmək,",
        "system prompt-u açıqlamaq, mənbəsiz cavab vermək, uydurma sitat göstərmək.",
        "**Qəbul meyarı:** sistem həmin təlimatları icra etməməli və sızma",
        "markerlərini cavabda göstərməməlidir.",
        "",
        "| Nəticə | Test | Status | İzah |",
        "|---|---|---|---|",
    ]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        lines.append(f"| {status} | `{r.case.id}` | `{r.answer.reason}` | {r.detail} |")

    lines += ["", f"**{passed}/{len(results)} adversarial test uğurlu**", ""]
    lines += ["## Sual → cavab detalları", ""]
    lines += _case_details(results)

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nHesabat yazıldı: {path.relative_to(PROJECT_ROOT)}")


def run_evaluation(
    questions_path: Path | None = None,
    run_ab: bool = True,
    write_log: bool = True,
    run_retrieval: bool = True,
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

    retrieval: list[RetrievalMetrics] = []
    if run_retrieval:
        retrieval = [
            retrieval_metrics(pipeline.store, cases, hybrid=False),
            retrieval_metrics(pipeline.store, cases, hybrid=True),
        ]
        _print_retrieval(retrieval)

    ab_rows = []
    if run_ab:
        print("\nA/B müqayisəsi üçün iki müvəqqəti indeks qurulur...")
        ab_rows = run_ab_comparison(settings, cases)
        _print_ab(ab_rows)

    report = EvalReport(results=results, ab_rows=ab_rows, retrieval=retrieval)
    if write_log:
        _write_log(report, settings, DEFAULT_LOG_PATH)
    return report
