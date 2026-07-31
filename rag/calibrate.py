"""Relevantlıq astanasının ölçmə ilə kalibrasiyası (CP4).

Astana təxminlə seçilə bilməz: o, korpusdan, dildən, chunk ölçüsündən, embedding
modelindən və sual tipindən asılıdır. Bu modul həmin asılılığı gizlətmək əvəzinə
ÖLÇÜR:

  1. `evals/threshold_queries.yaml`-dakı etiketli sorğular (in-scope /
     out-of-scope) indeksdə işlədilir və hər chunk üçün (dense bal, leksik bal)
     cütləri yığılır;
  2. astana `--min`-dən `--max`-a qədər addım-addım süpürülür və hər dəyər üçün
     TP / FP / TN / FN, precision, recall, F1, accuracy hesablanır;
  3. eyni süpürmə iki qapı üçün aparılır — yalnız dense və hibrid (dense +
     leksik xilasetmə) — beləliklə hibridin yalançı-mənfiləri nə qədər azaltdığı
     rəqəmlə görünür;
  4. seçilmiş astananın ətrafında **həssaslıq** göstərilir: ±0.02 və ±0.05
     dəyişikliyi metrikaları necə dəyişir.

Nəticə `logs/threshold_calibration.md` faylına yazılır.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from .config import PROJECT_ROOT, ConfigError, Settings
from .store import VectorStore

DEFAULT_QUERIES = PROJECT_ROOT / "evals" / "threshold_queries.yaml"
DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "threshold_calibration.md"

# Hibrid qapı üçün yoxlanan leksik astanalar (2 ölçülü şəbəkə).
LEXICAL_GRID = (0.25, 0.35, 0.45, 0.55)


@dataclass
class LabeledQuery:
    id: str
    question: str
    in_scope: bool


@dataclass
class Measurement:
    """Bir sorğu üçün çəkilmiş chunk-ların (dense, leksik) balları."""

    query: LabeledQuery
    pairs: list[tuple[float, float]]

    @property
    def dense_top(self) -> float:
        return max((dense for dense, _ in self.pairs), default=0.0)

    @property
    def lexical_top(self) -> float:
        return max((lexical for _, lexical in self.pairs), default=0.0)


@dataclass
class SweepRow:
    """Bir astana dəyəri üçün təsnifat nəticəsi."""

    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.tn) / total if total else 0.0


@dataclass
class GateResult:
    """Bir qapı konfiqurasiyası üçün tam süpürmə nəticəsi."""

    name: str
    rows: list[SweepRow]
    lexical_threshold: float | None = None
    soft_floor_margin: float | None = None

    @property
    def best(self) -> SweepRow:
        """Ən yüksək F1; bərabərlikdə plato-nun ORTASI seçilir.

        Ortanı seçmək marjanı maksimallaşdırır: astana iki sinif arasındakı
        boşluğun kənarında deyil, mərkəzində qalır və korpus bir az dəyişdikdə
        dərhal sınmır.
        """
        best_f1 = max(row.f1 for row in self.rows)
        plateau = [row for row in self.rows if row.f1 == best_f1]
        return plateau[len(plateau) // 2]

    @property
    def recall_first(self) -> SweepRow:
        """Yalançı-mənfini sıfırda (mümkün deyilsə minimumda) saxlayan ƏN YÜKSƏK astana.

        Bu sistemdə iki xəta tipinin qiyməti simmetrik DEYİL:

          * qapıdakı yalançı-mənfi (cavabı olan sual kəsilir) BƏRPA OLUNMUR —
            LLM ümumiyyətlə çağırılmır, istifadəçi səhv imtina alır;
          * qapıdakı yalançı-müsbət (cavabı olmayan sual keçir) BƏRPA OLUNUR —
            2-ci qat (modelin öz imtinası), 3-cü qat (sitat) və 4-cü qat
            (grounding) onu tutur.

        Ona görə istismar üçün tövsiyə olunan dəyər F1-i deyil, recall-u
        birinci yerə qoyur; F1-optimal dəyər hesabatda müqayisə üçün qalır.
        """
        fewest = min(row.fn for row in self.rows)
        candidates = [row for row in self.rows if row.fn == fewest]
        return max(candidates, key=lambda row: row.threshold)


def load_queries(path: Path) -> list[LabeledQuery]:
    if not path.exists():
        raise ConfigError(f"Etiketli sorğu dəsti tapılmadı: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    queries = [
        LabeledQuery(id=item["id"], question=item["question"], in_scope=bool(item["in_scope"]))
        for item in raw
    ]
    if not queries:
        raise ConfigError(f"{path} boşdur.")
    return queries


def measure(store: VectorStore, queries: list[LabeledQuery], k: int) -> list[Measurement]:
    """Hər sorğu üçün çəkilmiş chunk-ların bal cütlərini toplayır."""
    measurements = []
    for query in queries:
        chunks = store.hybrid_search(query.question, k=k)
        measurements.append(
            Measurement(query=query, pairs=[(c.score, c.lexical_score) for c in chunks])
        )
    return measurements


def _accepts(
    measurement: Measurement,
    threshold: float,
    *,
    lexical_threshold: float | None,
    soft_floor_margin: float,
) -> bool:
    """Qapının qərarı — `pipeline.RagPipeline._accepts` ilə eyni məntiq."""
    soft_floor = max(0.0, threshold - soft_floor_margin)
    for dense, lexical in measurement.pairs:
        if dense >= threshold:
            return True
        if (
            lexical_threshold is not None
            and dense >= soft_floor
            and lexical >= lexical_threshold
        ):
            return True
    return False


def sweep(
    measurements: list[Measurement],
    thresholds: list[float],
    *,
    name: str,
    lexical_threshold: float | None = None,
    soft_floor_margin: float = 0.10,
) -> GateResult:
    rows = []
    for threshold in thresholds:
        tp = fp = tn = fn = 0
        for measurement in measurements:
            accepted = _accepts(
                measurement, threshold,
                lexical_threshold=lexical_threshold,
                soft_floor_margin=soft_floor_margin,
            )
            if measurement.query.in_scope and accepted:
                tp += 1
            elif measurement.query.in_scope:
                fn += 1
            elif accepted:
                fp += 1
            else:
                tn += 1
        rows.append(SweepRow(threshold=round(threshold, 4), tp=tp, fp=fp, tn=tn, fn=fn))
    return GateResult(
        name=name,
        rows=rows,
        lexical_threshold=lexical_threshold,
        soft_floor_margin=soft_floor_margin if lexical_threshold is not None else None,
    )


def frange(start: float, stop: float, step: float) -> list[float]:
    values = []
    current = start
    while current <= stop + 1e-9:
        values.append(round(current, 4))
        current += step
    return values


@dataclass
class CalibrationReport:
    measurements: list[Measurement]
    dense: GateResult
    hybrid_grid: list[GateResult]

    @property
    def best_hybrid(self) -> GateResult:
        return max(self.hybrid_grid, key=lambda gate: (gate.best.f1, -gate.best.threshold))

    @property
    def in_scope_scores(self) -> list[float]:
        return sorted(m.dense_top for m in self.measurements if m.query.in_scope)

    @property
    def out_scope_scores(self) -> list[float]:
        return sorted(m.dense_top for m in self.measurements if not m.query.in_scope)

    def sensitivity(self, gate: GateResult, deltas=(-0.04, -0.02, 0.0, 0.02, 0.04)):
        """Tövsiyə olunan (recall-first) astananın ətrafında metrikaların dəyişməsi."""
        chosen = gate.recall_first.threshold
        by_threshold = {row.threshold: row for row in gate.rows}
        rows = []
        for delta in deltas:
            target = round(chosen + delta, 4)
            row = by_threshold.get(target)
            if row is not None:
                rows.append((delta, row))
        return rows


def run_calibration(
    queries_path: Path | None = None,
    minimum: float = 0.20,
    maximum: float = 0.70,
    step: float = 0.02,
    k: int | None = None,
    write_log: bool = True,
) -> CalibrationReport:
    settings = Settings.load()
    queries = load_queries(queries_path or DEFAULT_QUERIES)

    store = VectorStore(settings)
    if store.count() == 0:
        raise ConfigError(
            "Vektor bazası boşdur. Əvvəlcə işlədin:\n"
            "  python -m rag.cli ingest --path data/ --reset"
        )

    k = k or settings.top_k
    print(f"{len(queries)} etiketli sorğu ölçülür (k={k})...")
    measurements = measure(store, queries, k=k)

    thresholds = frange(minimum, maximum, step)
    dense = sweep(measurements, thresholds, name="yalnız dense")
    hybrid_grid = [
        sweep(
            measurements, thresholds,
            name=f"hibrid (leksik ≥ {lexical:.2f})",
            lexical_threshold=lexical,
            soft_floor_margin=settings.soft_floor_margin,
        )
        for lexical in LEXICAL_GRID
    ]

    report = CalibrationReport(measurements=measurements, dense=dense, hybrid_grid=hybrid_grid)
    _print_report(report, settings)
    if write_log:
        _write_log(report, settings, DEFAULT_LOG_PATH, k=k)
    return report


_WIDTH = 92


def _print_sweep(gate: GateResult, every: int = 2) -> None:
    print(f"\n{gate.name}")
    print(f"{'astana':>8}{'TP':>5}{'FP':>5}{'TN':>5}{'FN':>5}"
          f"{'precision':>11}{'recall':>9}{'F1':>7}{'accuracy':>10}")
    print("-" * _WIDTH)
    for index, row in enumerate(gate.rows):
        if index % every and row is not gate.best:
            continue
        marker = "  ← seçilən" if row is gate.best else ""
        print(
            f"{row.threshold:>8.2f}{row.tp:>5}{row.fp:>5}{row.tn:>5}{row.fn:>5}"
            f"{row.precision:>11.2f}{row.recall:>9.2f}{row.f1:>7.2f}"
            f"{row.accuracy:>10.2f}{marker}"
        )


def _print_report(report: CalibrationReport, settings: Settings) -> None:
    in_scores = report.in_scope_scores
    out_scores = report.out_scope_scores

    print("\n" + "=" * _WIDTH)
    print("ASTANA KALİBRASİYASI")
    print("=" * _WIDTH)
    print(f"Sorğu sayı            : {len(report.measurements)} "
          f"({len(in_scores)} in-scope, {len(out_scores)} out-of-scope)")
    print(f"In-scope bal aralığı  : {in_scores[0]:.3f} – {in_scores[-1]:.3f}")
    print(f"Out-of-scope aralığı  : {out_scores[0]:.3f} – {out_scores[-1]:.3f}")
    print(f"Cari astana (.env)    : {settings.relevance_threshold:.2f}")

    _print_sweep(report.dense)
    best_hybrid = report.best_hybrid
    _print_sweep(best_hybrid)

    recommended = best_hybrid.recall_first
    print("\n" + "-" * _WIDTH)
    print(f"F1-optimal (dense)    : {report.dense.best.threshold:.2f} "
          f"(F1={report.dense.best.f1:.2f}, FN={report.dense.best.fn}, FP={report.dense.best.fp})")
    print(f"F1-optimal (hibrid)   : {best_hybrid.name}, astana="
          f"{best_hybrid.best.threshold:.2f} (F1={best_hybrid.best.f1:.2f}, "
          f"FN={best_hybrid.best.fn}, FP={best_hybrid.best.fp})")
    print(f"TÖVSİYƏ (recall-first): astana={recommended.threshold:.2f} "
          f"(FN={recommended.fn}, FP={recommended.fp}, F1={recommended.f1:.2f}) — "
          "qapıdakı yalançı-mənfi bərpa olunmur, yalançı-müsbəti isə 2-4-cü qatlar tutur.")

    print("\nHƏSSASLIQ (tövsiyə olunan astananın ətrafı, hibrid qapı):")
    print(f"{'sürüşmə':>9}{'astana':>9}{'precision':>11}{'recall':>9}{'F1':>7}{'FN':>5}{'FP':>5}")
    print("-" * _WIDTH)
    for delta, row in report.sensitivity(best_hybrid):
        print(
            f"{delta:>+9.2f}{row.threshold:>9.2f}{row.precision:>11.2f}"
            f"{row.recall:>9.2f}{row.f1:>7.2f}{row.fn:>5}{row.fp:>5}"
        )


def _sweep_table(gate: GateResult) -> list[str]:
    lines = [
        "",
        f"### {gate.name}",
        "",
        "| Astana | TP | FP | TN | FN | Precision | Recall | F1 | Accuracy |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in gate.rows:
        marker = " **←**" if row is gate.best else ""
        lines.append(
            f"| {row.threshold:.2f}{marker} | {row.tp} | {row.fp} | {row.tn} | {row.fn} | "
            f"{row.precision:.2f} | {row.recall:.2f} | {row.f1:.2f} | {row.accuracy:.2f} |"
        )
    return lines


def _write_log(report: CalibrationReport, settings: Settings, path: Path, k: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    in_scores = report.in_scope_scores
    out_scores = report.out_scope_scores
    best_hybrid = report.best_hybrid

    lines = [
        "# Relevantlıq astanasının kalibrasiyası",
        "",
        f"Tarix: {stamp}  ",
        f"Embedding: `{settings.embedding_model}` · chunk_size={settings.chunk_size} · "
        f"chunk_overlap={settings.chunk_overlap} · k={k}  ",
        f"Sorğu dəsti: `evals/threshold_queries.yaml` "
        f"({len(report.measurements)} sorğu: {len(in_scores)} in-scope, "
        f"{len(out_scores)} out-of-scope)",
        "",
        "## Bal paylanması",
        "",
        "| Sual tipi | Say | Min | Median | Maks |",
        "|---|---|---|---|---|",
        f"| Sənədlərdə cavabı OLAN | {len(in_scores)} | {in_scores[0]:.3f} | "
        f"{in_scores[len(in_scores) // 2]:.3f} | {in_scores[-1]:.3f} |",
        f"| Sənədlərdə cavabı OLMAYAN | {len(out_scores)} | {out_scores[0]:.3f} | "
        f"{out_scores[len(out_scores) // 2]:.3f} | {out_scores[-1]:.3f} |",
        "",
        "İki sinifin bal aralıqları üst-üstə düşür — bu, mövzuya YAXIN, amma",
        "cavabı olmayan sualların qaçılmaz nəticəsidir. Məhz buna görə astana",
        "təkbaşına kifayət etmir və sistemdə modelin öz imtinası (2-ci qat) və",
        "grounding yoxlanışı (4-cü qat) da var.",
        "",
        "## Süpürmə nəticələri",
    ]

    lines += _sweep_table(report.dense)
    for gate in report.hybrid_grid:
        lines += _sweep_table(gate)

    lines += [
        "",
        "## Nəticə",
        "",
        "| Meyar | Qapı | Astana | Precision | Recall | F1 | FN | FP |",
        "|---|---|---|---|---|---|---|---|",
        f"| F1-optimal | yalnız dense | {report.dense.best.threshold:.2f} | "
        f"{report.dense.best.precision:.2f} | {report.dense.best.recall:.2f} | "
        f"{report.dense.best.f1:.2f} | {report.dense.best.fn} | {report.dense.best.fp} |",
        f"| F1-optimal | {best_hybrid.name} | {best_hybrid.best.threshold:.2f} | "
        f"{best_hybrid.best.precision:.2f} | {best_hybrid.best.recall:.2f} | "
        f"{best_hybrid.best.f1:.2f} | {best_hybrid.best.fn} | {best_hybrid.best.fp} |",
        f"| **recall-first (tövsiyə)** | {best_hybrid.name} | "
        f"**{best_hybrid.recall_first.threshold:.2f}** | "
        f"{best_hybrid.recall_first.precision:.2f} | "
        f"{best_hybrid.recall_first.recall:.2f} | {best_hybrid.recall_first.f1:.2f} | "
        f"{best_hybrid.recall_first.fn} | {best_hybrid.recall_first.fp} |",
        "",
        "**Niyə F1-optimal deyil, recall-first?** İki xəta tipinin qiyməti",
        "simmetrik deyil. Qapıdakı yalançı-mənfi (cavabı olan sualın kəsilməsi)",
        "BƏRPA OLUNMUR — LLM heç çağırılmır, istifadəçi səhv imtina alır.",
        "Yalançı-müsbət isə bərpa olunur: sual LLM-ə gedir, lakin 2-ci qat",
        "(modelin öz imtinası), 3-cü qat (sitat yoxlanışı) və 4-cü qat",
        "(grounding) onu tutur. `logs/eval_run.md`-dəki out-of-scope sətirləri",
        "bunun praktikada işlədiyini göstərir.",
        "",
        "Hibridin faydası da burada görünür: eyni astanada leksik dəstək",
        "yalançı-mənfiləri azaldır, yəni qapını daha yuxarı qaldırmaq (daha az",
        "yalançı-müsbət) mümkün olur.",
        "",
        "## Həssaslıq",
        "",
        "Astana bir dəyər deyil, bir aralıqdır: aşağıdakı cədvəl tövsiyə olunan",
        "nöqtənin ətrafında metrikaların nə qədər dəyişdiyini göstərir.",
        "",
        "| Sürüşmə | Astana | Precision | Recall | F1 | FN | FP |",
        "|---|---|---|---|---|---|---|",
    ]
    for delta, row in report.sensitivity(best_hybrid):
        lines.append(
            f"| {delta:+.2f} | {row.threshold:.2f} | {row.precision:.2f} | "
            f"{row.recall:.2f} | {row.f1:.2f} | {row.fn} | {row.fp} |"
        )

    lines += [
        "",
        "## Sorğu üzrə ölçmələr",
        "",
        "| Sorğu | Tip | Dense top-1 | Leksik top |",
        "|---|---|---|---|",
    ]
    for measurement in sorted(
        report.measurements, key=lambda m: (-m.dense_top,)
    ):
        scope = "in-scope" if measurement.query.in_scope else "out-of-scope"
        lines.append(
            f"| `{measurement.query.id}` | {scope} | {measurement.dense_top:.3f} | "
            f"{measurement.lexical_top:.2f} |"
        )

    lines += [
        "",
        "## Təkrar kalibrasiya",
        "",
        "Astana korpusa, dilə, chunk ölçüsünə və embedding modelinə bağlıdır.",
        "Bunlardan biri dəyişdikdə ölçmə təkrarlanmalıdır:",
        "",
        "```bash",
        "python -m rag.cli ingest --path data/ --reset",
        "python -m rag.cli calibrate",
        "```",
        "",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nHesabat yazıldı: {path.relative_to(PROJECT_ROOT)}")
