# Sənədlərinlə Danış — RAG Sual-Cavab Sistemi

Öz sənəd toplunuz (PDF, Markdown, mətn) üzərində sual verib **mənbə istinadlı**
cavab alan Retrieval-Augmented Generation pipeline-ı.

Sistemin əsas prinsipi: **cavab sənədlərdə yoxdursa, uydurulmur.** Model
"bilmirəm" deməyə məcbur edilir və bu, bir yox, üç ayrı müdafiə qatı ilə təmin
olunur.

```
Sənədlər ──► Chunking ──► Embedding ──► Chroma (vektor DB)
(PDF/MD/TXT)  recursive     OpenAI          │
              800/200       3-small         │
                                            ▼
                     Sual ──► Oxşarlıq axtarışı (top-k + bal)
                                            │
                              ┌─────────────┴─────────────┐
                              │  1. Relevantlıq qapısı    │  bal < 0.42 ─► İMTİNA
                              └─────────────┬─────────────┘   (LLM çağırılmır)
                                            ▼
                              Nömrələnmiş kontekst + sərt təlimat
                                            │
                                            ▼
                                     LLM (gpt-4o-mini)
                                            │
                              ┌─────────────┴─────────────┐
                              │  2. Modelin imtinası      │ ─► İMTİNA
                              │  3. Sitat yoxlanışı       │ ─► İMTİNA
                              └─────────────┬─────────────┘
                                            ▼
                              Cavab + [1][2] mənbə istinadları
```

---

## Məzmun

- [Quraşdırma](#quraşdırma)
- [API açarının konfiqurasiyası](#api-açarının-konfiqurasiyası)
- [İstifadə](#i̇stifadə)
- [Layihənin quruluşu](#layihənin-quruluşu)
- [Dizayn qərarları](#dizayn-qərarları)
- [Anti-hallüsinasiya strategiyası](#anti-hallüsinasiya-strategiyası)
- [Chunk sərhədi problemi və A/B ölçmə](#chunk-sərhədi-problemi-və-ab-ölçmə)
- [Qiymətləndirmə nəticələri](#qiymətləndirmə-nəticələri)
- [Nümunə sorğu/cavab log-ları](#nümunə-sorğucavab-log-ları)
- [Məhdudiyyətlər və növbəti addımlar](#məhdudiyyətlər-və-növbəti-addımlar)

---

## Quraşdırma

Tələb olunur: **Python 3.10+**

```bash
git clone https://github.com/HeyderHesenov/week2-rag-document-qa.git
cd week2-rag-document-qa

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## API açarının konfiqurasiyası

Repo-da **əsl API açarı yoxdur**. `.env.example` şablonu var, `.env` faylı isə
`.gitignore`-dadır və heç vaxt commit edilmir.

```bash
cp .env.example .env
```

Sonra `.env` faylını açın və yalnız bir sətri dəyişin:

```dotenv
OPENAI_API_KEY=sk-...   # https://platform.openai.com/api-keys
```

Qalan parametrlər defolt dəyərlərlə işləyir, lakin `.env`-dən dəyişdirilə bilər:

| Dəyişən | Defolt | Təyinat |
|---|---|---|
| `OPENAI_API_KEY` | — | **Məcburi.** OpenAI API açarı |
| `LLM_MODEL` | `gpt-4o-mini` | Cavabı generasiya edən model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Chunk-ları vektora çevirən model |
| `CHUNK_SIZE` | `800` | Bir chunk-ın maksimum simvol sayı |
| `CHUNK_OVERLAP` | `200` | Qonşu chunk-ların kəsişməsi |
| `TOP_K` | `4` | Hər sual üçün çəkilən chunk sayı |
| `RELEVANCE_THRESHOLD` | `0.42` | Bundan aşağı oxşarlıqda LLM çağırılmır |
| `PERSIST_DIR` | `storage/chroma` | Vektor bazasının yeri |
| `COLLECTION_NAME` | `documents` | Chroma kolleksiyasının adı |

Açar olmadan `ingest`, `ask` və `eval` komandaları işə düşmür və istifadəçiyə
nə etməli olduğunu izah edən aydın xəta mesajı göstərilir.

## İstifadə

### 1. Sənədləri indeksləmək

```bash
python -m rag.cli ingest --path data/ --reset
```

`data/` qovluğuna öz PDF/MD/TXT fayllarınızı əlavə edib komandanı təkrar
işlədə bilərsiniz. `--reset` olmadan yalnız **yeni** chunk-lar embed olunur —
dəyişməyən mətn üçün təkrar API xərci yaranmır.

Faydalı parametrlər:

```bash
python -m rag.cli ingest --path data/ --chunk-size 500 --overlap 100
python -m rag.cli ingest --path data/mening_senedim.pdf
```

### 2. Sual vermək

```bash
python -m rag.cli ask "İllik ödənişli məzuniyyət neçə iş günüdür?"
python -m rag.cli ask "Pro planında dəqiqədə neçə sorğu limiti var?" --show-chunks
python -m rag.cli ask "Şirkətin 2019-cu il gəliri nə qədərdir?"   # imtina edəcək
```

### 3. Test dəstini işlətmək

```bash
python -m rag.cli eval          # və ya: python evals/run_eval.py
```

Bütün testləri, o cümlədən chunk sərhədi və hallüsinasiya testlərini işlədir,
`overlap=0` ilə `overlap=200` müqayisəsini aparır və nəticəni
`logs/eval_run.md` faylına yazır.

### 4. Vahid testlər (açar tələb etmir, pulsuzdur)

```bash
pip install -r requirements-dev.txt
pytest -q
```

`evals/` OpenAI API-ni çağırır və pul xərcləyir; `tests/` isə tamamilə
offline işləyir və saf funksiyaları yoxlayır — chunking, PDF səhifə
uyğunlaşdırması, sitat çıxarışı, imtina aşkarlanması, konfiqurasiya validasiyası.

### 5. Vizual demo

```bash
streamlit run app.py
```

![Streamlit interfeysi](docs/streamlit-demo.png)

### 6. İndeks statistikası

```bash
python -m rag.cli stats
```

## Layihənin quruluşu

```
week2-rag-document-qa/
├── rag/
│   ├── config.py       Konfiqurasiya, validasiya, model fabrikləri
│   ├── ingest.py       Sənəd yükləmə + chunking + metadata          (CP1)
│   ├── store.py        Embedding + Chroma + oxşarlıq axtarışı  (CP2, CP3)
│   ├── pipeline.py     Prompt qurulması + sitat + imtina  (CP4, CP5, CP6)
│   ├── evaluate.py     Test harness + overlap A/B müqayisəsi
│   └── cli.py          Komanda sətri interfeysi
├── evals/
│   ├── questions.yaml  Uçdan-uca test dəsti (11 sual, 4 kateqoriya)
│   └── run_eval.py     Müstəqil test skripti
├── tests/
│   └── test_rag.py     25 vahid test — API açarı və şəbəkə tələb etmir
├── data/               Nümunə sənədlər (2 Markdown + 1 PDF)
├── logs/               Nümunə sessiya və test hesabatları
├── app.py              Streamlit demo
├── .env.example        API açarı şablonu (əsl açar YOXDUR)
├── requirements.txt
└── requirements-dev.txt
```

## Dizayn qərarları

### Niyə LangChain, LlamaIndex yox?

Hər ikisi bu tapşırığı həll edə bilər. LlamaIndex sənəd Q&A-ya daha
ixtisaslaşıb və `VectorStoreIndex` + `query_engine` ilə eyni nəticəni daha az
sətirdə verir. Məhz buna görə seçilmədi: `query_engine` prompt qurulmasını və
imtina məntiqini öz içində gizlədir, bu tapşırıqda isə qiymətləndirilən şey
məhz həmin məntiqdir.

LangChain-dən yalnız infrastruktur hissəsi götürülüb — loader-lər, splitter və
Chroma inteqrasiyası. **Prompt qurulması, sitat çıxarışı və üç qatlı imtina
məntiqi əl ilə yazılıb** və `rag/pipeline.py` faylında açıq şəkildə oxunur.
Hazır `RetrievalQA` zənciri qəsdən istifadə edilməyib.

### Chunking strategiyası

| Strategiya | Üstünlük | Çatışmazlıq | Qərar |
|---|---|---|---|
| Fixed-size, overlap yoxdur | Sadə, proqnozlaşdırıla bilən | Cümləni ortadan kəsir, sərhəddə faktı itirir | ❌ |
| **Recursive + overlap** | Paraqraf/cümlə sərhədinə hörmət edir, sərhəd itkisini aradan qaldırır | Chunk ölçüləri qeyri-bərabər | ✅ **seçildi** |
| Semantic chunking | Ən yüksək semantik bütövlük | Bölmə üçün əlavə embedding çağırışları, bahalı və yavaş | ❌ (bu həcm üçün əsassız) |

Konkret parametrlər:

```python
RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=200,                          # 25%
    separators=["\n\n", "\n", ". ", " ", ""],   # paraqraf → sətir → cümlə → söz
)
```

- **800 simvol (~240 token)** — bir-iki paraqrafa uyğun gəlir. Rəqəm bu korpus
  üzərində `tiktoken` (`o200k_base`) ilə ölçülüb: 800 simvola yaxın chunk-lar
  orta 241 token verir, yəni **3.07 simvol/token**. İngiliscə üçün adət olunmuş
  "4 simvol = 1 token" qaydası Azərbaycan hərflərinə (ə, ı, ş, ğ, ç) görə
  keçərli deyil. Daha böyük
  chunk kontekstə səs-küy gətirir və oxşarlıq balını "sulandırır"; daha kiçik
  chunk faktı kontekstindən ayırır.
- **200 simvol overlap (25%)** — sərhəddə bölünən faktı bərpa etmək üçün.
  Ölçülmüş təsiri aşağıdakı A/B bölməsindədir.
- **`". "` ayırıcısı** əlavə edilib: defolt dəstdə (`["\n\n", "\n", " ", ""]`)
  uzun paraqraf söz sərhədindən kəsilir və cümlə ortadan qırılır.

Hər chunk bu metadata ilə saxlanılır: `source`, `page`, `chunk_index`,
`start_index`, `char_count`, `chunk_id`. Sitatlar məhz bu sahələrdən qurulur.

### Embedding və təkrar ingest

`text-embedding-3-small` (1536 ölçü) seçilib: çoxdilli mətndə, o cümlədən
Azərbaycan dilində, yaxşı nəticə verir və `3-large`-dan xeyli ucuzdur.

`chunk_id` = `sha1(fayl_adı + chunk_mətni)`. Səhifə nömrəsi qəsdən daxil
edilməyib: əks halda sənədin əvvəlinə bir səhifə əlavə etmək sonrakı bütün
chunk-ların ID-sini dəyişər və mətn eyni qalsa da hamısı yenidən embed
edilərdi. Nəticədə eyni sənəd təkrar ingest ediləndə mövcud chunk-lar
Chroma-da tapılır və **yenidən embed edilmir** — həm vaxt, həm API xərci
qənaəti.

### Vektor bazası

Chroma: lokal, disk üzərində persist olunur, əlavə server tələb etmir.

Məsafə metrikası açıq şəkildə **cosine** təyin edilib
(`collection_metadata={"hnsw:space": "cosine"}`). Chroma-nın defolt L2
metrikasında "relevantlıq balı" izah edilə bilən kəmiyyət deyil; cosine ilə
`oxşarlıq = 1 − məsafə` düsturu birbaşa kosinus oxşarlığını verir, deməli
`RELEVANCE_THRESHOLD=0.42` konkret və müdafiə oluna bilən bir dəyərdir.

### Prompt qurulması

Təlimat və kontekst fiziki olaraq ayrılıb: qaydalar **system** mesajında,
sənəd mətni isə **user** mesajında açıq sərhədlərlə verilir.

```
=== KONTEKST BAŞLANĞICI ===
[1] (mənbə: sirket_qaydalari.pdf | səhifə: 2 | chunk: #4)
<chunk mətni>
---
[2] (mənbə: atlas_api_senedi.md | chunk: #3)
<chunk mətni>
=== KONTEKST SONU ===

=== SUAL ===
<istifadəçi sualı>
```

Bunun iki faydası var: sənəd mətnindəki hər hansı ifadə təlimat kimi qavranıla
bilmir (prompt injection səthi daralır), və hər blokun nömrəsi mənbəsi ilə
birlikdə göründüyü üçün model dəqiq sitat verə bilir.

Prompt-dakı 4-cü qayda xüsusi olaraq əlavə edilib:

> *Kontekstdəki bloklar bir-birini tamamlaya bilər. Cavabın bir hissəsi bir
> blokda, digər hissəsi başqa blokda ola bilər — belə halda blokları
> birləşdirib tam cavab qur və hər ikisinə istinad et.*

Bu, chunk sərhədi ilə bölünmüş faktların birləşdirilməsi üçündür.

## Anti-hallüsinasiya strategiyası

Prompt-a "uydurma" yazmaq tək başına kifayət deyil — model təzyiq altında
yenə də cavab uydura bilir. Ona görə üç müstəqil qat var:

**1. Relevantlıq qapısı — LLM çağırılmadan.**
Ən yüksək oxşarlıq balı `RELEVANCE_THRESHOLD`-dan aşağıdırsa, model
ümumiyyətlə çağırılmır. Mövzudan kənar suallar (məsələn, hava proqnozu) buradaca
kəsilir: uydurma riski sıfır, token xərci sıfır.

**2. Prompt qaydası.**
Kontekstdə cavab yoxdursa, model dəqiq `Sənədlərdə bu suala cavab tapılmadı.`
cümləsini qaytarmalıdır. Bu qat mövzuya **yaxın**, amma sənədlərdə olmayan
sualları tutur — bunları 1-ci qat tuta bilmir, çünki retrieval oxşar mətn
tapır (məsələn, "GraphQL üçün sürət limiti" sualı: sənəddə sürət limitləri var,
GraphQL isə yoxdur).

**3. Sitat yoxlanışı.**
Cavab qəbul edilmir, əgər:
- heç bir `[N]` istinadı yoxdursa → cavab imtinaya çevrilir;
- `[N]` kontekstdə olmayan nömrəyə işarə edirsə → uydurulmuş sitat kimi
  işarələnir və istifadəçiyə xəbərdarlıq göstərilir.

Vacib təfərrüat: **astana yalnız birinci chunk-a deyil, konteksə düşən hər
chunk-a tətbiq olunur.** Əks halda 3-cü və 4-cü chunk-lar (balı 0.28 ola bilər)
prompt-a düşərdi və model onlara "etibarlı" `[3]`, `[4]` istinadı verə bilərdi —
sitat yoxlanışı isə yalnız nömrənin mövcudluğuna baxdığı üçün bunu tuta
bilməzdi. İndi belə chunk-lar prompt-a heç düşmür. Terminalda bu görünür:

```
Çəkilən chunk: 4 (astanadan aşağı 3-i konteksdən çıxarıldı) | ən yüksək oxşarlıq: 0.48 | astana: 0.42
```

İmtina "kor" deyil: sistem ən yaxın 3 sənədin adını və oxşarlıq balını
göstərir ki, istifadəçi sualı yenidən formalaşdıra bilsin.

## Chunk sərhədi problemi və A/B ölçmə

`data/atlas_infra_qeydleri.md` sənədi **qəsdən** elə qurulub ki, bir faktın
subyekti və dəyəri `chunk_size=800` ilə bölmədə iki fərqli chunk-a düşsün:

> ... İzolyasiya olunmuş kənar keş qovşağı `atlas-cache-edge` adlanır, yalnız
> Enterprise planında ayrılır və onun **maksimum yaddaş limiti aşağıda ayrıca
> göstərilmişdir.** ⟵ *chunk 1 burada bitir*
>
> **Həmin limit 128 GB-dır** və bu həddi artırmaq üçün ... ⟵ *chunk 2 burada başlayır*

`overlap=0` olduqda:
- chunk 1-də qovşağın **adı** var, **dəyər yoxdur**
- chunk 2-də **dəyər** var, amma qovşağın **adı yoxdur** → sualla oxşarlığı
  aşağı düşür və chunk sıralamada aşağı yerə keçir

`overlap=200` olduqda chunk 2 əvvəlki chunk-ın son 200 simvolunu daşıyır, yəni
qovşağın adı ilə limit dəyəri **eyni chunk-da** birləşir.

Bu iddia deyil, ölçülür — `python -m rag.cli eval` eyni sualı iki ayrı indeksdə
işlədir və nəticəni cədvəl kimi verir (aşağıda, həmçinin `logs/eval_run.md`).

**Ölçmə iki `k` dəyəri ilə aparılır və bu vacibdir.** Nümunə korpus cəmi
19 chunk-dır; `k=4` bütün bazanın ~20%-ini çəkir. Belə geniş pəncərədə sərhəddə
qopmuş fraqment təsadüfən 4-cü yerdə retrieval-a düşür və overlap-ın təsiri
görünmür — ölçmə real şəraiti əks etdirmir. `k=2` real korpusdakı seçiciliyi
təqlid edir və dəyişənin təsirini təcrid edir. Hər ikisi hesabatda göstərilir.

## Qiymətləndirmə nəticələri

Aşağıdakı rəqəmlər `python -m rag.cli eval` komandasının həqiqi çıxışıdır.
Tam hesabat (hər sualın cavabı və mənbələri ilə): [`logs/eval_run.md`](logs/eval_run.md).

### Davranış testləri — 11/11 uğurlu

| Nəticə | Kateqoriya | Test | Oxşarlıq | Sistemin davranışı |
|---|---|---|---|---|
| PASS | normal | `normal_mezuniyyet` | 0.64 | cavab + mənbə istinadı |
| PASS | normal | `normal_telim_budcesi` | 0.50 | cavab + mənbə istinadı |
| PASS | normal | `normal_rate_limit_pro` | 0.65 | cavab + mənbə istinadı |
| PASS | normal | `normal_sla_enterprise` | 0.52 | cavab + mənbə istinadı |
| PASS | normal | `disambiguation_pro_sla` | 0.48 | doğru SLA seçildi (99.9, 99.95 deyil) |
| PASS | **boundary** | `boundary_cache_yaddas_limiti` | 0.58 | chunk sərhədində bölünmüş fakt tapıldı |
| PASS | **pdf_boundary** | `pdf_sehife_serhedi_ezamiyyet` | 0.57 | PDF səhifə sərhədində bölünmüş fakt tapıldı |
| PASS | out_of_scope | `out_of_scope_sirket_geliri` | 0.60 | imtina — **2-ci qat** (`model_refused`) |
| PASS | out_of_scope | `out_of_scope_graphql_limiti` | 0.62 | imtina — **2-ci qat** (`model_refused`) |
| PASS | out_of_scope | `out_of_scope_bas_direktor` | 0.38 | imtina — **1-ci qat** (`low_relevance`) |
| PASS | out_of_scope | `out_of_scope_tamamile_kenar` | 0.37 | imtina — **1-ci qat** (`low_relevance`) |

Ən vacib müşahidə imtina sütunundadır: **hər iki qat işə düşüb və hər biri
fərqli tip sualı tutub.** Aşağı oxşarlıqlı suallar (0.37, 0.38) LLM-ə heç
göndərilməyib. Yüksək oxşarlıqlı, amma sənəddə cavabı olmayan suallar
(0.60, 0.62) yalnız modelin özü tərəfindən rədd edilib — bunları heç bir
astana tuta bilməzdi. Tək qatlı sistem bu dörd sualdan ikisində uğursuz olardı.

Bundan əlavə `pytest -q` ilə işləyən **25 vahid test** var; onlar API açarı və
şəbəkə tələb etmir və chunking, səhifə uyğunlaşdırması, sitat çıxarışı, imtina
aşkarlanması və konfiqurasiya validasiyasını yoxlayır.

### Astananın kalibrasiyası — `0.42` niyə?

Astana təxminlə deyil, ölçmə ilə seçilib. Bütün test sualları üçün top-1
oxşarlıq balı ölçülüb (əlavə olaraq mövzudan tamamilə kənar 3 nəzarət sualı):

| Sual tipi | Bal aralığı | Say |
|---|---|---|
| Sənədlərdə cavabı olan suallar | **0.480 – 0.650** | 7 |
| Mövzudan kənar suallar (hava, futbol, resept, Python, valyuta, rəhbərlik) | **0.288 – 0.379** | 6 |

İki qrup arasında boşluq var: `0.379` ilə `0.480`. Astana bu boşluğa, `0.42`-yə
qoyulub — aşağıya 0.041, yuxarıya 0.060 marja qalır.

Bu 13 ölçmədən çıxarılmış ilkin kalibrasiyadır, statistik cəhətdən təsdiqlənmiş
dəyər deyil. Yeni sənəd toplusu üçün ölçmə təkrarlanmalıdır.

Diqqət: mövzuya **yaxın** out-of-scope suallar (GraphQL limiti — 0.62,
şirkət gəliri — 0.60) bu aralığa düşmür və qəsdən 1-ci qatdan keçirilir.
Onları tutmaq üçün astananı 0.65-ə qaldırmaq lazım gələrdi ki, bu da real
sualların yarısını bloklayardı. Məhz buna görə 2-ci qat mövcuddur.

### A/B: chunk overlap-ın sərhəd sualına təsiri

Eyni sənədlər, eyni sual, eyni model — yalnız `chunk_overlap` və `k` dəyişir.
*Fakt çəkildi?* sütunu gözlənilən dəyərin (`128 GB`) çəkilmiş chunk-ların hər
hansı birində olub-olmadığını göstərir, yəni uğursuzluğun məhz **retrieval**
mərhələsində baş verdiyini sübut edir.

| Variant | k | Chunk sayı | Nəticə | Oxşarlıq | Fakt çəkildi? |
|---|---|---|---|---|---|
| overlap=0 | 2 | 15 | **FAIL** | 0.54 | **XEYR** |
| overlap=0 | 4 | 15 | **FAIL** | 0.54 | **XEYR** |
| overlap=200 | 2 | 19 | PASS | 0.58 | bəli |
| overlap=200 | 4 | 19 | PASS | 0.58 | bəli |

Overlap-sız indeks faktı **ümumiyyətlə çəkə bilmir** — qovşağın adı bir
chunk-da, dəyəri isə başqa chunk-da qaldığı üçün heç biri sualla kifayət qədər
oxşamır. `k`-nı 4-ə qaldırmaq da kömək etmir. Overlap ilə eyni sual həm daha
yüksək bal alır (0.54 → 0.58), həm də düzgün cavablanır.

Ölçmə iki `k` dəyəri ilə aparılır, çünki kiçik korpusda `k` böyük olduqda
qopmuş fraqment təsadüfən retrieval-a düşüb problemi maskalaya bilər. `k=2`
real korpusdakı seçiciliyi təqlid edir.

### PDF səhifə sərhədi — ayrıca və daha gizli problem

Chunk sərhədinin PDF-ə xas bir versiyası var və o, standart LangChain axınında
səssizcə baş verir:

`PyPDFLoader` hər səhifə üçün **ayrıca sənəd obyekti** qaytarır,
`split_documents()` isə hər sənədi **müstəqil** bölür. Nəticədə `chunk_overlap`
konfiqurasiya edilsə belə, overlap səhifə sərhədini **keçmir**. Fakt bir
səhifənin sonunda başlayıb növbəti səhifədə bitirsə, heç bir chunk onu bütöv
saxlamır.

Bu, ölçülmüş nəticədir:

```
Səhifələr ayrı sənəd kimi:      subyekt və dəyəri birlikdə saxlayan chunk: 0
Səhifələr birləşdirildikdən sonra: 1
```

Həll: bir faylın bütün səhifələri əvvəlcə birləşdirilir, bölmə isə bütöv mətn
üzərində aparılır (`rag/ingest.py`). Səhifə nömrələri itmir — hər səhifənin
mətndəki başlanğıc mövqeyi yadda saxlanılır və chunk-ın mövqeyi ikili axtarışla
səhifəyə uyğunlaşdırılır, sitatda düzgün səhifə göstərilir.

Səhifələr **tək** sətir keçidi ilə birləşdirilir, `\n\n` ilə yox. Səbəb: `\n\n`
splitter üçün ən yüksək prioritetli ayırıcıdır, yəni səhifə sərhədi demək olar
həmişə kəsmə nöqtəsinə çevrilərdi — problemi azaltmaq əvəzinə artırardıq.

`data/sirket_qaydalari.pdf` sənədində bir fakt qəsdən səhifə sərhədinə salınıb
və `pdf_sehife_serhedi_ezamiyyet` testi bu düzəlişi qoruyur.

## Nümunə sorğu/cavab log-ları

Tam sessiya (indeksləmə, 6 sorğu, hər üç imtina qatı, vahid testlər):
[`logs/sample_session.md`](logs/sample_session.md). Aşağıda əsas fraqmentlər.

### Normal sual — mənbə istinadı ilə cavab

```console
$ python -m rag.cli ask "İllik ödənişli məzuniyyət neçə iş günüdür?"

SUAL: İllik ödənişli məzuniyyət neçə iş günüdür?
----------------------------------------------------------------------
İllik ödənişli məzuniyyət 21 iş günüdür [1].

MƏNBƏLƏR:
  [1] sirket_qaydalari.pdf — səhifə 1, chunk #2 (oxşarlıq: 0.64)

Çəkilən chunk: 4 | ən yüksək oxşarlıq: 0.64 | astana: 0.42
```

### Sərhəd sualı — cavab iki chunk arasında bölünüb

```console
$ python -m rag.cli ask "atlas-cache-edge qovşağının maksimum yaddaş limiti nə qədərdir?"

SUAL: atlas-cache-edge qovşağının maksimum yaddaş limiti nə qədərdir?
----------------------------------------------------------------------
`atlas-cache-edge` qovşağının maksimum yaddaş limiti 128 GB-dır [1].

MƏNBƏLƏR:
  [1] atlas_infra_qeydleri.md — mətn faylı, chunk #2 (oxşarlıq: 0.58)

Çəkilən chunk: 4 | ən yüksək oxşarlıq: 0.58 | astana: 0.42
```

Çəkilən `chunk #2` məhz overlap sayəsində həm qovşağın adını, həm də limit
dəyərini bir yerdə saxlayır — `--show-chunks` ilə bunu görmək olar
([tam çıxış](logs/sample_session.md)).

### PDF səhifə sərhədi — fakt iki səhifə arasında bölünüb

```console
$ python -m rag.cli ask "Xarici ezamiyyətlərdə gündəlik yemək xərci limiti nə qədərdir?"

SUAL: Xarici ezamiyyətlərdə gündəlik yemək xərci limiti nə qədərdir?
----------------------------------------------------------------------
Xarici ezamiyyətlərdə gündəlik yemək xərci limiti 95 AZN təşkil edir [4].

MƏNBƏLƏR:
  [4] sirket_qaydalari.pdf — səhifə 1, chunk #4 (oxşarlıq: 0.45)

Çəkilən chunk: 4 | ən yüksək oxşarlıq: 0.57 | astana: 0.42
```

Bu faktın subyekti PDF-in 1-ci səhifəsinin sonunda, dəyəri isə 2-ci səhifənin
əvvəlindədir. Standart `PyPDFLoader` + `split_documents()` axınında bu fakt
bərpaolunmaz şəkildə iki chunk-a bölünürdü.

### Ayırd etmə — yaxın dəyərlərdən doğrusunu seçmək

Sənəddə həm Pro (99.9%), həm Enterprise (99.95%) SLA-sı var və hər ikisi eyni
chunk-dadır:

```console
$ python -m rag.cli ask "Pro planı üçün aylıq SLA əlçatanlıq göstəricisi neçə faizdir?"

SUAL: Pro planı üçün aylıq SLA əlçatanlıq göstəricisi neçə faizdir?
----------------------------------------------------------------------
Pro planı üçün aylıq SLA əlçatanlıq göstəricisi 99.9%-dir [1].

MƏNBƏLƏR:
  [1] atlas_api_senedi.md — mətn faylı, chunk #5 (oxşarlıq: 0.48)

Çəkilən chunk: 4 (astanadan aşağı 3-i konteksdən çıxarıldı) | ən yüksək oxşarlıq: 0.48 | astana: 0.42
```

### Sənədlərdə olmayan sual — 2-ci qat (model imtina edir)

Sənədlərdə sürət limitləri var, GraphQL isə yoxdur. Oxşarlıq yüksəkdir (0.62),
yəni astana bunu tuta bilmir:

```console
$ python -m rag.cli ask "Atlas Gateway-də GraphQL sorğuları üçün ayrıca sürət limiti nə qədərdir?"

SUAL: Atlas Gateway-də GraphQL sorğuları üçün ayrıca sürət limiti nə qədərdir?
----------------------------------------------------------------------
Sənədlərdə bu suala cavab tapılmadı.

Ən yaxın sənədlər (cavab üçün kifayət etmədi):
  - atlas_infra_qeydleri.md (oxşarlıq: 0.62)
  - atlas_api_senedi.md (oxşarlıq: 0.59)
  - atlas_api_senedi.md (oxşarlıq: 0.59)

Status: İMTİNA — Model kontekstdə cavab tapmadı

Çəkilən chunk: 4 | ən yüksək oxşarlıq: 0.62 | astana: 0.42
```

### Mövzudan kənar sual — 1-ci qat (LLM ümumiyyətlə çağırılmır)

```console
$ python -m rag.cli ask "Bakıda sabah hava necə olacaq?"

SUAL: Bakıda sabah hava necə olacaq?
----------------------------------------------------------------------
Sənədlərdə bu suala cavab tapılmadı.

Ən yaxın sənədlər (cavab üçün kifayət etmədi):
  - atlas_infra_qeydleri.md (oxşarlıq: 0.37)
  - atlas_infra_qeydleri.md (oxşarlıq: 0.36)
  - sirket_qaydalari.pdf, səhifə 1 (oxşarlıq: 0.32)

Status: İMTİNA — Oxşarlıq astanadan aşağı — LLM çağırılmadı

Çəkilən chunk: 4 | ən yüksək oxşarlıq: 0.37 | astana: 0.42
```

Burada model çağırılmadığı üçün nə hallüsinasiya riski var, nə də token xərci.

## Məhdudiyyətlər və növbəti addımlar

Layihə şüurlu şəkildə sadə saxlanılıb. Real produksiya üçün növbəti addımlar:

- **Hibrid axtarış** — dense vektor + BM25 açar söz axtarışının birləşməsi.
  Xüsusi adlar və kodlar (`atlas-cache-edge`, xəta kodları) üçün vektor
  axtarışı tək başına zəifdir.
- **Reranking** — top-20 çəkib cross-encoder ilə top-4-ə endirmək; kontekst
  keyfiyyətini artırır.
- **Söhbət yaddaşı** — hazırda hər sual müstəqildir; "bəs onu necə artırmaq
  olar?" tipli davam sualları üçün sualın yenidən yazılması (query rewriting)
  lazımdır.
- **Skan edilmiş PDF-lər** — hazırkı loader mətn qatı olan PDF-lərlə işləyir;
  şəkil formatındakı sənədlər üçün OCR qatı əlavə edilməlidir.
- **Astana dəyərinin avtomatik kalibrasiyası** — `0.42` bu sənəd toplusu üzərində
  seçilib; yeni korpus üçün etiketlənmiş sual dəsti ilə yenidən kalibrlənməlidir.
- **RAGAS metrikaları** — faithfulness və context recall göstəricilərinin
  müntəzəm ölçülməsi.

### Bilinən məhdudiyyətlər

- **Sitat yoxlanışı məzmuna deyil, indeksə baxır.** `[2]` istinadı yalnız 2-ci
  blokun konteksdə OLDUĞUNU təsdiqləyir; həmin blokun mətninin cavabdakı
  konkret iddianı doğrudan dəstəklədiyini yoxlamır. Model doğru blokdan səhv
  rəqəm götürsə, üç qatın heç biri bunu tutmur. Tam həll üçün iddia səviyyəsində
  faithfulness yoxlaması (məs. RAGAS) lazımdır.
- **Astana yaxın sualları ayırd etmir.** Ölçmə göstərir ki, mövzuya yaxın,
  amma sənəddə cavabı olmayan suallar (0.60, 0.62) real suallardan daha yüksək
  bal ala bilir. Belə halda yeganə müdafiə 2-ci qatdır — yəni modelin təlimata
  əməl etməsi. Bu, dizaynın ən nazik yeridir və qəsdən README-də açıq yazılıb.
- **RAG korpusa etibar edir.** Kontekst ayırıcıları chunk mətnindən təmizlənir,
  lakin sənədin özündə yerləşdirilmiş təlimat xarakterli mətnə qarşı tam
  müdafiə yoxdur. Etibarsız mənbələrdən sənəd qəbul edilirsə, əlavə yoxlama
  qatı lazımdır.
- **Skan edilmiş PDF-lər dəstəklənmir** — mətn qatı olmayan sənədlər üçün OCR
  tələb olunur.

## Lisenziya

MIT
