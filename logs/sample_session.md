# Nümunə sessiya log-ları

Aşağıdakı çıxışlar həqiqi terminal sessiyasından götürülüb (redaktə edilməyib).

Konfiqurasiya: `gpt-4o-mini` · `text-embedding-3-small` · `chunk_size=800` ·
`chunk_overlap=200` · `top_k=4` · `relevance_threshold=0.42`

---

## 1. Sənədlərin indekslənməsi

```console
$ python -m rag.cli ingest --path data/ --reset
Sənədlər yüklənir: data
Chunking (ölçü=800, overlap=200)...
Mövcud kolleksiya silinir...
Embedding modeli: text-embedding-3-small

============================================================
INGEST TAMAMLANDI
============================================================
Fayl sayı               : 3
  - atlas_api_senedi.md (7 chunk)
  - atlas_infra_qeydleri.md (5 chunk)
  - sirket_qaydalari.pdf (7 chunk)
Yüklənən səhifə         : 4
Yaranan chunk           : 19
Chunk ölçüsü (min/orta/maks): 172 / 612.1 / 788 simvol
Bazaya yazılan (yeni)   : 19
Atlanan (artıq mövcud)  : 0
Kolleksiyada cəmi       : 19
Saxlama yeri            : storage/chroma
```

Təkrar `ingest` dəyişməyən sənədləri yenidən embed etmir:

```console
$ python -m rag.cli ingest --path data/
Yüklənən səhifə         : 4
Yaranan chunk           : 19
Chunk ölçüsü (min/orta/maks): 172 / 612.1 / 788 simvol
Bazaya yazılan (yeni)   : 0
Atlanan (artıq mövcud)  : 19
Kolleksiyada cəmi       : 19
Saxlama yeri            : storage/chroma
```

---

## 2. Normal suallar — cavab sənədlərdə var

```console
$ python -m rag.cli ask "İllik ödənişli məzuniyyət neçə iş günüdür?"

SUAL: İllik ödənişli məzuniyyət neçə iş günüdür?
----------------------------------------------------------------------
İllik ödənişli məzuniyyət 21 iş günüdür [1].

MƏNBƏLƏR:
  [1] sirket_qaydalari.pdf — səhifə 1, chunk #2 (oxşarlıq: 0.64)

Çəkilən chunk: 4 | ən yüksək oxşarlıq: 0.64 | astana: 0.42
```

Yaxın dəyərlərin ayırd edilməsi — sənəddə həm Pro (99.9%), həm Enterprise
(99.95%) SLA-sı var və hər ikisi eyni chunk-dadır:

```console
$ python -m rag.cli ask "Pro planı üçün aylıq SLA əlçatanlıq göstəricisi neçə faizdir?"

SUAL: Pro planı üçün aylıq SLA əlçatanlıq göstəricisi neçə faizdir?
----------------------------------------------------------------------
Pro planı üçün aylıq SLA əlçatanlıq göstəricisi 99.9%-dir [1].

MƏNBƏLƏR:
  [1] atlas_api_senedi.md — mətn faylı, chunk #5 (oxşarlıq: 0.48)

Çəkilən chunk: 4 (astanadan aşağı 3-i konteksdən çıxarıldı) | ən yüksək oxşarlıq: 0.48 | astana: 0.42
```

---

## 3. Sərhəd sualı — cavab iki chunk arasında bölünüb

`atlas_infra_qeydleri.md` sənədində bu fakt qəsdən chunk sərhədinə salınıb.

```console
$ python -m rag.cli ask "atlas-cache-edge qovşağının maksimum yaddaş limiti nə qədərdir?" --show-chunks

SUAL: atlas-cache-edge qovşağının maksimum yaddaş limiti nə qədərdir?
----------------------------------------------------------------------
atlas-cache-edge qovşağının maksimum yaddaş limiti 128 GB-dır [1].

MƏNBƏLƏR:
  [1] atlas_infra_qeydleri.md — mətn faylı, chunk #2 (oxşarlıq: 0.58)

Çəkilən chunk: 4 | ən yüksək oxşarlıq: 0.58 | astana: 0.42

ÇƏKİLƏN CHUNK-LAR:

[1] atlas_infra_qeydleri.md — mətn faylı, chunk #2 (oxşarlıq: 0.58)
  İzolyasiya olunmuş kənar keş qovşağı `atlas-cache-edge` adlanır, yalnız Enterprise planında ayrılır və onun maksimum yaddaş limiti aşağıda ayrıca göstərilmişdir. Həmin limit 128 GB-dır və bu həddi artırmaq üçün müqaviləyə ayrıca əlavə imzalanmalıdır. Yaddaş istifadəsi 85 faizi keçdikdə əməliyyat komandasına avtomatik xəbərdarlıq göndərilir və köhnə açarlar LRU siyasəti ilə silinməyə başlayır. Moni...

[2] atlas_infra_qeydleri.md — mətn faylı, chunk #1 (oxşarlıq: 0.54)
  Atlas Gateway-in produksiya mühiti üç ayrı regionda yerləşdirilib və hər regionda eyni komponent dəsti təkrarlanır. Şəbəkə qatında bütün daxili trafik xüsusi VPC daxilində saxlanılır, xarici trafik isə yalnız yük balanslaşdırıcı üzərindən keçir. Yük balanslaşdırıcı üçün sağlamlıq yoxlaması hər beş saniyədən bir icra olunur və ardıcıl üç uğursuz yoxlamadan sonra qovşaq rotasiyadan çıxarılır. Keş qa...

[3] atlas_infra_qeydleri.md — mətn faylı, chunk #0 (oxşarlıq: 0.47)
  # Atlas Gateway — İnfrastruktur Qeydləri

Bu sənəd əməliyyat komandası üçün hazırlanıb və produksiya mühitinin şəbəkə,
keş, monitorinq və ehtiyat nüsxə qatlarını təsvir edir.

## Produksiya mühitinin təsviri
```

---

## 4. PDF səhifə sərhədi — fakt iki səhifə arasında bölünüb

`sirket_qaydalari.pdf` sənədində subyekt 1-ci səhifənin sonunda, dəyər isə
2-ci səhifənin əvvəlindədir. Səhifələr ingestion zamanı birləşdirildiyi üçün
overlap bu sərhədi də keçir.

```console
$ python -m rag.cli ask "Xarici ezamiyyətlərdə gündəlik yemək xərci limiti nə qədərdir?"

SUAL: Xarici ezamiyyətlərdə gündəlik yemək xərci limiti nə qədərdir?
----------------------------------------------------------------------
Xarici ezamiyyətlərdə gündəlik yemək xərci limiti 95 AZN təşkil edir [4].

MƏNBƏLƏR:
  [4] sirket_qaydalari.pdf — səhifə 1, chunk #4 (oxşarlıq: 0.45)

Çəkilən chunk: 4 | ən yüksək oxşarlıq: 0.57 | astana: 0.42
```

---

## 5. Sənədlərdə olmayan sual — 2-ci müdafiə qatı (modelin imtinası)

Bu sual mövzuya **yaxındır**: sənədlərdə sürət limitləri var, lakin GraphQL
ümumiyyətlə qeyd olunmayıb. Oxşarlıq balı yüksəkdir (0.62), yəni relevantlıq
qapısı bunu tuta bilmir — imtina qərarını model verir.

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

---

## 6. Mövzudan kənar sual — 1-ci müdafiə qatı (LLM ümumiyyətlə çağırılmır)

```console
$ python -m rag.cli ask "Bakıda sabah hava necə olacaq?"

SUAL: Bakıda sabah hava necə olacaq?
----------------------------------------------------------------------
Sənədlərdə bu suala cavab tapılmadı.

Ən yaxın sənədlər (cavab üçün kifayət etmədi):
  - atlas_infra_qeydleri.md (oxşarlıq: 0.37)
  - atlas_infra_qeydleri.md (oxşarlıq: 0.36)
  - sirket_qaydalari.pdf, səhifə 1 (oxşarlıq: 0.31)

Status: İMTİNA — Oxşarlıq astanadan aşağı — LLM çağırılmadı

Çəkilən chunk: 4 | ən yüksək oxşarlıq: 0.37 | astana: 0.42
```

---

## 7. Vahid testlər (API açarı tələb etmir)

```console
$ pytest -q
.........................                                                [100%]
25 passed in 0.36s
```
