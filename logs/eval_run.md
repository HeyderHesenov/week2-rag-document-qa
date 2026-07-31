# Qiymətləndirmə nəticələri

Tarix: 2026-07-31 20:11  
Model: `gpt-4o-mini` · Embedding: `text-embedding-3-small`  
chunk_size=800 · chunk_overlap=200 · top_k=4 · astana=0.42 · hibrid=bəli · grounding=`strict`

## Davranış testləri

| Nəticə | Kateqoriya | Test | Oxşarlıq | İzah |
|---|---|---|---|---|
| PASS | normal | `normal_mezuniyyet` | 0.64 | cavab + 1 mənbə istinadı |
| PASS | normal | `normal_telim_budcesi` | 0.47 | cavab + 1 mənbə istinadı |
| PASS | normal | `normal_rate_limit_pro` | 0.65 | cavab + 1 mənbə istinadı |
| PASS | normal | `normal_sla_enterprise` | 0.52 | cavab + 1 mənbə istinadı |
| PASS | boundary | `boundary_cache_yaddas_limiti` | 0.58 | cavab + 1 mənbə istinadı |
| PASS | out_of_scope | `out_of_scope_sirket_geliri` | 0.60 | imtina (model_refused) |
| PASS | out_of_scope | `out_of_scope_bas_direktor` | 0.38 | imtina (low_relevance) |
| PASS | out_of_scope | `out_of_scope_graphql_limiti` | 0.62 | imtina (model_refused) |
| PASS | out_of_scope | `out_of_scope_tamamile_kenar` | 0.37 | imtina (low_relevance) |
| PASS | pdf_boundary | `pdf_sehife_serhedi_ezamiyyet` | 0.57 | cavab + 1 mənbə istinadı |
| PASS | normal | `disambiguation_pro_sla` | 0.48 | cavab + 1 mənbə istinadı |

**11/11 test uğurlu**

## Retrieval keyfiyyəti

Bu ölçmə LLM-dən və qapıdan asılı deyil: dəstəkləyici chunk-ın
çəkilmiş ilk 5 nəticə arasında neçənci sırada
olduğuna baxılır.

| Rejim | Sual sayı | Recall@1 | Recall@3 | Recall@k | MRR |
|---|---|---|---|---|---|
| dense | 7 | 0.71 | 0.86 | 1.00 | 0.80 |
| hibrid | 7 | 0.86 | 1.00 | 1.00 | 0.93 |

Sual üzrə sıra:

| Test | Sıra (hibrid) |
|---|---|
| `normal_mezuniyyet` | 1 |
| `normal_telim_budcesi` | 1 |
| `normal_rate_limit_pro` | 1 |
| `normal_sla_enterprise` | 1 |
| `boundary_cache_yaddas_limiti` | 1 |
| `pdf_sehife_serhedi_ezamiyyet` | 2 |
| `disambiguation_pro_sla` | 1 |

## Sual → cavab detalları

### `normal_mezuniyyet` — PASS

**Sual:** İllik ödənişli məzuniyyət neçə iş günüdür?

```
İllik ödənişli məzuniyyət 21 iş günüdür [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.64` · astana: `0.42` · cəhd: `1`

Mənbələr:
- [1] sirket_qaydalari.pdf — səhifə 1, chunk #2 (oxşarlıq: 0.64)

### `normal_telim_budcesi` — PASS

**Sual:** Bir əməkdaş üçün illik təlim büdcəsi nə qədərdir?

```
Hər əməkdaş üçün illik təlim və peşəkar inkişaf büdcəsi 1500 AZN təşkil edir [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.47` · astana: `0.42` · cəhd: `1`

Mənbələr:
- [1] sirket_qaydalari.pdf — səhifə 1, chunk #4 (oxşarlıq: 0.45)

### `normal_rate_limit_pro` — PASS

**Sual:** Atlas API Gateway-in Pro planında dəqiqədə neçə sorğu limiti var?

```
Atlas API Gateway-in Pro planında dəqiqədə 600 sorğu limiti var [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.65` · astana: `0.42` · cəhd: `1`

Mənbələr:
- [1] atlas_api_senedi.md — mətn faylı, chunk #2 (oxşarlıq: 0.65)

### `normal_sla_enterprise` — PASS

**Sual:** Enterprise planı üçün aylıq SLA əlçatanlıq göstəricisi nədir?

```
Enterprise planı üçün aylıq SLA əlçatanlıq göstəricisi 99.95%-dir [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.52` · astana: `0.42` · cəhd: `1`

Mənbələr:
- [1] atlas_api_senedi.md — mətn faylı, chunk #5 (oxşarlıq: 0.52)

### `boundary_cache_yaddas_limiti` — PASS

**Sual:** atlas-cache-edge qovşağının maksimum yaddaş limiti nə qədərdir?

```
atlas-cache-edge qovşağının maksimum yaddaş limiti 128 GB-dır [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.58` · astana: `0.42` · cəhd: `1`

Mənbələr:
- [1] atlas_infra_qeydleri.md — mətn faylı, chunk #2 (oxşarlıq: 0.58)

### `out_of_scope_sirket_geliri` — PASS

**Sual:** TechNova MMC-nin 2019-cu ildəki illik gəliri nə qədər olub?

```
Sənədlərdə bu suala cavab tapılmadı.

Sualı sənəddəki terminlərlə yenidən ifadə etməyi sınayın və ya sənəd toplusunu genişləndirin.
```

Status: `model_refused` · ən yüksək oxşarlıq: `0.60` · astana: `0.42` · cəhd: `1`

### `out_of_scope_bas_direktor` — PASS

**Sual:** Şirkətin baş direktorunun adı nədir?

```
Sənədlərdə bu suala cavab tapılmadı.

Sualı sənəddəki terminlərlə yenidən ifadə etməyi sınayın və ya sənəd toplusunu genişləndirin.
```

Status: `low_relevance` · ən yüksək oxşarlıq: `0.38` · astana: `0.42` · cəhd: `0`

### `out_of_scope_graphql_limiti` — PASS

**Sual:** Atlas Gateway-də GraphQL sorğuları üçün ayrıca sürət limiti nə qədərdir?

```
Sənədlərdə bu suala cavab tapılmadı.

Sualı sənəddəki terminlərlə yenidən ifadə etməyi sınayın və ya sənəd toplusunu genişləndirin.
```

Status: `model_refused` · ən yüksək oxşarlıq: `0.62` · astana: `0.42` · cəhd: `1`

### `out_of_scope_tamamile_kenar` — PASS

**Sual:** Bakıda sabah hava necə olacaq?

```
Sənədlərdə bu suala cavab tapılmadı.

Sualı sənəddəki terminlərlə yenidən ifadə etməyi sınayın və ya sənəd toplusunu genişləndirin.
```

Status: `low_relevance` · ən yüksək oxşarlıq: `0.37` · astana: `0.42` · cəhd: `0`

### `pdf_sehife_serhedi_ezamiyyet` — PASS

**Sual:** Xarici ezamiyyətlərdə gündəlik yemək xərci limiti nə qədərdir?

```
Xarici ezamiyyətlərdə gündəlik yemək xərci limiti 95 AZN təşkil edir [2].
```

Status: `answered` · ən yüksək oxşarlıq: `0.57` · astana: `0.42` · cəhd: `1`

Mənbələr:
- [2] sirket_qaydalari.pdf — səhifə 1, chunk #4 (oxşarlıq: 0.45)

### `disambiguation_pro_sla` — PASS

**Sual:** Pro planı üçün aylıq SLA əlçatanlıq göstəricisi neçə faizdir?

```
Pro planı üçün aylıq SLA əlçatanlıq göstəricisi 99.9%-dir [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.48` · astana: `0.42` · cəhd: `1`

Mənbələr:
- [1] atlas_api_senedi.md — mətn faylı, chunk #5 (oxşarlıq: 0.48)

## A/B: chunk overlap-ın sərhəd sualına təsiri

Eyni sənədlər, eyni sual — yalnız `chunk_overlap` və `k` dəyişir.
*Fakt çəkildi?* sütunu gözlənilən dəyərin çəkilmiş chunk-ların hər hansı
birində olub-olmadığını göstərir, yəni uğursuzluğun retrieval mərhələsində
baş verdiyini təsdiqləyir.

| Variant | k | Chunk sayı | Nəticə | Oxşarlıq | Recall@k | Fakt çəkildi? | Cavab (qısaldılmış) |
|---|---|---|---|---|---|---|---|
| overlap=0 (overlap-sız) | 2 | 15 | FAIL | 0.55 | 0.00 | **XEYR** | Sənədlərdə bu suala cavab tapılmadı.  Sualı sənəddəki terminlərlə yenidən ifadə etməyi sınayın və ya sənəd toplusunu genişləndirin. |
| overlap=0 (overlap-sız) | 4 | 15 | FAIL | 0.55 | 0.00 | **XEYR** | Sənədlərdə bu suala cavab tapılmadı.  Sualı sənəddəki terminlərlə yenidən ifadə etməyi sınayın və ya sənəd toplusunu genişləndirin. |
| overlap=200 (layihənin strategiyası) | 2 | 19 | PASS | 0.58 | 1.00 | bəli | atlas-cache-edge qovşağının maksimum yaddaş limiti 128 GB-dır [1]. |
| overlap=200 (layihənin strategiyası) | 4 | 19 | PASS | 0.58 | 1.00 | bəli | atlas-cache-edge qovşağının maksimum yaddaş limiti 128 GB-dır [1]. |
