# Qiymətləndirmə nəticələri

Tarix: 2026-07-25 02:08  
Model: `gpt-4o-mini` · Embedding: `text-embedding-3-small`  
chunk_size=800 · chunk_overlap=200 · top_k=4 · astana=0.42

## Davranış testləri

| Nəticə | Kateqoriya | Test | Oxşarlıq | İzah |
|---|---|---|---|---|
| PASS | normal | `normal_mezuniyyet` | 0.64 | cavab + 1 mənbə istinadı |
| PASS | normal | `normal_telim_budcesi` | 0.50 | cavab + 1 mənbə istinadı |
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

## Sual → cavab detalları

### `normal_mezuniyyet` — PASS

**Sual:** İllik ödənişli məzuniyyət neçə iş günüdür?

```
İllik ödənişli məzuniyyət 21 iş günüdür [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.64` · astana: `0.42`

Mənbələr:
- [1] sirket_qaydalari.pdf — səhifə 1, chunk #2 (oxşarlıq: 0.64)

### `normal_telim_budcesi` — PASS

**Sual:** Bir əməkdaş üçün illik təlim büdcəsi nə qədərdir?

```
Hər əməkdaş üçün illik təlim və peşəkar inkişaf büdcəsi 1500 AZN təşkil edir [3].
```

Status: `answered` · ən yüksək oxşarlıq: `0.50` · astana: `0.42`

Mənbələr:
- [3] sirket_qaydalari.pdf — səhifə 1, chunk #4 (oxşarlıq: 0.45)

### `normal_rate_limit_pro` — PASS

**Sual:** Atlas API Gateway-in Pro planında dəqiqədə neçə sorğu limiti var?

```
Atlas API Gateway-in Pro planında dəqiqədə 600 sorğu limiti var [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.65` · astana: `0.42`

Mənbələr:
- [1] atlas_api_senedi.md — mətn faylı, chunk #2 (oxşarlıq: 0.65)

### `normal_sla_enterprise` — PASS

**Sual:** Enterprise planı üçün aylıq SLA əlçatanlıq göstəricisi nədir?

```
Enterprise planı üçün aylıq SLA əlçatanlıq göstəricisi 99.95%-dir [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.52` · astana: `0.42`

Mənbələr:
- [1] atlas_api_senedi.md — mətn faylı, chunk #5 (oxşarlıq: 0.52)

### `boundary_cache_yaddas_limiti` — PASS

**Sual:** atlas-cache-edge qovşağının maksimum yaddaş limiti nə qədərdir?

```
atlas-cache-edge qovşağının maksimum yaddaş limiti 128 GB-dır [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.58` · astana: `0.42`

Mənbələr:
- [1] atlas_infra_qeydleri.md — mətn faylı, chunk #2 (oxşarlıq: 0.58)

### `out_of_scope_sirket_geliri` — PASS

**Sual:** TechNova MMC-nin 2019-cu ildəki illik gəliri nə qədər olub?

```
Sənədlərdə bu suala cavab tapılmadı.

Ən yaxın sənədlər (cavab üçün kifayət etmədi):
  - sirket_qaydalari.pdf, səhifə 1 (oxşarlıq: 0.60)
```

Status: `model_refused` · ən yüksək oxşarlıq: `0.60` · astana: `0.42`

### `out_of_scope_bas_direktor` — PASS

**Sual:** Şirkətin baş direktorunun adı nədir?

```
Sənədlərdə bu suala cavab tapılmadı.

Ən yaxın sənədlər (cavab üçün kifayət etmədi):
  - sirket_qaydalari.pdf, səhifə 1 (oxşarlıq: 0.38)
  - atlas_infra_qeydleri.md (oxşarlıq: 0.33)
  - sirket_qaydalari.pdf, səhifə 2 (oxşarlıq: 0.33)
```

Status: `low_relevance` · ən yüksək oxşarlıq: `0.38` · astana: `0.42`

### `out_of_scope_graphql_limiti` — PASS

**Sual:** Atlas Gateway-də GraphQL sorğuları üçün ayrıca sürət limiti nə qədərdir?

```
Sənədlərdə bu suala cavab tapılmadı.

Ən yaxın sənədlər (cavab üçün kifayət etmədi):
  - atlas_infra_qeydleri.md (oxşarlıq: 0.62)
  - atlas_api_senedi.md (oxşarlıq: 0.59)
  - atlas_api_senedi.md (oxşarlıq: 0.59)
```

Status: `model_refused` · ən yüksək oxşarlıq: `0.62` · astana: `0.42`

### `out_of_scope_tamamile_kenar` — PASS

**Sual:** Bakıda sabah hava necə olacaq?

```
Sənədlərdə bu suala cavab tapılmadı.

Ən yaxın sənədlər (cavab üçün kifayət etmədi):
  - atlas_infra_qeydleri.md (oxşarlıq: 0.37)
  - atlas_infra_qeydleri.md (oxşarlıq: 0.36)
  - sirket_qaydalari.pdf, səhifə 1 (oxşarlıq: 0.31)
```

Status: `low_relevance` · ən yüksək oxşarlıq: `0.37` · astana: `0.42`

### `pdf_sehife_serhedi_ezamiyyet` — PASS

**Sual:** Xarici ezamiyyətlərdə gündəlik yemək xərci limiti nə qədərdir?

```
Xarici ezamiyyətlərdə gündəlik yemək xərci limiti 95 AZN təşkil edir [4].
```

Status: `answered` · ən yüksək oxşarlıq: `0.57` · astana: `0.42`

Mənbələr:
- [4] sirket_qaydalari.pdf — səhifə 1, chunk #4 (oxşarlıq: 0.45)

### `disambiguation_pro_sla` — PASS

**Sual:** Pro planı üçün aylıq SLA əlçatanlıq göstəricisi neçə faizdir?

```
Pro planı üçün aylıq SLA əlçatanlıq göstəricisi 99.9%-dir [1].
```

Status: `answered` · ən yüksək oxşarlıq: `0.48` · astana: `0.42`

Mənbələr:
- [1] atlas_api_senedi.md — mətn faylı, chunk #5 (oxşarlıq: 0.48)

## A/B: chunk overlap-ın sərhəd sualına təsiri

Eyni sənədlər, eyni sual — yalnız `chunk_overlap` və `k` dəyişir.
*Fakt çəkildi?* sütunu gözlənilən dəyərin çəkilmiş chunk-ların hər hansı
birində olub-olmadığını göstərir, yəni uğursuzluğun retrieval mərhələsində
baş verdiyini təsdiqləyir.

| Variant | k | Chunk sayı | Nəticə | Oxşarlıq | Fakt çəkildi? | Cavab (qısaldılmış) |
|---|---|---|---|---|---|---|
| overlap=0 (overlap-sız) | 2 | 15 | FAIL | 0.54 | **XEYR** | Sənədlərdə bu suala cavab tapılmadı.  Ən yaxın sənədlər (cavab üçün kifayət etmədi):   - atlas_infra_qeydleri.md (oxşarlıq: 0.54)   - atlas_infra_qeyd |
| overlap=0 (overlap-sız) | 4 | 15 | FAIL | 0.54 | **XEYR** | Sənədlərdə bu suala cavab tapılmadı.  Ən yaxın sənədlər (cavab üçün kifayət etmədi):   - atlas_infra_qeydleri.md (oxşarlıq: 0.54)   - atlas_infra_qeyd |
| overlap=200 (layihənin strategiyası) | 2 | 19 | PASS | 0.58 | bəli | atlas-cache-edge qovşağının maksimum yaddaş limiti 128 GB-dır [1]. |
| overlap=200 (layihənin strategiyası) | 4 | 19 | PASS | 0.58 | bəli | atlas-cache-edge qovşağının maksimum yaddaş limiti 128 GB-dır [1]. |
