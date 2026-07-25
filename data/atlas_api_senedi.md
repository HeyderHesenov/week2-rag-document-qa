# Atlas API Gateway — Texniki Sənəd

Versiya: 3.2 · Sonuncu yenilənmə: 12 mart 2025

## 1. Ümumi məlumat

Atlas API Gateway TechNova MMC tərəfindən hazırlanmış, mikroservis
arxitekturası üçün nəzərdə tutulmuş idarəetmə qatıdır. Gateway sorğuların
marşrutlaşdırılması, autentifikasiya, sürət limiti və monitorinq funksiyalarını
bir yerdə təqdim edir.

Baza ünvanı: `https://api.atlas.technova.az/v3`

## 2. Autentifikasiya

Bütün sorğular `Authorization` başlığında Bearer token tələb edir:

```
Authorization: Bearer <API_TOKEN>
```

Token-lər idarəetmə panelindən yaradılır və defolt olaraq 90 gün etibarlıdır.
Etibarlılıq müddəti bitmiş token `401 Unauthorized` qaytarır. Token-in
etibarlılığını uzatmaq üçün `POST /auth/refresh` endpoint-indən istifadə edilir;
bu əməliyyat gündə maksimum 5 dəfə icra oluna bilər.

Servis-servis əlaqəsi üçün mTLS dəstəklənir, lakin bu funksiya yalnız
Enterprise planında aktivdir.

## 3. Sürət limitləri (rate limit)

Sürət limiti hər API token üzrə ayrıca hesablanır və sürüşən pəncərə
(sliding window) alqoritmi ilə tətbiq olunur.

| Plan | Dəqiqədə sorğu | Gündəlik limit | Eyni vaxtda bağlantı |
|---|---|---|---|
| Free | 60 | 20 000 | 10 |
| Pro | 600 | 500 000 | 100 |
| Enterprise | 6 000 | limitsiz | 1 000 |

Limit aşıldıqda gateway `429 Too Many Requests` və `Retry-After` başlığını
qaytarır. Free planda limit aşımı ardıcıl 3 dəfə təkrarlanarsa, token 15 dəqiqə
müddətinə müvəqqəti bloklanır.

## 4. Əsas endpoint-lər

| Metod | Yol | Təyinat |
|---|---|---|
| GET | `/services` | Qeydiyyatdan keçmiş servislərin siyahısı |
| POST | `/services` | Yeni servisin qeydiyyatı |
| GET | `/services/{id}/health` | Servisin sağlamlıq statusu |
| POST | `/routes` | Yeni marşrut qaydası |
| DELETE | `/routes/{id}` | Marşrutun silinməsi |
| GET | `/metrics` | Prometheus formatında metrikalar |

Səhifələmə `limit` və `cursor` parametrləri ilə aparılır. `limit` üçün maksimum
dəyər 200-dür; daha böyük dəyər göndərilsə, gateway avtomatik olaraq 200-ə
endirir.

## 5. Xəta kodları

| Kod | Məna | Tövsiyə olunan davranış |
|---|---|---|
| 400 | Yanlış sorğu strukturu | Sorğunu düzəldin, təkrar cəhd etməyin |
| 401 | Token yoxdur və ya etibarsızdır | Token-i yeniləyin |
| 403 | İcazə çatışmır | Plan və rolları yoxlayın |
| 429 | Sürət limiti aşılıb | `Retry-After` qədər gözləyin |
| 502 | Yuxarı axın servisi cavab vermir | Eksponensial geri çəkilmə ilə təkrarlayın |
| 503 | Gateway texniki xidmətdədir | Status səhifəsini izləyin |

## 6. Xidmət səviyyəsi (SLA)

- **Free** — SLA öhdəliyi yoxdur, "best effort" rejimində işləyir.
- **Pro** — aylıq 99.9% əlçatanlıq. Pozulduqda aylıq abunənin 10%-i kredit
  şəklində qaytarılır.
- **Enterprise** — aylıq 99.95% əlçatanlıq və 24/7 dəstək. Kritik insidentlərə
  ilk cavab müddəti 30 dəqiqədir.

Planlı texniki xidmət pəncərəsi hər ayın ilk bazar günü 02:00–04:00 (UTC+4)
aralığındadır və SLA hesablamasına daxil edilmir.

## 7. Versiyalaşma və köhnəlmə siyasəti

API versiyası yolda göstərilir (`/v3`). Yeni major versiya buraxıldıqda köhnə
versiya ən azı 6 ay ərzində dəstəklənməyə davam edir. Köhnələn endpoint-lər
cavabda `Deprecation` və `Sunset` başlıqları ilə işarələnir.

Geriyə uyğun olmayan dəyişikliklər yalnız major versiya artımı ilə tətbiq
olunur. Yeni sahələrin (field) əlavə edilməsi geriyə uyğun dəyişiklik sayılır və
minor versiyada da baş verə bilər.
