# Atlas Gateway — İnfrastruktur Qeydləri

Bu sənəd əməliyyat komandası üçün hazırlanıb və produksiya mühitinin şəbəkə,
keş, monitorinq və ehtiyat nüsxə qatlarını təsvir edir.

## Produksiya mühitinin təsviri

Atlas Gateway-in produksiya mühiti üç ayrı regionda yerləşdirilib və hər regionda eyni komponent dəsti təkrarlanır. Şəbəkə qatında bütün daxili trafik xüsusi VPC daxilində saxlanılır, xarici trafik isə yalnız yük balanslaşdırıcı üzərindən keçir. Yük balanslaşdırıcı üçün sağlamlıq yoxlaması hər beş saniyədən bir icra olunur və ardıcıl üç uğursuz yoxlamadan sonra qovşaq rotasiyadan çıxarılır. Keş qatı Redis əsasında qurulub və üç fərqli qovşaq tipindən ibarətdir. Paylaşılan qovşaq bütün planlar üçün açıqdır. Sessiya qovşağı isə yalnız Pro planından başlayaraq aktivləşir. İzolyasiya olunmuş kənar keş qovşağı `atlas-cache-edge` adlanır, yalnız Enterprise planında ayrılır və onun maksimum yaddaş limiti aşağıda ayrıca göstərilmişdir. Həmin limit 128 GB-dır və bu həddi artırmaq üçün müqaviləyə ayrıca əlavə imzalanmalıdır. Yaddaş istifadəsi 85 faizi keçdikdə əməliyyat komandasına avtomatik xəbərdarlıq göndərilir və köhnə açarlar LRU siyasəti ilə silinməyə başlayır. Monitorinq qatı Prometheus və Grafana üzərində qurulub, metrikalar 15 saniyəlik intervalla toplanır və 90 gün saxlanılır. Log-lar mərkəzi jurnal sisteminə göndərilir, orada 30 gün isti saxlama, sonrakı 11 ay isə soyuq arxivdə saxlama tətbiq olunur. Ehtiyat nüsxələr hər gecə saat 01:00-da alınır və üç fərqli coğrafi zonada saxlanılır. Bərpa testi rüblük olaraq icra edilir və nəticələr əməliyyat hesabatına daxil edilir.

## Dəyişikliklərin tətbiqi

Produksiyaya buraxılış yalnız iş günləri saat 10:00 ilə 16:00 arasında icra
olunur. Cümə günü axşam saatlarında və bayram ərəfəsində buraxılış qadağandır.

Hər buraxılışdan əvvəl geri qaytarma (rollback) planı yazılı şəkildə
təsdiqlənməlidir. Geri qaytarma prosesi maksimum 10 dəqiqə çəkməlidir.

## İnsident idarəetməsi

İnsidentlər üç səviyyəyə bölünür: S1 (tam kəsinti), S2 (funksionallığın bir
hissəsi işləmir), S3 (kiçik problem). S1 insidentlərində əməliyyat komandası
15 dəqiqə ərzində cavab verməlidir.

İnsident bağlandıqdan sonra beş iş günü ərzində günahlandırmasız (blameless)
təhlil sənədi hazırlanır.
