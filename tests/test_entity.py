"""Varlık sadakati metriği testleri (src/metrics/entity_faithfulness.py).

Örneklerin hepsi elle yazıldı. Bazıları gerçek hata örneklerinden alındı
(docs/HATA_ORNEKLERI.md: "Feajsa", "Jeremy Raab").
"""
import math

from src.io_utils import load_config
from src.metrics.entity_faithfulness import (
    LEVELS,
    entity_faithfulness,
    entity_rows,
    extract_numbers,
    in_source,
    number_mentions,
    word_forms,
)

# --- kelime biçimleri

def test_word_forms_l0_keeps_suffix_l1_drops_it():
    # L0 eki atmaz, L1 kesme işaretinden sonrasını atar; ikisi de Türkçe küçük harf yapar.
    assert word_forms("Ankara'da TBMM", "L0") == [{"ankara'da"}, {"tbmm"}]
    assert word_forms("Ankara'da TBMM", "L1") == [{"ankara"}, {"tbmm"}]


def test_word_forms_curly_apostrophe():
    # Haberlerde düz (') yerine kıvrık (’) kesme de geçiyor; ikisi aynı işlem görmeli.
    assert word_forms("Fenerbahçe’nin", "L1") == [{"fenerbahçe"}]


def test_word_forms_l2_adds_lemma():
    # L2: L1 hali + zeyrek kökü. "Bakanlığınca" kesmesiz ek alıyor, kökü "bakanlık".
    forms = word_forms("Bakanlığınca", "L2")
    assert "bakanlığınca" in forms[0] and "bakanlık" in forms[0]


# --- haberde var mı?

def test_turkish_i_case():
    # İ/I harfleri: "İSTANBUL" ile "İstanbul", "IRAK" ile "Irak" aynı varlık.
    assert in_source("İSTANBUL", "Toplantı İstanbul'da değil, İstanbul merkezde.", "L0")
    assert in_source("IRAK", "Irak hükümeti açıklama yaptı.", "L0")


def test_multiword_entity_must_be_consecutive():
    # Çok kelimeli ad: kelimeler kaynakta yan yana ve aynı sırada olmalı.
    src = "Cumhurbaşkanı Recep Tayyip Erdoğan konuştu. Tayyip adlı bir çocuk da vardı."
    assert in_source("Recep Tayyip Erdoğan", src, "L0")
    assert not in_source("Tayyip Recep", src, "L0")


def test_word_boundary():
    # "Ak" kelimesi "Akdeniz"in içinde geçiyor ama ayrı bir kelime değil -> yok sayılmalı.
    assert not in_source("Ak", "Akdeniz'de fırtına bekleniyor.", "L2")


def test_suffix_in_source():
    # Kaynakta ek var: L0 bulamaz (yanlış alarm), L1 bulur.
    src = "Bakan Ankara'da açıklama yaptı."
    assert not in_source("Ankara", src, "L0")
    assert in_source("Ankara", src, "L1")


def test_suffix_in_entity():
    # Özetteki varlıkta ek var, kaynakta yok.
    src = "Fenerbahçe yeni transferini duyurdu."
    assert not in_source("Fenerbahçe'nin", src, "L0")
    assert in_source("Fenerbahçe'nin", src, "L1")


def test_abbreviation_with_suffix():
    # Kısaltma + ek: "TBMM'ye" -> "tbmm".
    assert in_source("TBMM", "Teklif TBMM'ye sunuldu.", "L1")


def test_suffix_without_apostrophe_needs_l2():
    # Kesmesiz ek: "Bakanlığı" / "Bakanlığınca". L1 bulamaz, L2 (kök) bulur.
    src = "Karar Sağlık Bakanlığınca açıklandı."
    assert not in_source("Sağlık Bakanlığı", src, "L1")
    assert in_source("Sağlık Bakanlığı", src, "L2")


def test_real_hallucination_not_found_at_any_level():
    # Gerçek hata (TURNA): haberde "Dominic Raab" var, özet "Jeremy Raab" demiş.
    src = "Dışişleri Bakanı Dominic Raab, Brexit görüşmelerini değerlendirdi."
    for level in ["L0", "L1", "L2"]:
        assert not in_source("Jeremy Raab", src, level)


def test_misspelled_name_not_found():
    # Gerçek hata (TURNA): "Fejsa" yerine "Feajsa". Bozuk isim desteklenmemeli.
    src = "Fenerbahçe, Fejsa'nın menajeriyle temasta bulundu."
    for level in ["L0", "L1", "L2"]:
        assert not in_source("Feajsa", src, level)


def test_l2_overmatching_limitation():
    # SINIRLILIK: zeyrek "Fenerbahçeli" -> "Fenerbahçe" yapar.
    # Anlamı farklı olsa da L2 eşleşmiş sayar. Bu test bu davranışı belgeler.
    src = "Fenerbahçeli taraftarlar stadı doldurdu."
    assert not in_source("Fenerbahçe", src, "L1")
    assert in_source("Fenerbahçe", src, "L2")


def test_l2_unknown_word_limitation():
    # SINIRLILIK: zeyrek'in tanımadığı kelimeye kök bulunamaz -> L2 de bulamaz.
    assert not in_source("kakaponun", "Kakapolar yeniden üremeye başladı.", "L2")


def test_empty_entity_or_source():
    # Boş varlık ya da boş kaynak: çökmemeli, "yok" demeli.
    assert not in_source("", "Bir haber.", "L1")
    assert not in_source("Ankara", "", "L1")


# --- sayılar

def test_number_formats():
    # Türkçe biçimler: binlik nokta, ondalık virgül, yüzde, çarpan kelimeleri.
    assert extract_numbers("3.000 kişi") == [3000]
    assert extract_numbers("yüzde 3,5 arttı") == [3.5]
    assert extract_numbers("1.250,75 lira") == [1250.75]
    assert extract_numbers("%5 ve yüzde 5") == [5, 5]
    assert extract_numbers("3 milyon lira") == [3_000_000]
    assert extract_numbers("2,5 milyar dolar ve 10 bin kişi") == [2_500_000_000, 10_000]


def test_number_edge_cases():
    # Ek almış sayı: "3'üncü" -> 3.  Tarih: 14.12.2026 -> üç ayrı sayı.
    # Kelimenin içindeki rakam ("G20") sayı değildir. Yazıyla sayı desteklenmez (karar).
    assert extract_numbers("3'üncü kez") == [3]
    assert extract_numbers("14.12.2026 tarihinde") == [14, 12, 2026]
    assert extract_numbers("G20 zirvesi") == []
    assert extract_numbers("üç milyon kişi") == []
    assert extract_numbers("") == []


def test_number_multiplier_with_suffix():
    # Çarpan ek alınca da ("milyona") çarpan sayılmalı: "23 milyona" -> 23 milyon.
    # Gerçek örnekler (prova P003, Lead-3, TURNA, Gemini özetleri).
    assert extract_numbers("sayının 23 milyona ulaşacağını") == [23_000_000]
    assert extract_numbers("1 milyondan fazla izlendi") == [1_000_000]
    assert extract_numbers("1 milyarın üzerinde kullanıcı") == [1_000_000_000]
    assert extract_numbers("500 milyonluk yatırım, 3 milyarlık bütçe") == [500_000_000, 3_000_000_000]
    assert extract_numbers("10 bini aşkın kişi, 2 binden fazla araç") == [10_000, 2_000]


def test_number_multiplier_with_suffix_uppercase():
    # Lead-3'teki başlık: "1 MİLYONDAN FAZLA İZLENDİ" (büyük İ, Türkçe küçük harf çevrimi)
    assert extract_numbers("1 MİLYONDAN FAZLA İZLENDİ") == [1_000_000]


def test_number_bin_is_not_bina():
    # Ünlü uyumu: "bin" ince ünlülü ek alır (bine, binden). "bina" = bin + kalın "a" -> çarpan DEĞİL.
    assert extract_numbers("depremde 5 bina yıkıldı") == [5]
    assert extract_numbers("2 binici yarıştı") == [2]


def test_number_mentions_keep_suffixed_form():
    # Etiketleyici sayıyı özette yazıldığı gibi görür: "23 milyona".
    assert number_mentions("23 milyona ulaşacak") == [("23 milyona", 23_000_000)]


def test_score_suffixed_multiplier_matches_plain():
    # Özette "23 milyona", haberde "23 milyon": aynı değer -> desteklenir (önceden yanlış alarm).
    src = "Ölenlerin sayısı 2030'da 23 milyon olacak."
    r = entity_faithfulness([], "Sayı 23 milyona ulaşacak.", src, "L1")
    assert r["n_entities"] == 1 and r["n_supported"] == 1


# --- skor

def test_score_counts_repeated_entity_once():
    # Karar: aynı varlık iki kez geçse de bir kez sayılır.
    r = entity_faithfulness(["Ankara", "Ankara", "İzmir"], "", "Bakan Ankara'ya gitti.", "L1")
    assert r["n_entities"] == 2 and r["n_supported"] == 1
    assert r["score"] == 0.5
    assert r["unsupported"] == ["İzmir"]


def test_score_numbers_in_different_formats_match():
    # Özette "3 milyon", kaynakta "3.000.000": aynı değer -> desteklenir.
    # Özette "yüzde 7", kaynakta yalnızca 5 var -> desteklenmez (rakam hatası).
    src = "Kampanyada 3.000.000 lira toplandı, katılım yüzde 5 arttı."
    r = entity_faithfulness([], "3 milyon lira toplandı, katılım yüzde 7 arttı.", src, "L1")
    assert r["n_entities"] == 2 and r["n_supported"] == 1
    assert r["unsupported"] == ["7"]


def test_score_without_numbers():
    # Ayar: include_numbers=False -> sayılar hiç sayılmaz.
    src = "Bakan Ankara'da 5 kişiyle görüştü."
    r = entity_faithfulness(["Ankara"], "Bakan Ankara'da 9 kişiyle görüştü.", src, "L1",
                            include_numbers=False)
    assert r["n_entities"] == 1 and r["score"] == 1.0


def test_score_no_entities_is_nan():
    # Özette hiç varlık yoksa skor tanımsız (NaN), 0 ya da 1 değil.
    r = entity_faithfulness([], "Hava bugün güzel.", "Hava bugün güzeldi.", "L1")
    assert r["n_entities"] == 0 and math.isnan(r["score"])


# --- tablo satırları (07_score_entity.py)
# Girdiler dosyalardaki biçimde: özetler [{id, summary}], isimler {id: [{text, type, score}]},
# haberler {id: metin}.

SOURCES = {
    "h1": "Bakan Ankara'da 5 kişiyle görüştü.",
    "h2": "Dışişleri Bakanı Dominic Raab, Fransa'yı ziyaret etti.",
    "h3": "Hava bugün güzeldi.",
}
SUMMARIES = [
    {"id": "h1", "summary": "Bakan Ankara'da 5 kişiyle görüştü."},
    {"id": "h2", "summary": "Jeremy Raab Fransa'yı 7 kez ziyaret etti."},
    {"id": "h3", "summary": "Hava güzel."},
]
ENTITIES = {
    "h1": [{"text": "Ankara", "type": "LOC", "score": 0.99}],
    "h2": [{"text": "Jeremy Raab", "type": "PER", "score": 0.99},
           {"text": "Fransa", "type": "LOC", "score": 0.99}],
    "h3": [],
}


def test_rows_one_per_summary_with_level_columns():
    # Her özet bir satır; her düzey için skor, varlık sayısı, desteklenmeyenler sütunu.
    rows = entity_rows(SUMMARIES, ENTITIES, SOURCES, ["L0", "L1"], include_numbers=True)
    assert [r["id"] for r in rows] == ["h1", "h2", "h3"]
    h1 = rows[0]
    # Haberde "Ankara'da" var: L0 eki görmez -> Ankara bulunamaz; sayı 5 bulunur.
    assert h1["n_entities_L0"] == 2 and h1["score_L0"] == 0.5
    assert h1["score_L1"] == 1.0


def test_rows_unsupported_joined_for_error_analysis():
    # Bulunamayanlar " | " ile tek hücreye yazılır (hata analizinde okunacak).
    # Sırası: önce isimler, sonra sayılar. Hepsi bulunduysa boş metin.
    rows = entity_rows(SUMMARIES, ENTITIES, SOURCES, ["L1"], include_numbers=True)
    assert rows[1]["unsupported_L1"] == "Jeremy Raab | 7"
    assert abs(rows[1]["score_L1"] - 1 / 3) < 1e-9     # Fransa bulundu; Jeremy Raab ve 7 bulunamadı
    assert rows[0]["unsupported_L1"] == ""


def test_rows_no_entities_nan():
    # İsim de sayı da yoksa skor NaN; analizde ortalamaya girmez, ayrı sayılır.
    rows = entity_rows(SUMMARIES, ENTITIES, SOURCES, ["L1"], include_numbers=True)
    assert rows[2]["n_entities_L1"] == 0 and math.isnan(rows[2]["score_L1"])


def test_rows_without_numbers():
    # Ayar include_numbers=false: "7" artık sayılmaz.
    rows = entity_rows(SUMMARIES, ENTITIES, SOURCES, ["L1"], include_numbers=False)
    assert rows[1]["unsupported_L1"] == "Jeremy Raab" and rows[1]["score_L1"] == 0.5


def test_rows_skip_summary_without_ner():
    # Özeti olup NER'i henüz çalışmamış kayıt (ör. Gemini yarımken) atlanır, hata vermez.
    # Betik kaç kaydın atlandığını ekrana yazar.
    extra = SUMMARIES + [{"id": "h4", "summary": "NER'i yapılmamış özet."}]
    rows = entity_rows(extra, ENTITIES, SOURCES, ["L1"], include_numbers=True)
    assert [r["id"] for r in rows] == ["h1", "h2", "h3"]


def test_config_entity_levels_valid():
    # Ayar dosyasındaki düzeyler tanınan düzeyler olmalı (yazım hatası "L3" yakalanır).
    e = load_config()["entity"]
    assert e["levels"] and all(level in LEVELS for level in e["levels"])
    assert isinstance(e["include_numbers"], bool)
