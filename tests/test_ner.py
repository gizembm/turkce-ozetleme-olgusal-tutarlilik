"""NER (isim bulma) adımının modelsiz test edilebilen parçaları (src/ner.py).

Gerçek model yerine SAHTE çıktılar kullanılır: transformers pipeline'ının
aggregation_strategy ile döndürdüğü biçimde elle yazıldı:
    {"entity_group": "PER", "score": 0.99, "word": "...", "start": 0, "end": 5}
Gerçek model Colab'da 30 deneme özetiyle kontrol edilir (notebooks/03_ner.ipynb).
"""
import pytest

from src.io_utils import load_config
from src.ner import run_ner, spans_to_entities


def pred(group, start, end, score=0.99, word="?"):
    """Sahte model çıktısı (bir isim)."""
    return {"entity_group": group, "score": score, "word": word, "start": start, "end": end}


# --- ham çıktı -> isim listesi

def test_text_is_cut_from_summary_not_from_word_field():
    # Modelin 'word' alanı bozuk olabilir ("Fe ##jsa"); ismi özetin kendisinden keseriz.
    s = "Fenerbahçe, Fejsa ile anlaştı."
    out = spans_to_entities(s, [pred("ORG", 0, 10, word="Fenerbahçe"),
                                pred("PER", 12, 17, word="Fe ##jsa")])
    assert [e["text"] for e in out] == ["Fenerbahçe", "Fejsa"]


def test_keeps_turkish_letters_and_case():
    # Kesilen metin özetteki gibi kalır: büyük harf, İ/ş/ğ korunur (küçültme metrikte yapılır).
    s = "İstanbul Büyükşehir Belediyesi açıklama yaptı."
    out = spans_to_entities(s, [pred("ORG", 0, 30)])
    assert out[0]["text"] == "İstanbul Büyükşehir Belediyesi"


def test_type_and_score_saved():
    # Tür (PER/ORG/LOC) ve güven puanı kaydedilir; puan düz sayıya çevrilip 4 haneye yuvarlanır.
    out = spans_to_entities("Ankara'da toplantı", [pred("LOC", 0, 6, score=0.987654)])
    assert out == [{"text": "Ankara", "type": "LOC", "score": 0.9877}]


def test_strips_spaces_around_span():
    # Model bazen ismin önündeki boşluğu da alır: " Ankara" -> "Ankara".
    out = spans_to_entities("Bakan Ankara'da", [pred("LOC", 5, 12)])
    assert out[0]["text"] == "Ankara"


def test_min_score_filter():
    # Ayar: min_score'un altındaki isimler atılır. Varsayılan 0 = hiçbiri atılmaz.
    preds = [pred("PER", 0, 5, score=0.95), pred("LOC", 10, 16, score=0.40)]
    s = "Ahmet dün Ankara'ya gitti."
    assert len(spans_to_entities(s, preds)) == 2
    assert [e["text"] for e in spans_to_entities(s, preds, min_score=0.5)] == ["Ahmet"]


def test_no_entities():
    # Özette isim yoksa boş liste (hata değil).
    assert spans_to_entities("Hava bugün güzel.", []) == []


def test_missing_offsets_gives_clear_error():
    # Konum bilgisi yoksa (yavaş tokenizer) sessizce yanlış isim kesmek yerine hata ver.
    with pytest.raises(ValueError, match="konum"):
        spans_to_entities("Ankara", [pred("LOC", None, None)])


# --- yapışık parçaları birleştirme
# Model bazı isimleri parçalıyor: "Eto" + "'o", "A" + ".K.", "JD" + ".com".
# Kural: AYNI tür ve arada HİÇ boşluk yok (biri tam diğerinin bittiği yerde başlıyor) -> tek isim.

def test_merge_apostrophe_inside_name():
    # Gerçek örnek (Lead-3, tr_news): "'o" ayrı isim kalınca haberde bulunamıyor -> yanlış alarm.
    s = "Eto'o, Instagram hesabından paylaştı."
    out = spans_to_entities(s, [pred("PER", 0, 3), pred("PER", 3, 5)])
    assert [e["text"] for e in out] == ["Eto'o"]


def test_merge_initials():
    # Haberlerde kısaltılmış kişi adı: "A.K. isimli şahıs".
    s = "A.K. isimli şahıs gözaltına alındı."
    out = spans_to_entities(s, [pred("PER", 0, 1), pred("PER", 1, 4)])
    assert [e["text"] for e in out] == ["A.K."]


def test_merge_three_pieces_and_keep_lowest_score():
    # Birden çok parça zincir gibi birleşir; güven puanı en düşük parçanınki olur
    # (emin olunmayan parça birleşince puan yapay olarak yükselmesin).
    s = "Çinli firma JD.com büyüdü."
    out = spans_to_entities(s, [pred("ORG", 12, 14, score=0.92), pred("ORG", 14, 15, score=0.80),
                                pred("ORG", 15, 18, score=0.71)])
    assert out == [{"text": "JD.com", "type": "ORG", "score": 0.71}]


def test_no_merge_when_space_between():
    # Arada boşluk varsa iki ayrı isimdir: "Ankara Washington" -> iki yer.
    s = "Ankara Washington hattı"
    out = spans_to_entities(s, [pred("LOC", 0, 6), pred("LOC", 7, 17)])
    assert [e["text"] for e in out] == ["Ankara", "Washington"]


def test_no_merge_when_types_differ():
    # Yapışık ama türleri farklıysa birleştirme (modelin tür kararına saygı).
    s = "Eto'o"
    out = spans_to_entities(s, [pred("PER", 0, 3), pred("ORG", 3, 5)])
    assert [e["type"] for e in out] == ["PER", "ORG"]


# --- toplu çalıştırma (sahte model)

class SahteNER:
    """transformers pipeline gibi çağrılır: ner(liste, batch_size=..) -> her metin için liste.
    Boş metin gelirse hata verir (gerçek modelin de boş metinde sorun çıkarmasına karşı)."""
    def __init__(self):
        self.calls = []

    def __call__(self, texts, batch_size):
        self.calls.append((list(texts), batch_size))
        assert all(t for t in texts), "boş metin modele gönderilmemeli"
        # Her metindeki ilk kelimeyi kişi adı sayan sahte model
        return [[pred("PER", 0, len(t.split()[0]))] for t in texts]


def test_run_ner_keeps_order_and_skips_empty():
    # Sıra korunur; boş özet modele gönderilmez, onun için boş liste döner.
    ner = SahteNER()
    out = run_ner(ner, ["Ahmet geldi.", "", "Ayşe gitti."], batch_size=8)
    assert [[e["text"] for e in ents] for ents in out] == [["Ahmet"], [], ["Ayşe"]]
    assert ner.calls == [(["Ahmet geldi.", "Ayşe gitti."], 8)]


def test_run_ner_all_empty():
    # Hepsi boşsa model hiç çağrılmaz.
    ner = SahteNER()
    assert run_ner(ner, ["", ""], batch_size=8) == [[], []]
    assert ner.calls == []


# --- ayarlar

def test_config_ner_section():
    # Model kartının önerisi 'first'; eşik yok (insan etiketine bakmadan sabitlendi).
    n = load_config()["ner"]
    assert n["model"] == "akdeniz27/bert-base-turkish-cased-ner"
    assert n["aggregation"] == "first"
    assert n["min_score"] == 0
    assert n["batch_size"] > 0
