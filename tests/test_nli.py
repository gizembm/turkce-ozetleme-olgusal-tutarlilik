"""NLI tutarlılık metriğinin modelsiz test edilebilen parçaları (src/metrics/nli_consistency.py).

Gerçek model (mDeBERTa, Colab GPU) yerine elle yazılmış olasılıklar ve SAHTE model kullanılır.
Gerçek model Colab'da deneme özetleriyle ve Lead-3 akıl sağlığı kontrolüyle denenir.
"""
import math

import pytest

from src.io_utils import load_config
from src.metrics.nli_consistency import (
    entail_index,
    make_pairs,
    nli_scores,
    premise_units,
    sentence_support,
    summac_zs,
)

# --- etiket sırası

def test_entail_index_read_from_model_config():
    # Etiket sırası modelden modele değişir; koda sabit yazılmaz, modelin ayarından okunur.
    assert entail_index({0: "entailment", 1: "neutral", 2: "contradiction"}) == 0
    assert entail_index({0: "contradiction", 1: "entailment", 2: "neutral"}) == 1
    assert entail_index({0: "NEUTRAL", 1: "CONTRADICTION", 2: "ENTAILMENT"}) == 2


def test_entail_index_missing_gives_clear_error():
    # Modelde "entailment" etiketi yoksa (yanlış model) sessizce yanlış sütunu okuma.
    with pytest.raises(ValueError, match="entailment"):
        entail_index({0: "LABEL_0", 1: "LABEL_1"})


# --- cümlelere bölme

def test_make_pairs_splits_both_texts_into_sentences():
    # Haber ve özet, projenin ortak cümle bölücüsüyle bölünür ("Prof. Dr." cümle sonu değil).
    src = "Prof. Dr. Ayşe Kaya açıklama yaptı. Toplantı Ankara'da oldu. Karar yarın açıklanacak."
    summ = "Ayşe Kaya açıklama yaptı. Karar yarın."
    src_s, summ_s = make_pairs(src, summ)
    assert src_s == ["Prof. Dr. Ayşe Kaya açıklama yaptı.", "Toplantı Ankara'da oldu.",
                     "Karar yarın açıklanacak."]
    assert summ_s == ["Ayşe Kaya açıklama yaptı.", "Karar yarın."]


# --- birleştirme (SummaC-ZS)
# Matris: satır = özet cümlesi, sütun = haber cümlesi, değer = P(gerektirir).
# Örnek tablo:
MATRIX = [[0.05, 0.91, 0.10],
          [0.02, 0.08, 0.12]]


def test_sentence_support_is_row_max():
    # Her özet cümlesi için: onu en iyi destekleyen haber cümlesinin olasılığı.
    assert sentence_support(MATRIX) == [0.91, 0.12]


def test_summac_mean_and_min():
    # Ana skor: ortalama (0,91 + 0,12) / 2. Ek analiz: en zayıf cümle (min).
    assert summac_zs(MATRIX, "mean") == pytest.approx(0.515)
    assert summac_zs(MATRIX, "min") == pytest.approx(0.12)


def test_summac_empty_is_nan():
    # Boş özet (hiç cümle yok) ya da boş haber (destekleyecek cümle yok): skor tanımsız.
    assert math.isnan(summac_zs([], "mean"))
    assert math.isnan(summac_zs([[], []], "mean"))


def test_summac_unknown_aggregate_gives_clear_error():
    # Ayar dosyasında yazım hatası ("ortalama") sessizce geçmesin.
    with pytest.raises(ValueError, match="ortalama"):
        summac_zs(MATRIX, "ortalama")


# --- toplu çalıştırma (sahte model)

class SahteNLI:
    """Gerçek model gibi çağrılır: nli(öncüller, hipotezler, batch_size) -> P(gerektirir) listesi.
    Kural: özet cümlesi haber cümlesinin AYNISIYSA 1, değilse 0. Çağrıları kaydeder."""
    def __init__(self):
        self.calls = []

    def __call__(self, premises, hypotheses, batch_size):
        self.calls.append((len(premises), batch_size))
        return [1.0 if p == h else 0.0 for p, h in zip(premises, hypotheses)]


SRC = "Fenerbahçe Fejsa ile temasta bulundu. Oyuncu 30 yaşında. Görüşmeler sürüyor."


def test_nli_scores_copied_summary_gets_one():
    # Lead-3 akıl sağlığı: haberden kopyalanmış cümleler tam destek almalı.
    out = nli_scores(SahteNLI(), [SRC], ["Fenerbahçe Fejsa ile temasta bulundu."], batch_size=16)
    assert out[0]["nli_mean"] == 1.0 and out[0]["nli_min"] == 1.0


def test_nli_scores_unsupported_sentence_lowers_score():
    # Gerçek hata (pilot, Gemini): "temasta bulundu" -> "anlaşma sağladı". İkinci cümle
    # hiçbir haber cümlesince desteklenmiyor -> ortalama 0,5, en zayıf cümle 0.
    summ = "Oyuncu 30 yaşında. Fenerbahçe Fejsa ile anlaşma sağladı."
    out = nli_scores(SahteNLI(), [SRC], [summ], batch_size=16)[0]
    assert out["nli_mean"] == 0.5 and out["nli_min"] == 0.0
    assert out["support"] == [1.0, 0.0]          # hata analizi için cümle başına destek
    assert out["n_summary_sents"] == 2 and out["n_source_sents"] == 3


def test_nli_scores_many_summaries_one_model_call():
    # Tüm özetlerin cümle çiftleri tek seferde (toplu) modele gider, sonra özetlere geri dağıtılır.
    # Boş özet modele hiç gönderilmez ve NaN alır.
    nli = SahteNLI()
    summaries = ["Oyuncu 30 yaşında.", "", "Görüşmeler sürüyor. Transfer bitti."]
    out = nli_scores(nli, [SRC, SRC, SRC], summaries, batch_size=16)
    assert [o["nli_mean"] for o in out[::2]] == [1.0, 0.5]
    assert math.isnan(out[1]["nli_mean"])
    # 1. özet 1 cümle × 3 + 3. özet 2 cümle × 3 = 9 çift, tek çağrı, batch_size iletildi
    assert nli.calls == [(9, 16)]


# --- öncül genişliği
# Pilotta tek cümle öncülü, birden çok haber cümlesini birleştiren özet cümlelerini cezalandırdı.
# window: 1 = tek cümle, k = ardışık k cümle (kayan pencere), 0 = haberin tamamı tek öncül.

S3 = ["A oldu.", "B oldu.", "C oldu."]


def test_premise_units_windows():
    assert premise_units(S3, 1) == S3
    assert premise_units(S3, 2) == ["A oldu. B oldu.", "B oldu. C oldu."]
    assert premise_units(S3, 3) == ["A oldu. B oldu. C oldu."]


def test_premise_units_whole_document_and_short_text():
    # 0 = tamamı; pencere haberden uzunsa da tamamı tek öncül olur (boş liste değil).
    assert premise_units(S3, 0) == ["A oldu. B oldu. C oldu."]
    assert premise_units(S3, 5) == ["A oldu. B oldu. C oldu."]
    assert premise_units([], 2) == []


def test_premise_units_negative_gives_clear_error():
    with pytest.raises(ValueError, match="window"):
        premise_units(S3, -1)


class KelimeNLI:
    """Sahte model: hipotezin TÜM kelimeleri öncülde varsa 1, yoksa 0.
    Birleştirme etkisini göstermek için: iki haber cümlesinden kelime alan özet cümlesi
    yalnızca iki cümleyi birlikte gören öncülle desteklenir."""
    def __call__(self, premises, hypotheses, batch_size):
        words = lambda t: set(t.lower().replace(".", "").replace(",", "").split())
        return [1.0 if words(h) <= words(p) else 0.0 for p, h in zip(premises, hypotheses)]


def test_window_two_supports_fused_sentence():
    # Haber: "Putin Obama ile görüştü. Konu Snowden oldu."  Özet: "Putin Obama ile Snowden konusunu..."
    # gibi iki cümleyi birleştiren özet cümlesi: tek cümle öncülüyle 0, iki cümleyle 1.
    src = "Putin Obama ile görüştü. Konu Snowden oldu."
    summ = "Putin Obama ile görüştü konu Snowden oldu."
    assert nli_scores(KelimeNLI(), [src], [summ], 16, window=1)[0]["nli_mean"] == 0.0
    assert nli_scores(KelimeNLI(), [src], [summ], 16, window=2)[0]["nli_mean"] == 1.0
    assert nli_scores(KelimeNLI(), [src], [summ], 16, window=0)[0]["nli_mean"] == 1.0


def test_window_reported_source_units():
    # n_source_sents haberin CÜMLE sayısı olarak kalır (pencere sayısı değil).
    out = nli_scores(KelimeNLI(), [SRC], ["Oyuncu 30 yaşında."], 16, window=2)[0]
    assert out["n_source_sents"] == 3


# --- ana pencere + ek analiz
# Ana skor 3 cümlelik, ek analiz 1 cümlelik öncülle; ikisi aynı CSV satırında yan yana.

BIRLESIK_SRC = "Putin Obama ile görüştü. Konu Snowden oldu. Hava güneşliydi. Tören bitti."
BIRLESIK_OZET = "Putin Obama ile görüştü konu Snowden oldu."


def satir(src, summ, extra_window=1, aggregate="mean"):
    """Betiğin yaptığını sahte modelle yapar: özeti iki pencereyle puanla, CSV satırını kur."""
    from src.metrics.nli_consistency import nli_row
    main = nli_scores(KelimeNLI(), [src], [summ], 16, window=3)[0]
    extra = None
    if extra_window is not None:
        extra = nli_scores(KelimeNLI(), [src], [summ], 16, window=extra_window)[0]
    return nli_row(main, aggregate, extra, extra_window)


def test_nli_row_fused_summary_main_one_extra_zero():
    # İki haber cümlesini birleştiren özet: 3 cümleye bakınca destekli, tek cümleye bakınca değil.
    row = satir(BIRLESIK_SRC, BIRLESIK_OZET)
    assert row["nli"] == 1.0 and row["nli_mean"] == 1.0
    assert row["nli_mean_w1"] == 0.0


def test_nli_row_columns_do_not_mix():
    # İlk özet cümlesi birleşik, ikincisi haberden kopya. Ana: 1 ve 1; ek: 0 ve 1.
    row = satir(BIRLESIK_SRC, BIRLESIK_OZET + " Hava güneşliydi.")
    assert row["support"] == "1.000 | 1.000"
    assert row["support_w1"] == "0.000 | 1.000"
    assert row["nli_mean"] == 1.0 and row["nli_mean_w1"] == 0.5
    assert row["n_summary_sents"] == 2 and row["n_source_sents"] == 4


def test_nli_row_aggregate_chooses_main_score():
    # Ana skor ayardaki "aggregate"e göre seçilir: biri destekli, biri uydurma cümle.
    summ = "Hava güneşliydi. Uçak düştü."
    assert satir(BIRLESIK_SRC, summ, aggregate="mean")["nli"] == 0.5
    assert satir(BIRLESIK_SRC, summ, aggregate="min")["nli"] == 0.0


def test_nli_row_without_extra_has_no_w_columns():
    # extra_window: null -> ek sütun hiç oluşmaz.
    row = satir(BIRLESIK_SRC, BIRLESIK_OZET, extra_window=None)
    assert row["nli"] == 1.0
    assert not [k for k in row if "_w" in k]


def test_nli_row_empty_summary_is_nan_in_both():
    # Boş özet 0 (kötü) değil NaN (puanlanamadı) alır, iki pencerede de.
    row = satir(BIRLESIK_SRC, "")
    assert math.isnan(row["nli"]) and math.isnan(row["nli_mean_w1"])
    assert row["support"] == "" and row["support_w1"] == ""


def test_config_nli_windows():
    # Ana skor 3 ardışık cümle, ek analiz 1 cümle.
    n = load_config()["nli"]
    assert n["window"] == 3
    assert n["extra_window"] == 1

# --- ayarlar

def test_config_nli_section():
    # Ana skor P(gerektirir) ortalaması; min yalnızca ek analiz.
    # Model: "terazi sınavı"nı (08c, önceden yazılmış ölçüt) geçen tek aday. mDeBERTa Lead-3'te 0,65 aldı.
    n = load_config()["nli"]
    assert n["model"] == "joeddav/xlm-roberta-large-xnli"
    assert n["aggregate"] in ("mean", "min")
    assert n["batch_size"] > 0 and n["max_length"] > 0
    assert isinstance(n["window"], int) and n["window"] >= 0
