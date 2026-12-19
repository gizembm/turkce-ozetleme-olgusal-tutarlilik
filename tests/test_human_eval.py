"""İnsan etiketleriyle karşılaştırma (src/human_eval.py): beklenen değerler elle hesaplandı."""
import math

import pytest

NAN = math.nan


def he():
    """Modülü testin içinde yükle: kod yokken her test ayrı ayrı başarısız görünsün."""
    from src import human_eval
    return human_eval


# --- etiket dosyası tamam mı?

def ozet(kod="A001", sadik=1, hata=None):
    return {"kod": kod, "sadik": sadik, "hata_turu": hata}


def oge(kod="A001", no=1, etiket="D"):
    return {"kod": kod, "no": no, "etiket": etiket}


def test_label_problems_clean_file():
    # Sorunsuz dosya: boş liste. Tek U ve sadık 0, hata türü yazılmış -> kılavuza uygun.
    summaries = [ozet("A001", 1), ozet("A002", 0, "isim")]
    items = [oge("A001", 1, "D"), oge("A002", 1, "U"), oge("A002", 2, "X")]
    assert he().label_problems(summaries, items) == []


def test_label_problems_lists_missing_labels():
    # Excel'de boş hücre NaN ya da None gelir; hangi kodun eksik olduğu söylenir.
    problems = he().label_problems([ozet("A001", NAN), ozet("A002", 1)],
                                   [oge("A002", 3, None)])
    assert len(problems) == 2
    assert "A001" in problems[0]
    assert "A002" in problems[1] and "3" in problems[1]


def test_label_problems_guide_rule_u_means_zero():
    # KILAVUZ 3(b): tek bir U bile varsa özet 0 olmalı.
    problems = he().label_problems([ozet("A001", 1)], [oge("A001", 1, "U")])
    assert len(problems) == 1 and "A001" in problems[0]


def test_label_problems_zero_needs_error_type():
    # KILAVUZ 3(c): 0 verilen özette hata türü yazılmalı.
    problems = he().label_problems([ozet("A001", 0, None)], [])
    assert len(problems) == 1 and "A001" in problems[0]


# --- Cohen's kappa

def test_kappa_by_hand():
    # 5 özetin 4'ünde aynı karar: gözlenen 0,8. Şansla beklenen: 0,6×0,4 + 0,4×0,6 = 0,48.
    # kappa = (0,8 − 0,48) / (1 − 0,48) = 0,615
    assert he().cohen_kappa([1, 1, 0, 0, 1], [1, 0, 0, 0, 1]) == pytest.approx(0.32 / 0.52)


def test_kappa_extremes():
    assert he().cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0      # tam uyum
    assert he().cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0      # yalnızca şans kadar uyum


def test_kappa_undefined_if_everyone_says_one():
    # İkisi de hep 1 dediyse şansla uyum da %100: kappa tanımsız (0/0).
    assert math.isnan(he().cohen_kappa([1, 1, 1], [1, 1, 1]))


# --- metrik–insan ilişkisi (haber bazlı)

def test_resample_news_keeps_group_together():
    # Aynı haberin 3 özeti birbirine bağlı: haber seçilince ÜÇÜ birden gelir, haber sayısı korunur.
    import numpy as np
    news = ["a", "a", "a", "b", "b", "b", "c", "c", "c"]
    for seed in range(20):
        rows = list(he().resample_news(news, np.random.default_rng(seed)))
        assert len(rows) == 9
        for first in (0, 3, 6):
            assert rows.count(first) == rows.count(first + 1) == rows.count(first + 2)


def test_spearman_ci_perfect_relation():
    # Metrik insanla hep aynı yönde -> ρ = 1 ve hangi haberler çekilirse çekilsin 1 kalır.
    metric, human, news = [0.2, 0.9] * 5, [0, 1] * 5, [i // 2 for i in range(10)]
    r = he().spearman_ci(metric, human, news, n_boot=50, level=0.95, seed=42)
    assert (r["rho"], r["low"], r["high"], r["n"]) == (pytest.approx(1), pytest.approx(1),
                                                       pytest.approx(1), 10)


def test_spearman_ci_skips_empty_metric():
    # İsimsiz özetin varlık puanı boş: o özet çıkar, kalanlarla hesaplanır.
    r = he().spearman_ci([0.2, 0.9, NAN, 0.8], [0, 1, 0, 1], [1, 1, 2, 2], 50, 0.95, 42)
    assert r["n"] == 3


# --- varlık metriğinin isabeti

SRC = "Bakan Raab Ankara'da konuştu. Toplantıya 3 milyon kişi çağrıldı."


def test_item_supported_levels():
    # Metriğin tek bir öğe için kararı, seçilen eşleştirme düzeyinde.
    f = he().item_supported
    assert f("Ankara", "YER", SRC, "L0") is False        # L0: "ankara'da" != "ankara" (yanlış alarm)
    assert f("Ankara", "YER", SRC, "L1") is True         # L1: ek atılınca bulunur
    assert f("Jeremy Raab", "KİŞİ", SRC, "L1") is False  # haberde yalnızca "Raab"


def test_item_supported_numbers_by_value():
    f = he().item_supported
    assert f("3.000.000", "SAYI", SRC, "L1") is True     # değer aynı, yazılış farklı
    assert f("3", "SAYI", SRC, "L1") is False            # 3 değil, 3 milyon


def test_split_missed():
    # "Kaçırılan" sütunu: öğeler virgül ya da noktalı virgülle ayrılır; ondalık virgül bölmez.
    f = he().split_missed
    assert f("Veli Şara, NTV Radyo; 1,5 milyar") == ["Veli Şara", "NTV Radyo", "1,5 milyar"]
    assert f(None) == [] and f(NAN) == [] and f("  ") == []


def test_prf_by_hand():
    # U+alarm: doğru yakalama (1) · U+alarm yok: kaçırma (1) · D+alarm: yanlış alarm (1)
    # D+alarm yok: sorun yok · X: isim değil, hiç sayılmaz · "Kaçırılan" sütununda 1 öğe: kaçırma (+1)
    labels = ["U", "U", "D", "D", "X"]
    supported = [False, True, False, True, False]
    r = he().prf(labels, supported, n_missed=1)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 2)
    assert r["precision"] == pytest.approx(1 / 2)        # 2 alarmın 1'i doğru
    assert r["recall"] == pytest.approx(1 / 3)           # 3 gerçek hatanın 1'i yakalandı
    assert r["f1"] == pytest.approx(2 / 5)               # 2·TP / (2·TP + FP + FN)


def test_prf_undefined_without_alarms_or_errors():
    # Hiç alarm ve hiç hata yoksa kesinlik/duyarlılık tanımsız: 0 değil NaN.
    r = he().prf(["D", "D"], [True, True], n_missed=0)
    assert math.isnan(r["precision"]) and math.isnan(r["recall"]) and math.isnan(r["f1"])