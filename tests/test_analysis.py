"""Analiz fonksiyonları (src/analysis.py): beklenen değerler elle hesaplandı."""
import math

import pytest

from src.io_utils import load_config

NAN = math.nan


def an():
    """Modülü testin içinde yükle: kod yokken her test ayrı ayrı başarısız görünsün."""
    from src import analysis
    return analysis


# --- bootstrap güven aralığı

def test_bootstrap_same_values_gives_zero_width():
    # Bütün özetler 0,5 aldıysa yeniden çekmek hiçbir şeyi değiştirmez: aralık sıfır genişlikte.
    assert an().bootstrap_ci([0.5] * 20, n_boot=100, level=0.95, seed=42) == (0.5, 0.5, 0.5)


def test_bootstrap_mean_inside_and_repeatable():
    # Ortalama aralığın içinde; aynı seed aynı sonucu verir (yeniden çalıştırınca aynı tablo).
    values = [0.0, 1.0] * 50
    mean, low, high = an().bootstrap_ci(values, n_boot=1000, level=0.95, seed=42)
    assert mean == 0.5
    assert 0.35 < low < 0.5 < high < 0.65        # kuram: 0,5 ± 1,96 × 0,05 = 0,40–0,60
    assert an().bootstrap_ci(values, 1000, 0.95, 42) == (mean, low, high)


def test_bootstrap_skips_nan():
    # İsimsiz özetin puanı boş (NaN): 0 sayılmaz, hesaptan çıkar.
    assert an().bootstrap_ci([1.0, NAN, 1.0], 100, 0.95, 42) == (1.0, 1.0, 1.0)
    assert all(math.isnan(x) for x in an().bootstrap_ci([NAN, NAN], 100, 0.95, 42))


# --- sıralama

def test_rank_systems_best_first():
    assert an().rank_systems({"gemini": 0.59, "turna": 0.82, "open_llm": 0.71}) == \
        ["turna", "open_llm", "gemini"]


# --- Wilcoxon + Holm

def test_wilcoxon_all_better():
    # 5 haberin 5'inde A önde. Şansla hepsi aynı yönde: 2 × (1/2)^5 = 0,0625.
    r = an().paired_wilcoxon([0.6, 0.7, 0.8, 0.9, 1.0], [0.5, 0.5, 0.5, 0.5, 0.5])
    assert r["n"] == 5
    assert r["diff"] == pytest.approx(0.3)       # ortalama fark: (0,1+0,2+0,3+0,4+0,5)/5
    assert r["p"] == pytest.approx(0.0625)


def test_wilcoxon_identical_scores_is_not_significant():
    # Hiç fark yoksa hata vermez, p = 1 döner.
    r = an().paired_wilcoxon([0.5, 0.7], [0.5, 0.7])
    assert r["diff"] == 0 and r["p"] == 1.0


def test_wilcoxon_drops_pair_if_either_is_nan():
    # Bir sistemin puanı boşsa o HABER iki sistem için de çıkar (eşleştirme bozulmasın).
    r = an().paired_wilcoxon([0.6, NAN, 0.8], [0.5, 0.5, NAN])
    assert r["n"] == 1 and r["diff"] == pytest.approx(0.1)


def test_holm_by_hand():
    # Küçükten büyüğe: 0,01×3 = 0,03 · 0,03×2 = 0,06 · 0,04×1 = 0,04 → azalamaz → 0,06.
    assert an().holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_never_above_one():
    assert an().holm([0.6, 0.9]) == [1.0, 1.0]


# --- Spearman

def test_spearman_direction():
    assert an().spearman([1, 2, 3, 4], [10, 20, 30, 99]) == (pytest.approx(1.0), 4)
    assert an().spearman([1, 2, 3, 4], [4, 3, 2, 1]) == (pytest.approx(-1.0), 4)


def test_spearman_constant_is_nan():
    # Lead-3'ün isim puanı hep 1: ilişki hesaplanamaz → NaN (tabloda "–").
    rho, n = an().spearman([1, 1, 1], [0.2, 0.5, 0.9])
    assert math.isnan(rho) and n == 3


def test_spearman_drops_nan_pairs():
    rho, n = an().spearman([1, 2, NAN, 4], [1, 2, 3, 4])
    assert rho == pytest.approx(1.0) and n == 3


# --- kopyalama etkisi (keşif amaçlı)

def test_new_bigram_rate_by_hand():
    # Özet ikilileri: (kedi, eve) haberde var, (eve, gitti) yok → 1/2.
    assert an().new_bigram_rate("Kedi eve geldi.", "Kedi eve gitti.") == 0.5


def test_new_bigram_rate_copy_is_zero_with_turkish_case():
    # Birebir kopya 0; büyük/küçük İ-I farkı yeni kelime sayılmaz.
    assert an().new_bigram_rate("İstanbul IŞIK saçtı.", "istanbul ışık saçtı") == 0.0


def test_new_bigram_rate_single_word_is_nan():
    # Tek kelimede ikili yok: oran tanımsız.
    assert math.isnan(an().new_bigram_rate("Kedi eve geldi.", "Kedi"))


def test_novelty_bin_edges():
    # Üst sınır dilime dahil; 0 (tam kopya) ilk dilimde; tanımsız oran hiçbir dilime girmez.
    edges = [0, 0.2, 0.4, 0.6, 0.8, 1]
    f = an().novelty_bin
    assert f(0.0, edges) == "0–0.2"
    assert f(0.2, edges) == "0–0.2"
    assert f(0.21, edges) == "0.2–0.4"
    assert f(1.0, edges) == "0.8–1"
    assert f(NAN, edges) is None


# --- ayarlar

def test_config_analysis_section():
    # Bu ayarlar insan etiketleri gelmeden sabitlendi.
    a = load_config()["analysis"]
    assert a["main_metrics"] == ["rouge1", "score_L2", "nli"]
    assert a["ranked_systems"] == ["turna", "gemini", "open_llm"]     # Lead-3 yalnız kontrol
    assert a["control_system"] == "lead3"
    assert a["n_boot"] == 1000 and a["ci_level"] == 0.95
    assert a["novelty_edges"] == [0, 0.2, 0.4, 0.6, 0.8, 1]