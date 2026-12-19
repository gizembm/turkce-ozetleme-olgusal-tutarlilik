"""Analiz fonksiyonları: puan listelerinden tabloya girecek sayıları üretir (scripts/09_analyze.py).

Boş puan (NaN) kuralı: 0 sayılmaz, hesaptan çıkar. İkili hesaplarda (Wilcoxon, Spearman)
iki taraftan biri boşsa o haber iki taraf için de çıkar.
"""
import math

import numpy as np
from scipy import stats

from src.text_tr import tr_words


def bootstrap_ci(values, n_boot: int, level: float, seed: int) -> tuple[float, float, float]:
    """(ortalama, alt sınır, üst sınır). Haberler yerine koyarak n_boot kez yeniden çekilir;
    ortalamaların ortadaki %95'i (level) güven aralığıdır."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, size=len(x), replace=True).mean() for _ in range(n_boot)]
    tail = (1 - level) / 2                       # %95 için iki uçtan %2,5
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(x.mean()), float(low), float(high)


def rank_systems(means: dict) -> list[str]:
    """{sistem: ortalama} -> en iyiden en kötüye sistem adları."""
    return sorted(means, key=means.get, reverse=True)


def drop_nan_pairs(a, b) -> tuple[np.ndarray, np.ndarray]:
    """İki listeden, herhangi birinde boş puan olan sıraları çıkarır."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = ~(np.isnan(a) | np.isnan(b))
    return a[keep], b[keep]


def paired_wilcoxon(a, b) -> dict:
    """Aynı haberlerde iki sistemin farkı şansla açıklanabilir mi? diff > 0: a daha yüksek."""
    a, b = drop_nan_pairs(a, b)
    if len(a) == 0:
        return {"n": 0, "diff": math.nan, "p": math.nan}
    diff = a - b
    p = 1.0 if np.all(diff == 0) else float(stats.wilcoxon(diff).pvalue)
    return {"n": len(a), "diff": float(diff.mean()), "p": p}


def holm(pvalues: list[float]) -> list[float]:
    """Çoklu test düzeltmesi: en küçük p test sayısıyla, sonraki bir eksiğiyle... çarpılır.
    Düzeltilmiş değer bir öncekinden küçük olamaz ve 1'i geçmez."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, previous = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        previous = max(previous, min(1.0, pvalues[i] * (len(pvalues) - rank)))
        adjusted[i] = previous
    return adjusted


def spearman(x, y) -> tuple[float, int]:
    """(ρ, kullanılan özet sayısı). Bir tarafın bütün puanları aynıysa ρ tanımsız: NaN."""
    x, y = drop_nan_pairs(x, y)
    if len(set(x)) < 2 or len(set(y)) < 2:
        return math.nan, len(x)
    return float(stats.spearmanr(x, y).statistic), len(x)


def new_bigram_rate(source: str, summary: str) -> float:
    """Özetteki ardışık kelime ikililerinin ne kadarı haberde yok? 0 = kopya, 1 = tamamen yeni."""
    src, summ = tr_words(source), tr_words(summary)
    src_bigrams = set(zip(src, src[1:]))
    summ_bigrams = list(zip(summ, summ[1:]))
    if not summ_bigrams:
        return math.nan
    return sum(b not in src_bigrams for b in summ_bigrams) / len(summ_bigrams)


def novelty_bin(rate: float, edges: list[float]) -> str | None:
    """Oranın dilimi, ör. 0,35 -> "0.2–0.4". Üst sınır dilime dahildir."""
    for low, high in zip(edges, edges[1:]):
        if rate <= high:                         # NaN hiçbir karşılaştırmayı geçmez -> None
            return f"{low}–{high}"
    return None