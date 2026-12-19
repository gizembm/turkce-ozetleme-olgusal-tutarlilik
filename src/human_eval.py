"""Metrikleri insan etiketleriyle karşılaştırma fonksiyonları (scripts/09b_human_eval.py).

Etiketler (annotation/KILAVUZ.md): özet sadık mı 1/0; her isim ve sayı D (haberde var),
U (haberde yok), X (isim/sayı değil, hesaba girmez).
"""
import math
import re

import numpy as np

from src.analysis import spearman
from src.metrics.entity_faithfulness import extract_numbers, in_source


def is_empty(value) -> bool:
    """Excel'de boş bırakılmış hücre: None, NaN ya da yalnızca boşluk."""
    return value is None or value != value or str(value).strip() == ""   # NaN kendine eşit değildir


# --- etiket dosyası denetimi

def label_problems(summaries: list[dict], items: list[dict]) -> list[str]:
    """Eksik ya da kılavuza aykırı etiketlerin listesi. Hiçbir etiketi DEĞİŞTİRMEZ, yalnızca bildirir."""
    problems = []
    codes_with_u = {it["kod"] for it in items if it["etiket"] == "U"}
    for s in summaries:
        if s["sadik"] not in (0, 1):
            problems.append(f"{s['kod']}: sadik sütunu boş ya da 1/0 değil")
        elif s["sadik"] == 1 and s["kod"] in codes_with_u:
            problems.append(f"{s['kod']}: U işaretli öğe var ama özet 1 (kılavuz 3b: 0 olmalı)")
        elif s["sadik"] == 0 and is_empty(s["hata_turu"]):
            problems.append(f"{s['kod']}: özet 0 ama hata türü yazılmamış (kılavuz 3c)")
    for it in items:
        if it["etiket"] not in ("D", "U", "X"):
            problems.append(f"{it['kod']}, öğe {it['no']}: etiket boş ya da D/U/X değil")
    return problems


# --- iki etiketleyicinin uyumu

def cohen_kappa(a: list, b: list) -> float:
    """(gözlenen uyum − şansla beklenen) / (1 − şansla beklenen). 1 tam uyum, 0 şans kadar."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    if expected == 1:                            # ikisi de hep aynı tek etiketi verdi: 0/0
        return math.nan
    return (observed - expected) / (1 - expected)


# --- metrik–insan ilişkisi

def resample_news(news: list, rng) -> np.ndarray:
    """Haberleri yerine koyarak yeniden çeker; seçilen haberin BÜTÜN özetlerinin sıra numaraları."""
    news = np.asarray(news)
    unique = np.unique(news)
    chosen = rng.choice(unique, size=len(unique), replace=True)
    return np.concatenate([np.flatnonzero(news == c) for c in chosen])


def spearman_ci(metric, human, news, n_boot: int, level: float, seed: int) -> dict:
    """Metrik ile insan kararının ilişkisi + haber bazlı bootstrap güven aralığı."""
    metric, human = np.asarray(metric, dtype=float), np.asarray(human, dtype=float)
    rho, n = spearman(metric, human)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        rows = resample_news(news, rng)
        values.append(spearman(metric[rows], human[rows])[0])
    values = [v for v in values if not math.isnan(v)]      # çekilenlerin hepsi 1 ise ρ tanımsız
    if not values:
        return {"rho": rho, "low": math.nan, "high": math.nan, "n": n}
    tail = (1 - level) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return {"rho": rho, "low": float(low), "high": float(high), "n": n}


# --- varlık metriğinin isabeti

def item_supported(item: str, kind: str, source: str, level: str) -> bool:
    """Metrik bu öğeyi haberde buluyor mu? Sayılar değere, isimler yazılışa (düzeye göre) bakar."""
    if kind == "SAYI":
        source_numbers = extract_numbers(source)
        return all(v in source_numbers for v in extract_numbers(item))
    return in_source(item, source, level)


def split_missed(cell) -> list[str]:
    """"Kaçırılan" hücresi -> öğeler. ", " ya da ";" ayırır; "1,5" içindeki virgül ayırmaz."""
    if is_empty(cell):
        return []
    return [part.strip() for part in re.split(r";|,\s+", str(cell)) if part.strip()]


def prf(labels: list[str], supported: list[bool], n_missed: int) -> dict:
    """Alarm = metriğin "haberde yok" demesi; gerçek hata = insanın U demesi. X sayılmaz.
    n_missed: otomatik listede hiç olmayan hatalar; metrik göremediği için hepsi kaçırma (fn)."""
    pairs = list(zip(labels, supported))
    tp = sum(label == "U" and not ok for label, ok in pairs)
    fp = sum(label == "D" and not ok for label, ok in pairs)
    fn = sum(label == "U" and ok for label, ok in pairs) + n_missed
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else math.nan,
        "recall": tp / (tp + fn) if tp + fn else math.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else math.nan,
    }