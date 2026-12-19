"""Etiketsiz analiz tabloları (yerelde çalışır). Kullanım: python scripts/09_analyze.py
Girdi: outputs/scores/{rouge,entity,nli}_<sistem>.csv + örneklem ve özetler
Çıktı: outputs/tables/ (Excel'de açılır CSV'ler)
   tablo1_puanlar      sistem × veri seti × metrik: ortalama + güven aralığı
   tablo2_siralama     her veri setinde metriklere göre sistem sırası
   tablo3_farklar      sistem çiftleri: ortalama fark, Wilcoxon p, Holm düzeltmeli p
   tablo4_korelasyon   ROUGE ile sadakat metrikleri özet özet birlikte yükseliyor mu (Spearman)
   tablo5_kopyalama    KEŞİF AMAÇLI: yeni bigram dilimlerine göre NLI
"""
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import (bootstrap_ci, holm, new_bigram_rate, novelty_bin,
                          paired_wilcoxon, rank_systems, spearman)
from src.io_utils import load_config, p, read_jsonl

cfg = load_config()
a = cfg["analysis"]
datasets = list(cfg["datasets"])
systems = [a["control_system"]] + a["ranked_systems"]


def load_scores(system: str) -> pd.DataFrame:
    """Bir sistemin üç puan dosyasını haber kimliğine göre yan yana getirir + yeni bigram oranı."""
    df = pd.read_csv(p(cfg, "scores") / f"rouge_{system}.csv")
    for metric in ("entity", "nli"):
        other = pd.read_csv(p(cfg, "scores") / f"{metric}_{system}.csv")
        df = df.merge(other, on=["dataset", "system", "id"], how="outer", validate="one_to_one")
    expected = cfg["n_per_dataset"] * len(datasets)
    if len(df) != expected or df[["rouge1", "nli"]].isna().any().any():
        raise ValueError(f"{system}: puan dosyaları eksik ya da kimlikler uyuşmuyor ({len(df)} satır)")
    rates = {}
    for ds in datasets:
        sources = {r["id"]: r["text"] for r in read_jsonl(p(cfg, "samples") / f"{ds}.jsonl")}
        for r in read_jsonl(p(cfg, "summaries") / system / f"{ds}.jsonl"):
            rates[r["id"]] = new_bigram_rate(sources[r["id"]], r["summary"])
    df["yeni_bigram"] = df["id"].map(rates)
    return df


def save(rows: list[dict], name: str) -> pd.DataFrame:
    """Tabloyu yazar (utf-8-sig: Excel Türkçe harfleri doğru açsın) ve ekrana basar."""
    df = pd.DataFrame(rows)
    out = p(cfg, "tables") / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n== {name}\n{df.round(4).to_string(index=False)}")
    return df


scores = pd.concat([load_scores(s) for s in systems])


def column(ds: str, system: str, metric: str) -> pd.Series:
    """Bir veri seti ve sistemin puanları, haber kimliğine göre sıralı (eşleştirme için)."""
    part = scores[(scores.dataset == ds) & (scores.system == system)]
    return part.set_index("id")[metric].sort_index()


# Tablo 1: ortalama + güven aralığı
rows = []
for ds in datasets:
    for system in systems:
        for metric in a["all_metrics"]:
            values = column(ds, system, metric)
            mean, low, high = bootstrap_ci(values, a["n_boot"], a["ci_level"], cfg["seed"])
            rows.append({"dataset": ds, "system": system, "metric": metric, "mean": mean,
                         "low": low, "high": high, "n": int(values.notna().sum())})
t1 = save(rows, "tablo1_puanlar")

# Tablo 2: sıralama (kontrol sistemi hariç)
rows = []
for ds in datasets:
    for metric in a["main_metrics"]:
        part = t1[(t1.dataset == ds) & (t1.metric == metric) & t1.system.isin(a["ranked_systems"])]
        rows.append({"dataset": ds, "metric": metric,
                     "sira": " > ".join(rank_systems(dict(zip(part.system, part["mean"]))))})
save(rows, "tablo2_siralama")

# Tablo 3: sistem çiftleri; Holm düzeltmesi tablodaki BÜTÜN testler üzerinden
rows = []
for ds in datasets:
    for metric in a["main_metrics"]:
        for s1, s2 in combinations(a["ranked_systems"], 2):
            result = paired_wilcoxon(column(ds, s1, metric), column(ds, s2, metric))
            rows.append({"dataset": ds, "metric": metric, "a": s1, "b": s2, **result})
for row, p_adj in zip(rows, holm([r["p"] for r in rows])):
    row["p_holm"] = p_adj
save(rows, "tablo3_farklar")

# Tablo 4: ROUGE–sadakat ilişkisi, her sistem ve veri seti ayrı
rouge, *faithfulness = a["main_metrics"]
rows = []
for ds in datasets:
    for system in systems:
        for metric in faithfulness:
            rho, n = spearman(column(ds, system, rouge), column(ds, system, metric))
            rows.append({"dataset": ds, "system": system, "x": rouge, "y": metric, "rho": rho, "n": n})
save(rows, "tablo4_korelasyon")

# Tablo 5 (keşif amaçlı): benzer oranda yeniden yazılmış özetlerde NLI
scores["dilim"] = [novelty_bin(x, a["novelty_edges"]) for x in scores["yeni_bigram"]]
rows = []
for (dilim, system), part in scores.groupby(["dilim", "system"]):
    if system in a["ranked_systems"]:
        mean, low, high = bootstrap_ci(part["nli"], a["n_boot"], a["ci_level"], cfg["seed"])
        rows.append({"yeni_bigram": dilim, "system": system, "nli": mean, "low": low,
                     "high": high, "n": len(part)})
save(rows, "tablo5_kopyalama")