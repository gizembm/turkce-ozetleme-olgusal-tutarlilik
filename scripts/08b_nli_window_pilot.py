"""NLI öncül genişliği teşhisi — YALNIZCA deneme (validation) verisi, Colab GPU.
   python scripts/08b_nli_window_pilot.py
Neden? Deneme verisinde tek cümle öncülü (window=1), birden çok haber cümlesini tek cümlede
birleştiren özetlere (Gemini) doğru olsalar bile çok düşük puan verdi.
Aynı deneme özetlerini window = 1, 2, 3, 0 (haberin tamamı) ile puanlar.
Lead-3 deneme haberlerinden anında üretilir (akıl sağlığı: her genişlikte yüksek olmalı).
Çıktı: outputs/pilot/scores/nli_window.csv + ekranda özet tablolar.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import ROOT, load_config, p, read_jsonl
from src.metrics.nli_consistency import load_nli, nli_scores
from src.systems.lead3 import lead_k

WINDOWS = [1, 2, 3, 0]   # 0 = haberin tamamı (model ~512 parçadan sonrasını keser)
cfg = load_config()
n = cfg["nli"]
pilot_dir = ROOT / "outputs" / "pilot"

# Girdiler: her veri seti için deneme haberleri ve sistemlerin özetleri
data = {}   # (sistem, ds) -> (kaynaklar, özetler, id'ler)
for ds in cfg["datasets"]:
    samples = read_jsonl(p(cfg, "samples") / "pilot" / f"{ds}.jsonl")
    texts = {s["id"]: s["text"] for s in samples}
    data[("lead3", ds)] = ([s["text"] for s in samples],
                           [lead_k(s["text"], cfg["lead_k"]) for s in samples],
                           [s["id"] for s in samples])
    for system in ["turna", "gemini", "gemma"]:
        f = pilot_dir / system / f"{ds}.jsonl"
        if f.exists():
            summ = read_jsonl(f)
            data[(system, ds)] = ([texts[s["id"]] for s in summ], [s["summary"] for s in summ],
                                  [s["id"] for s in summ])

nli = load_nli(n["model"], n["max_length"])
rows = []
for w in WINDOWS:
    for (system, ds), (sources, summaries, ids) in data.items():
        for i, sc in zip(ids, nli_scores(nli, sources, summaries, n["batch_size"], window=w)):
            rows.append({"window": w, "system": system, "dataset": ds, "id": i,
                         "nli_mean": sc["nli_mean"], "nli_min": sc["nli_min"],
                         "support": " | ".join(f"{x:.3f}" for x in sc["support"])})
df = pd.DataFrame(rows)
out = pilot_dir / "scores" / "nli_window.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"-> {out}\n")

# 1) Sistem × genişlik ortalaması (tüm veri setleri birlikte)
print("== nli_mean ortalaması (satır: sistem, sütun: window; 0 = haberin tamamı)")
print(df.pivot_table(index="system", columns="window", values="nli_mean").round(3), "\n")

# 2) Veri seti ayrıntısı
print("== veri seti ayrıntısı")
print(df.pivot_table(index=["system", "dataset"], columns="window", values="nli_mean").round(3), "\n")

# 3) Desteklenmeyen cümle payı: özet cümlelerinin kaçı < 0,5 destek alıyor?
def low_share(s):
    vals = [float(x) for x in "|".join(s).split("|") if x.strip()]
    return sum(v < 0.5 for v in vals) / len(vals)
print("== desteği 0,5'in altında kalan özet cümlesi oranı")
print(df.groupby(["system", "window"])["support"].apply(low_share).unstack().round(3), "\n")

# 4) Bilgi amaçlı: deneme özetlerinde elle bulunmuş hatalar (seçim ölçütü DEĞİL)
WATCH = [("gemini", "Fejsa"), ("turna", "dudak uçuklatan"), ("turna", "JD.com"),
         ("turna", "Jeremy"), ("turna", "1 milyar 340"), ("gemini", "Snowden")]
print("== bilinen örnekler (bilgi amaçlı; window'u bunlara göre SEÇMİYORUZ)")
for system, key in WATCH:
    for (sy, ds), (_, summaries, ids) in data.items():
        if sy != system:
            continue
        for i, s in zip(ids, summaries):
            if key in s:
                vals = df[(df.system == sy) & (df.id == i)].set_index("window")["nli_mean"]
                print(f"[{sy}/{ds}] '{key}': " + "  ".join(f"w{w}={vals[w]:.3f}" for w in WINDOWS))
                print(f"     {s[:160]}")
