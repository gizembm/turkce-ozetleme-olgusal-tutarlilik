"""Adım 12: Bilge-embedding-1B ile özet–haber benzerliği (yerel, işlemci). Ek, keşif amaçlı ölçüm.
   python scripts/12_score_bilge.py --etiketli   -> yalnız elle etiketlenen 90 özet (annotation/anahtar.csv)
   python scripts/12_score_bilge.py              -> 3 sistemin bütün test özetleri
Çıktı: outputs/scores/bilge_<sistem>.csv  (dataset, system, id, bilge). 09b_human_eval.py kendiliğinden okur.
Gerekenler: transformers 4.57 (requirements'taki not) ve config'teki bilge.model_dir klasörü.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import ROOT, load_config, p, read_jsonl
from src.metrics.bilge_similarity import cosine, embed, load_bilge

cfg = load_config()
b = cfg["bilge"]
only = None      # None: hepsi; değilse yalnız bu (sistem, id) çiftleri
if "--etiketli" in sys.argv:
    key = pd.read_csv(ROOT / "annotation" / "anahtar.csv")
    key = key[~key["code"].str.startswith("P")]      # prova özetleri test değil
    only = set(zip(key["system"], key["id"]))

start = time.time()
tokenizer, model = load_bilge(str((ROOT / b["model_dir"]).resolve()))
print(f"model yüklendi ({time.time() - start:.0f} sn)")


def vectors(texts):
    """Metinleri batch_size'lık gruplar halinde parmak izine çevirir."""
    out = []
    for i in range(0, len(texts), b["batch_size"]):
        out.append(embed(tokenizer, model, texts[i:i + b["batch_size"]], b["instruction"], b["max_length"]))
    return [v for part in out for v in part]


news_cache = {}   # haber id -> parmak izi
for system in cfg["analysis"]["ranked_systems"]:
    rows = []
    for ds in cfg["datasets"]:
        texts = {r["id"]: r["text"] for r in read_jsonl(p(cfg, "samples") / f"{ds}.jsonl")}
        summaries = [r for r in read_jsonl(p(cfg, "summaries") / system / f"{ds}.jsonl")
                     if only is None or (system, r["id"]) in only]
        if not summaries:
            continue
        s_vec = vectors([r["summary"] for r in summaries])
        new = [r["id"] for r in summaries if r["id"] not in news_cache]
        news_cache.update(zip(new, vectors([texts[i] for i in new])))   # 3 sistem aynı haberi özetler: bir kez
        n_vec = [news_cache[r["id"]] for r in summaries]
        scores = cosine(torch.stack(s_vec), torch.stack(n_vec))
        for r, score in zip(summaries, scores):
            rows.append({"dataset": ds, "system": system, "id": r["id"], "bilge": score})
        print(f"{system}/{ds}: {len(summaries)} özet ({time.time() - start:.0f} sn)", flush=True)
    out = p(cfg, "scores") / f"bilge_{system}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")
