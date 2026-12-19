"""Varlık sadakati puanla (yerel, CPU). Önce NER çalışmış olmalı (06_run_ner.py, Colab). Kullanım:
   python scripts/07_score_entity.py turna           -> outputs/scores/entity_turna.csv
   python scripts/07_score_entity.py turna --pilot   -> outputs/pilot/scores/entity_turna.csv
Düzeyler (L0/L1/L2) ve sayıların dahil olup olmadığı config'teki 'entity' bölümünden.
Çıktı özet düzeyinde CSV; ekrana veri seti ortalamaları (NaN = isimsiz özet, ortalamaya girmez).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import ROOT, load_config, p, read_jsonl
from src.metrics.entity_faithfulness import entity_rows

pilot = "--pilot" in sys.argv
system = [a for a in sys.argv[1:] if not a.startswith("--")][0]
cfg = load_config()
levels, include_numbers = cfg["entity"]["levels"], cfg["entity"]["include_numbers"]
if pilot:
    samples_dir, summ_dir = p(cfg, "samples") / "pilot", ROOT / "outputs" / "pilot"
    ent_dir, scores_dir = summ_dir / "entities", summ_dir / "scores"
else:
    samples_dir, summ_dir = p(cfg, "samples"), p(cfg, "summaries")
    ent_dir, scores_dir = p(cfg, "entities"), p(cfg, "scores")

rows = []
for name in cfg["datasets"]:
    ent_file = ent_dir / system / f"{name}.jsonl"
    if not ent_file.exists():
        print(f"{name}: NER çıktısı yok ({ent_file}), atlandı")
        continue
    sources = {r["id"]: r["text"] for r in read_jsonl(samples_dir / f"{name}.jsonl")}
    summaries = read_jsonl(summ_dir / system / f"{name}.jsonl")
    entities = {r["id"]: r["entities"] for r in read_jsonl(ent_file)}
    new = entity_rows(summaries, entities, sources, levels, include_numbers)
    if len(new) < len(summaries):
        print(f"{name}: {len(summaries) - len(new)} özetin NER'i yok, atlandı "
              f"(06_run_ner.py {system} ile yeniden çalıştır)")
    rows += [{"dataset": name, "system": system, **r} for r in new]

df = pd.DataFrame(rows)
out = scores_dir / f"entity_{system}.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"sayılar dahil: {include_numbers} -> {out}")
score_cols = [f"score_{level}" for level in levels]
summary = df.groupby("dataset")[score_cols].mean().round(3)
summary["n"] = df.groupby("dataset").size()
summary["isimsiz (NaN)"] = df.groupby("dataset")[score_cols[0]].apply(lambda s: s.isna().sum())
print(summary)
