"""ROUGE puanla. Kullanım:
   python scripts/05_score_rouge.py lead3            -> outputs/scores/rouge_lead3.csv
   python scripts/05_score_rouge.py turna --pilot    -> deneme (validation) özetleri:
                                                        outputs/pilot/scores/rouge_turna.csv
Çıktı özet düzeyinde CSV; ekrana veri seti ortalamaları.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import ROOT, load_config, p, read_jsonl
from src.metrics.rouge_tr import rouge_tr

pilot = "--pilot" in sys.argv
system = [a for a in sys.argv[1:] if not a.startswith("--")][0]
cfg = load_config()
if pilot:
    samples_dir, summ_dir = p(cfg, "samples") / "pilot", ROOT / "outputs" / "pilot"
    scores_dir = ROOT / "outputs" / "pilot" / "scores"
else:
    samples_dir, summ_dir, scores_dir = p(cfg, "samples"), p(cfg, "summaries"), p(cfg, "scores")

rows = []
for name in cfg["datasets"]:
    refs = {r["id"]: r["reference"] for r in read_jsonl(samples_dir / f"{name}.jsonl")}
    for s in read_jsonl(summ_dir / system / f"{name}.jsonl"):
        rows.append({"id": s["id"], "dataset": name, "system": system,
                     **rouge_tr(refs[s["id"]], s["summary"])})

df = pd.DataFrame(rows)
out = scores_dir / f"rouge_{system}.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(df.groupby("dataset")[["rouge1", "rouge2", "rougeL"]].agg(["mean", "count"]).round(2))
