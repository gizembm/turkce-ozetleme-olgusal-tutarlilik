"""NLI tutarlılık puanla (Colab GPU: notebooks/04_nli.ipynb). Kullanım:
   python scripts/08_run_nli.py                 -> özeti olan TÜM sistemler
   python scripts/08_run_nli.py lead3 turna     -> yalnızca bu sistemler
   python scripts/08_run_nli.py --pilot         -> deneme (validation) özetleri
Çıktı: outputs/scores/nli_<sistem>.csv — özet başına:
   nli (config'teki ana skor), nli_mean, nli_min, cümle sayıları,
   support (özet cümlesi başına en iyi destek, " | " ile; hata analizi için)
   nli_mean_w1, support_w1: ek analiz (config nli.extra_window; null ise bu sütunlar yok)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import ROOT, load_config, p, read_jsonl
from src.metrics.nli_consistency import load_nli, nli_row, nli_scores

pilot = "--pilot" in sys.argv
cfg = load_config()
n = cfg["nli"]
if pilot:
    samples_dir, summ_dir = p(cfg, "samples") / "pilot", ROOT / "outputs" / "pilot"
    scores_dir = summ_dir / "scores"
else:
    samples_dir, summ_dir, scores_dir = p(cfg, "samples"), p(cfg, "summaries"), p(cfg, "scores")

systems = [a for a in sys.argv[1:] if not a.startswith("--")]
if not systems:
    systems = sorted(d.name for d in summ_dir.iterdir()
                     if d.is_dir() and d.name not in ("scores", "entities"))
print("sistemler:", systems)

nli = load_nli(n["model"], n["max_length"])
for system in systems:
    rows = []
    for name in cfg["datasets"]:
        summ_file = summ_dir / system / f"{name}.jsonl"
        if not summ_file.exists():
            print(f"{system}/{name}: özet dosyası yok, atlandı")
            continue
        sources = {r["id"]: r["text"] for r in read_jsonl(samples_dir / f"{name}.jsonl")}
        summaries = read_jsonl(summ_file)
        print(f"{system}/{name}: {len(summaries)} özet")
        src_texts = [sources[s["id"]] for s in summaries]
        summ_texts = [s["summary"] for s in summaries]
        main = nli_scores(nli, src_texts, summ_texts, n["batch_size"], n["window"])
        extra = [None] * len(summaries)          # ek analiz kapalıysa boş kalır
        if n["extra_window"] is not None:
            extra = nli_scores(nli, src_texts, summ_texts, n["batch_size"], n["extra_window"])
        for s, m, e in zip(summaries, main, extra):
            rows.append({"dataset": name, "system": system, "id": s["id"],
                         **nli_row(m, n["aggregate"], e, n["extra_window"])})
    if not rows:
        continue
    df = pd.DataFrame(rows)
    out = scores_dir / f"nli_{system}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"-> {out} (ana skor: {n['aggregate']}, pencere {n['window']}, ek {n['extra_window']})")
    means = [c for c in df.columns if c.startswith(("nli_mean", "nli_min"))]
    print(df.groupby("dataset")[means].agg(["mean", "count"]).round(3).to_string())
