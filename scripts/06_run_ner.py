"""Özetlerdeki isimleri bul (NER). Colab'da çalışır: notebooks/03_ner.ipynb. Kullanım:
   python scripts/06_run_ner.py                 -> özeti olan TÜM sistemler
   python scripts/06_run_ner.py gemini          -> yalnızca bu sistem(ler)
   python scripts/06_run_ner.py --pilot         -> deneme (validation) özetleri
Girdi : outputs/summaries/<sistem>/<ds>.jsonl     (id, summary)
Çıktı : outputs/entities/<sistem>/<ds>.jsonl      (id, entities: [{text, type, score}])
Dosya her seferinde baştan yazılır (hızlı iş; Gemini tamamlanınca yalnızca onu tekrar çalıştır).
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import ROOT, load_config, p, read_jsonl, write_jsonl
from src.ner import load_ner, run_ner

pilot = "--pilot" in sys.argv
cfg = load_config()
n = cfg["ner"]
if pilot:
    summ_dir, ent_dir = ROOT / "outputs" / "pilot", ROOT / "outputs" / "pilot" / "entities"
else:
    summ_dir, ent_dir = p(cfg, "summaries"), p(cfg, "entities")

# Sistem adları komut satırından; verilmezse özet klasöründeki tüm sistemler
systems = [a for a in sys.argv[1:] if not a.startswith("--")]
if not systems:
    systems = sorted(d.name for d in summ_dir.iterdir()
                     if d.is_dir() and d.name not in ("scores", "entities"))
print("sistemler:", systems)

ner = load_ner(n["model"], n["aggregation"])
for system in systems:
    for ds in cfg["datasets"]:
        src = summ_dir / system / f"{ds}.jsonl"
        if not src.exists():
            print(f"{system}/{ds}: özet dosyası yok, atlandı")
            continue
        rows = read_jsonl(src)
        found = run_ner(ner, [r["summary"] for r in rows], n["batch_size"], n["min_score"])
        write_jsonl([{"id": r["id"], "entities": e} for r, e in zip(rows, found)],
                    ent_dir / system / f"{ds}.jsonl")
        # Kısa kontrol: özet başına isim sayısı ve tür dağılımı
        types = Counter(e["type"] for ents in found for e in ents)
        print(f"{system}/{ds}: {len(rows)} özet, özet başına {sum(types.values()) / len(rows):.2f} isim, "
              f"{dict(types)}, isimsiz özet {sum(not e for e in found)}")
