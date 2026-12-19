"""Adım 4: TURNA ile özet üret (GPU'lu Colab'da: notebooks/02_turna.ipynb).

Deneme (validation, veri seti başına 10 haber):  python scripts/04_run_turna.py --pilot
   -> outputs/pilot/turna/<ds>.jsonl
Asıl iş (test, 300'er haber):                    python scripts/04_run_turna.py
   -> outputs/summaries/turna/<ds>.jsonl  (05_score_rouge.py turna ile puanlanır)

Yarıda kesilirse (Colab bağlantısı koptu) AYNI komutu tekrar çalıştır: biten özetleri atlar.
"""
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import get_inputs
from src.io_utils import ROOT, append_jsonl, done_ids, load_config, p
from src.systems.turna import batches, load_model, model_for, summarize_batch

pilot = "--pilot" in sys.argv
cfg = load_config()
t = cfg["turna"]
out_dir = (ROOT / "outputs" / "pilot" / "turna") if pilot else (p(cfg, "summaries") / "turna")
out_dir.mkdir(parents=True, exist_ok=True)

loaded_name, tok, model, device = None, None, None, None
for name in cfg["datasets"]:
    out = out_dir / f"{name}.jsonl"
    rows = get_inputs(cfg, name, pilot)
    done = done_ids(out)
    todo = [r for r in rows if r["id"] not in done]
    model_name = model_for(t, name)
    print(f"{name}: {len(rows)} haber, {len(done)} hazır, {len(todo)} yapılacak  [{model_name}]")
    if not todo:
        continue

    # tr_news ve xlsum aynı modeli kullanır: zaten yüklüyse tekrar yükleme
    if model_name != loaded_name:
        tok, model, device = load_model(model_name)
        loaded_name = model_name
        print(f"  model yüklendi ({device})")

    start = time.time()
    for group in batches(todo, t["batch_size"]):
        summaries = summarize_batch(tok, model, device, [r["text"] for r in group],
                                    t["max_input_tokens"], t["generation"])
        for r, s in zip(group, summaries):
            append_jsonl({"id": r["id"], "summary": s}, out)   # grup biter bitmez diske
    print(f"  bitti: {len(todo)} özet, {time.time() - start:.0f} sn")

# Yeniden üretim için: hangi model, hangi ayar, hangi sürüm, hangi gün
import torch
import transformers

meta = {"models": {n: model_for(t, n) for n in cfg["datasets"]},
        "max_input_tokens": t["max_input_tokens"], "generation": t["generation"],
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "split": cfg["pilot_split"] if pilot else cfg["eval_split"],
        "last_run": datetime.date.today().isoformat()}
(out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
