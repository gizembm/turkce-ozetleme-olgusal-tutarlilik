"""Adım 4b: Açık LLM (Gemma-2-9B-it; config open_llm.model) ile özet üret (Colab L4/A100: notebooks/05_open_llm.ipynb).

Deneme (validation, veri seti başına 10 haber):  python scripts/04b_run_open_llm.py --pilot
   -> outputs/pilot/open_llm/<ds>.jsonl
Asıl iş (test, 300'er haber):                    python scripts/04b_run_open_llm.py
   -> outputs/summaries/open_llm/<ds>.jsonl  (05_score_rouge.py open_llm ile puanlanır)

İstem ve uzunluk sınırı Gemini ile aynı (config: prompt_template, summary_max_words).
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
from src.systems.gemini import build_prompt
from src.systems.open_llm import load_llm, model_version, summarize_batch
from src.systems.turna import batches

pilot = "--pilot" in sys.argv
cfg = load_config()
o = cfg["open_llm"]
out_dir = (ROOT / "outputs" / "pilot" / "open_llm") if pilot else (p(cfg, "summaries") / "open_llm")
out_dir.mkdir(parents=True, exist_ok=True)

tok, model = load_llm(o["model"])
# Yüklenen dosyaların klasörü (internetsiz, makinedeki kopyadan) -> sürüm kodu
from huggingface_hub import snapshot_download
version = model_version(o["model"], snapshot_download(o["model"], local_files_only=True))
print(f"model yüklendi: {version}")

for name in cfg["datasets"]:
    out = out_dir / f"{name}.jsonl"
    rows = get_inputs(cfg, name, pilot)
    done = done_ids(out)
    todo = [r for r in rows if r["id"] not in done]
    print(f"{name}: {len(rows)} haber, {len(done)} hazır, {len(todo)} yapılacak")
    start, empty = time.time(), 0
    for group in batches(todo, o["batch_size"]):
        prompts = [build_prompt(cfg["prompt_template"], r["text"], cfg["summary_max_words"][name])
                   for r in group]
        for r, s in zip(group, summarize_batch(tok, model, prompts, o["max_new_tokens"],
                                               o["do_sample"])):
            if s:
                append_jsonl({"id": r["id"], "summary": s, "model_version": version}, out)
            else:
                empty += 1
                print(f"  ATLANDI (boş cevap): {r['id']}")
    print(f"  bitti: {len(todo)} haber, boş {empty}, {time.time() - start:.0f} sn")

# Yeniden üretim için: hangi model, hangi istem, hangi ortam, hangi gün
import torch
import transformers

meta = {"model": version, "do_sample": o["do_sample"], "max_new_tokens": o["max_new_tokens"],
        "dtype": "bfloat16", "prompt_template": cfg["prompt_template"],
        "summary_max_words": cfg["summary_max_words"],
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "split": cfg["pilot_split"] if pilot else cfg["eval_split"],
        "last_run": datetime.date.today().isoformat()}
(out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
