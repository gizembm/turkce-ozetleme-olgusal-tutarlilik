"""Adım 3: Google API'si üzerinden LLM ile özet üret (Gemini veya Gemma).

Deneme (validation, veri seti başına 10 haber):  python scripts/03_run_gemini.py --pilot
   -> girdiler data/samples/pilot/<ds>.jsonl, özetler outputs/pilot/gemini/<ds>.jsonl
Asıl iş (test, 300'er haber):                    python scripts/03_run_gemini.py
   -> özetler outputs/summaries/gemini/<ds>.jsonl  (05_score_rouge.py gemini ile puanlanır)
Gemma için sistem adını ver:                     python scripts/03_run_gemini.py gemma --pilot
   (sistem adı = config.yaml'daki bölüm adı = çıktı klasörünün adı; verilmezse gemini)

İş yarıda kesilirse (günlük sınır, internet) AYNI komutu tekrar çalıştır: biten özetleri atlar.
"""
import datetime
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import get_inputs
from src.io_utils import ROOT, append_jsonl, done_ids, load_config, p
from src.systems.gemini import build_prompt, make_client, summarize

pilot = "--pilot" in sys.argv
names = [a for a in sys.argv[1:] if not a.startswith("--")]
system = names[0] if names else "gemini"     # "gemini" veya "gemma"
cfg = load_config()
g = cfg[system]
load_dotenv(ROOT / ".env")          # GEMINI_API_KEY'i code/.env'den ortam değişkenine yükler
client = make_client(g["timeout_seconds"])

if pilot:
    out_dir = ROOT / "outputs" / "pilot" / system
else:
    out_dir = p(cfg, "summaries") / system
out_dir.mkdir(parents=True, exist_ok=True)


for name in cfg["datasets"]:
    out = out_dir / f"{name}.jsonl"
    rows = get_inputs(cfg, name, pilot)
    done = done_ids(out)
    todo = [r for r in rows if r["id"] not in done]
    print(f"{name}: {len(rows)} haber, {len(done)} hazır, {len(todo)} yapılacak")

    skipped = 0
    for i, r in enumerate(todo, start=1):
        prompt = build_prompt(cfg["prompt_template"], r["text"], cfg["summary_max_words"][name])
        summary, version = summarize(client, prompt, g["model"], g["temperature"], cfg["seed"],
                                     g["max_tries"], g["retry_wait_seconds"])
        if summary:
            append_jsonl({"id": r["id"], "summary": summary, "model_version": version}, out)
        else:
            skipped += 1
            print(f"  ATLANDI (boş cevap, büyük olasılıkla güvenlik filtresi): {r['id']}")
        if i % 10 == 0:
            print(f"  {i}/{len(todo)}")
        time.sleep(g["seconds_between_requests"])
    print(f"{name}: bitti, atlanan {skipped}")

# Yeniden üretim için: hangi model, hangi istem, hangi gün
meta = {"model": g["model"], "temperature": g["temperature"], "seed": cfg["seed"],
        "prompt_template": cfg["prompt_template"], "summary_max_words": cfg["summary_max_words"],
        "split": cfg["pilot_split"] if pilot else cfg["eval_split"],
        "last_run": datetime.date.today().isoformat()}
(out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
