"""Adım 11: Yapay zekâ hakem (OpenAI API). Yerelde çalışır; code/.env içinde OPENAI_API_KEY gerekir.
   python scripts/11_run_judge.py --sinav      -> cevabı bilinen uydurma sorular (configs/hakem_sinavi.yaml)
   python scripts/11_run_judge.py --pilot      -> deneme (validation) özetleri -> outputs/pilot/judge/
   python scripts/11_run_judge.py --etiketli   -> yalnız elle etiketlenen 90 özet (annotation/anahtar.csv, prova hariç)
   python scripts/11_run_judge.py              -> bütün test özetleri (3 sistem × 900) -> outputs/judge/
Sıra: sınav -> pilot -> (soru sabitlenir) -> test. Kararlar ekrana YAZILMAZ: etiketleyiciler görmesin.
İş yarıda kesilirse aynı komutu tekrar çalıştır: biten özetler atlanır.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import ROOT, append_jsonl, done_ids, load_config, p, read_jsonl
from src.metrics.llm_judge import ask_judge, build_judge_prompt, cost_usd, load_exam, make_client

cfg = load_config()
j = cfg["judge"]
load_dotenv(ROOT / ".env")
client = make_client(j["timeout_seconds"], j["max_retries"])

if "--sinav" in sys.argv:
    rows, correct = [], 0
    for q in load_exam(ROOT / "configs" / "hakem_sinavi.yaml"):
        r = ask_judge(client, build_judge_prompt(j["prompt"], q["text"], q["summary"]), j)
        rows.append(r)
        print(f"{'DOĞRU ' if r['sadik'] == q['sadik'] else 'YANLIŞ'} {q['id']} beklenen {q['sadik']}, "
              f"hakem {r['sadik']} | {q['kural']}\n         {r['gerekce']}")
        correct += r["sadik"] == q["sadik"]
    print(f"\n{correct}/{len(rows)} doğru, maliyet: {cost_usd(rows, j):.4f} $")
    sys.exit()

pilot = "--pilot" in sys.argv
if pilot:
    samples_dir, summ_dir = p(cfg, "samples") / "pilot", ROOT / "outputs" / "pilot"
    out_dir = summ_dir / "judge"
else:
    samples_dir, summ_dir, out_dir = p(cfg, "samples"), p(cfg, "summaries"), p(cfg, "judge")
out_dir.mkdir(parents=True, exist_ok=True)

# Soru ya da model değiştiyse eski cevaplarla yenileri aynı dosyada karışmasın
settings = {k: j[k] for k in ("model", "effort", "prompt")}
meta = out_dir / "meta.json"
if meta.exists() and json.loads(meta.read_text(encoding="utf-8")) != settings:
    sys.exit(f"{out_dir} başka bir soru/model ile üretilmiş. Önce o klasörün adını değiştir.")
meta.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")

only = None      # None: hepsi; değilse yalnız bu (sistem, id) çiftleri
if "--etiketli" in sys.argv:
    key = pd.read_csv(ROOT / "annotation" / "anahtar.csv")
    key = key[~key["code"].str.startswith("P")]      # prova özetleri test değil
    only = set(zip(key["system"], key["id"]))

spent = []
for system in cfg["analysis"]["ranked_systems"]:
    for ds in cfg["datasets"]:
        texts = {r["id"]: r["text"] for r in read_jsonl(samples_dir / f"{ds}.jsonl")}
        out = out_dir / system / f"{ds}.jsonl"
        done = done_ids(out)
        todo = [r for r in read_jsonl(summ_dir / system / f"{ds}.jsonl")
                if r["id"] not in done and (only is None or (system, r["id"]) in only)]
        unanswered = 0
        for i, r in enumerate(todo, start=1):
            answer = ask_judge(client, build_judge_prompt(j["prompt"], texts[r["id"]], r["summary"]), j)
            spent.append(answer)
            if answer["sadik"] is None:
                unanswered += 1          # yazılmaz: komut tekrar çalışınca yeniden sorulur
            else:
                append_jsonl({"id": r["id"], **answer}, out)
            if i % 50 == 0:
                print(f"  {system}/{ds}: {i}/{len(todo)}, şimdiye kadar {cost_usd(spent, j):.3f} $")
        print(f"{system}/{ds}: {len(done)} hazırdı, {len(todo)} soruldu, {unanswered} cevapsız")
print(f"toplam: {len(spent)} soru, {cost_usd(spent, j):.4f} $")
