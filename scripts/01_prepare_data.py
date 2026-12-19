"""Adım 1: Drive'daki ham veriden (data/raw) her veri setinin test bölümünü filtrele
ve seed ile 300 haber seç.
Çıktı: data/samples/<dataset>.jsonl  ve  data/samples/stats.json
Çalıştır:  python scripts/01_prepare_data.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import filter_and_sample, load_raw
from src.io_utils import load_config, p, write_jsonl

cfg = load_config()
f = cfg["filters"]
all_stats = {}
for name in cfg["datasets"]:
    records = load_raw(p(cfg, "raw"), name, cfg["eval_split"])
    sample, stats = filter_and_sample(records, cfg["n_per_dataset"], cfg["seed"],
                                      f["min_words"], f["max_words"], f["dedupe"])
    write_jsonl(sample, p(cfg, "samples") / f"{name}.jsonl")
    all_stats[name] = stats
    print(f"{name}: {stats}")

(p(cfg, "samples") / "stats.json").write_text(
    json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")
