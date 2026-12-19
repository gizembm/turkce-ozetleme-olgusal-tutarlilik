"""Adım 2: Lead-3 özetlerini üret.
Çıktı: outputs/summaries/lead3/<dataset>.jsonl   (id, summary)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import load_config, p, read_jsonl, write_jsonl
from src.systems.lead3 import lead_k

cfg = load_config()
for name in cfg["datasets"]:
    rows = read_jsonl(p(cfg, "samples") / f"{name}.jsonl")
    out = [{"id": r["id"], "summary": lead_k(r["text"], cfg["lead_k"])} for r in rows]
    write_jsonl(out, p(cfg, "summaries") / "lead3" / f"{name}.jsonl")
    print(f"{name}: {len(out)} özet")
