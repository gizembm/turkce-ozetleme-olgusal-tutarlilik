"""Veri yükleme, filtreleme ve sabit tohumla örneklem seçimi.

Sızıntı notu: Hiçbir model eğitmiyoruz, ama yalnızca TEST bölümünü kullanıyoruz.
TURNA'nın ince ayarlı modelleri MLSUM ve TR-News'in EĞİTİM bölümünde eğitildi;
resmi test bölümünü kullandığımız sürece bu modeller örneklerimizi görmemiştir.
"""
import hashlib
import random

from .text_tr import tr_words


def load_raw(raw_dir, name: str, split: str) -> list[dict]:
    """00_download_data.ipynb'in kaydettiği ortak biçimli parquet'i okur.
    Dönen kayıtlar: {'id', 'text', 'reference'}"""
    import pandas as pd
    from pathlib import Path

    path = Path(raw_dir) / name / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Önce notebooks/00_download_data.ipynb'i çalıştır.")
    df = pd.read_parquet(path, columns=["id", "text", "reference"])
    return df.to_dict("records")


def get_inputs(cfg: dict, name: str, pilot: bool) -> list[dict]:
    """Bir sistemin özetleyeceği haberler.
    pilot=True : validation bölümünden aynı filtrelerle pilot_n haber (test'e bakılmaz).
                 Seed sabit olduğu için her sistem AYNI deneme haberlerini alır.
    pilot=False: 01_prepare_data.py'nin seçtiği test haberleri."""
    from .io_utils import p, read_jsonl, write_jsonl

    if not pilot:
        return read_jsonl(p(cfg, "samples") / f"{name}.jsonl")
    path = p(cfg, "samples") / "pilot" / f"{name}.jsonl"
    if path.exists():   # zaten seçildiyse yeniden yazma (Drive'da yerel+Colab çakışmasın)
        return read_jsonl(path)
    f = cfg["filters"]
    rows, _ = filter_and_sample(load_raw(p(cfg, "raw"), name, cfg["pilot_split"]),
                                cfg["pilot_n"], cfg["seed"], f["min_words"], f["max_words"], f["dedupe"])
    write_jsonl(rows, path)
    return rows


def filter_and_sample(records: list[dict], n: int, seed: int, min_words: int,
                      max_words: int, dedupe: bool = True) -> tuple[list[dict], dict]:
    """records: {'id','text','reference'} sözlükleri.
    Önce filtre, sonra örneklem. Sayılar rapor için döndürülür."""
    stats = {"raw": len(records)}

    kept, seen = [], set()
    n_short = n_long = n_dup = n_empty_ref = 0
    for r in records:
        if not r["reference"].strip():
            n_empty_ref += 1
            continue
        n_words = len(tr_words(r["text"]))
        if n_words < min_words:
            n_short += 1
            continue
        if n_words > max_words:
            n_long += 1
            continue
        if dedupe:
            h = hashlib.md5(r["text"].strip().encode("utf-8")).hexdigest()
            if h in seen:
                n_dup += 1
                continue
            seen.add(h)
        kept.append(r)

    stats.update(empty_reference=n_empty_ref, too_short=n_short, too_long=n_long,
                 duplicate=n_dup, after_filter=len(kept))

    if len(kept) < n:
        raise ValueError(f"Filtreden sonra yalnızca {len(kept)} örnek kaldı, {n} istendi.")

    # Sıralama sabit olsun diye id'ye göre sırala, sonra tohumlu örnekle.
    kept.sort(key=lambda r: r["id"])
    sample = random.Random(seed).sample(kept, n)
    stats["sampled"] = len(sample)
    return sample, stats
