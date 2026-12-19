"""Ortak okuma/yazma ve ayar yükleme. Tüm ara çıktılar JSONL: satır başına bir kayıt."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]   # code/ klasörü


def load_config(path: str | Path = ROOT / "configs" / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(row: dict, path: str | Path) -> None:
    """Tek bir kaydı dosyanın SONUNA ekler. Uzun işlerde her sonuç gelir gelmez
    diske yazılsın diye: iş yarıda kesilirse o ana kadarkiler kaybolmaz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def done_ids(path: str | Path) -> set:
    """Dosyada zaten olan id'ler (kaldığı yerden devam için). Dosya yoksa boş küme."""
    if not Path(path).exists():
        return set()
    return {r["id"] for r in read_jsonl(path)}


def p(cfg: dict, key: str) -> Path:
    """config'teki göreli yolu code/ köküne göre mutlak yola çevirir."""
    return ROOT / cfg["paths"][key]
