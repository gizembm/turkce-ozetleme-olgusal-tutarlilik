"""Adım 10: İnsan etiketleme dosyalarını hazırla (yerel). Kılavuz: annotation/KILAVUZ.md
   python scripts/10_make_annotation.py
Gerekenler: 3 sistemin test özetleri (outputs/summaries/) ve NER çıktıları (outputs/entities/).
Çıktı (annotation/):
   etiketleme_gizem.xlsx    90 özet (30 haber × 3 sistem) + 5 özetlik prova
   etiketleme_arkadas.xlsx  aynı kodlarla 30 özet (10 haber × 3) + aynı prova
   anahtar.csv              kod -> veri seti, haber id, SİSTEM. Etiketleyiciler AÇMAZ; analiz kullanır.
Var olan Excel dosyasının üzerine YAZMAZ (etiketleme başlamış olabilir). Yeniden üretmek için: --force
Denemek için: --systems turna,gemini --out <başka klasör>
"""
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.annotation import arrange, friend_rows, pick_news, summary_items, write_workbook
from src.io_utils import ROOT, load_config, p, read_jsonl


def arg(name, default):
    """--ad değer biçimindeki seçeneği okur."""
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


cfg = load_config()
a = cfg["annotation"]
seed = cfg["seed"]
systems = arg("--systems", ",".join(a["systems"])).split(",")
out_dir = Path(arg("--out", ROOT / "annotation"))
out_dir.mkdir(parents=True, exist_ok=True)
main_xlsx, friend_xlsx = out_dir / "etiketleme_gizem.xlsx", out_dir / "etiketleme_arkadas.xlsx"
if (main_xlsx.exists() or friend_xlsx.exists()) and "--force" not in sys.argv:
    sys.exit(f"{main_xlsx.name} zaten var: etiketleme başlamış olabilir, üzerine yazmıyorum (--force).")

# Kılavuzda çözülmüş örnek olarak kullanılan deneme haberleri: provada tekrar sorulmaz
GUIDE_NEWS = {"mlsum-validation-011176", "mlsum-validation-001942", "tr_news-validation-001940",
              "xlsum-validation-000456", "xlsum-validation-000102"}


def load(base: Path, ent_base: Path, sample_dir: Path, system: str, ds: str):
    """Bir sistem + veri seti için {id: (haber, özet, isimler)}. Özet ya da NER yoksa boş."""
    f_sum, f_ent = base / system / f"{ds}.jsonl", ent_base / system / f"{ds}.jsonl"
    if not (f_sum.exists() and f_ent.exists()):
        return {}
    texts = {r["id"]: r["text"] for r in read_jsonl(sample_dir / f"{ds}.jsonl")}
    ents = {r["id"]: r["entities"] for r in read_jsonl(f_ent)}
    return {r["id"]: (texts[r["id"]], r["summary"], ents.get(r["id"], []))
            for r in read_jsonl(f_sum) if r["id"] in ents}


def sheet_rows(rows, data):
    """Excel satırları: özet sayfası + öğe sayfası (öğeler özet başına 1'den numaralanır)."""
    summaries, items = [], []
    for r in rows:
        text, summary, ents = data[(r["system"], r["dataset"])][r["id"]]
        summaries.append({"code": r["code"], "haber": text, "ozet": summary})
        for no, it in enumerate(summary_items(summary, ents), start=1):
            items.append({"code": r["code"], "no": no, **it})
    return summaries, items


# 1) Asıl özetler: her veri setinde tüm sistemlerin özetlediği haberlerden 10'ar
data, rows = {}, []
for ds in cfg["datasets"]:
    for s in systems:
        data[(s, ds)] = load(p(cfg, "summaries"), p(cfg, "entities"), p(cfg, "samples"), s, ds)
        if not data[(s, ds)]:
            sys.exit(f"{s}/{ds}: özet ya da NER çıktısı yok. Önce 04b/06'yı çalıştır.")
    chosen = pick_news({s: list(data[(s, ds)]) for s in systems}, a["news_per_dataset"], seed)
    rows += [{"id": i, "dataset": ds} for i in chosen]
by_id = {r["id"]: r["dataset"] for r in rows}
rows = [{**r, "dataset": by_id[r["id"]]} for r in arrange(list(by_id), systems, seed)]
friend = friend_rows(rows, a["friend_news"], seed)

# 2) Prova: deneme (validation) özetlerinden, kılavuz örnekleri hariç
pilot = ROOT / "outputs" / "pilot"
candidates = []
for ds in cfg["datasets"]:
    for s in systems:
        # deneme özetleri ayrı anahtarla ("pilot_turna"), test özetleriyle karışmasın
        d = load(pilot, pilot / "entities", p(cfg, "samples") / "pilot", s, ds)
        data[(f"pilot_{s}", ds)] = d
        candidates += [{"id": i, "dataset": ds, "system": f"pilot_{s}"} for i in sorted(d)
                       if i not in GUIDE_NEWS]
prova = random.Random(seed).sample(candidates, a["prova_n"])
prova = [{**r, "code": f"P{k:03d}"} for k, r in enumerate(prova, start=1)]

# 3) Yaz
prova_s, prova_i = sheet_rows(prova, data)
s_main, i_main = sheet_rows(rows, data)
s_friend, i_friend = sheet_rows(friend, data)
write_workbook(main_xlsx, s_main, i_main, prova_s, prova_i)
write_workbook(friend_xlsx, s_friend, i_friend, prova_s, prova_i)
with open(out_dir / "anahtar.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["code", "dataset", "id", "system", "arkadas"])
    w.writeheader()
    friend_codes = {r["code"] for r in friend}
    for r in prova + rows:
        w.writerow({"code": r["code"], "dataset": r["dataset"], "id": r["id"], "system": r["system"],
                    "arkadas": int(r["code"] in friend_codes or r["code"].startswith("P"))})

print(f"-> {main_xlsx}: {len(s_main)} özet, {len(i_main)} öğe (+ prova {len(prova_s)} özet)")
print(f"-> {friend_xlsx}: {len(s_friend)} özet, {len(i_friend)} öğe")
print(f"-> {out_dir / 'anahtar.csv'} (etiketleyiciler açmaz)")
# Denge kontrolü: her veri seti × sistem hücresinde news_per_dataset özet olmalı
counts = {}
for r in rows:
    counts[(r["dataset"], r["system"])] = counts.get((r["dataset"], r["system"]), 0) + 1
print("veri seti × sistem özet sayıları:", counts)
