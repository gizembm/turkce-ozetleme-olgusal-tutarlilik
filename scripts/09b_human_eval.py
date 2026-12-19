"""Metrikleri insan etiketleriyle karşılaştır (yerelde çalışır). Kullanım:
   python scripts/09b_human_eval.py            -> 90 özet bitince: Tablo 6–9
   python scripts/09b_human_eval.py --ortak    -> yalnız ortak 30 özette iki kişinin uyumu (Tablo 6)
   --dir <klasör> --out <klasör>               -> deneme için başka etiket / çıktı klasörü
Girdi: annotation/etiketleme_gizem.xlsx, etiketleme_arkadas.xlsx, anahtar.csv + outputs/scores/
Çıktı (outputs/tables/):
   tablo6_uyum             Cohen's kappa: özet kararı ve öğe etiketleri (+ uyusmazliklar.csv)
   tablo7_metrik_insan     her metriğin insan kararıyla Spearman ilişkisi, haber bazlı güven aralığı
   tablo8_varlik_isabeti   varlık metriği L0/L1/L2: kesinlik, duyarlılık, F1
   tablo9_insan_sistem     sistem başına insana göre sadık özet oranı ve hata türleri
   (hakem ve Bilge puanı varsa Tablo 7'ye eklenir)
   tablo10_hakem           yapay zekâ hakemin (11_run_judge.py) iki etiketleyiciyle uyumu; hakem çalıştıysa
Etiketler eksikse tablo üretmez, eksikleri listeler.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import bootstrap_ci
from src.annotation import ERROR_TYPES
from src.human_eval import (cohen_kappa, item_supported, label_problems, prf,
                            spearman_ci, split_missed)
from src.io_utils import ROOT, load_config, p, read_jsonl


def arg(name, default):
    """--ad değer biçimindeki seçeneği okur."""
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


cfg = load_config()
a = cfg["analysis"]
boot = (a["n_boot"], a["ci_level"], cfg["seed"])
label_dir = Path(arg("--dir", ROOT / "annotation"))
out_dir = Path(arg("--out", p(cfg, "tables")))
only_common = "--ortak" in sys.argv


def load_labels(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bir etiketleyicinin (özetler, öğeler) sayfaları. " d" gibi yazımlar "D" okunur."""
    book = pd.read_excel(label_dir / f"etiketleme_{name}.xlsx", sheet_name=["ozetler", "ogeler"])
    items = book["ogeler"]
    items["etiket"] = items["etiket"].map(lambda x: str(x).strip().upper())
    return book["ozetler"], items


def check(name: str, summaries: pd.DataFrame, items: pd.DataFrame):
    """Etiketler eksik ya da kılavuza aykırıysa listeler ve durur."""
    problems = label_problems(summaries.to_dict("records"), items.to_dict("records"))
    if problems:
        print(f"{name}: {len(problems)} sorun var, tablo üretilmedi. İlk 20:")
        sys.exit("\n".join("  " + x for x in problems[:20]))


def save(rows, name: str):
    """Tabloyu yazar (utf-8-sig: Excel Türkçe harfleri doğru açsın) ve ekrana basar."""
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n== {name}\n{df.round(3).to_string(index=False)}")


main_s, main_i = load_labels("gizem")
friend_s, friend_i = load_labels("arkadas")
common = set(friend_s["kod"])

# Tablo 6: iki kişinin uyumu, ortak 30 özet
common_s, common_i = main_s[main_s.kod.isin(common)], main_i[main_i.kod.isin(common)]
check("gizem (ortak özetler)", common_s, common_i)
check("arkadaş", friend_s, friend_i)
both_s = common_s.merge(friend_s, on="kod", suffixes=("_gizem", "_arkadas"), validate="one_to_one")
both_i = common_i.merge(friend_i, on=["kod", "no"], suffixes=("_gizem", "_arkadas"), validate="one_to_one")
rows = []
for what, df, col in [("özet (1/0)", both_s, "sadik"), ("öğe (D/U/X)", both_i, "etiket")]:
    x, y = df[f"{col}_gizem"].tolist(), df[f"{col}_arkadas"].tolist()
    rows.append({"ne": what, "n": len(x), "ayni_oran": sum(i == j for i, j in zip(x, y)) / len(x),
                 "kappa": cohen_kappa(x, y)})
save(rows, "tablo6_uyum")
diff = both_s[both_s.sadik_gizem != both_s.sadik_arkadas]
save(diff[["kod", "sadik_gizem", "sadik_arkadas", "not_gizem", "not_arkadas"]], "uyusmazliklar")
if only_common:
    sys.exit()

# Buradan sonrası birinci etiketleyicinin 90 etiketi
check("gizem", main_s, main_i)
key = pd.read_csv(label_dir / "anahtar.csv")
labels = main_s.merge(key, left_on="kod", right_on="code", validate="one_to_one")
scores = []
for system in a["ranked_systems"]:
    df = pd.read_csv(p(cfg, "scores") / f"rouge_{system}.csv")
    for metric in ("entity", "nli"):
        df = df.merge(pd.read_csv(p(cfg, "scores") / f"{metric}_{system}.csv"),
                      on=["dataset", "system", "id"], validate="one_to_one")
    scores.append(df)
labels = labels.merge(pd.concat(scores), on=["dataset", "system", "id"], validate="one_to_one")
if len(labels) != len(main_s):
    sys.exit(f"{len(main_s)} etiketin yalnızca {len(labels)} tanesinin puanı bulundu")

# Yapay zekâ hakem çalıştırıldıysa kararlarını bir metrik olarak ekle (çalışmadıysa tablolar onsuz)
metrics = list(a["all_metrics"])
judge = [{"system": f.parent.name, "dataset": f.stem, "id": r["id"], "judge": r["sadik"]}
         for f in p(cfg, "judge").glob("*/*.jsonl") for r in read_jsonl(f)]
if judge:
    labels = labels.merge(pd.DataFrame(judge), on=["dataset", "system", "id"], how="left", validate="one_to_one")
    if labels["judge"].isna().any():
        sys.exit(f"hakem {int(labels['judge'].isna().sum())} etiketli özete bakmamış: 11_run_judge.py --etiketli")
    metrics.append("judge")

# Bilge benzerliği hesaplandıysa (12_score_bilge.py) o da bir metrik olarak eklenir
bilge = [pd.read_csv(f) for f in p(cfg, "scores").glob("bilge_*.csv")]
if bilge:
    labels = labels.merge(pd.concat(bilge), on=["dataset", "system", "id"], how="left", validate="one_to_one")
    if labels["bilge"].isna().any():
        sys.exit(f"Bilge {int(labels['bilge'].isna().sum())} etiketli özete bakmamış: 12_score_bilge.py --etiketli")
    metrics.append("bilge")

# Tablo 7: metrik–insan ilişkisi (hepsi birlikte + her sistem ayrı; sistem başına yalnız 30 özet)
rows = []
for group, part in [("hepsi", labels)] + list(labels.groupby("system")):
    for metric in metrics:
        rows.append({"grup": group, "metric": metric,
                     **spearman_ci(part[metric], part["sadik"], part["id"], *boot)})
save(rows, "tablo7_metrik_insan")

# Tablo 8: varlık metriği hangi düzeyde insana en yakın?
source = dict(zip(main_s["kod"], main_s["haber"]))
n_missed = sum(len(split_missed(x)) for x in main_s["kacirilan"])
rows = []
for level in cfg["entity"]["levels"]:
    supported = [item_supported(str(it.oge), it.tur, source[it.kod], level) for it in main_i.itertuples()]
    rows.append({"duzey": level, **prf(main_i["etiket"].tolist(), supported, n_missed)})
save(rows, "tablo8_varlik_isabeti")

# Tablo 9: insana göre hangi sistem daha sadık?
rows = []
for system, part in labels.groupby("system"):
    rate, low, high = bootstrap_ci(part["sadik"], *boot)
    counts = {t: int(part["hata_turu"].fillna("").str.contains(t).sum()) for t in ERROR_TYPES}
    rows.append({"system": system, "n": len(part), "sadik_oran": rate, "low": low, "high": high, **counts})
save(rows, "tablo9_insan_sistem")

# Tablo 10: yapay zekâ hakem iki insanla ne kadar aynı karara varıyor? (insan–insan uyumu: Tablo 6)
if judge:
    both = labels.merge(friend_s[["kod", "sadik"]], on="kod", how="left", suffixes=("", "_arkadas"))
    rows = []
    for name, col in [("gizem", "sadik"), ("arkadaş", "sadik_arkadas")]:
        part = both.dropna(subset=[col])
        x, y = part["judge"].astype(int).tolist(), part[col].astype(int).tolist()
        rows.append({"hakem_ile": name, "n": len(x), "ayni_oran": sum(i == k for i, k in zip(x, y)) / len(x),
                     "kappa": cohen_kappa(x, y), "hakem_sadik_oran": sum(x) / len(x), "insan_sadik_oran": sum(y) / len(y)})
    save(rows, "tablo10_hakem")
