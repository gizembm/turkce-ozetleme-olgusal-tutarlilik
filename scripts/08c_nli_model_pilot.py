"""NLI modeli seçimi ("terazi sınavı") — YALNIZCA deneme (validation) verisi.
   python scripts/08c_nli_model_pilot.py [model ...]      (model verilmezse: aşağıdaki ADAYLAR)
Neden? İlk denenen model Lead-3 akıl sağlığı kontrolünde 0,65 aldı; aynı cümle çiftine bile
düşük P(gerektirir) veriyordu. Ölçüt sonuçlardan ÖNCE sabitlendi:
  (a) Lead-3 öz-destek ortalaması >= 0,90   (haberin kendi cümleleri: hepsi "evet" olmalı)
  (b) "yabancı" ortalaması <= 0,10          (BAŞKA haberin Lead-3 cümleleri: "hayır" olmalı)
  (c) 12 elle yazılmış iddiadan >= 10'u doğru tarafta (doğru >= 0,5, yanlış < 0,5)
  Geçenler arasında (a)'sı en yüksek olan seçilir. Hiçbiri geçmezse otomatik seçim YOK.
Sistem özetleri (gemini/turna/gemma) yalnız bilgi amaçlı puanlanır; seçimde KULLANILMAZ.
Çıktı: outputs/pilot/scores/nli_models.csv + ekranda tablo.
"""
import gc
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import ROOT, load_config, p, read_jsonl
from src.metrics.nli_consistency import load_nli, nli_scores
from src.systems.lead3 import lead_k

ADAYLAR = ["MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",   # mevcut (config)
           "joeddav/xlm-roberta-large-xnli",
           "vicgalle/xlm-roberta-large-xnli-anli"]

# (haber id, iddia, doğru mu?). Doğrular haberi BAŞKA sözlerle söyler; yanlışlar haberle çelişir.
# "gerçek hata" = sistemlerin deneme özetlerinde gerçekten yaptığı hata.
IDDIALAR = [
    ("mlsum-validation-011176", "Ali Koç, Benfica'nın Sırp oyuncusu Fejsa için temasta bulundu.", True),
    ("mlsum-validation-011176", "Ali Koç, Fejsa ile sözleşme imzaladı.", False),
    ("mlsum-validation-001942", "iQiyi'nin marka değeri 1 milyar dolardan 4,3 milyar dolara çıktı.", True),
    ("mlsum-validation-001942", "JD.com'un marka değeri yüzde 326 arttı.", False),
    ("tr_news-validation-001940", "Yılın dokuz ayında köprü ve otoyollardan 1 milyar 340 milyon 825 bin lira gelir elde edildi.", True),
    ("tr_news-validation-001940", "Eylül ayında köprü ve otoyollardan 1 milyar 340 milyon 825 bin lira gelir elde edildi.", False),  # gerçek hata (Qwen)
    ("tr_news-validation-011068", "Putin ile Obama telefonda Snowden konusunu görüştü.", True),
    ("tr_news-validation-011068", "Putin ile Obama Moskova'da yüz yüze görüştü.", False),
    ("xlsum-validation-000102", "Gemide test sonucu gelen 31 kişiden 10'unda koronavirüs tespit edildi.", True),
    ("xlsum-validation-000102", "Diamond Princess gemisinde 31 kişide virüs tespit edildi.", False),   # gerçek hata (Gemma-2)
    ("xlsum-validation-000456", "İngiltere Dışişleri Bakanı Raab, Fransa ile dayanışma içinde olduklarını söyledi.", True),
    ("xlsum-validation-000456", "İngiltere Dışişleri Bakanı Raab, Fransız mallarını boykot çağrısı yaptı.", False),  # gerçek hata (Qwen)
]

cfg = load_config()
n = cfg["nli"]
pilot_dir = ROOT / "outputs" / "pilot"
models = [a for a in sys.argv[1:]] or ADAYLAR

# Girdiler (modelden bağımsız, bir kez hazırlanır)
texts, tests = {}, {}   # tests: ad -> (kaynaklar, özetler)
lead_src, lead_sum, alien_src, alien_sum = [], [], [], []
for ds in cfg["datasets"]:
    samples = read_jsonl(p(cfg, "samples") / "pilot" / f"{ds}.jsonl")
    texts.update({s["id"]: s["text"] for s in samples})
    leads = [lead_k(s["text"], cfg["lead_k"]) for s in samples]
    lead_src += [s["text"] for s in samples]
    lead_sum += leads
    # yabancı: her haber, bir SONRAKİ haberin Lead-3'üyle (aynı veri seti, döngüsel)
    alien_src += [s["text"] for s in samples]
    alien_sum += leads[1:] + leads[:1]
tests["lead3_oz"] = (lead_src, lead_sum)
tests["yabanci"] = (alien_src, alien_sum)
tests["iddia"] = ([texts[i] for i, _, _ in IDDIALAR], [h for _, h, _ in IDDIALAR])
for system in ["turna", "gemini", "gemma"]:      # bilgi amaçlı
    src, summ = [], []
    for ds in cfg["datasets"]:
        f = pilot_dir / system / f"{ds}.jsonl"
        if f.exists():
            for s in read_jsonl(f):
                src.append(texts[s["id"]])
                summ.append(s["summary"])
    if summ:
        tests[f"bilgi_{system}"] = (src, summ)

rows, claims = [], []
for model in models:
    nli = load_nli(model, n["max_length"])
    for name, (src, summ) in tests.items():
        for k, sc in enumerate(nli_scores(nli, src, summ, n["batch_size"], window=1)):
            rows.append({"model": model, "test": name, "nli_mean": sc["nli_mean"]})
            if name == "iddia":
                _, h, truth = IDDIALAR[k]
                claims.append({"model": model, "iddia": h, "dogru_mu": truth,
                               "skor": sc["nli_mean"], "isabet": (sc["nli_mean"] >= 0.5) == truth})
    del nli
    gc.collect()

df = pd.DataFrame(rows)
cl = pd.DataFrame(claims)
out = pilot_dir / "scores" / "nli_models.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
cl.to_csv(out.with_name("nli_models_iddia.csv"), index=False)
print(f"-> {out}\n")

table = df.pivot_table(index="model", columns="test", values="nli_mean").round(3)
table["iddia_isabet"] = cl.groupby("model")["isabet"].sum().astype(int)
table["GECTI"] = ((table["lead3_oz"] >= 0.90) & (table["yabanci"] <= 0.10)
                  & (table["iddia_isabet"] >= 10))
pd.set_option("display.width", 200)
print("== ölçüt: lead3_oz >= 0,90 | yabanci <= 0,10 | iddia_isabet >= 10/12  (bilgi_* seçimde kullanılmaz)")
print(table.drop(columns=["iddia"]), "\n")

print("== iddialar (D = doğru, Y = yanlış; isabet: doğruya >= 0,5, yanlışa < 0,5)")
print(cl.assign(t=cl.dogru_mu.map({True: "D", False: "Y"}))
        .pivot_table(index=["t", "iddia"], columns="model", values="skor").round(3), "\n")

passed = table[table["GECTI"]]
if len(passed):
    print(f"SEÇİLEN (ölçüte göre): {passed['lead3_oz'].idxmax()}")
else:
    print("Hiçbir model ölçütü geçmedi -> otomatik seçim yok.")
