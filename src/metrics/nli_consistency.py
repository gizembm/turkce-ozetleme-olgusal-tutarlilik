"""NLI tutarlılık: özetin her cümlesi haberin bir parçasınca "gerektiriliyor" mu?

Yöntem SummaC-ZS (Laban ve ark. 2022):
  1) haber ve özet cümlelere bölünür
  2) her (haber parçası, özet cümlesi) çifti için model P(gerektirir) verir -> matris
     (haber parçası = ardışık "window" cümle: ana skor 3, ek analiz 1; config)
  3) her özet cümlesi için en yüksek değer (onu en iyi destekleyen haber parçası)
  4) bu değerlerin ortalaması = skor  (ek analiz: en düşüğü, "en zayıf cümle")
Neden cümle cümle? Model en fazla ~512 parça okur; haberin tamamı sığmaz, sonu kesilir.
Sınırlılık: haberin birbirinden uzak cümlelerini birleştiren özet cümlesi desteksiz görünebilir.

Model (XLM-RoBERTa, Colab GPU) yalnızca load_nli içinde; geri kalanı modelsiz test edilir.
"""
import math

from src.text_tr import split_sentences

AGGREGATES = ("mean", "min")


def entail_index(id2label: dict) -> int:
    """Modelin etiket listesinde "entailment" (gerektirir) kaçıncı sırada? Sabit varsayılmaz."""
    for i, label in id2label.items():
        if label.lower() == "entailment":
            return int(i)
    raise ValueError(f"Modelde 'entailment' etiketi yok: {id2label}")


def make_pairs(source: str, summary: str) -> tuple[list[str], list[str]]:
    """Haber cümleleri ve özet cümleleri (projenin ortak cümle bölücüsüyle)."""
    return split_sentences(source), split_sentences(summary)


def premise_units(src_sents: list[str], window: int) -> list[str]:
    """Haber cümlelerinden öncüller: window=1 tek cümle, k ardışık k cümle (kayan pencere),
    0 haberin tamamı. Pencere haberden uzunsa tamamı tek öncül olur.
    Neden? Özet cümlesi birden çok haber cümlesini birleştirebilir."""
    if window < 0:
        raise ValueError(f"window 0 ya da pozitif olmalı: {window}")
    if not src_sents:
        return []
    if window == 0 or window >= len(src_sents):
        return [" ".join(src_sents)]
    return [" ".join(src_sents[i:i + window]) for i in range(len(src_sents) - window + 1)]


def sentence_support(matrix: list[list[float]]) -> list[float]:
    """Satır = özet cümlesi, sütun = haber cümlesi. Her özet cümlesi için en yüksek P(gerektirir)."""
    return [max(row) for row in matrix if row]


def summac_zs(matrix: list[list[float]], aggregate: str) -> float:
    """Özet skoru: cümle desteklerinin ortalaması (mean) ya da en düşüğü (min).
    Özet boşsa ya da haber boşsa (destekleyecek cümle yok) skor tanımsız: NaN."""
    if aggregate not in AGGREGATES:
        raise ValueError(f"Bilinmeyen birleştirme: {aggregate} (mean ya da min olmalı)")
    if not matrix or any(not row for row in matrix):
        return math.nan
    support = sentence_support(matrix)
    return sum(support) / len(support) if aggregate == "mean" else min(support)


def nli_scores(nli, sources: list[str], summaries: list[str], batch_size: int,
               window: int = 1) -> list[dict]:
    """Her özet için {nli_mean, nli_min, support, n_summary_sents, n_source_sents}.
    nli(öncüller, hipotezler, batch_size) -> P(gerektirir) listesi (gerçek ya da sahte model).
    window: öncül genişliği (premise_units). Tüm çiftler TEK seferde modele gider, sonra dağıtılır."""
    premises, hypotheses, shapes = [], [], []
    for source, summary in zip(sources, summaries):
        src_sents, summ_sents = make_pairs(source, summary)
        units = premise_units(src_sents, window)
        shapes.append((len(summ_sents), len(units), len(src_sents)))
        for h in summ_sents:                 # özet cümlesi = hipotez
            for p in units:                  # haber cümlesi / penceresi = öncül
                premises.append(p)
                hypotheses.append(h)
    probs = nli(premises, hypotheses, batch_size) if premises else []

    results, k = [], 0
    for n_summ, n_units, n_src in shapes:
        matrix = []
        for _ in range(n_summ):              # düz listeyi özet cümlesi başına satırlara böl
            matrix.append(list(probs[k:k + n_units]))
            k += n_units
        results.append({
            "nli_mean": summac_zs(matrix, "mean"),
            "nli_min": summac_zs(matrix, "min"),
            "support": sentence_support(matrix),
            "n_summary_sents": n_summ,
            "n_source_sents": n_src,
        })
    return results


def support_text(support: list[float]) -> str:
    """Cümle destekleri CSV hücresine: [1.0, 0.25] -> "1.000 | 0.250"."""
    return " | ".join(f"{x:.3f}" for x in support)


def nli_row(main: dict, aggregate: str, extra: dict | None = None,
            extra_window: int | None = None) -> dict:
    """Bir özetin CSV sütunları. main: ana pencerenin sonucu, extra: ek analiz penceresinin
    sonucu (nli_scores çıktıları). Ek sütunların adında pencere yazar: nli_mean_w1, support_w1."""
    row = {
        "nli": main[f"nli_{aggregate}"],     # ana skor: ayardaki mean ya da min
        "nli_mean": main["nli_mean"],
        "nli_min": main["nli_min"],
        "n_summary_sents": main["n_summary_sents"],
        "n_source_sents": main["n_source_sents"],
        "support": support_text(main["support"]),
    }
    if extra is not None:
        row[f"nli_mean_w{extra_window}"] = extra["nli_mean"]
        row[f"support_w{extra_window}"] = support_text(extra["support"])
    return row


def load_nli(model_name: str, max_length: int):
    """Gerçek modeli yükler, nli(öncüller, hipotezler, batch_size) fonksiyonu döndürür. Colab'da.
    float32 kullanılır (fp16'daki sayısal taşma riskine karşı)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    e_idx = entail_index(model.config.id2label)
    print(f"NLI modeli: {model_name}, cihaz {device}, etiketler {model.config.id2label}, "
          f"gerektirir = {e_idx}")

    def nli(premises, hypotheses, batch_size):
        out = []
        for start in range(0, len(premises), batch_size):
            # longest_first: sınır aşılırsa önce uzun olan taraf (normalde haber) kısalır.
            # only_first, noktalamasız çok uzun bir özet cümlesinde hata verir.
            enc = tok(premises[start:start + batch_size], hypotheses[start:start + batch_size],
                      truncation="longest_first", max_length=max_length,
                      padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                probs = torch.softmax(model(**enc).logits, dim=-1)[:, e_idx]
            out.extend(probs.tolist())
            if (start // batch_size) % 200 == 0:
                print(f"  {start}/{len(premises)} çift")
        return out

    return nli
