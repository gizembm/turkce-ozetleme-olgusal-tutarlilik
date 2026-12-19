"""NER: özetlerdeki isimleri (kişi PER / kurum ORG / yer LOC) bulur.

Model: akdeniz27/bert-base-turkish-cased-ner (Türkçe BERT, NER için ince ayarlı).
Bulunan isimler varlık sadakati metriğine gider (src/metrics/entity_faithfulness.py).

Üç parça:
  spans_to_entities -> modelin ham çıktısını sade listeye çevirir   (modelsiz, test edilir)
  run_ner           -> özetleri toplu halde modele verir            (sahte modelle test edilir)
  load_ner          -> gerçek modeli yükler                         (Colab'da)
"""


def spans_to_entities(summary: str, preds: list[dict], min_score: float = 0.0) -> list[dict]:
    """Modelin çıktısı -> [{"text", "type", "score"}].
    İsmi modelin 'word' alanından DEĞİL, özetin kendisinden keseriz (start:end):
    'word' alanı kelime parçalarından yeniden kurulur ve bozulabilir ("Fe ##jsa").
    Yapışık parçalar birleştirilir: model "Eto'o"yu "Eto" + "'o" diye bölebiliyor."""
    # 1) Parçaları topla; yapışık olanları birleştir
    pieces = []
    for p in preds:
        if p["start"] is None or p["end"] is None:
            raise ValueError("Model konum bilgisi (start/end) vermedi: hızlı (fast) tokenizer gerekli")
        score = float(p["score"])   # model numpy sayısı döndürür -> düz sayı
        last = pieces[-1] if pieces else None
        # Aynı tür ve tam önceki parçanın bittiği yerde başlıyor (arada boşluk yok) -> öncekine ekle
        if last and last["type"] == p["entity_group"] and last["end"] == p["start"]:
            last["end"] = p["end"]
            last["score"] = min(last["score"], score)   # güven = en zayıf parça
        else:
            pieces.append({"start": p["start"], "end": p["end"],
                           "type": p["entity_group"], "score": score})

    # 2) İsmi özetten kes, eşiği uygula
    entities = []
    for q in pieces:
        text = summary[q["start"]:q["end"]].strip()
        score = round(q["score"], 4)
        if text and score >= min_score:
            entities.append({"text": text, "type": q["type"], "score": score})
    return entities


def run_ner(ner, summaries: list[str], batch_size: int, min_score: float = 0.0) -> list[list[dict]]:
    """Her özet için isim listesi (sıra korunur). Boş özet modele gönderilmez -> []."""
    filled = [i for i, s in enumerate(summaries) if s]          # boş olmayan özetlerin sırası
    results = [[] for _ in summaries]
    if not filled:
        return results
    preds = ner([summaries[i] for i in filled], batch_size=batch_size)
    for i, p in zip(filled, preds):
        results[i] = spans_to_entities(summaries[i], p, min_score)
    return results


def load_ner(model_name: str, aggregation: str):
    """Gerçek modeli yükler (GPU varsa GPU'ya). transformers yalnızca burada gerekir.
    aggregation='first': bir kelimenin parçaları ayrı etiketlenmez, kelime ilk parçanın
    etiketini alır -> yarım isim ("Ank" + "ara") çıkmaz (model kartının önerisi)."""
    import torch
    from transformers import pipeline
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("ner", model=model_name, aggregation_strategy=aggregation, device=device)
