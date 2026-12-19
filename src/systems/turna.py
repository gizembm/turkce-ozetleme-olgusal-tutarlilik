"""ROUGE'a göre ince ayarlanmış Türkçe model: TURNA (Uludoğan ve ark. 2024).

Rolü: Araştırma sorusunu sınamak için "ROUGE'da parlaması beklenen" sistem.
Rastgelelik yok (ışın araması): aynı haber her seferinde aynı özeti verir.

torch/transformers yalnızca load_model içinde içe aktarılır: böylece birim testleri
bu ağır kütüphaneler kurulu olmadan da (yerelde) çalışır.
"""


def model_for(turna_cfg: dict, dataset: str) -> str:
    """Veri setine göre hangi TURNA modelinin kullanılacağı (config.yaml -> turna.models)."""
    models = turna_cfg["models"]
    if dataset not in models:
        raise ValueError(f"'{dataset}' için TURNA modeli tanımlı değil. Tanımlı: {list(models)}")
    return models[dataset]


def batches(items: list, size: int) -> list[list]:
    """Listeyi sırayı bozmadan size'lık gruplara böler (GPU'ya grup grup vermek için)."""
    return [items[i:i + size] for i in range(0, len(items), size)]


def load_model(name: str):
    """Modeli ve tokenizer'ı indirir/yükler. GPU varsa GPU'ya koyar.
    Ağırlıklar F32 yayımlandı; F32 bırakıyoruz (1,1B parametre GPU'ya rahat sığar)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()
    return tok, model, device


def summarize_batch(tok, model, device: str, texts: list[str],
                    max_input_tokens: int, generation: dict) -> list[str]:
    """Bir grup haberi özetler. Haber max_input_tokens'tan uzunsa sonu kesilir (truncation)."""
    import torch

    inputs = tok(texts, max_length=max_input_tokens, truncation=True,
                 padding=True, return_tensors="pt").to(device)
    with torch.no_grad():                      # yalnızca üretim: gradyan gerekmez, bellek azalır
        out = model.generate(**inputs, **generation)
    summaries = tok.batch_decode(out, skip_special_tokens=True)
    return [" ".join(s.split()) for s in summaries]   # fazla boşluk/satır sonu -> tek boşluk
