"""Açık LLM: Gemma-2-9B-it ile haber özetleme (Colab GPU, L4/A100).

Model adı config'te (open_llm.model): başka model denemek tek satır.

Gemini ile AYNI istem ve AYNI temizlik (build_prompt, clean_summary): sistemler arasında tek fark model.
Rastgelelik yok: do_sample=False -> her adımda en olası kelime (temperature=0 karşılığı).
torch/transformers yalnızca load_llm / summarize_batch içinde: testler bunlar olmadan çalışır.
"""
from pathlib import PurePosixPath

from src.systems.gemini import clean_summary


def model_version(name: str, snapshot_dir: str) -> str:
    """'model@sürüm-kodu'. Hugging Face modeli .../snapshots/<sürüm-kodu>/ klasörüne indirir:
    son klasör adı = gerçekten yüklenen dosyaların sürümü. Yol Colab'dan (Linux) gelir."""
    path = PurePosixPath(snapshot_dir)        # sondaki "/" kendiliğinden atılır
    if path.parent.name != "snapshots":
        raise ValueError(f"model klasörü 'snapshots' altında değil: {snapshot_dir}")
    return f"{name}@{path.name}"


def chat_texts(tok, prompts: list[str]) -> list[str]:
    """Her istemi modelin sohbet şablonuna koyar: tek 'kullanıcı' mesajı + cevabın başlayacağı yer."""
    return [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                    add_generation_prompt=True) for p in prompts]


def only_new_tokens(output_ids: list[list[int]], input_len: int) -> list[list[int]]:
    """Model çıktısı = istem + cevap. İstemi kes. Sol doldurma sayesinde istem her satırda
    aynı uzunlukta olduğu için cevap hep input_len'den başlar."""
    return [row[input_len:] for row in output_ids]


def load_llm(name: str):
    """Model + tokenizer. bf16 (kuantizasyon yok), GPU'ya. Doldurma SOLDAN (üretim için şart)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    return tok, model


def summarize_batch(tok, model, prompts: list[str], max_new_tokens: int,
                    do_sample: bool) -> list[str]:
    """Bir grup istemi özetler. do_sample=False (config): açgözlü üretim, rastgelelik yok."""
    import torch

    enc = tok(chat_texts(tok, prompts), padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        # temperature/top_p/top_k=None: modelin kendi varsayılan örnekleme ayarlarını devre dışı bırak
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
    new = only_new_tokens(out.tolist(), enc["input_ids"].shape[1])
    return [clean_summary(t) for t in tok.batch_decode(new, skip_special_tokens=True)]
