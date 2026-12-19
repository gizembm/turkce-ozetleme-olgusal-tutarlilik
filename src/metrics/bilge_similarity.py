"""Bilge-embedding-1B ile özet–haber anlam benzerliği (ek, keşif amaçlı ölçüm).

Fikir: Her metni model 2048 sayılık bir "anlam parmak izine" çevirir. İki parmak izinin aynı yöne
bakma derecesi (kosinüs benzerliği) 1'e ne kadar yakınsa metinler anlamca o kadar benzer.
Tanım (hesaplamadan önce sabitlendi): özetin TAMAMI ile haberin TAMAMI, iki tarafa da model
kartının "sts" yönergesi, ortalama havuzlama + boy 1'e indirme (model kartındaki yol).
Uyarı (model kartı): benzerlik olgusal doğruluğun kanıtı değildir.
Bilge ile geliştirilmiştir — https://bilge.gov.tr/license
"""
import torch
import torch.nn.functional as F


def add_instruction(instruction: str, texts: list[str]) -> list[str]:
    """Her metnin başına yönergeyi ekler. Boş metin varsa hata verir (boş özet puan almasın)."""
    if any(not t.strip() for t in texts):
        raise ValueError("boş metin var")
    return [instruction + t for t in texts]


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Parça vektörlerinin ortalaması (dolgu parçaları hariç), sonra boyu 1'e indirilir."""
    mask = mask.unsqueeze(-1).to(hidden.dtype)            # (metin, parça, 1)
    mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
    return F.normalize(mean.float(), p=2, dim=1)


def cosine(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    """Boyu 1 olan vektör çiftlerinin benzerliği: satır satır iç çarpım."""
    return (a * b).sum(dim=1).tolist()


def load_bilge(model_dir: str):
    """Modeli ve parçalayıcıyı yerel klasörden yükler (internet gerekmez).
    trust_remote_code: model kendi kod dosyasını (modeling_llama_bidirect.py) kullanır."""
    from transformers import AutoModel, AutoTokenizer   # burada: testler transformers olmadan çalışsın
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32).eval()
    return tokenizer, model


def embed(tokenizer, model, texts: list[str], instruction: str, max_length: int) -> torch.Tensor:
    """Metinlerin anlam parmak izleri (metin × 2048)."""
    batch = tokenizer(add_instruction(instruction, texts), padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    return mean_pool(hidden, batch["attention_mask"])
