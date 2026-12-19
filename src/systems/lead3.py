"""Temel model: haberin ilk k cümlesi. Hiçbir şey öğrenmez, kaynaktan kopyalar.
Bu yüzden sadakat metriklerinde neredeyse tam puan alması beklenir: metriklerimiz için
bir 'akıl sağlığı kontrolü'dür. Lead-3 düşük sadakat alırsa metrikte hata vardır."""
from ..text_tr import split_sentences


def lead_k(text: str, k: int = 3) -> str:
    return " ".join(split_sentences(text)[:k])
