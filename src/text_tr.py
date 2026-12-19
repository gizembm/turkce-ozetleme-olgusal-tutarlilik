"""Türkçeye özgü metin yardımcıları: küçük harf, kelime bölme, cümle bölme.

İngilizce için yazılmış ön işleme Türkçeye olduğu gibi taşınmaz (I/İ, kesme işareti).
Bütün metrikler bu fonksiyonları kullanır; hepsi aynı normalizasyonu görür.
"""
import re

# --- küçük harf
def tr_lower(text: str) -> str:
    """Türkçe küçük harf. Python'un .lower()'ı 'I'yı 'i' yapar (yanlış) ve
    'İ'yi 'i̇' (i + birleşik nokta) yapar. Önce bu iki harfi elle çeviriyoruz."""
    return text.replace("I", "ı").replace("İ", "i").lower()


# --- kelime bölme
# \w Python'da Unicode'a duyarlıdır: ç, ğ, ı, ö, ş, ü harf sayılır.
# Kesme işareti (', ’) ayırıcı sayılır: "Ankara'da" -> ["ankara", "da"].
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def tr_words(text: str) -> list[str]:
    return _WORD_RE.findall(tr_lower(text))


class TurkishTokenizer:
    """rouge_score kütüphanesine verilecek tokenizer. Kütüphane yalnızca
    .tokenize(text) metodunu çağırır."""

    def tokenize(self, text: str) -> list[str]:
        return tr_words(text)


# --- cümle bölme
# Sonunda nokta olan ama cümle bitirmeyen kısaltmalar (küçük harfle).
_ABBREV = {
    "dr", "prof", "doç", "yrd", "av", "op", "uzm", "sn", "vb", "vs", "örn",
    "no", "st", "mah", "cad", "sok", "apt", "tel", "bkz", "çev", "ed", "yy",
    "ltd", "şti", "a.ş", "inc", "corp", "mr", "mrs", "gen", "org", "alb",
}

# Aday sınır: . ! ? … sonrası boşluk ve ardından büyük harf / rakam / tırnak.
_BOUNDARY = re.compile(r"(?<=[.!?…])[\"”’']?\s+(?=[\"“'‘(]?[A-ZÇĞİÖŞÜ0-9])")


def split_sentences(text: str) -> list[str]:
    """Kural tabanlı cümle bölücü.
    Bilinen sınırlılık: kısaltma listesinde olmayan kısaltmalarda ve
    'Mehmet A. Yılmaz' gibi tek harfli baş harflerde hata yapabilir."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    pieces, start = [], 0
    for m in _BOUNDARY.finditer(text):
        candidate = text[start:m.start()].strip()
        last_token = candidate.split(" ")[-1].rstrip(".").lower() if candidate else ""
        # Kısaltma ya da tek harf (baş harf) ise burada bölme
        if last_token in _ABBREV or (len(last_token) == 1 and last_token.isalpha()):
            continue
        pieces.append(candidate)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return [p for p in pieces if p]
