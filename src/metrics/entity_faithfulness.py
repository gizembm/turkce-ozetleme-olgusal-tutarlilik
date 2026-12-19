"""Varlık sadakati: özetteki isimler (kişi/kurum/yer) ve sayılar haberde geçiyor mu?

Nan ve ark. 2021'deki prec_s ölçüsünün Türkçe uyarlaması:
    skor = haberde bulunan varlık sayısı / özetteki varlık sayısı

İsimleri bu modül bulmaz: NER modeli Colab'da çalışır, bulduğu isimler buraya liste
olarak gelir. Sayıları ise bu modül kendisi bulur (düzenli ifade ile).

Eşleştirme düzeyleri (Türkçenin ekleri yüzünden):
    L0: kelime olduğu gibi (küçük harf)           "Ankara'da" != "Ankara"
    L1: kesme işaretinden sonrası atılır           "Ankara'da" -> "ankara"
    L2: L1 + zeyrek ile kök                        "Bakanlığınca" -> "bakanlık"
"""
import math
import re
from functools import lru_cache

from src.text_tr import tr_lower

LEVELS = ("L0", "L1", "L2")

# Kelime: harf/rakam dizisi; kesme işaretinden sonraki ek kelimeye dahil ("Ankara'da").
_APOSTROPHES = "'’‘"
_TOKEN_RE = re.compile(r"\w+(?:[" + _APOSTROPHES + r"]\w+)?")
_APOSTROPHE_RE = re.compile("[" + _APOSTROPHES + "]")


# --- kelime biçimleri

def _tokens(text: str, level: str) -> list[str]:
    """Metni küçük harfli kelimelere böler. L1 ve L2'de kesmeden sonrasını atar."""
    words = [tr_lower(w) for w in _TOKEN_RE.findall(text)]
    if level != "L0":
        words = [_APOSTROPHE_RE.split(w)[0] for w in words]
    return words


_analyzer = None


@lru_cache(maxsize=None)  # aynı kelimeye zeyrek'i bir kez sorarız (hız)
def _lemmas(word: str) -> frozenset:
    """zeyrek'in bulduğu kökler (küçük harf). Tanımadığı kelimeyi aynen döndürür.
    Birden çok kök dönebilir; hepsini tutarız (sınırlılık: aşırı eşleştirme)."""
    global _analyzer
    if _analyzer is None:  # zeyrek yalnızca L2 gerekince yüklenir
        import zeyrek
        _analyzer = zeyrek.MorphAnalyzer()
    return frozenset(tr_lower(l) for l in _analyzer.lemmatize(word))


def word_forms(text: str, level: str) -> list[set[str]]:
    """Her kelime için 'kabul edilen yazılışlar' kümesi.
    L0/L1: tek yazılış. L2: L1 yazılışı + zeyrek kökleri."""
    if level not in LEVELS:
        raise ValueError(f"Bilinmeyen düzey: {level} (L0, L1, L2 olmalı)")
    forms = [{w} for w in _tokens(text, level)]
    if level == "L2":
        # zeyrek'e kelimenin özgün halini veriyoruz: özel isimleri büyük harften tanıyor
        for form, original in zip(forms, _TOKEN_RE.findall(text)):
            form |= _lemmas(original)
    return forms


# --- haberde var mı?

def _found(entity_forms: list[set], source_forms: list[set]) -> bool:
    """Varlığın kelimeleri kaynakta yan yana ve aynı sırada geçiyor mu?
    İki kelime, yazılış kümeleri en az bir ortak öğe içeriyorsa eşleşir."""
    n = len(entity_forms)
    if n == 0:
        return False
    for i in range(len(source_forms) - n + 1):
        if all(entity_forms[j] & source_forms[i + j] for j in range(n)):
            return True
    return False


def in_source(entity: str, source: str, level: str) -> bool:
    return _found(word_forms(entity, level), word_forms(source, level))


# --- sayılar

# Sayı: rakamla başlar, araya nokta/virgül girebilir. Önünde harf olmamalı ("G20" sayı değil).
# Ardından gelen "bin/milyon/milyar/trilyon" çarpan olarak alınır; EK alabilir ("23 milyona").
# Ekler ünlü uyumuna göre: "bin" ince ünlülü ek alır (bine, binden, binlik);
# milyon/milyar/trilyon kalın ünlülü (milyona, milyardan, milyonluk). Böylece "5 bina" = 5 kalır.
_BIN_SUFFIX = "e|i|in|de|den|le|lik|ler|lerce"
_BIG_SUFFIX = "a|ı|u|ın|un|da|dan|la|lık|luk|lar|larca"
_NUMBER_RE = re.compile(
    r"(?<!\w)(\d+(?:[.,]\d+)*)"                                   # 1: sayı
    rf"(?:\s+(?:(bin)(?:{_BIN_SUFFIX})?"                          # 2: bin (+ ek)
    rf"|(milyon|milyar|trilyon)(?:{_BIG_SUFFIX})?)(?!\w))?")      # 3: büyük çarpan (+ ek)
_MULTIPLIER = {"bin": 1e3, "milyon": 1e6, "milyar": 1e9, "trilyon": 1e12}


def _parse_number(s: str) -> list[float]:
    """Türkçe yazım: nokta binlik ayırıcı, virgül ondalık. "1.250,75" -> 1250.75
    Sayı gibi okunamayan diziler (tarih "14.12.2026") ayrı sayılara bölünür."""
    whole, _, fraction = s.partition(",")
    groups = whole.split(".")
    if "," in fraction or "." in fraction:                      # "1,2,3" gibi listeler
        return [float(p) for p in re.split(r"[.,]", s)]
    if len(groups) > 1 and all(len(g) == 3 for g in groups[1:]):
        whole = "".join(groups)                                  # "3.000.000" -> 3000000
    elif len(groups) == 2 and not fraction:
        return [float(s)]                                        # "3.5": İngilizce ondalık
    elif len(groups) > 1:
        return [float(g) for g in groups]                        # "14.12.2026" -> 14, 12, 2026
    return [float(whole + "." + fraction) if fraction else float(whole)]


def number_mentions(text: str) -> list[tuple[str, float]]:
    """Metindeki sayılar: (özette yazıldığı hali, değeri). "3 milyon" -> ("3 milyon", 3000000.0).
    "%5" ve "yüzde 5" ikisi de 5 olur. Yazıyla yazılan sayılar ("üç") desteklenmez.
    Etiketleme dosyası yazılış biçimini, metrik değeri kullanır."""
    out = []
    # tr_lower harf sayısını değiştirmez -> eşleşmenin yeri özgün metinde de aynı
    for m in _NUMBER_RE.finditer(tr_lower(text)):
        parsed = _parse_number(m.group(1))
        multiplier = m.group(2) or m.group(3)      # ekten bağımsız kök: "milyona" -> "milyon"
        if multiplier and len(parsed) == 1:
            parsed = [parsed[0] * _MULTIPLIER[multiplier]]
        # Yuvarlama: 1,1 × 1 milyon bilgisayarda 1100000.0000000002 çıkıyor
        out.extend((text[m.start():m.end()], round(v, 4)) for v in parsed)
    return out


def extract_numbers(text: str) -> list[float]:
    """Metindeki sayıların yalnızca değerleri (metrik bunları karşılaştırır)."""
    return [v for _, v in number_mentions(text)]


def _show(value: float) -> str:
    """Sayıyı rapor için yazar: 7.0 -> "7", 3.5 -> "3.5"."""
    return str(int(value)) if value.is_integer() else str(value)


# --- skor

def entity_faithfulness(entities: list[str], summary: str, source: str, level: str,
                        include_numbers: bool = True) -> dict:
    """entities: NER'in özetten bulduğu isimler. summary: özet (sayılar buradan alınır).
    Aynı varlık birden çok geçerse bir kez sayılır. Varlık yoksa skor NaN."""
    source_forms = word_forms(source, level)

    # İsimler: tekrarları bu düzeydeki yazılışa göre ayıkla ("Ankara" ile "Ankara'da" L1'de aynı)
    unique_names = {}
    for e in entities:
        key = tuple(_tokens(e, level))
        if key and key not in unique_names:
            unique_names[key] = e
    supported = [e for e in unique_names.values() if _found(word_forms(e, level), source_forms)]
    unsupported = [e for e in unique_names.values() if e not in supported]

    # Sayılar: değere göre karşılaştır ("3 milyon" = "3.000.000"). Düzeyden bağımsız.
    n_numbers = n_numbers_ok = 0
    if include_numbers:
        source_numbers = set(extract_numbers(source))
        for v in dict.fromkeys(extract_numbers(summary)):  # tekrarsız, sıra korunur
            n_numbers += 1
            if v in source_numbers:
                n_numbers_ok += 1
            else:
                unsupported.append(_show(v))

    n = len(unique_names) + n_numbers
    n_ok = len(supported) + n_numbers_ok
    return {
        "n_entities": n,
        "n_supported": n_ok,
        "score": n_ok / n if n else math.nan,
        "unsupported": unsupported,
    }


# --- tablo satırları

def entity_rows(summaries: list[dict], entities: dict, sources: dict, levels: list[str],
                include_numbers: bool) -> list[dict]:
    """Her özet için bir tablo satırı (scripts/07_score_entity.py bunu CSV'ye yazar).
    summaries: [{id, summary}]   entities: {id: [{text, type, score}]}   sources: {id: haber metni}
    NER'i henüz yapılmamış özet (entities'te yok) atlanır."""
    rows = []
    for s in summaries:
        if s["id"] not in entities:
            continue
        names = [e["text"] for e in entities[s["id"]]]
        row = {"id": s["id"]}
        for level in levels:
            r = entity_faithfulness(names, s["summary"], sources[s["id"]], level, include_numbers)
            row[f"score_{level}"] = r["score"]
            row[f"n_entities_{level}"] = r["n_entities"]
            row[f"unsupported_{level}"] = " | ".join(r["unsupported"])
        rows.append(row)
    return rows
