"""Türkçe için doğru ROUGE.

Sorun: rouge_score'un varsayılan tokenizer'ı ASCII dışı harfleri siler.
  "açıklamasında" -> ['a', 'klamas', 'nda']
Bu yüzden Türkçe metinde ROUGE sessizce bozulur. Çözüm: kendi tokenizer'ımızı vermek
ve İngilizce Porter stemmer'ı kapatmak.
"""
from rouge_score import rouge_scorer

from ..text_tr import TurkishTokenizer

ROUGE_TYPES = ["rouge1", "rouge2", "rougeL"]

_scorer = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=False,
                                   tokenizer=TurkishTokenizer())


def rouge_tr(reference: str, summary: str) -> dict:
    """F1 skorları, 0-100 ölçeğinde."""
    s = _scorer.score(reference, summary)
    return {k: round(100 * s[k].fmeasure, 2) for k in ROUGE_TYPES}
