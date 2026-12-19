"""Birim testleri: python -m pytest -q tests"""
from rouge_score import rouge_scorer

from src.data import filter_and_sample
from src.metrics.rouge_tr import rouge_tr
from src.systems.lead3 import lead_k
from src.text_tr import split_sentences, tr_lower, tr_words


def test_tr_lower():
    assert tr_lower("IŞIK İzmir") == "ışık izmir"


def test_words_keep_turkish_letters_and_split_apostrophe():
    assert tr_words("Ankara'da açıklama yapıldı") == ["ankara", "da", "açıklama", "yapıldı"]


def test_default_rouge_breaks_turkish_ours_does_not():
    ref, hyp = "Bakan açıklamasında görüşmeyi değerlendirdi.", "Bakan açıklamasında görüşmeyi değerlendirdi."
    default = rouge_scorer.RougeScorer(["rouge1"]).score(ref, hyp)["rouge1"].fmeasure
    assert rouge_tr(ref, hyp)["rouge1"] == 100.0
    # Aynı metin ikisinde de 1.0 verir ama varsayılan tokenizer kelimeleri parçalar;
    # asıl fark farklı metinlerde ortaya çıkar:
    ref2, hyp2 = "Görüşme ışığında öğrenciler", "Görüşme ışığında öğretmenler"
    d2 = rouge_scorer.RougeScorer(["rouge1"]).score(ref2, hyp2)["rouge1"].fmeasure
    o2 = rouge_tr(ref2, hyp2)["rouge1"] / 100
    assert default == 1.0 and abs(o2 - 2 / 3) < 1e-3 and d2 > o2


def test_sentence_split_abbrev_and_numbers():
    t = ("Prof. Dr. Ahmet Yılmaz açıklama yaptı. Enflasyon yüzde 3.5 arttı! "
         "Toplantı saat 14.00'te başladı. Mehmet A. Kaya da katıldı.")
    s = split_sentences(t)
    assert s == ["Prof. Dr. Ahmet Yılmaz açıklama yaptı.", "Enflasyon yüzde 3.5 arttı!",
                 "Toplantı saat 14.00'te başladı.", "Mehmet A. Kaya da katıldı."]


def test_lead3():
    assert lead_k("Bir. İki. Üç. Dört.", 3) == "Bir. İki. Üç."


def test_sampling_is_deterministic():
    recs = [{"id": f"x{i}", "text": "kelime " * 60, "reference": "ref"} for i in range(50)]
    for i, r in enumerate(recs):
        r["text"] += str(i)  # tekrar filtresine takılmasın
    a, st = filter_and_sample(recs, 10, 42, 50, 1500)
    b, _ = filter_and_sample(list(reversed(recs)), 10, 42, 50, 1500)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert st["after_filter"] == 50
