"""Yapay zekâ hakemin internete bağlanmayan parçalarının testleri.
(OpenAI'a gerçek istek burada atılmaz; "sahte istemci" hazır cevap döndürür.)"""
from types import SimpleNamespace

import pytest

from src.io_utils import ROOT, load_config
from src.metrics.llm_judge import ask_judge, build_judge_prompt, cost_usd, load_exam, parse_answer

HABER = "Bornova'daki kazada 5 kişi yaralandı. Vali {resmî} açıklama yapmadı."
OZET = "Bornova'daki kazada 15 kişi yaralandı."


def test_prompt_contains_news_and_summary():
    # Haber de özet de isteme girmeli; haberdeki süslü parantez şablonu bozmamalı.
    istem = build_judge_prompt(load_config()["judge"]["prompt"], HABER, OZET)
    assert HABER in istem and OZET in istem
    assert "{text}" not in istem and "{summary}" not in istem


def test_prompt_summary_slot_inside_news_is_not_filled():
    # Haberin içinde "{summary}" yazsa bile oraya özet yerleştirilmemeli.
    assert build_judge_prompt("H: {text} Ö: {summary}", "a {summary} b", "x") == "H: a {summary} b Ö: x"


def test_parse_good_answers():
    assert parse_answer('{"gerekce": "Haberde 5 yazıyor.", "sadik": 0}') == (0, "Haberde 5 yazıyor.")
    assert parse_answer('{"gerekce": "Hepsi haberde var.", "sadik": 1}') == (1, "Hepsi haberde var.")


@pytest.mark.parametrize("raw", ["", "Sadık.", '{"gerekce": "x"}', '{"gerekce": "x", "sadik": 2}',
                                 '{"gerekce": "x", "sadik": null}', '[1]', '{"sadik": 1'])
def test_parse_bad_answers_return_none(raw):
    # Boş, yarım ya da kalıba uymayan cevap TAHMİN EDİLMEZ: karar yok (None).
    assert parse_answer(raw) is None


def fake_client(text, calls):
    """Gerçek istemci gibi görünen, isteği kaydedip hazır cevap veren nesne."""
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(output_text=text, model="gpt-x-2026",
                               usage=SimpleNamespace(input_tokens=700, output_tokens=40))
    return SimpleNamespace(responses=SimpleNamespace(create=create))


def test_ask_judge_returns_record():
    calls = []
    j = {"model": "gpt-x", "effort": "low", "max_output_tokens": 500}
    out = ask_judge(fake_client('{"gerekce": "5 yazıyor", "sadik": 0}', calls), "istem", j)
    assert out == {"sadik": 0, "gerekce": "5 yazıyor", "model_version": "gpt-x-2026",
                   "input_tokens": 700, "output_tokens": 40}
    assert calls[0]["model"] == "gpt-x" and calls[0]["input"] == "istem"
    assert calls[0]["store"] is False          # cevaplar OpenAI tarafında saklanmasın


def test_ask_judge_keeps_tokens_when_answer_is_bad():
    # Cevap işe yaramasa da parası ödendi: token sayısı kaybolmamalı, karar None olmalı.
    j = {"model": "gpt-x", "effort": "low", "max_output_tokens": 500}
    out = ask_judge(fake_client("", []), "istem", j)
    assert out["sadik"] is None and out["input_tokens"] == 700


def test_cost():
    # 1 milyon girdi × 0,10 $ + 2 milyon çıktı × 0,50 $ = 1,10 $
    j = {"price_input": 0.10, "price_output": 0.50}
    rows = [{"input_tokens": 1_000_000, "output_tokens": 500_000},
            {"input_tokens": 0, "output_tokens": 1_500_000}]
    assert cost_usd(rows, j) == pytest.approx(1.10)
    assert cost_usd([], j) == 0


def test_exam_is_valid():
    # Sınav soruları: kimlikler farklı, cevaplar 1/0, iki cevaptan da yeterince var.
    exam = load_exam(ROOT / "configs" / "hakem_sinavi.yaml")
    assert len({q["id"] for q in exam}) == len(exam) >= 10
    answers = [q["sadik"] for q in exam]
    assert set(answers) == {0, 1} and min(answers.count(0), answers.count(1)) >= 4
    assert all(q["text"].strip() and q["summary"].strip() and q["kural"] for q in exam)
