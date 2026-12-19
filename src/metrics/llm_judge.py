"""Yapay zekâ hakem: OpenAI modeline "özetteki her bilgi haberde var mı?" diye sorar (1/0 + gerekçe).

Dört parça:
  build_judge_prompt -> haberi ve özeti soru şablonuna yerleştirir   (internet yok, test edilir)
  parse_answer       -> cevabı (karar, gerekçe) ikilisine çevirir    (internet yok, test edilir)
  ask_judge          -> modele sorar                                 (sahte istemciyle test edilir)
  cost_usd           -> harcanan tokenlardan maliyeti hesaplar

Hakem bir METRİKTİR, insan etiketinin yerine geçmez; insan etiketleriyle sınanır (09b_human_eval.py).
API anahtarı koda yazılmaz: OPENAI_API_KEY ortam değişkeninden okunur (code/.env).
"""
import json
import re

import yaml

# Cevabın kalıbı. Önce gerekçe, sonra karar: model karar vermeden önce nedenini yazsın.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"gerekce": {"type": "string"}, "sadik": {"type": "integer", "enum": [0, 1]}},
    "required": ["gerekce", "sadik"],
    "additionalProperties": False,
}


def build_judge_prompt(template: str, text: str, summary: str) -> str:
    """{text} ve {summary} boşluklarını TEK geçişte doldurur; haberin içindeki {} işaretlerine dokunmaz."""
    values = {"{text}": text, "{summary}": summary}
    return re.sub(r"\{text\}|\{summary\}", lambda m: values[m.group()], template)


def parse_answer(raw: str) -> tuple[int, str] | None:
    """'{"gerekce": ..., "sadik": 0}' -> (0, gerekçe). Boş, yarım ya da kalıp dışıysa None."""
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict) or answer.get("sadik") not in (0, 1):
        return None
    return int(answer["sadik"]), str(answer.get("gerekce", "")).strip()


def make_client(timeout_seconds: int, max_retries: int):
    """OPENAI_API_KEY'i okuyan istemci. Geçici hatalarda (sınır, sunucu, bağlantı) kütüphane
    kendisi bekleyip max_retries kez tekrar dener; sonra hata verir ve betik durur."""
    from openai import OpenAI   # burada: testler kütüphane kurulu olmadan da çalışsın
    return OpenAI(timeout=timeout_seconds, max_retries=max_retries)


def ask_judge(client, prompt: str, j: dict) -> dict:
    """Tek özet için hakem kararı. Cevap kullanılamıyorsa sadik=None (tahmin edilmez)."""
    resp = client.responses.create(
        model=j["model"], input=prompt, reasoning={"effort": j["effort"]},
        max_output_tokens=j["max_output_tokens"], store=False,
        text={"format": {"type": "json_schema", "name": "karar", "strict": True, "schema": ANSWER_SCHEMA}})
    sadik, gerekce = parse_answer(resp.output_text or "") or (None, "")
    return {"sadik": sadik, "gerekce": gerekce, "model_version": resp.model,
            "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}


def cost_usd(rows: list[dict], j: dict) -> float:
    """Token sayıları × fiyat (config: 1 milyon token için dolar)."""
    return sum(r["input_tokens"] * j["price_input"] + r["output_tokens"] * j["price_output"]
               for r in rows) / 1_000_000


def load_exam(path) -> list[dict]:
    """Cevabı bilinen sınav soruları: [{id, kural, text, summary, sadik}]."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
