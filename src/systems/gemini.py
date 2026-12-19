"""Ticari LLM: Gemini ile haber özetleme.

Üç parça:
  build_prompt   -> haberi istem şablonuna yerleştirir          (internet yok, test edilir)
  clean_summary  -> modelin cevabını tek paragraf temiz metne çevirir (internet yok, test edilir)
  summarize      -> Gemini'ye sorar, hata olursa bekleyip tekrar dener (deneme haberleriyle kontrol)

API anahtarı koda yazılmaz: GEMINI_API_KEY ortam değişkeninden okunur (code/.env).
"""
import re
import time

import httpx2   # google-genai'nin internet kütüphanesi; bağlantı hataları buradan gelir
from google import genai
from google.genai import errors, types


def build_prompt(template: str, text: str, n: int) -> str:
    """Şablondaki {text} yerine haberi, {n} yerine kelime sınırını koyar."""
    return template.format(text=text, n=n)


def clean_summary(raw: str) -> str:
    """Model cevabını temizler. Büyük/küçük harfe ve Türkçe harflere DOKUNMAZ."""
    # 1) Tüm satır sonlarını ve fazla boşlukları tek boşluğa indir -> tek paragraf
    text = " ".join(raw.split())
    # 2) Yalnızca BAŞTAKİ "Özet:" / "**Özet:**" etiketini at (cümle içindeki 'özet' kalır)
    text = re.sub(r"^[*#\s]*özet\s*:[*\s]*", "", text, flags=re.IGNORECASE)
    # 3) Metnin tamamı çift tırnak içindeyse tırnakları at.
    #    (Yalnızca baştakini atmayız: özet "'Dünyanın en...' olarak" diye başlayabilir.)
    if len(text) >= 2 and text[0] in '"“' and text[-1] in '"”':
        text = text[1:-1].strip()
    return text


def make_client(timeout_seconds: int) -> genai.Client:
    """Anahtarı ortam değişkeninden (GEMINI_API_KEY) okuyan istemci.
    timeout: bir isteğe en fazla bu kadar beklenir (SDK süreyi milisaniye ister)."""
    return genai.Client(http_options=types.HttpOptions(timeout=timeout_seconds * 1000))


def summarize(client, prompt: str, model: str, temperature: float, seed: int,
              max_tries: int, retry_wait: int) -> tuple[str, str]:
    """Gemini'den özet ister. Dönen: (temiz özet, model sürümü).
    temperature=0 tek başına aynı cevabı garanti etmez; seed de sabitlenir.
    Güvenlik filtresine takılırsa cevap boş gelir -> özet "" döner (betik bunu 'atlandı' sayar).
    Geçici hatalar: 429 (sınır doldu), 500/503/504 (sunucu), bağlantı (zaman aşımı, kopma).
    Kalıcı hatalar (400/403: yanlış istek/anahtar) tekrar denenmez.
    Bunlarda retry_wait saniye bekleyip tekrar dener; max_tries denemeden sonra hâlâ
    olmuyorsa hatayı yukarı fırlatır (betik durur; tekrar çalıştırınca kaldığı yerden devam)."""
    config = types.GenerateContentConfig(temperature=temperature, seed=seed)
    for attempt in range(1, max_tries + 1):
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
            return clean_summary(resp.text or ""), resp.model_version
        # TransportError: zaman aşımı, bağlantı kopması gibi internet sorunları
        except (errors.APIError, httpx2.TransportError) as e:
            code = getattr(e, "code", "bağlantı")   # bağlantı hatalarının HTTP kodu yok
            if code in (429, 500, 503, 504, "bağlantı") and attempt < max_tries:
                print(f"  hata {code}; {retry_wait} sn bekleyip tekrar deniyorum "
                      f"({attempt}/{max_tries})")
                time.sleep(retry_wait)
            else:
                raise
