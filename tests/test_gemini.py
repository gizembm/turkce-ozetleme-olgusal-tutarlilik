"""Gemini özetleyicinin internete bağlanmayan parçalarının testleri.
(Gemini'ye istek atan kısım burada test edilmez; 10 deneme haberiyle elle kontrol edilir.)"""
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors

from src.io_utils import append_jsonl, done_ids, load_config, read_jsonl
from src.systems.gemini import build_prompt, clean_summary, summarize

HABER = "İzmir'de dün akşam başlayan yağış, Bornova ve Buca'da su baskınlarına yol açtı."


# --- 1. İstemi hazırla ---------------------------------------------------------

def test_prompt_contains_text_and_word_limit():
    # Haber metni ve kelime sınırı istemin içine yerleşmeli; Türkçe harfler bozulmamalı.
    istem = build_prompt("Haber: {text} | Sınır: {n}", HABER, 20)
    assert istem == f"Haber: {HABER} | Sınır: 20"


def test_config_prompt_has_both_slots():
    # config'teki gerçek istem şablonu iki boşluğu da içermeli, yoksa haber/sınır kaybolur.
    cfg = load_config()
    istem = build_prompt(cfg["prompt_template"], HABER, 25)
    assert HABER in istem and "25 kelime" in istem


def test_api_systems_have_same_settings():
    # Gemini ve Gemma aynı betikle çalışıyor: ikisinin ayar bölümü aynı anahtarlara sahip olmalı,
    # yoksa betik yarıda KeyError verir. Sıcaklık da aynı olmalı (adil karşılaştırma).
    cfg = load_config()
    assert set(cfg["gemma"]) == set(cfg["gemini"])
    assert cfg["gemma"]["temperature"] == cfg["gemini"]["temperature"]


# --- 2. Cevabı temizle ---------------------------------------------------------

def test_clean_removes_ozet_prefix():
    # Model cevabı "Özet:" ile başlatırsa bu etiket atılmalı.
    assert clean_summary("Özet: İzmir'de su baskını oldu.") == "İzmir'de su baskını oldu."


def test_clean_removes_markdown_prefix_and_quotes():
    # "**Özet:**" gibi kalın yazılı etiket ve metni saran tırnaklar atılmalı.
    assert clean_summary('**Özet:** "İzmir\'de su baskını oldu."') == "İzmir'de su baskını oldu."


def test_clean_joins_lines_into_one_paragraph():
    # Birden çok satır ve fazla boşluk tek satıra, tek boşluğa inmeli.
    assert clean_summary("Yağış başladı.\n\n  Bornova'da   su baskını oldu.\n") == \
        "Yağış başladı. Bornova'da su baskını oldu."


def test_clean_keeps_case_and_turkish_letters():
    # Temizleme küçük harfe çevirmemeli, Türkçe harflere dokunmamalı.
    assert clean_summary("İŞÇİLER Çağlayan'da toplandı.") == "İŞÇİLER Çağlayan'da toplandı."


def test_clean_does_not_cut_ozet_inside_sentence():
    # Yalnızca BAŞTAKİ etiket atılır; cümle içindeki "özet" kelimesi kalmalı.
    assert clean_summary("Bakan özet bilgi verdi.") == "Bakan özet bilgi verdi."


def test_clean_empty():
    # Boş ya da yalnızca boşluk içeren cevap boş metin olmalı (sonra 'atlandı' sayılır).
    assert clean_summary("   \n ") == ""


# --- 2b. Gemini'ye sor: hata durumları (gerçek Gemini yerine SAHTE istemci) --------

class SahteGemini:
    """Gerçek Gemini gibi davranan sahte istemci: sırayla önce verilen hataları fırlatır,
    sonra cevap döner. İnternete bağlanmaz, kota harcamaz."""
    def __init__(self, hatalar, cevap="Özet: Bornova'da su baskını oldu."):
        self.hatalar, self.cevap, self.cagri = list(hatalar), cevap, 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.cagri += 1
        if self.hatalar:
            raise self.hatalar.pop(0)
        return SimpleNamespace(text=self.cevap, model_version="sahte-1")


def test_timeout_is_retried():
    # Zaman aşımı geçici hatadır: bekle, tekrar dene, ikinci denemede özeti al.
    g = SahteGemini([httpx2.ReadTimeout("cevap gelmedi")])
    assert summarize(g, "istem", "m", 0, 42, max_tries=3, retry_wait=0) == \
        ("Bornova'da su baskını oldu.", "sahte-1")
    assert g.cagri == 2


def test_connection_reset_is_retried():
    # Bağlantı kopması (ReadError) da geçici bir internet sorunu: bekle, tekrar dene.
    g = SahteGemini([httpx2.ReadError("WinError 10054")])
    assert summarize(g, "istem", "m", 0, 42, max_tries=3, retry_wait=0)[0] == \
        "Bornova'da su baskını oldu."
    assert g.cagri == 2


def test_server_deadline_504_is_retried():
    # 504 DEADLINE_EXCEEDED da 503 gibi geçici bir sunucu hatası.
    e504 = errors.ServerError(504, {"error": {"code": 504, "message": "Deadline expired",
                                              "status": "DEADLINE_EXCEEDED"}}, None)
    g = SahteGemini([e504])
    assert summarize(g, "istem", "m", 0, 42, max_tries=3, retry_wait=0)[0] == \
        "Bornova'da su baskını oldu."
    assert g.cagri == 2


def test_wrong_api_key_is_not_retried():
    # Kalıcı hata (400/403: yanlış anahtar, yanlış istek) tekrar denenmez: hemen durmalı.
    e403 = errors.ClientError(403, {"error": {"code": 403, "message": "bad key",
                                              "status": "PERMISSION_DENIED"}}, None)
    g = SahteGemini([e403])
    with pytest.raises(errors.ClientError):
        summarize(g, "istem", "m", 0, 42, max_tries=3, retry_wait=0)
    assert g.cagri == 1


def test_gives_up_after_max_tries():
    # Hep zaman aşımı olursa sonsuza dek denememeli: max_tries kez dener, sonra hatayı yükseltir.
    g = SahteGemini([httpx2.ReadTimeout("yok")] * 5)
    with pytest.raises(httpx2.TimeoutException):
        summarize(g, "istem", "m", 0, 42, max_tries=3, retry_wait=0)
    assert g.cagri == 3


def test_api_systems_have_timeout():
    # Her API sistemi için bekleme sınırı tanımlı olmalı (yoksa takılma geri gelir).
    cfg = load_config()
    assert cfg["gemini"]["timeout_seconds"] > 0


# --- 3. Kaldığın yerden devam et ----------------------------------------------

def test_done_ids_missing_file_is_empty(tmp_path):
    # Henüz hiç özet yoksa (dosya yok) hata vermemeli, boş küme dönmeli.
    assert done_ids(tmp_path / "yok.jsonl") == set()


def test_append_then_done_ids(tmp_path):
    # Satır satır eklenen özetler okunabilmeli; Türkçe harfler korunmalı; id'ler bulunmalı.
    yol = tmp_path / "ozet.jsonl"
    append_jsonl({"id": "a1", "summary": "Bornova'da su baskını."}, yol)
    append_jsonl({"id": "a2", "summary": "Çiğli'de yağış."}, yol)
    assert done_ids(yol) == {"a1", "a2"}
    assert read_jsonl(yol)[1]["summary"] == "Çiğli'de yağış."
