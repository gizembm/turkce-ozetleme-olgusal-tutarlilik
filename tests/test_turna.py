"""TURNA özetleyicinin modelsiz (GPU'suz) test edilebilen parçaları.
Modelin kendisi Colab'da 30 deneme haberiyle kontrol edilir."""
import pytest

from src.data import get_inputs
from src.io_utils import load_config, read_jsonl, write_jsonl
from src.systems.turna import batches, model_for

ORG = "boun-tabi-LMG/"


def test_each_dataset_gets_right_model():
    # mlsum -> MLSUM'la eğitilmiş model; tr_news ve xlsum -> TR-News modeli
    # (XL-Sum'a özel TURNA yok: 'hiç görmediği veri seti' deneyi).
    t = load_config()["turna"]
    assert model_for(t, "mlsum") == ORG + "turna_summarization_mlsum"
    assert model_for(t, "tr_news") == ORG + "turna_summarization_tr_news"
    assert model_for(t, "xlsum") == ORG + "turna_summarization_tr_news"


def test_unknown_dataset_gives_clear_error():
    # Yazım hatası ("trnews") sessizce yanlış modele gitmemeli, anlaşılır hata vermeli.
    with pytest.raises(ValueError, match="trnews"):
        model_for(load_config()["turna"], "trnews")


def test_batches_split_in_order():
    # Haberler sırası bozulmadan gruplara bölünmeli; son grup eksik kalabilir.
    assert batches(["a", "b", "c", "d", "e"], 2) == [["a", "b"], ["c", "d"], ["e"]]


def test_batches_empty():
    # Yapılacak haber kalmadıysa (hepsi önceden bitti) boş liste dönmeli, hata vermemeli.
    assert batches([], 8) == []


def test_get_inputs_reads_existing_pilot_without_rewriting(tmp_path):
    # Deneme haberleri zaten seçildiyse ham veriye hiç dokunmadan aynen okunmalı
    # (yerel + Colab aynı dosyayı yeniden yazıp Drive'da çakışma yaratmasın).
    # Bu test ayrıca Colab'da src/data.py'nin GÜNCEL sürümünün senkronlandığını da yakalar.
    cfg = {"paths": {"samples": str(tmp_path), "raw": str(tmp_path / "yok")}}
    rows = [{"id": "v1", "text": "Bornova'da su baskını yaşandı.", "reference": "Su baskını."}]
    write_jsonl(rows, tmp_path / "pilot" / "mlsum.jsonl")
    assert get_inputs(cfg, "mlsum", pilot=True) == rows
    assert read_jsonl(tmp_path / "pilot" / "mlsum.jsonl") == rows


def test_generation_settings_match_turna_paper():
    # Ayarlar TURNA makalesi / turkish-lm-tuner ile aynı olmalı (Uludoğan ve ark. 2024):
    # 4 ışınlı arama, uzunluk cezası 2, 3-gram tekrar yasağı, girdi 768 token.
    t = load_config()["turna"]
    g = t["generation"]
    assert (g["num_beams"], g["length_penalty"], g["no_repeat_ngram_size"]) == (4, 2.0, 3)
    assert t["max_input_tokens"] == 768
