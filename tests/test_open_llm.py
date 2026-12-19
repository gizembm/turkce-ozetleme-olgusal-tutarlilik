"""Açık LLM (Gemma-2-9B) özetleyicinin modelsiz test edilebilen parçaları (src/systems/open_llm.py).
Model Colab'da (L4/A100) 30 deneme haberiyle kontrol edilir: notebooks/05_open_llm.ipynb."""
import pytest

from src.io_utils import load_config
from src.systems.open_llm import chat_texts, model_version, only_new_tokens


class SahteTokenizer:
    """Sohbet şablonunu taklit eder: modelin gördüğü metni basitçe işaretler."""
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"


def test_chat_texts_wraps_each_prompt_as_user_message():
    # Her istem ayrı bir sohbet: tek "kullanıcı" mesajı + modelin cevaba başlayacağı yer.
    out = chat_texts(SahteTokenizer(), ["Haberi özetle: A", "Haberi özetle: B"])
    assert out == ["<user>Haberi özetle: A<assistant>", "<user>Haberi özetle: B<assistant>"]


def test_only_new_tokens_cuts_prompt():
    # Model çıktısı = istem + cevap. Sol doldurma (padding) sayesinde her satırda istem
    # aynı uzunlukta (3) -> cevap hep 3. konumdan başlar.  0 = doldurma.
    out = [[0, 5, 6, 91, 92],
           [4, 5, 6, 81, 82]]
    assert only_new_tokens(out, input_len=3) == [[91, 92], [81, 82]]


def test_config_open_llm_section():
    # Gemma-2-9B, örnekleme yok (= temperature 0), ortak istem.
    cfg = load_config()
    o = cfg["open_llm"]
    assert o["model"] == "google/gemma-2-9b-it"
    assert o["do_sample"] is False
    assert o["max_new_tokens"] > 0 and o["batch_size"] > 0
    assert "{text}" in cfg["prompt_template"]       # Gemini ile aynı istem


def test_model_version_reads_commit_from_colab_cache_path():
    # Colab'da model buraya iner; son klasör adı = modelin sürüm (commit) kodu.
    path = ("/root/.cache/huggingface/hub/models--google--gemma-2-9b-it/"
            "snapshots/11c9b309abf73637e4b6f9a3fa1e92e615547819")
    assert model_version("google/gemma-2-9b-it", path) == \
        "google/gemma-2-9b-it@11c9b309abf73637e4b6f9a3fa1e92e615547819"


def test_model_version_ignores_trailing_slash():
    # Yol sonunda "/" olsa da aynı sonuç (boş klasör adı alınmamalı).
    path = "/root/.cache/huggingface/hub/models--google--gemma-2-9b-it/snapshots/abc123/"
    assert model_version("google/gemma-2-9b-it", path) == "google/gemma-2-9b-it@abc123"


def test_model_version_rejects_path_outside_snapshots():
    # "snapshots" altında değilse son klasör adı sürüm değildir: yanlış bilgi yazmak yerine dur.
    with pytest.raises(ValueError):
        model_version("google/gemma-2-9b-it", "/content/drive/MyDrive/modeller/gemma")
