"""Bilge benzerlik ölçümünün modelsiz parçalarının testleri (elle hesaplanmış küçük sayılarla)."""
import math

import pytest
import torch

from src.metrics.bilge_similarity import add_instruction, cosine, mean_pool


def test_instruction_added_to_every_text():
    # Yönerge her metnin başına eklenmeli; metnin kendisi (Türkçe harfler) bozulmamalı.
    assert add_instruction("Yönerge: X\nSorgu: ", ["Ağaç düştü.", "İş bitti."]) == \
        ["Yönerge: X\nSorgu: Ağaç düştü.", "Yönerge: X\nSorgu: İş bitti."]


def test_empty_text_is_refused():
    # Boş özet sessizce puan almamalı: hata versin, betik durup bildirsin.
    with pytest.raises(ValueError):
        add_instruction("Y: ", ["Ağaç düştü.", "   "])


def test_mean_pool_ignores_padding():
    # 1 metin, 3 parça; 3. parça dolgu (maske 0) -> ortalamaya girmez.
    # Gerçek parçalar (3, 0) ve (1, 0) -> ortalama (2, 0) -> boyu 1'e indirilince (1, 0).
    hidden = torch.tensor([[[3.0, 0.0], [1.0, 0.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert mean_pool(hidden, mask).tolist() == [[1.0, 0.0]]


def test_mean_pool_length_is_one():
    hidden = torch.tensor([[[3.0, 4.0]]])           # boyu 5 -> 1'e indirilince (0,6; 0,8)
    out = mean_pool(hidden, torch.tensor([[1]]))
    assert out[0].tolist() == pytest.approx([0.6, 0.8])


def test_cosine_examples():
    # Aynı yön 1, dik 0, 45 derece 0,707.
    a = torch.tensor([[1.0, 0.0]])
    assert cosine(a, torch.tensor([[1.0, 0.0]])) == [pytest.approx(1.0)]
    assert cosine(a, torch.tensor([[0.0, 1.0]])) == [pytest.approx(0.0)]
    b = torch.tensor([[1.0, 1.0]]) / math.sqrt(2)
    assert cosine(a, b) == [pytest.approx(0.7071, abs=1e-4)]
