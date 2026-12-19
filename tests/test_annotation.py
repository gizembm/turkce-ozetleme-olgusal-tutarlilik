"""Etiketleme dosyası hazırlama (src/annotation.py). Elle yazılmış küçük Türkçe örnekler.
Tasarım: 30 haber × 3 sistem; her haberin 3 özeti art arda, sistem sırası karışık;
arkadaşa bütün haber grupları (10 haber × 3 özet); sistem adı ve metrik sonucu gösterilmez."""
import pytest

from src.annotation import arrange, friend_rows, pick_news, summary_items, write_workbook
from src.io_utils import load_config
from src.metrics.entity_faithfulness import number_mentions

SYSTEMS = ["turna", "gemini", "open_llm"]


# --- pick_news

def test_pick_news_only_ids_summarized_by_all_systems():
    # h3'ü Gemini özetlememiş (boş cevap atlanmış olabilir) -> seçilemez.
    ids = {"turna": ["h1", "h2", "h3"], "gemini": ["h1", "h2"], "open_llm": ["h2", "h1", "h3"]}
    assert sorted(pick_news(ids, n=2, seed=42)) == ["h1", "h2"]


def test_pick_news_same_seed_same_choice():
    # Aynı seed -> aynı haberler (yeniden üretilebilirlik).
    ids = {s: [f"h{i}" for i in range(50)] for s in SYSTEMS}
    assert pick_news(ids, n=10, seed=42) == pick_news(ids, n=10, seed=42)
    assert len(set(pick_news(ids, n=10, seed=42))) == 10


def test_pick_news_does_not_depend_on_file_order():
    # Dosyadaki sıra farklı olsa da seçim aynı (önce sıralanır, sonra seçilir).
    a = {s: [f"h{i}" for i in range(50)] for s in SYSTEMS}
    b = {s: list(reversed(v)) for s, v in a.items()}
    assert pick_news(a, n=10, seed=42) == pick_news(b, n=10, seed=42)


def test_pick_news_not_enough_raises():
    # İstenenden az ortak haber varsa sessizce az seçmek yerine dur.
    ids = {"turna": ["h1"], "gemini": ["h1"], "open_llm": ["h1"]}
    with pytest.raises(ValueError):
        pick_news(ids, n=2, seed=42)


# --- arrange

def test_arrange_groups_three_summaries_of_same_news():
    # Her haberin 3 özeti art arda; her grupta her sistem bir kez.
    rows = arrange(["h1", "h2", "h3", "h4"], SYSTEMS, seed=42)
    assert len(rows) == 12
    for g in range(4):
        group = rows[3 * g: 3 * g + 3]
        assert len({r["id"] for r in group}) == 1
        assert sorted(r["system"] for r in group) == sorted(SYSTEMS)


def test_arrange_codes_are_sequential_and_hide_system():
    # Kodlar A001, A002, ... sırayla; koddan sistem anlaşılmaz.
    rows = arrange(["h1", "h2"], SYSTEMS, seed=42)
    assert [r["code"] for r in rows] == ["A001", "A002", "A003", "A004", "A005", "A006"]


def test_arrange_system_order_is_mixed():
    # 10 haberde sistem sırası hep aynı olmamalı (yoksa etiketleyici sırayı öğrenir).
    rows = arrange([f"h{i}" for i in range(10)], SYSTEMS, seed=42)
    orders = {tuple(r["system"] for r in rows[3 * g: 3 * g + 3]) for g in range(10)}
    assert len(orders) > 1


def test_arrange_same_seed_same_file():
    ids = [f"h{i}" for i in range(10)]
    assert arrange(ids, SYSTEMS, seed=42) == arrange(ids, SYSTEMS, seed=42)


# --- friend_rows

def test_friend_rows_takes_whole_news_groups():
    # Arkadaşa 2 haber -> 6 özet; her haberin 3 özeti birlikte; kodlar aynı kalır (karşılaştırma için).
    rows = arrange(["h1", "h2", "h3", "h4"], SYSTEMS, seed=42)
    sub = friend_rows(rows, n_news=2, seed=42)
    assert len(sub) == 6
    assert all(sum(r["id"] == i for r in sub) == 3 for i in {r["id"] for r in sub})
    assert {r["code"] for r in sub} <= {r["code"] for r in rows}


def test_friend_rows_keeps_original_order():
    # Arkadaşın dosyasında da gruplar dağılmasın: asıl dosyadaki sıra korunur.
    rows = arrange([f"h{i}" for i in range(6)], SYSTEMS, seed=42)
    sub = friend_rows(rows, n_news=3, seed=42)
    assert [r["code"] for r in sub] == sorted(r["code"] for r in sub)


# --- number_mentions / summary_items

def test_number_mentions_keeps_written_form_and_value():
    # Etiketleyici sayıyı özette yazıldığı gibi görmeli ("3 milyon"), analiz değeriyle karşılaştırır.
    assert number_mentions("Fejsa'ya 3 milyon Euro, %42 kayıp.") == [("3 milyon", 3e6), ("42", 42.0)]


def test_summary_items_names_then_numbers_with_types():
    ents = [{"text": "Ali Koç", "type": "PER"}, {"text": "Benfica", "type": "ORG"},
            {"text": "Portekiz", "type": "LOC"}]
    items = summary_items("Ali Koç Portekiz'de Benfica'ya 3 milyon Euro teklif etti.", ents)
    assert items == [{"item": "Ali Koç", "kind": "KİŞİ"}, {"item": "Benfica", "kind": "KURUM"},
                     {"item": "Portekiz", "kind": "YER"}, {"item": "3 milyon", "kind": "SAYI"}]


def test_summary_items_repeated_name_listed_once():
    # Aynı isim iki kez bulunduysa (büyük-küçük harf farkıyla) bir kez sorulur.
    ents = [{"text": "Fejsa", "type": "PER"}, {"text": "FEJSA", "type": "PER"}]
    assert summary_items("Fejsa ... FEJSA", ents) == [{"item": "Fejsa", "kind": "KİŞİ"}]


def test_summary_items_same_number_value_listed_once():
    # "3 milyon" ve "3.000.000" aynı değer -> bir kez (isim ölçümü de bir kez sayıyor).
    assert summary_items("3 milyon, yani 3.000.000 Euro", []) == [{"item": "3 milyon", "kind": "SAYI"}]


def test_summary_items_no_entities_no_numbers():
    assert summary_items("Toplantı yarın yapılacak.", []) == []


# --- write_workbook

def test_write_workbook_sheets_headers_and_dropdowns(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    summaries = [{"code": "A001", "haber": "Haber metni.", "ozet": "Özet metni."}]
    items = [{"code": "A001", "no": 1, "item": "Ali Koç", "kind": "KİŞİ"}]
    path = tmp_path / "etiketleme.xlsx"
    write_workbook(path, summaries, items, prova=summaries, prova_items=items)

    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == ["prova", "prova_ogeler", "ozetler", "ogeler"]
    ws = wb["ozetler"]
    header = [c.value for c in ws[1]]
    assert header[:3] == ["kod", "haber", "ozet"]
    assert {"sadik", "hata_turu", "kacirilan", "emin_degilim", "not"} <= set(header)
    assert ws["A2"].value == "A001" and ws["C2"].value == "Özet metni."
    # Açılır listeler: sadık (1/0) ve öğe etiketi (D/U/X)
    assert any('"1,0"' in dv.formula1 for dv in ws.data_validations.dataValidation)
    assert any('"D,U,X"' in dv.formula1 for dv in wb["ogeler"].data_validations.dataValidation)


def test_config_annotation_section():
    # Kararlar config'te: 3 soyutlayıcı sistem, veri seti başına 10 haber, arkadaşa 10 haber, prova 5.
    a = load_config()["annotation"]
    assert a["systems"] == ["turna", "gemini", "open_llm"]
    assert a["news_per_dataset"] == 10 and a["friend_news"] == 10 and a["prova_n"] == 5
