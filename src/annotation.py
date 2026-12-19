"""İnsan etiketlemesi için Excel dosyası hazırlama (annotation/KILAVUZ.md).

Tasarım: veri seti başına 10 haber × 3 soyutlayıcı sistem = 90 özet.
Her haberin 3 özeti art arda (haber bir kez okunur), sistem sırası her haberde karışık.
Sistem adı ve metrik sonucu dosyada YOK; kod -> sistem eşleşmesi ayrı anahtar dosyasında.
Arkadaşa bütün haber grupları (10 haber × 3 özet = 30) -> Cohen's kappa.
openpyxl yalnızca write_workbook içinde: diğer fonksiyonlar onsuz test edilir.
"""
import random

from src.metrics.entity_faithfulness import _tokens, number_mentions

KINDS = {"PER": "KİŞİ", "ORG": "KURUM", "LOC": "YER"}   # NER türü -> etiketleyicinin göreceği ad
ERROR_TYPES = ["isim", "sayı", "ilişki", "dış", "kesinlik", "diğer"]   # KILAVUZ 3(c)


def pick_news(ids_by_system: dict, n: int, seed: int) -> list[str]:
    """Tüm sistemlerin özetlediği haberlerden n tanesi. Önce sıralanır: dosya sırası seçimi değiştirmez."""
    common = set.intersection(*(set(ids) for ids in ids_by_system.values()))
    if len(common) < n:
        raise ValueError(f"{n} haber istendi, tüm sistemlerde ortak olan yalnızca {len(common)}")
    return random.Random(seed).sample(sorted(common), n)


def arrange(news_ids: list[str], systems: list[str], seed: int) -> list[dict]:
    """Satır sırası: haberler karışık; her haberin özetleri art arda, sistem sırası her haberde ayrı
    karıştırılır. Kod (A001, A002, ...) yalnızca sıradan gelir, sistemi belli etmez."""
    rng = random.Random(seed)
    order = list(news_ids)
    rng.shuffle(order)
    rows = []
    for news_id in order:
        group = list(systems)
        rng.shuffle(group)
        for system in group:
            rows.append({"code": f"A{len(rows) + 1:03d}", "id": news_id, "system": system})
    return rows


def friend_rows(rows: list[dict], n_news: int, seed: int) -> list[dict]:
    """Arkadaşın dosyası: n_news haberin TÜM özetleri; asıl dosyadaki sıra ve kodlar korunur."""
    news = sorted({r["id"] for r in rows})
    chosen = set(random.Random(seed).sample(news, n_news))
    return [r for r in rows if r["id"] in chosen]


def summary_items(summary: str, entities: list[dict]) -> list[dict]:
    """Etiketleyiciye sorulacak öğeler: önce NER isimleri, sonra sayılar.
    Aynı isim (küçük harfle aynı yazılış) ya da aynı değerdeki sayı bir kez sorulur."""
    items, seen_names, seen_values = [], set(), set()
    for e in entities:
        key = tuple(_tokens(e["text"], "L0"))
        if key and key not in seen_names:
            seen_names.add(key)
            items.append({"item": e["text"], "kind": KINDS.get(e["type"], e["type"])})
    for written, value in number_mentions(summary):
        if value not in seen_values:
            seen_values.add(value)
            items.append({"item": written, "kind": "SAYI"})
    return items


# --- Excel

SUMMARY_COLS = ["kod", "haber", "ozet", "sadik", "hata_turu", "kacirilan", "emin_degilim", "not"]
ITEM_COLS = ["kod", "no", "oge", "tur", "etiket"]


def _summary_sheet(ws, rows: list[dict]):
    """Özet sayfası: haber ve özet okunur, sağdaki sütunlar doldurulur (açılır listelerle)."""
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    ws.append(SUMMARY_COLS)
    for r in rows:
        ws.append([r["code"], r["haber"], r["ozet"], None, None, None, None, None])
    widths = {"A": 7, "B": 90, "C": 45, "D": 7, "E": 14, "F": 18, "G": 8, "H": 30}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")   # uzun haber satır satır görünsün
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"
    last = max(len(rows) + 1, 2)
    for col, options in [("D", "1,0"), ("E", ",".join(ERROR_TYPES)), ("G", "E")]:
        dv = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{last}")


def _item_sheet(ws, items: list[dict]):
    """Öğe sayfası: her isim/sayı için D / U / X (KILAVUZ 3a)."""
    from openpyxl.styles import Font
    from openpyxl.worksheet.datavalidation import DataValidation

    ws.append(ITEM_COLS)
    for it in items:
        ws.append([it["code"], it["no"], it["item"], it["kind"], None])
    for col, w in {"A": 7, "B": 5, "C": 35, "D": 8, "E": 8}.items():
        ws.column_dimensions[col].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"
    dv = DataValidation(type="list", formula1='"D,U,X"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{max(len(items) + 1, 2)}")


def write_workbook(path, summaries: list[dict], items: list[dict],
                   prova: list[dict], prova_items: list[dict]):
    """summaries: [{code, haber, ozet}]   items: [{code, no, item, kind}]. Prova sayfaları önce gelir."""
    from openpyxl import Workbook

    wb = Workbook()
    wb.remove(wb.active)
    _summary_sheet(wb.create_sheet("prova"), prova)
    _item_sheet(wb.create_sheet("prova_ogeler"), prova_items)
    _summary_sheet(wb.create_sheet("ozetler"), summaries)
    _item_sheet(wb.create_sheet("ogeler"), items)
    wb.save(path)
