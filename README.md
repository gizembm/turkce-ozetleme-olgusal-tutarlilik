# Türkçe Haber Özetlemede Olgusal Tutarlılık

**ROUGE'a göre en iyi görünen özetleme sistemi, habere en sadık sistem midir?**

Bu depo, Türkçe haber özetlerinde en yaygın otomatik ölçüt olan ROUGE ile *olgusal tutarlılık* (özetteki bilginin haberde gerçekten bulunması) arasındaki ilişkiyi inceleyen bir projenin kodunu ve çıktılarını içerir.

Gizem Efe · Kocaeli Üniversitesi, Bilgisayar Mühendisliği · 2026

---

## Kısaca

ROUGE bir özeti, insanın önceden yazdığı bir *referans özet*le karşılaştırır ve ortak kelimeleri sayar. Habere hiç bakmaz. Bu yüzden haberde olmayan bir bilgi içeren özet de yüksek puan alabilir:

> **Haber:** “… 2-2'den sonra iki takım da gol atabilirdi. Evimizde kazanmak isterdik ama 1 puan aldık.”
>
> **Özet A (TURNA):** “Beşiktaş'ın Bursaspor'u **4-1 yendiği** maçın ardından … ‘Evimizde kazanmak isterdik ama 1 puan aldık’ dedi.” → **ROUGE-1: 25**, ama maç 2-2 bitmiş.
>
> **Özet B (Gemma-2):** “Cenk Tosun, … 2-2 berabere kaldıklarını söyledi.” → **ROUGE-1: 11**, habere sadık.

Bu çalışmada dört özetleyici, üç Türkçe veri seti ve üç otomatik ölçümle bu çelişkinin ne kadar yaygın olduğu ölçüldü. Ölçümler 90 özetlik bir insan değerlendirmesiyle sınandı.

## Ana bulgular

1. **ROUGE'un birincisi, habere en az sadık olan.** TURNA, MLSUM ve TR-News'te ROUGE-1'de açık ara birinci (37,5 ve 34,4). Ama 900 özetinden **192'si** haberde olmayan en az bir isim ya da sayı içeriyor; Gemini'de bu sayı 75, Gemma-2'de 62. Fark üç veri setinde de istatistiksel olarak anlamlı.
2. **Habere bakan iki ölçüm de birbiriyle çelişiyor.** İsim-sayı kontrolünde sonuncu olan TURNA, NLI (çıkarım modeli) ölçümünde birinci. Olası neden: TURNA haberden neredeyse aynen kopyalıyor (900 özetin 567'si), NLI modeli de kopyayı kolayca onaylıyor.
3. **İnsanların sıralaması isim-sayı kontrolüne benziyor:** sadık özet oranı Gemini %80, Gemma-2 %70, TURNA %67. Ancak sistem başına 30 özetle bu farklar istatistiksel olarak kesin değil. İki etiketleyicinin uyumu yüksek (Cohen κ = 0,92).
4. **Hazır araçlar Türkçede yanılıyor.** `rouge_score` kütüphanesinin varsayılan kelime bölücüsü Türkçe harfleri siliyor ve puanları şişiriyor: TURNA'nın MLSUM ROUGE-1'i 42,7'den 37,5'e iniyor. Varlık eşleştirmesinde ise kesme işaretinden sonrasını atmak ("Ankara'da" → "ankara"), haberin kopyası olan 900 özetteki yanlış alarmı 574'ten 1'e indiriyor.
5. **Ek denemeler:** Bir dil modeli hakemi (GPT-6 Luna) insan kararıyla en uyumlu ölçüm oldu (Spearman ρ = 0,39), ama çok katı davrandı ve sistemleri insanların tersine sıraladı. Bilge anlam benzerliği modeli, sadık ve sadık olmayan özetlere neredeyse aynı puanı verdi (0,708 ve 0,692).

**Cevap:** Hayır, her zaman değil. ROUGE'da birinci olmak, habere sadık özet yazmak anlamına gelmiyor. ROUGE'un yanında habere bakan en az iki ölçüm ve küçük de olsa bir insan kontrolü gerekiyor.

### Ortalama skorlar (sistem ve veri seti başına 300 özet)

| Ölçüm | Sistem | MLSUM | TR-News | XL-Sum |
|---|---|---|---|---|
| ROUGE-1 | TURNA | **37,5** | **34,4** | 18,4 |
| | Gemini | 29,4 | 30,6 | 19,2 |
| | Gemma-2 | 30,4 | 29,8 | **20,4** |
| Varlık sadakati (L2) | TURNA | 0,925 | 0,931 | 0,916 |
| | Gemini | 0,973 | 0,967 | **0,974** |
| | Gemma-2 | **0,985** | **0,979** | 0,970 |
| NLI (3 cümlelik pencere) | TURNA | **0,827** | **0,826** | **0,800** |
| | Gemini | 0,638 | 0,664 | 0,479 |
| | Gemma-2 | 0,779 | 0,738 | 0,623 |

Lead-3 (haberin ilk üç cümlesi) kontrol sistemidir: haberin kopyası olduğu için sadakat ölçümlerinde tam ya da tama yakın puan alması gerekir. Nitekim varlık sadakatinde 1,000, NLI'de 0,93 alıyor. Güven aralıkları, fark testleri ve diğer tablolar `outputs/tables/` klasöründe.

---

## Yöntem

| | |
|---|---|
| **Veri** | MLSUM (Türkçe), TR-News, XL-Sum (Türkçe). Her birinin **test** bölümünden, filtrelendikten sonra sabit tohumla (42) 300 haber. Model ve istem denemeleri yalnız **validation** bölümünde yapıldı. |
| **Özetleyiciler** | **Lead-3** (kontrol) · **TURNA** (ROUGE'a göre ince ayarlı Türkçe model) · **Gemma-2-9B-it** (açık büyük dil modeli) · **Gemini 3.5 Flash-Lite** (ticari model). Büyük dil modellerine aynı Türkçe istem verildi, rastgelelik kapalı. |
| **ROUGE** | Türkçeye uygun kelime bölücü ve Türkçe küçük harf (I→ı, İ→i); İngilizce kök bulucu kapalı. |
| **Varlık sadakati** | Nan ve ark. (2021) *prec_s* ölçüsünün Türkçe uyarlaması: özetteki kişi, kurum, yer adları ve sayılardan kaçı haberde geçiyor? Türkçe ekler için üç eşleştirme düzeyi: L0 ham, L1 kesme işaretinden sonrası atılmış, L2 kök bulma eklenmiş (zeyrek). |
| **NLI tutarlılığı** | SummaC-ZS tarzı (Laban ve ark., 2022): özetin her cümlesi, haberin 3 ardışık cümlelik pencerelerinden en iyi destekleyeni tarafından ne olasılıkla "gerektiriliyor"? Model validation'da önceden belirlenen bir sınavla seçildi. |
| **İnsan değerlendirmesi** | 90 özet (30 haber × 3 sistem), sistem adları gizli. İki etiketleyici, 30 ortak özette. Tek soru: "Özetteki her bilgi haberde var mı?" |
| **Analiz** | Bootstrap güven aralıkları, Wilcoxon + Holm düzeltmesi, Spearman korelasyonu. Metrik tanımları ve analiz ayarları insan etiketlerine bakılmadan sabitlendi. |

---

## Depo yapısı

```
├── README.md
├── requirements.txt
├── .env.example             API anahtarı şablonu (gerçek anahtarlar .env'e yazılır, repoya girmez)
├── configs/
│   ├── config.yaml          BÜTÜN ayarlar: tohum, örneklem, modeller, istem, metrik ve analiz ayarları
│   └── hakem_sinavi.yaml    dil modeli hakeminin cevabı bilinen 12 soruluk sınavı
├── src/                     yeniden kullanılan fonksiyonlar
│   ├── text_tr.py           Türkçe küçük harf, kelime ve cümle bölme (bütün metrikler kullanır)
│   ├── data.py, io_utils.py veri okuma, filtre, örneklem, dosya yardımcıları
│   ├── systems/             özetleyiciler: lead3, turna, open_llm (Gemma-2), gemini
│   ├── metrics/             rouge_tr, entity_faithfulness, nli_consistency, llm_judge, bilge_similarity
│   ├── ner.py               özetlerdeki isimleri bulma
│   ├── analysis.py          güven aralığı, fark testleri, korelasyon
│   └── annotation.py, human_eval.py   etiketleme dosyaları, kappa, metrik–insan karşılaştırması
├── scripts/                 numaralı adımlar (sırayla çalıştırılır, aşağıdaki tabloya bakın)
├── notebooks/               Google Colab defterleri (veri indirme ve GPU gerektiren adımlar)
├── tests/                   172 birim testi (elle yazılmış Türkçe örneklerle)
├── annotation/KILAVUZ.md    insan etiketleme kılavuzu
├── outputs/
│   ├── summaries/           sistemlerin ürettiği özetler (JSONL)
│   ├── entities/            özetlerde bulunan isimler
│   ├── scores/              özet başına ROUGE, varlık sadakati, NLI, Bilge skorları (CSV)
│   ├── judge/               dil modeli hakeminin kararları ve gerekçeleri
│   ├── pilot/               validation denemelerinin çıktıları (model ve ayar seçimi)
│   └── tables/              analiz tabloları (CSV)
```

## Kurulum

Python 3.10 veya üstü gerekir.

```bash
git clone <bu deponun adresi>
cd <depo klasörü>
pip install -r requirements.txt
python -m pytest -q tests        # 172 test geçmeli; veri, GPU ya da internet gerekmez
```

GPU gerektiren adımlar (TURNA, Gemma-2, NER, NLI) Google Colab'da çalıştırıldı; `torch` ve `transformers` bu yüzden `requirements.txt`'de değil, Colab'da hazır geliyor. API kullanan adımlar için `.env.example` dosyasını `.env` adıyla kopyalayıp anahtarlarınızı yazın.

## Kullanım

### 1) Sonuçları incelemek (hiçbir şey çalıştırmadan)
Bütün özetler, skorlar ve tablolar `outputs/` klasöründe hazır. Örneğin bir sistemin özet başına skorları `outputs/scores/entity_turna.csv` dosyasında; haberde bulunamayan isimler `unsupported_L2` sütununda yazıyor.

### 2) Analiz tablolarını yeniden üretmek (GPU ve API gerekmez)
Haber metinleri repoda olmadığı için önce veriyi indirip örneklemi yeniden oluşturmak gerekir. Sabit tohum sayesinde aynı haberler seçilir.

```bash
# 1. notebooks/00_download_data.ipynb defterini Colab'da çalıştırın → data/raw/
python scripts/01_prepare_data.py   # data/samples/ : 3 × 300 test haberi
python scripts/02_run_lead3.py      # Lead-3 özetleri (haberin ilk 3 cümlesi)
python scripts/09_analyze.py        # outputs/tables/tablo1–5
```

İnsan değerlendirmesi tabloları (`tablo6`–`tablo10`) haber metni içeren etiket dosyalarından üretildiği için repoda yalnızca **sonuç** olarak bulunuyor.

### 3) Her şeyi baştan üretmek
Komutlar depo kök klasöründen çalıştırılır. ★ = Colab GPU (defter adı parantez içinde). Uzun adımlar yarıda kesilirse aynı komut tekrar çalıştırılır; biten kayıtlar atlanır.

| Adım | Komut | Çıktı |
|---|---|---|
| 0 Veri indirme | `notebooks/00_download_data.ipynb` | `data/raw/` |
| 1 Örneklem | `python scripts/01_prepare_data.py` | `data/samples/` |
| 2 Lead-3 | `python scripts/02_run_lead3.py` | `outputs/summaries/lead3/` |
| 3 Gemini (API) | `python scripts/03_run_gemini.py` | `outputs/summaries/gemini/` |
| 4 TURNA ★ | `python scripts/04_run_turna.py` (`02_turna.ipynb`) | `outputs/summaries/turna/` |
| 4b Gemma-2 ★ | `python scripts/04b_run_open_llm.py` (`05_open_llm.ipynb`) | `outputs/summaries/open_llm/` |
| 5 ROUGE | `python scripts/05_score_rouge.py <sistem>` | `outputs/scores/rouge_<sistem>.csv` |
| 6 NER ★ | `python scripts/06_run_ner.py` (`03_ner.ipynb`) | `outputs/entities/` |
| 7 Varlık sadakati | `python scripts/07_score_entity.py <sistem>` | `outputs/scores/entity_<sistem>.csv` |
| 8 NLI ★ | `python scripts/08_run_nli.py` (`04_nli.ipynb`) | `outputs/scores/nli_<sistem>.csv` |
| 9 Analiz | `python scripts/09_analyze.py` | `outputs/tables/tablo1–5` |
| 10 Etiketleme dosyaları | `python scripts/10_make_annotation.py` | `annotation/*.xlsx` |
| 9b İnsan değerlendirmesi | `python scripts/09b_human_eval.py` | `outputs/tables/tablo6–10` |
| 11 Dil modeli hakemi (ek) | `python scripts/11_run_judge.py --sinav`, `--pilot`, `--etiketli` | `outputs/judge/` |
| 12 Bilge benzerliği (ek) | `python scripts/12_score_bilge.py --etiketli` | `outputs/scores/bilge_<sistem>.csv` |

Deneme (validation) sürümleri için üretim ve puanlama betiklerine `--pilot` eklenir. NLI modelinin ve pencere genişliğinin seçildiği denemeler: `scripts/08c_nli_model_pilot.py` ve `scripts/08b_nli_window_pilot.py`.

**Not:** API kullanan adımlar (Gemini, hakem) sunucu tarafında güncellenebildiği için yeniden çalıştırıldığında birebir aynı sonucu vermeyebilir. Bu yüzden analiz, `outputs/` altında saklanan çıktılardan yapılır. Kullanılan model adı, sürümü ve tarih her çıktı klasöründeki `meta.json` dosyasında kayıtlıdır.

### Ayarları değiştirmek
Bütün ayarlar [`configs/config.yaml`](configs/config.yaml) dosyasındadır; koda sabit değer gömülmemiştir. Örneğin örneklem tohumu `seed`, varlık eşleştirme düzeyleri `entity.levels`, NLI pencere genişliği `nli.window` satırlarıyla değiştirilir.

---

## Repoda neler yok, neden?

| Ne | Neden | Nasıl elde edilir |
|---|---|---|
| Haber metinleri (`data/`) | Haberlerin hakları yayıncılara ait; veri setlerinin lisansları yeniden dağıtımı sınırlıyor | `notebooks/00_download_data.ipynb` + `scripts/01_prepare_data.py` |
| Lead-3 özetleri | Haberin ilk üç cümlesinin kopyasıdır | `python scripts/02_run_lead3.py` |
| İnsan etiketi Excel dosyaları | Haber metnini içerir | Sonuçları `outputs/tables/tablo6–10` dosyalarında |
| API anahtarları | Kişiseldir | Kendi anahtarınızı `.env` dosyasına yazın |
| Bilge-embedding-1B modeli | Büyük; lisans kabulüyle indirilir | [Hugging Face sayfası](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) |

## Kullanılan veri setleri ve modeller

| Kaynak | Bağlantı |
|---|---|
| MLSUM (Türkçe) | [`mteb/mlsum`](https://huggingface.co/datasets/mteb/mlsum) (`tu`) |
| TR-News | [`batubayk/TR-News`](https://huggingface.co/datasets/batubayk/TR-News) |
| XL-Sum (Türkçe) | [`csebuetnlp/xlsum`](https://huggingface.co/datasets/csebuetnlp/xlsum) |
| TURNA | [`boun-tabi-LMG/turna_summarization_mlsum`](https://huggingface.co/boun-tabi-LMG/turna_summarization_mlsum), [`..._tr_news`](https://huggingface.co/boun-tabi-LMG/turna_summarization_tr_news) |
| Gemma-2 | [`google/gemma-2-9b-it`](https://huggingface.co/google/gemma-2-9b-it) |
| Gemini | `gemini-3.5-flash-lite` (Google AI Studio API) |
| NER | [`akdeniz27/bert-base-turkish-cased-ner`](https://huggingface.co/akdeniz27/bert-base-turkish-cased-ner) |
| NLI | [`joeddav/xlm-roberta-large-xnli`](https://huggingface.co/joeddav/xlm-roberta-large-xnli) |
| Dil modeli hakemi | `gpt-6-luna` (OpenAI API) |
| Anlam benzerliği | [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) |

Veri setlerini ve modelleri kullanırken her birinin kendi lisansına uyulmalıdır.

Bilge ile geliştirilmiştir — https://bilge.gov.tr/license

## Sınırlılıklar

- İnsan değerlendirmesi küçük (90 özet, sistem başına 30): sistemler arasındaki küçük farkları ayırmaya yetmez.
- Varlık sadakati yalnız isim ve sayıların haberde geçip geçmediğine bakar. İnsanların bulduğu hataların çoğu ise isimler arasındaki **ilişkideydi** ("olabilir"i "oldu" yapmak, bir kişiyi yanlış olaya bağlamak); bu metrik onları göremez.
- XL-Sum için ince ayarlı bir TURNA modeli yok; orada TR-News modeli kullanıldı. TURNA'nın XL-Sum'daki düşük ROUGE'u kısmen bundan kaynaklanabilir.

## Yapay zekâ kullanımı

Kodun yazımında yapay zekâ destekli kodlama araçlarından yararlanıldı. Yöntem kararları, insan etiketleri ve sonuçların yorumu proje sahibine aittir; bütün fonksiyonlar birim testleriyle sınanmıştır.

## Lisans

Bu depodaki kod [MIT lisansı](LICENSE) ile paylaşılmıştır: kaynak gösterilmesi koşuluyla serbestçe kullanılabilir, değiştirilebilir ve dağıtılabilir.

Bu lisans yalnızca kodu kapsar. Kullanılan veri setleri ve modeller kendi lisanslarına tabidir. `outputs/` altındaki özetler bu veri setlerinin haberlerinden üretildiği için onları kullanırken de ilgili veri setinin lisansına uyulmalıdır.
