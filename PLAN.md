# Proje Planı — Karbon Yoğunluğuna Duyarlı LLM İş Zamanlaması

> **Çalışma başlığı (EN):** *Carbon-Aware Scheduling of Batch LLM Inference Jobs on the Turkish Grid under GPU Memory and Quality Constraints*
>
> **Ders:** Optimizasyon — Dönem Projesi
> **Teslim tarihi:** `__ / __ / 2027` ← doldurun

---

## 1. Amaç ve Teslimatlar

**Amaç:** Son tarihi olan toplu (batch) LLM çıkarım işlerini; hangi saatte, hangi GPU'da, hangi modelle (ve hangi frekansta) çalıştırılacağına karar vererek **toplam CO₂ salımını minimize** etmek. Bunu yaparken son tarihleri, GPU belleğini, güç tavanını ve kalite tabanını sağlamak.

**Teslim edilecekler:**

| # | Teslimat | Format | Durum |
|---|---|---|---|
| D1 | Makale (en fazla 10 sayfa) | IEEE konferans şablonu (LaTeX, `IEEEtran`) | ☐ |
| D2 | Makaledeki **her** sonucu üreten kod | GitHub deposu | ☐ |
| D3 | Grafiksel özet (graphical abstract) | Tek görsel (PNG/PDF) | ☐ |

**Hocanın değerlendireceği 4 yetkinlik → projede nerede karşılanıyor:**

| Yetkinlik | Karşılığı |
|---|---|
| Problemi modelleme | Bölüm 3'teki MILP formülasyonu |
| Yapıya uygun yöntem seçimi | Kesin MILP çözümü + LP gevşetmesi alt sınırı + kayan ufuk (rolling-horizon) sezgiseli |
| Uygulama | Python + PuLP/HiGHS, gerçek veri boru hattı |
| Sonucu eleştirel değerlendirme | Optimalite boşluğu, duyarlılık analizi, tahmin hatası etkisi, sınırlılıklar |

---

## 2. Veri Kaynakları

**İlke:** Mümkün olan her parametre gerçek veriden gelir. Varsayım olanlar makalede açıkça belirtilir ve duyarlılık analizine girer.

| Parametre | Tür | Kaynak | Ham dosya yeri |
|---|---|---|---|
| Saatlik kaynak bazlı elektrik üretimi | Gerçek | EPİAŞ Şeffaflık Platformu — Gerçek Zamanlı Üretim | `data/raw/epias/` |
| Emisyon faktörleri (gCO₂/kWh) | Literatür | IPCC AR5 WGIII Annex III (yaşam döngüsü medyan değerleri) | `data/raw/emission_factors.csv` |
| İş gelişleri ve token sayıları | Gerçek | Azure LLM Inference Trace (`Azure/AzurePublicDataset`) | `data/raw/azure_trace/` |
| Token başına enerji ve verim | Gerçek ölçüm | ML.ENERGY Leaderboard / benchmark | `data/raw/mlenergy/` |
| Model kalite skorları | Gerçek | Model kartları (MMLU vb.) | `data/raw/model_quality.csv` |
| Model bellek ihtiyacı, KV-cache | Hesaplanan | Parametre sayısı × bit genişliği; KV formülü | `src/params.py` |
| Son tarihler `d_j` | **Varsayım** | Geliş zamanı + {2, 6, 12, 24} saat | Senaryo dosyası |
| Küme boyutu, güç tavanı | **Varsayım** | Örn. 8×A100, `P_cap` | Senaryo dosyası |
| ~~Frekans seviyeleri~~ → batch boyutu çalışma noktaları (güç, verim) | **Gerçek ölçüm** | ML.ENERGY (aynı dosyalar) | `data/processed/operating_points.csv` |

**Yedek kaynaklar:** EPİAŞ erişilemezse → Electricity Maps (TR bölgesi) veya Ember. ML.ENERGY yetersizse → Colab T4 üzerinde `nvidia-smi` ile kendi ölçümümüz.

---

## 3. Matematiksel Model (özet)

**Kümeler:** işler `J`, zaman dilimleri `T` (1 saat, 24–72 saat ufuk), GPU'lar `G`, modeller `M`, frekans seviyeleri `F`.

**Değişkenler:**
- `y[j,g,m,f,t] ≥ 0` : işlenen token sayısı
- `z[j,m] ∈ {0,1}` : j işi için m modelinin seçimi
- `h[g,m,t] ∈ {0,1}` : m modeli g GPU'sunda yüklü mü
- `u[g,f,t] ∈ {0,1}` : g GPU'su f frekansında açık mı
- `s[g,m,t] ≥ 0` : model yükleme (geçiş) göstergesi

**Amaç:**
`min Σ_t CI_t · Σ_g Σ_f P_f · u[g,f,t] · Δt + λ · Σ s[g,m,t]`

**Kısıtlar:**
1. İşin tamamlanması: `Σ y = W_j`
2. Tek model: `Σ_m z[j,m] = 1`, `y ≤ W_j · z[j,m]`
3. Zaman penceresi: `[r_j, d_j]` dışında `y = 0`
4. GPU zaman kapasitesi: `Σ_{j,m} y[j,g,m,f,t] / θ[m,f] ≤ u[g,f,t] · Δt`
5. Tek frekans durumu: `Σ_f u[g,f,t] ≤ 1`
6. Bellek: `Σ_m B_m · h[g,m,t] + KV payı ≤ Mem_g`
7. Model yüklü olmalı: `y ≤ W_j · h[g,m,t]`
8. Geçiş: `s[g,m,t] ≥ h[g,m,t] − h[g,m,t−1]`
9. Kalite tabanı: `Σ_m q_m · z[j,m] ≥ Q_j` (veya ortalama kalite ≥ `Q̄`)
10. Güç tavanı: `Σ P_f · u[g,f,t] ≤ P_cap`

**Sınıf:** MILP (karma tamsayılı doğrusal programlama).

**Kademeli geliştirme:** Önce **v0** (tek model, frekans yok, bellek yok) → **v1** (+model seçimi, +kalite) → **v2** (+bellek, +geçiş) → **v3** (+frekans, +güç tavanı). Her sürüm çalışır halde commit'lenir. Zaman yetmezse elimizde mutlaka çalışan bir sürüm olur.

---

## 4. Yöntemler

| Yöntem | Ne için | Araç |
|---|---|---|
| **M1 – Kesin MILP** | Küçük ve orta boyutlu örneklerde optimum | PuLP + HiGHS (ücretsiz); varsa Gurobi akademik |
| **M2 – LP gevşetmesi** | Alt sınır, optimalite boşluğu | Aynı model, tamsayı kısıtları gevşetilmiş |
| **M3 – Kayan ufuk (rolling-horizon)** | Büyük örnekler, gerçekçi çevrimiçi kullanım | M1'i 24 saatlik pencerelerle tekrar tekrar çözme |
| **B1 – FCFS (baseline)** | Karşılaştırma | Hemen çalıştır, büyük model, maksimum frekans |
| **B2 – Açgözlü karbon (baseline)** | Karşılaştırma | Her işi kendi penceresindeki en düşük `CI_t` saatine koy |

---

## 5. Depo Yapısı

```
optimization2/
├── PLAN.md                 ← bu dosya
├── README.md               ← kurulum + "tüm sonuçları üret" komutu
├── requirements.txt
├── data/
│   ├── raw/                ← indirilen ham veri (git'e büyükse eklenmez, indirme betiği eklenir)
│   └── processed/          ← temizlenmiş CSV'ler
├── scripts/
│   ├── download_data.py    ← tüm veriyi indirir
│   └── run_all.sh          ← makaledeki TÜM tablo/şekilleri üretir
├── src/
│   ├── carbon.py           ← EPİAŞ → CI_t
│   ├── workload.py         ← Azure trace → işler (W_j, r_j, d_j)
│   ├── params.py           ← model/GPU parametreleri
│   ├── model_milp.py       ← MILP kurulumu (v0..v3)
│   ├── heuristics.py       ← FCFS, açgözlü, rolling-horizon
│   └── experiments.py      ← deney tanımları
├── results/                ← CSV çıktıları
├── figures/                ← makale şekilleri
├── paper/                  ← LaTeX (IEEEtran)
└── abstract_graphic/       ← grafiksel özet
```

**Tekrarlanabilirlik kuralları:** Sabit rastgele tohum (seed), sürümleri sabitlenmiş `requirements.txt`, tek komutla tüm sonuçlar (`scripts/run_all.sh`), donanım bilgisi `results/` içine yazılır.

---

## 6. Deneyler (Bölüm VI'yı besleyecek)

| # | Deney | Değiştirilen | Çıktı (şekil/tablo) |
|---|---|---|---|
| E1 | Ana karşılaştırma | Yöntem: M1, M3, B1, B2 | Tablo: CO₂, enerji, kalite, süre |
| E2 | Son tarih esnekliği | Esneklik ∈ {2, 6, 12, 24} saat | Şekil: CO₂ tasarrufu – esneklik |
| E3 | Karbon ile kalite ödünleşimi | `Q̄` taraması | Şekil: Pareto cephesi |
| E4 | Ölçeklenebilirlik | İş sayısı, GPU sayısı | Şekil: çözüm süresi ve boşluk – boyut |
| E5 | Tahmin hatası | `CI_t`'ye gürültü (±%5–30) | Şekil: gerçekleşen CO₂ – hata |
| E6 | Mevsimsellik | Kış haftası ve yaz haftası | Tablo: tasarruf farkı |
| E7 | Ablasyon | v0 → v3 kısıt katmanları | Tablo: her kısıtın etkisi |

---

## 7. Makale Taslağı → Kaynak Eşlemesi

| Bölüm | İçerik | Kaynak | Tahmini uzunluk |
|---|---|---|---|
| Abstract + Index Terms | 150–250 kelime | Son yazılır | — |
| I. Introduction | Problem, önemi, katkılar (3–4 madde) | — | 1 sayfa |
| II. Related Work | Karbona duyarlı hesaplama, LLM sunma, GPU enerji | Bölüm 9 | 1 sayfa |
| III. Problem Formulation | Kümeler, değişkenler, amaç, kısıtlar, sınıf | §3 | 1.5 sayfa |
| IV. Method | M1–M3, neden uygun oldukları | §4 | 1 sayfa |
| V. Experimental Setup | Veri, parametreler, donanım, baseline'lar | §2, §6 | 1 sayfa |
| VI. Results & Discussion | E1–E7 | §6 | 2.5 sayfa |
| VII. Conclusion & Limitations | Varsayımlar, gelecek çalışma | — | 0.5 sayfa |
| References | ~15–25 kaynak | — | 0.5 sayfa |

---

## 8. İş Paketleri ve Zaman Çizelgesi

> Teslim tarihi girildiğinde haftalar takvime oturtulacak. Varsayılan: **8 hafta**.

### Faz 0 — Kurulum (Hafta 1)
- [x] Yerel git deposu, `requirements.txt`, klasör yapısı
- [x] GitHub'a yükleme: https://github.com/pelinsaglamer/OptimizationProject
- [x] Python ortamı (Python 3.12 venv: pandas, numpy, pulp, highspy, matplotlib)
- [ ] Overleaf'te IEEE şablonu

### Faz 1 — Veri (Hafta 1–2)
- [x] EPİAŞ erişimini kontrol et → anonim erişim kapalı, ücretsiz hesap gerekli
- [x] EPİAŞ hesabı aç, `.env` doldur, `download_data.py epias` çalıştır (2024, 8784 saat, eksiksiz)
- [x] Emisyon faktörü tablosu → `CI_t` serisi → `data/processed/carbon_intensity_2024.csv`
- [ ] Emisyon faktörlerini doğrula (özellikle petrol) + günlük/mevsimsel grafik
- [x] Azure 2024 trace'i indir, saatlik toplama → `data/processed/azure_hourly.csv` (168 saat, 27,3 M istek)
- [ ] Saatlik talebi işlere dönüştür (ölçek faktörü, slack). Not: trace UTC, Türkiye UTC+3'e kaydırılacak.
- [x] ML.ENERGY'den çalışma noktaları → `data/processed/operating_points.csv` (89 satır)
- [x] Model kalite tablosu → `data/model_quality.csv` (Qwen3 raporu Tablo 14/16/18; sütun hizası PDF'ten doğrulandı)
- [x] Bellek tablosu: mimari değerleri HuggingFace `config.json` dosyalarından
- **Kontrol noktası:** Tüm parametreler `data/processed/` içinde, her birinin kaynağı not edilmiş.

### Faz 2 — Model (Hafta 2–4)
- [x] v0 MILP (`src/model_milp.py`, `src/scenario.py`) gerçek veriyle çalışıyor
- [x] v0 için küçük oyuncak örnekle elle doğrulama (`tests/test_models.py`)
- [x] v1: model seçimi + kalite tabanı (Arena-Hard), oyuncak testli
- [x] v2: sıcak havuz / model başlatma (unit commitment yapısı) + boşta güç, oyuncak testli
- [x] v3: batch çalışma noktası seçimi + bellek kısıtı + güç tavanı, oyuncak testli (11 test)
- [x] Bellek modeli (`src/memory.py`): ağırlık + KV-cache, ML.ENERGY maks. batch'leriyle doğrulandı
- [ ] v1, v2, v3 sürümleri
- [ ] Olurluk testleri: tüm işler bitiyor mu, bellek aşılıyor mu (otomatik kontroller)
- **Kontrol noktası:** v3 gerçek veriyle orta boyutlu bir örnekte çözülüyor.

### Faz 3 — Yöntemler ve Baseline'lar (Hafta 4–5)
- [x] B1 FCFS, B2 açgözlü (`src/heuristics.py`, ortak `dispatch` maliyet modeli)
- [x] M2 LP gevşetmesi
- [x] M3 kayan ufuk + relax-and-fix yedeği + kapasite payı (`reserve`)
- **Kontrol noktası:** E1 tablosunun ilk hali.

### Faz 4 — Deneyler (Hafta 5–6)
- [x] E1 (`results/e1_methods.csv`)
- [x] E2–E7 + duyarlılık (`results/*.csv`)
- [x] `scripts/run_all.sh` (tek komut)
- [x] Şekiller f1–f7 (`figures/*.pdf`), çakışma kontrolü yapıldı. Doğrulanmış kategorik palet + işaretçi/çizgi stili (gri baskıda okunur)
- [x] LaTeX tabloları + sayı makroları (`src/tables.py` → `paper/generated/`)

### Faz 5 — Yazım (Hafta 6–8)
- [x] Taslak: tüm bölümler (`paper/main.tex`, 6 sayfa, özet 249 kelime)
- [x] Grafiksel özet (`abstract_graphic/`, `src/graphical_abstract.py`)
- [x] README: kurulum + tekrar üretme + tablo/şekil eşlemesi
- [x] Kaynakça: 18 girdi, Crossref/arXiv/yayıncı sayfasından doğrulandı
- [x] Yazar bilgileri (bölüm adı "Computer Engineering" varsayıldı — kontrol edilecek)
- [ ] Kullanıcı okuması ve düzeltmeler

### Faz 6 — Son Kontrol (Hafta 8)
- [ ] Temiz ortamda `run_all.sh` → makaledeki sayılarla birebir aynı mı?
- [ ] 10 sayfa sınırı, IEEE formatı, kaynakça tutarlılığı
- [x] Tüm kaynakların doğrulanması (künye, yıl, mekan)

---

## 9. Literatür (doğrulanacak başlangıç listesi)

- [x] Wiesner ve ark., "Let's Wait Awhile: How Temporal Workload Shifting Can Reduce Carbon Emissions in the Cloud", Middleware 2021
- [x] Radovanović ve ark., "Carbon-Aware Computing for Datacenters", IEEE Trans. Power Systems, 2022
- [x] Kwon ve ark., "Efficient Memory Management for LLM Serving with PagedAttention" (vLLM), SOSP 2023
- [x] Patel ve ark., "Splitwise: Efficient Generative LLM Inference Using Phase Splitting", ISCA 2024
- [x] Stojkovic ve ark., "DynamoLLM", HPCA 2025
- [x] ML.ENERGY / Zeus (Chung ve ark.)
- [ ] Yenilik kontrolü: Google Scholar'da "carbon-aware LLM inference scheduling" aramasının sonuçlarını not et

---

## 10. Riskler ve B Planları

| Risk | Olasılık | Etki | B planı |
|---|---|---|---|
| EPİAŞ API üyelik veya erişim sorunu | Orta | Yüksek | Sitedeki CSV indirme → Electricity Maps → Ember |
| ML.ENERGY'de uygun model/GPU yok | Orta | Orta | Colab T4'te kendi ölçümümüz |
| Frekans verisi bulunamıyor | Orta | Düşük | Frekans boyutu çıkarılır (v2'de kalınır), sınırlılık olarak yazılır |
| MILP büyük örneklerde çözülemiyor | Yüksek | Orta | Zaman limiti + boşluk raporu, M3 kayan ufuk. Bu durumun kendisi bir sonuç (E4). |
| Benzer bir yayın bulunması | Düşük–orta | Orta | Katkıyı Türkiye şebekesi + kısıt birleşimi olarak konumlandır |
| 10 sayfa sınırını aşma | Orta | Düşük | Ablasyon/mevsimsellik ayrıntıları kısaltılır |

---

## 11. Karar Günlüğü

| Tarih | Karar | Gerekçe |
|---|---|---|
| 2026-12-13 | Konu: karbon yoğunluğuna duyarlı LLM toplu iş zamanlaması (MILP) | Gerçek veri mevcut, yerel katkı, modelleme zenginliği |
| 2026-12-13 | Gerçek veri ilkesi; son tarih ve küme boyutu senaryo parametresi | Trace'de son tarih yok; duyarlılık analiziyle telafi edilecek |
| 2026-12-13 | **Frekans seviyesi yerine "batch boyutu çalışma noktası"** (`f` = max batch) | ML.ENERGY her (model, GPU, batch) için ölçülmüş güç ve verim veriyor: 89 gerçek çalışma noktası. Frekans verisi gerekmiyor. Büyük batch daha fazla KV-cache istiyor, yani bellek kısıtıyla doğal olarak bağlantılı. |
| 2026-12-13 | Modeller: Qwen3-8B / 14B / 32B (+ 30B-A3B MoE); GPU'lar: H100, B200 | ML.ENERGY'de aynı ailenin üç boyutu ölçülmüş; kalite ile enerji karşılaştırması tutarlı |
| 2026-12-13 | İş yükü: Azure 2024 **1 haftalık** konuşma trace'i | 2023 trace'i sadece 1 saat; 24–72 saatlik ufuk için 1 hafta gerekli |
| 2026-12-13 | EPİAŞ için ücretsiz hesap (TGT) gerekli; kimlik bilgileri `.env` içinde | API anonim erişime kapalı (HTTP 406) |
| 2026-12-13 | PuLP 4.3 API'si: `prob.add_variable`, `solve()` → `LpSolveStats` | Eski `LpVariable(...)` / `LpStatus` kaldırılmış |
| 2026-12-13 | MIP boşluk toleransı %0,1 | %0,01'de son kırıntıyı kapatmak 60 sn+ sürüyor; boşluk her sonuçta raporlanacak |
| 2026-12-13 | **İlk bulgu (v0):** 48 saat slack ile %13,8 CO₂ azalması, ama bunun ~%11'i GPU'ları dolu kullanmaktan (enerji: 487→433 kWh), sadece ~%3'ü saat kaydırmaktan | v0 yarı dolu GPU'ya tam güç yazıyor; bu etki abartılı. v3'teki batch çalışma noktaları (düşük yük = düşük güç) bunu düzeltecek. Makalede iki etki **ayrı ayrı** raporlanmalı. |
| 2026-12-13 | Türkiye'de gün içi CI farkı zayıf (saatlik ort. 390–463), günler arası fark büyük (trace haftası 282–452) | Karbon kazancı için uzun slack (24–72 saat) gerekiyor; E2 deneyinin ana mesajı bu olacak |
| 2026-12-13 | Kalite ölçütü: Arena-Hard (non-thinking); MMLU-Redux duyarlılık için | ML.ENERGY ölçümü sohbet iş yükü (lm-arena-chat); Arena-Hard da sohbet kalitesi |
| 2026-12-13 | Ana model seti: Qwen3-8B / 14B / 32B; 30B-A3B yalnızca ek deney | ML.ENERGY 30B-A3B'nin **2507** sürümünü ölçmüş, rapor ise orijinal sürümü değerlendiriyor: uyumsuz |
| 2026-12-13 | **v1 bulgusu:** Kalite tabanı 79,6→86,3 olunca CO₂ %47 artıyor (124→182 kg, slack 0); 89 ve üstü slack 0'da olursuz (32B kapasitesi yetmiyor), 24 saat slack ile 89 olurlu | E3 Pareto deneyinin ilk hali; slack kapasite darboğazını da gevşetiyor |
| 2026-12-13 | v1 bazı örneklerde 120 sn'de %0,1–0,2 boşlukta kalıyor | Kayan ufuk (M3) gerekliliğinin ilk kanıtı |
| 2026-12-13 | **v2 = sıcak havuz / başlatma** (unit commitment); bellek kısıtı v3'te batch seçimini sınırlayan kısıt olarak girecek | Sabit çalışma noktasında bellek kısıtı sadece sabit bir ön filtre olurdu; zaman boyunca bağlantıyı kuran asıl yapı GPU açma/kapama |
| 2026-12-13 | Bellek modeli doğrulaması: kapasite / ölçülen maks. batch → dizi başına 737–1011 token (4 yapılandırmada tutarlı) | Formül, ML.ENERGY'nin hangi batch'lere çıkabildiğini açıklıyor; makalede tablo olarak verilecek |
| 2026-12-13 | Akış değişkeni token yerine iş oranı `x = y/W_j ∈ [0,1]` | Katsayılar 2e-8…2 aralığındaydı; HiGHS kök LP'yi 120 sn'de çözemedi. Ölçekleme sonrası saniyeler. Makalede "numerical scaling" olarak anılmalı. |
| 2026-12-13 | H100 boşta gücü (`P_idle`) için güvenilir kaynak bulunamadı → varsayım (70 W), {0, 70, 150} taraması | Duyarlılık analizi |
| 2026-12-13 | **v2 bulgusu:** `P_idle` sonucu neredeyse etkilemiyor (CO₂ farkı < %1); optimizer GPU'ları boşta bekletmek yerine kapatıp yeniden başlatıyor (haftada 29–94 başlatma). Belirleyici parametre başlatma süresi `τ` (5 dk varsayım) | E5/duyarlılık: `τ` taranmalı (5, 15, 30 dk); gerçekte vLLM soğuk başlatması dakikalar sürüyor |
| 2026-12-13 | v3'te her modelin GPU sayısı sabit: 8B ve 14B → 1×H100, 32B → 2×H100 | Tek H100'de 32B en fazla batch 32 (bellek); çalışma noktası seçimi model başına tek GPU grubunda yapılıyor |
| 2026-12-13 | Bellek kısıtında dizi uzunluğu `L` = 1738 token (Azure trace ortalaması: 1632 giriş + 106 çıkış); 760 (ML.ENERGY'nin örtük değeri) duyarlılık için | Gerçek iş yükü uzun bağlamlı → KV-cache kısıtı bağlayıcı: 8B ≤ 192, 14B ≤ 128, 32B(2 GPU) ≤ 128 |
| 2026-12-13 | **Sınırlılık:** ML.ENERGY verimi ~640 çıkış token'lı sohbet iş yüküyle ölçülmüş; Azure istekleri bağlam ağırlıklı (106 çıkış). Gerçek verim (çıktı token/s) Azure iş yükünde muhtemelen daha düşük | Makalede açıkça yazılacak |
| 2026-12-13 | **v3 bulguları:** (1) Bellek kısıtı (L=1738) CO₂'yi %15 artırıyor (173→199 kg, S=0). (2) Batch uyarlaması v0/v2'deki "yarı dolu GPU tam güç" yapaylığını gideriyor: 24 sa slack tasarrufu %12,5'ten **%8'e** iniyor (gerçekçi değer). (3) %60 güç tavanı slack=0'da olursuz, 24 sa slack ile olurlu → esneklik güç tavanına uyumu mümkün kılıyor. (4) Güç tavanlı örnekte 120 sn sonunda %0,59 boşluk | E1/E2/E7 için ana sonuçlar; M3 (kayan ufuk) gerekçesi güçleniyor |
| 2026-12-13 | Kayan ufukta kalite tabanı **kümülatif** (önceki pencerelerde kesinleşen işler dahil) | Pencere başına taban örtüşen pencerelerde ihlale yol açıyordu (83,89 < 84) |
| 2026-12-13 | M3 pencere toleransı %0,5, süre 20 sn | %0,1'de her pencere 60 sn'ye takılıyordu; M3'ün amacı sınırlı süre |
| 2026-12-13 | M3'e yedek: **relax-and-fix** (LP → model seçimini yuvarla + kaliteyi onar → MILP) | Bazı pencerelerde HiGHS hiç olurlu çözüm bulamıyordu |
| 2026-12-13 | M3'e **kapasite payı** (`reserve`): kesinleşmeyen dilimlerde kapasitenin yalnızca (1−r)'si planlanır | Miyopik birikim + kalite tabanı + güç tavanı → sonraki pencere olursuz. r=0 ve 0,3'te %60 tavanlı vaka olursuz, r=0,5'te olurlu (193,5 kg, MILP 190,2) |
| 2026-12-13 | **E1 bulgusu:** B2 (açgözlü karbon) B1'den bile kötü (200,8 vs 199,9 kg): en temiz saatleri tam kapasiteye doldurmak başlatma ve yarım instance israfı yaratıyor. Türkiye'de gün içi CI farkı zayıf olduğu için saf zaman kaydırma yetmiyor; enerji ile birlikte optimize etmek şart | Tartışma bölümünün ana argümanlarından biri |
| 2026-12-13 | E6 mevsim haftaları: Oca 7–13, Nis 14–20, May 12–18, Tem 14–20, Eki 6–12 (hepsi Pazar başlangıçlı, haftanın günü hizalı) | Aynı iş yükü haftası, farklı şebeke koşulları |
| 2026-12-13 | E5 tahmin: log-normal gürültü σ∈{0,05…0,3} × 5 tohum + kalıcılık tahmini (dünün aynı saati, gerçek veri) | Plan tahminle, maliyet gerçek CI ile |
| 2026-12-13 | **Ana bulgu (E2+E6+E7):** M1, FCFS'e göre %8,3–9,3 CO₂ azaltıyor (5 mevsimde de); bunun **~6,5 puanı enerji** (batch/konsolidasyon), yalnızca **~2–3 puanı temiz saate kayma**. Tasarrufun çoğu 2 saat slack ile geliyor. Karbon farkındalığı Türkiye'de ikincil; enerji-farkında toplu iş planlaması birincil | Başlık/özet bu dürüst mesaja göre yazılmalı |
| 2026-12-13 | E7: basit modeller (v0/v1) slack faydasını abartıyor (%13,3 vs %7,9) ve mutlak CO₂'yi %8 düşük tahmin ediyor | "Modelleme ayrıntısı neden önemli" argümanı |
| 2026-12-13 | E5: kalıcılık tahmini (dünün aynı saati) yalnızca %0,5 kayıp; σ=0,3 gürültüde bile FCFS'ten %4,6 iyi | Yöntem tahmin hatasına dayanıklı |
| 2026-12-13 | E4: M1'in boşluğu küme büyüdükçe küçülüyor (%0,41→0,12; 64 GPU'da 20 sn'de optimal); M3 LP'ye %1,3–1,9 uzak, 40–110 sn. M3'ün asıl değeri çevrimiçi kullanım (tam hafta öngörüsü gerekmez) | Hız iddiası abartılmamalı |
| 2026-12-13 | E3: kalite 79,6→86,3 CO₂'yi +%48 artırıyor; 86,3 üstü çok dik (89'da +%49 daha), slack 0'da 86,3 üstü olursuz | Pareto |
| 2026-12-13 | Duyarlılık: τ, P_idle, L sonucu ±1 puan değiştiriyor; doluluk %30'da tasarruf %11,5'e çıkıyor, %70'te slack 0 olursuz | Sağlam sonuç; doluluk asıl belirleyici |
| 2026-12-13 | Emisyon faktörleri IPCC AR5 Tablo A.III.2 (s. 1335) ile doğrulandı; petrol tabloda yok → 650 varsayımı, etkisi < 1 g/kWh (üretimin %0,23'ü) | Makalede belirtildi |
| 2026-12-13 | Makaledeki tüm sayılar `paper/generated/numbers.tex` makrolarından | Elle kopyalama hatası olmasın; deneyler yenilenince makale de yenilenir |
| 2026-12-13 | Qwen3 kalite skorları (Arena-Hard, MMLU-Redux, GPQA) rapor PDF'inden Tablo 14/16/18 ekran görüntüleriyle doğrulandı | Hepsi eşleşti, sonuçlar değişmedi |
| | | |

---

## 12. Sıradaki Adım

➡️ **Faz 6:** Kullanıcı taslağı okur; yazar bilgileri; GitHub'a yükleme; temiz ortamda `run_all.sh` ile son doğrulama.
